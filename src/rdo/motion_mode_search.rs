// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Per-block state for searching the motion modes of inter candidates.

use crate::context::{
  has_overlappable_candidates, motion_mode_signalled, CandidateMV,
  ContextWriter, TileBlockOffset,
};
use crate::cpu_features::CpuFeatureLevel;
use crate::ec::{Writer, WriterCounter};
use crate::encoder::FrameInvariants;
use crate::tiling::PlaneRegion;
use crate::global_motion::global_mvs;
use crate::mc::MotionVector;
use crate::motion_stats::{
  obmc_controls, obmc_level, sequence_qp, wm_controls, wm_level,
  ObmcControls, WmControls, PRUNE_OBMC, PRUNE_WARP,
};
use crate::obmc::{obmc_motion_search, ObmcFullPel, ObmcPreds, Overlaps};
use crate::partition::{BlockSize, RefType};
use crate::predict::{MotionMode, PredictionMode};
use crate::tiling::{PlaneRegionMut, TileStateMut};
use crate::util::{CastFromPrimitive, Pixel};
use crate::warp::{
  banded_warp_model, find_samples, local_warp_model, refine_warped_mv,
  sah_refine_warped_mv, WarpModel,
};

pub(super) struct MotionModeSearch<T: Pixel> {
  bsize: BlockSize,
  bo: TileBlockOffset,
  /// The overlapping neighbours and their luma predictions, built once per
  /// block. libaom: av1_build_prediction_by_above_preds and
  /// av1_build_prediction_by_left_preds in handle_inter_mode setup.
  obmc: Option<(Overlaps, ObmcPreds<T>)>,
  /// The OBMC controls when the block may use OBMC at this level and the
  /// block size is not pruned.
  obmc_ctrls: Option<ObmcControls>,
  /// The warped motion controls of the frame.
  wm_ctrls: Option<WmControls>,
}

/// The variance of the difference between a source block and a prediction.
pub(super) fn block_variance<T: Pixel>(
  src: &PlaneRegion<'_, T>, pred: &PlaneRegion<'_, T>, w: usize, h: usize,
) -> u64 {
  let (mut sum, mut sse) = (0i64, 0i64);
  for r in 0..h {
    for (&s, &p) in src[r][..w].iter().zip(&pred[r][..w]) {
      let d = i64::from(i32::cast_from(s) - i32::cast_from(p));
      sum += d;
      sse += d * d;
    }
  }
  (sse - sum * sum / (w * h) as i64) as u64
}

impl<T: Pixel> MotionModeSearch<T> {
  pub(super) fn new(
    fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
    bsize: BlockSize, bo: TileBlockOffset,
  ) -> Self {
    let blocks = cw.bc.blocks.as_const();
    let obmc = (fi.is_motion_mode_switchable
      && bsize.width().min(bsize.height()) >= 8
      && has_overlappable_candidates(&blocks, bo, bsize))
    .then(|| {
      let overlaps = Overlaps::new(&blocks, bo, bsize);
      let preds = ObmcPreds::new(fi, ts, &overlaps, bo, bsize, 1);
      (overlaps, preds)
    });
    let qp = sequence_qp(fi);
    // SAH: svt_aom_obmc_motion_mode_allowed (max_blk_size); libaom:
    // prune_obmc_prob_thresh in motion_mode_rd.
    let obmc_ctrls = obmc_controls(obmc_level(qp)).filter(|c| {
      PRUNE_OBMC
        && obmc.is_some()
        && bsize.width().max(bsize.height()) <= c.max_blk_size
        && !fi.motion_stats.prunes_obmc(fi, bsize)
    });
    // SAH: the base layer is temporal layer 0.
    let wm_ctrls = wm_controls(wm_level(fi.pyramid_level == 0, qp))
      .filter(|_| PRUNE_WARP && fi.is_motion_mode_switchable);
    Self { bsize, bo, obmc, obmc_ctrls, wm_ctrls }
  }

  /// Whether a candidate's translation faces off against OBMC: a single
  /// reference candidate that may signal a motion mode, when this level
  /// allows OBMC for the block.
  ///
  /// SAH: obmc_trans_face_off, svt_aom_obmc_motion_mode_allowed
  pub(super) fn faces_off_obmc(
    &self, fi: &FrameInvariants<T>, cw: &ContextWriter, mode: PredictionMode,
    refs: [RefType; 2],
  ) -> bool {
    self.obmc_ctrls.is_some()
      && motion_mode_signalled(
        fi,
        &cw.bc.blocks.as_const(),
        self.bo,
        self.bsize,
        mode,
        refs,
      )
  }

  /// Blend the neighbours' predictions into a luma prediction of the block.
  pub(super) fn blend_obmc(
    &self, dst: &mut PlaneRegionMut<'_, T>, cpu: CpuFeatureLevel,
  ) {
    if let Some((overlaps, preds)) = &self.obmc {
      preds.blend(0, dst, overlaps, self.bsize, cpu);
    }
  }

  /// The cost in 1/8 bits of coding OBMC rather than translation.
  ///
  /// SAH: obmc_trans_face_off (motion_mode_fac_bits)
  pub(super) fn obmc_rate_delta(
    &self, fi: &FrameInvariants<T>, cw: &ContextWriter, refs: [RefType; 2],
  ) -> i64 {
    let warp_allowed = fi.allow_warped_motion
      && fi.force_integer_mv == 0
      && !find_samples(&cw.bc.blocks.as_const(), self.bo, self.bsize, refs[0])
        .is_empty();
    let bits = |m: MotionMode| {
      let mut w = WriterCounter::new();
      if warp_allowed {
        w.symbol(m as u32, &cw.fc.motion_mode_cdf[self.bsize as usize]);
      } else {
        w.symbol(
          u32::from(m == MotionMode::OBMC_CAUSAL),
          &cw.fc.obmc_cdf[self.bsize as usize],
        );
      }
      i64::from(w.tell_frac())
    };
    bits(MotionMode::OBMC_CAUSAL) - bits(MotionMode::SIMPLE_TRANSLATION)
  }

  /// The motion vectors of a candidate that won the OBMC face-off, refined
  /// at the last stage for NEWMV as the level asks.
  ///
  /// SAH: opt_non_translation_motion_mode, svt_aom_obmc_motion_refinement
  pub(super) fn faced_off_obmc_mvs(
    &self, fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
    mode: PredictionMode, refs: [RefType; 2], mvs: [MotionVector; 2],
    mv_stack: &[CandidateMV],
  ) -> [MotionVector; 2] {
    let (Some(ctrls), Some((overlaps, preds))) = (self.obmc_ctrls, &self.obmc)
    else {
      return mvs;
    };
    if mode != PredictionMode::NEWMV
      || self.bsize.width().max(self.bsize.height())
        > ctrls.max_blk_size_to_refine
    {
      return mvs;
    }
    // SAH: single_motion_search; levels 2 and 4 search sub-pel only.
    let full_pel = (!matches!(ctrls.refine_level, 2 | 4)).then_some(
      ObmcFullPel {
        range: ctrls.fpel_search_range,
        diag: ctrls.fpel_search_diag,
        floor_start: true,
      },
    );
    let ref_mv = self.ref_mv(fi, ts, refs, mv_stack);
    let mv = obmc_motion_search(
      fi, ts, preds, overlaps, self.bo, self.bsize, refs[0], mvs[0], ref_mv,
      full_pel,
    );
    if mv == ref_mv {
      mvs
    } else {
      [mv, mvs[1]]
    }
  }

  fn ref_mv(
    &self, fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
    refs: [RefType; 2], mv_stack: &[CandidateMV],
  ) -> MotionVector {
    mv_stack.first().map_or_else(
      || {
        let frame_bo = ts.to_frame_block_offset(self.bo).0;
        global_mvs(fi, refs, self.bsize, frame_bo)[0]
      },
      |c| c.this_mv,
    )
  }

  /// A warped motion candidate made from a translation candidate, with its
  /// motion vectors and model, when the level injects one for the mode and
  /// the model passes the band check. A NEWMV candidate is refined first
  /// when the level refines at injection.
  ///
  /// SAH: inj_non_simple_modes (INJECT WARP), warped_motion_mode_allowed,
  /// svt_aom_warped_motion_parameters
  pub(super) fn inject_warp(
    &self, fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
    cw: &ContextWriter, mode: PredictionMode, refs: [RefType; 2],
    mvs: [MotionVector; 2], mv_stack: &[CandidateMV],
  ) -> Option<([MotionVector; 2], WarpModel)> {
    let ctrls = self.wm_ctrls?;
    let injected = match mode {
      PredictionMode::NEWMV => true,
      PredictionMode::NEARESTMV
      | PredictionMode::NEAR0MV
      | PredictionMode::NEAR1MV
      | PredictionMode::NEAR2MV => ctrls.use_wm_for_mvp,
      _ => false,
    };
    let blocks = cw.bc.blocks.as_const();
    if !injected
      || !fi.allow_warped_motion
      || fi.force_integer_mv != 0
      || !motion_mode_signalled(fi, &blocks, self.bo, self.bsize, mode, refs)
    {
      return None;
    }
    let samples = find_samples(&blocks, self.bo, self.bsize, refs[0]);
    if samples.is_empty() {
      return None;
    }
    let bands = Some((ctrls.lower_band_th, ctrls.upper_band_th));
    let mut mv = mvs[0];
    if mode == PredictionMode::NEWMV
      && ctrls.refinement_iterations > 0
      && ctrls.refine_level == 0
    {
      let ref_mv = self.ref_mv(fi, ts, refs, mv_stack);
      mv = sah_refine_warped_mv(
        fi,
        ts,
        self.bo,
        self.bsize,
        refs[0],
        &samples,
        mv,
        ref_mv,
        ctrls.refinement_iterations,
        ctrls.refine_diag,
        bands,
      );
    }
    let frame_bo = ts.to_frame_block_offset(self.bo).0;
    let model = banded_warp_model(&samples, self.bsize, mv, frame_bo, bands)?;
    Some(([mv, mvs[1]], model))
  }

  /// The motion vectors of an injected warped motion candidate, refined at
  /// the first stage for NEWMV as the level asks. A refinement that moves
  /// the vector to a valid model replaces it.
  ///
  /// SAH: opt_non_translation_motion_mode, svt_aom_wm_motion_refinement
  pub(super) fn staged_warp_mvs(
    &self, fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
    cw: &ContextWriter, mode: PredictionMode, refs: [RefType; 2],
    mvs: [MotionVector; 2], mv_stack: &[CandidateMV],
  ) -> [MotionVector; 2] {
    let Some(ctrls) = self.wm_ctrls else {
      return mvs;
    };
    if mode != PredictionMode::NEWMV
      || ctrls.refinement_iterations == 0
      || ctrls.refine_level != 1
    {
      return mvs;
    }
    let samples =
      find_samples(&cw.bc.blocks.as_const(), self.bo, self.bsize, refs[0]);
    let bands = (!ctrls.shut_approx_if_not_mds0)
      .then_some((ctrls.lower_band_th, ctrls.upper_band_th));
    let ref_mv = self.ref_mv(fi, ts, refs, mv_stack);
    let mv = sah_refine_warped_mv(
      fi,
      ts,
      self.bo,
      self.bsize,
      refs[0],
      &samples,
      mvs[0],
      ref_mv,
      ctrls.refinement_iterations,
      ctrls.refine_diag,
      bands,
    );
    let frame_bo = ts.to_frame_block_offset(self.bo).0;
    if mv != mvs[0]
      && local_warp_model(&samples, self.bsize, mv, frame_bo).is_some()
    {
      [mv, mvs[1]]
    } else {
      mvs
    }
  }

  /// The motion vectors to try a candidate with in OBMC, if it may use OBMC.
  /// NEWMV refines its vector against the overlapped target.
  ///
  /// libaom: motion_mode_rd (OBMC_CAUSAL), av1_check_newmv_joint_nonzero
  pub(super) fn obmc_mvs(
    &mut self, fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
    cw: &ContextWriter, mode: PredictionMode, refs: [RefType; 2],
    mvs: [MotionVector; 2], mv_stack: &[CandidateMV],
  ) -> Option<[MotionVector; 2]> {
    let (overlaps, preds) = self.obmc.as_ref()?;
    if !motion_mode_signalled(
      fi,
      &cw.bc.blocks.as_const(),
      self.bo,
      self.bsize,
      mode,
      refs,
    ) {
      return None;
    }
    if mode != PredictionMode::NEWMV {
      return Some(mvs);
    }
    let ref_mv = mv_stack.first().map_or_else(
      || {
        let frame_bo = ts.to_frame_block_offset(self.bo).0;
        global_mvs(fi, refs, self.bsize, frame_bo)[0]
      },
      |c| c.this_mv,
    );
    let mv = obmc_motion_search(
      fi,
      ts,
      preds,
      overlaps,
      self.bo,
      self.bsize,
      refs[0],
      mvs[0],
      ref_mv,
      Some(ObmcFullPel::LIBAOM),
    );
    (mv != ref_mv).then_some([mv, mvs[1]])
  }
}

impl<T: Pixel> MotionModeSearch<T> {
  /// The motion vectors to try a candidate with in local warped motion, if
  /// it may use it and its neighbours give a valid model. NEWMV refines its
  /// vector against the warped prediction.
  ///
  /// libaom: motion_mode_allowed, motion_mode_rd (WARPED_CAUSAL),
  /// av1_refine_warped_mv
  pub(super) fn warp_mvs(
    &self, fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
    cw: &ContextWriter, mode: PredictionMode, refs: [RefType; 2],
    mvs: [MotionVector; 2], mv_stack: &[CandidateMV],
  ) -> Option<[MotionVector; 2]> {
    let blocks = cw.bc.blocks.as_const();
    if !fi.allow_warped_motion
      || fi.force_integer_mv != 0
      || !motion_mode_signalled(fi, &blocks, self.bo, self.bsize, mode, refs)
    {
      return None;
    }
    let samples = find_samples(&blocks, self.bo, self.bsize, refs[0]);
    let frame_bo = ts.to_frame_block_offset(self.bo).0;
    let model = local_warp_model(&samples, self.bsize, mvs[0], frame_bo)?;
    if mode != PredictionMode::NEWMV {
      return Some(mvs);
    }
    let ref_mv = mv_stack.first().map_or_else(
      || {
        let frame_bo = ts.to_frame_block_offset(self.bo).0;
        global_mvs(fi, refs, self.bsize, frame_bo)[0]
      },
      |c| c.this_mv,
    );
    let mv = refine_warped_mv(
      fi, ts, self.bo, self.bsize, refs[0], &samples, mvs[0], model, ref_mv,
    );
    Some([mv, mvs[1]])
  }
}
