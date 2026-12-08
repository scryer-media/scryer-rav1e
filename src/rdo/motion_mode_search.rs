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
use crate::encoder::FrameInvariants;
use crate::global_motion::global_mvs;
use crate::mc::MotionVector;
use crate::motion_stats::{
  hierarchical_levels, sequence_qp, wm_controls, wm_level, WmControls,
};
use crate::obmc::{obmc_motion_search, ObmcPreds, Overlaps};
use crate::partition::{BlockSize, RefType};
use crate::predict::PredictionMode;
use crate::tiling::TileStateMut;
use crate::util::Pixel;
use crate::warp::{
  banded_warp_model, find_samples, local_warp_model, sah_refine_warped_mv,
  WarpModel,
};

pub(super) struct MotionModeSearch<T: Pixel> {
  bsize: BlockSize,
  bo: TileBlockOffset,
  /// The overlapping neighbours and their luma predictions, built once per
  /// block. libaom: av1_build_prediction_by_above_preds and
  /// av1_build_prediction_by_left_preds in handle_inter_mode setup.
  obmc: Option<(Overlaps, ObmcPreds<T>)>,
  /// The warped motion controls of the frame.
  wm_ctrls: Option<WmControls>,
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
    // SAH: svt_aom_sig_deriv_mode_decision_config_default
    let wm_ctrls = wm_controls(wm_level(
      fi.pyramid_level,
      hierarchical_levels(fi),
      sequence_qp(fi),
    ))
    .filter(|_| fi.is_motion_mode_switchable);
    Self { bsize, bo, obmc, wm_ctrls }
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
    // libaom: prune_obmc_prob_thresh in motion_mode_rd
    if fi.motion_stats.prunes_obmc(fi, self.bsize) {
      return None;
    }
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
    let ref_mv = self.ref_mv(fi, ts, refs, mv_stack);
    let mv = obmc_motion_search(
      fi, ts, preds, overlaps, self.bo, self.bsize, refs[0], mvs[0], ref_mv,
    );
    (mv != ref_mv).then_some([mv, mvs[1]])
  }
}
