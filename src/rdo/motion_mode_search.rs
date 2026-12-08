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
use crate::obmc::{obmc_motion_search, ObmcPreds, Overlaps};
use crate::partition::{BlockSize, RefType};
use crate::predict::PredictionMode;
use crate::tiling::TileStateMut;
use crate::util::Pixel;
use crate::warp::{find_samples, local_warp_model, refine_warped_mv};

pub(super) struct MotionModeSearch<T: Pixel> {
  bsize: BlockSize,
  bo: TileBlockOffset,
  /// The overlapping neighbours and their luma predictions, built once per
  /// block. libaom: av1_build_prediction_by_above_preds and
  /// av1_build_prediction_by_left_preds in handle_inter_mode setup.
  obmc: Option<(Overlaps, ObmcPreds<T>)>,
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
    Self { bsize, bo, obmc }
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
      fi, ts, preds, overlaps, self.bo, self.bsize, refs[0], mvs[0], ref_mv,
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
