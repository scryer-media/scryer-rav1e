// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Motion mode syntax: eligibility, overlappable neighbours and the
//! `use_obmc` / `motion_mode` symbols.

use super::*;
use crate::predict::{MotionMode, PredictionMode};

/// Whether a block above or to the left, inside the tile, is inter coded.
///
/// libaom: av1_count_overlappable_neighbors; AV1 spec:
/// has_overlappable_candidates. Only the odd 4x4 column (row) of each 8x8
/// pair is examined, clamped to the last column (row) of the frame.
pub fn has_overlappable_candidates(
  blocks: &TileBlocks<'_>, bo: TileBlockOffset, bsize: BlockSize,
) -> bool {
  let (x, y) = (bo.0.x, bo.0.y);
  if y > 0 {
    let end = blocks.cols().min(x + bsize.width_mi());
    let mut x4 = x;
    while x4 < end {
      let x5 = (x4 | 1).min(blocks.cols() - 1);
      if blocks[y - 1][x5].ref_frames[0] > INTRA_FRAME {
        return true;
      }
      x4 += 2;
    }
  }
  if x > 0 {
    let end = blocks.rows().min(y + bsize.height_mi());
    let mut y4 = y;
    while y4 < end {
      let y5 = (y4 | 1).min(blocks.rows() - 1);
      if blocks[y5][x - 1].ref_frames[0] > INTRA_FRAME {
        return true;
      }
      y4 += 2;
    }
  }
  false
}

/// Whether the block signals a motion mode at all.
///
/// libaom: is_motion_variation_allowed_bsize, is_motion_variation_allowed
/// (with the overlappable count); AV1 spec: read_motion_mode. The caller has
/// already excluded skip mode.
pub fn motion_mode_signalled<T: Pixel>(
  fi: &FrameInvariants<T>, blocks: &TileBlocks<'_>, bo: TileBlockOffset,
  bsize: BlockSize, mode: PredictionMode, ref_frames: [RefType; 2],
) -> bool {
  fi.is_motion_mode_switchable
    && bsize.width().min(bsize.height()) >= 8
    && !(fi.force_integer_mv == 0
      && mode == PredictionMode::GLOBALMV
      && fi.globalmv_transformation_type[ref_frames[0].to_index()]
        > GlobalMVMode::TRANSLATION)
    && ref_frames[1] == NONE_FRAME
    && has_overlappable_candidates(blocks, bo, bsize)
}

impl ContextWriter<'_> {
  /// Write the motion mode of a block for which
  /// [`motion_mode_signalled`] holds. `warp_allowed` is the spec's condition
  /// for the three-symbol `motion_mode` (warped motion allowed in the frame,
  /// at least one warp sample, an unscaled reference and fractional motion
  /// vectors).
  pub fn write_motion_mode<W: Writer>(
    &mut self, w: &mut W, bsize: BlockSize, motion_mode: MotionMode,
    warp_allowed: bool,
  ) {
    if warp_allowed {
      let cdf = &self.fc.motion_mode_cdf[bsize as usize];
      symbol_with_update!(self, w, motion_mode as u32, cdf);
    } else {
      debug_assert!(motion_mode != MotionMode::WARPED_CAUSAL);
      let cdf = &self.fc.obmc_cdf[bsize as usize];
      symbol_with_update!(
        self,
        w,
        (motion_mode == MotionMode::OBMC_CAUSAL) as u32,
        cdf
      );
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::ec::WriterCounter;

  fn cdf_words(fc: &CDFContext) -> Vec<u16> {
    let len = std::mem::size_of::<CDFContext>() / 2;
    // SAFETY: CDFContext is repr(C) and made only of u16 arrays.
    unsafe {
      std::slice::from_raw_parts(fc as *const CDFContext as *const u16, len)
    }
    .to_vec()
  }

  // The small log copies 4 values and the large log 16 from each logged
  // CDF. Updates to the motion-mode CDFs interleaved with large-CDF updates
  // must roll back to the exact checkpoint state, whichever log restores
  // last.
  #[test]
  fn motion_mode_cdfs_roll_back_with_large_cdf_updates() {
    let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    let mut frame = FrameBlocks::new(1, 1);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(100);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    let mut w = WriterCounter::new();
    let checkpoint = cw.checkpoint(&bo, ChromaSampling::Cs420);
    let before = cdf_words(cw.fc);
    let dims = [4, 8, 16, 32, 64, 128];
    let bsizes: Vec<BlockSize> = dims
      .iter()
      .flat_map(|&w| dims.iter().map(move |&h| (w, h)))
      .filter_map(|(w, h)| BlockSize::from_width_and_height_opt(w, h).ok())
      .collect();
    std::assert_eq!(bsizes.len(), BlockSize::BLOCK_SIZES_ALL);
    for round in 0..3 {
      for &bsize in &bsizes {
        let mode = [
          MotionMode::OBMC_CAUSAL,
          MotionMode::WARPED_CAUSAL,
          MotionMode::SIMPLE_TRANSLATION,
        ][(bsize as usize + round) % 3];
        cw.write_motion_mode(&mut w, bsize, mode, true);
        let obmc = if mode == MotionMode::WARPED_CAUSAL {
          MotionMode::OBMC_CAUSAL
        } else {
          mode
        };
        cw.write_motion_mode(&mut w, bsize, obmc, false);
      }
      for s in 0..8 {
        symbol_with_update!(cw, w, s, &cw.fc.cfl_sign_cdf);
        symbol_with_update!(cw, w, s, &cw.fc.compound_mode_cdf[0]);
        symbol_with_update!(cw, w, s, &cw.fc.partition_w128_cdf[3]);
        symbol_with_update!(cw, w, s % 5, &cw.fc.eob_flag_cdf16[0][0]);
        symbol_with_update!(cw, w, s % 5, &cw.fc.intra_tx_2_cdf[0][0]);
      }
    }
    std::assert_ne!(cdf_words(cw.fc), before);
    cw.rollback(&checkpoint);
    std::assert_eq!(cdf_words(cw.fc), before);
  }
}
