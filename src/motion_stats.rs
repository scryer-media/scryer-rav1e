// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! How much of the motion mode and global motion search a frame runs: the
//! per-preset levels of OBMC and local warped motion, and the statistics of
//! earlier frames that prune OBMC and global motion.

use crate::api::FrameType;
use crate::encoder::FrameInvariants;
use crate::partition::{BlockSize, GlobalMVMode};
use crate::util::Pixel;

const BLOCK_SIZES_ALL: usize = BlockSize::BLOCK_SIZES_ALL;

// Measurement toggles: each prunes one tool the reference way.
pub const PRUNE_OBMC: bool = true;
pub const PRUNE_WARP: bool = true;
pub const PRUNE_GM: bool = true;

/// libaom: FRAME_UPDATE_TYPES
const FRAME_UPDATE_TYPES: usize = 7;
const KF_UPDATE: usize = 0;
const LF_UPDATE: usize = 1;
const ARF_UPDATE: usize = 3;
const INTNL_ARF_UPDATE: usize = 6;

/// The libaom frame update type of a frame of the pyramid: the top level is
/// the altref, the middle level an internal altref and the bottom level a
/// leaf.
///
/// libaom: get_frame_update_type
fn update_type<T: Pixel>(fi: &FrameInvariants<T>) -> usize {
  if fi.frame_type == FrameType::KEY {
    KF_UPDATE
  } else {
    match fi.pyramid_level {
      0 => ARF_UPDATE,
      1 => INTNL_ARF_UPDATE,
      _ => LF_UPDATE,
    }
  }
}

// libaom: default_obmc_probs
const DEFAULT_OBMC_PROBS: [[u8; BLOCK_SIZES_ALL]; FRAME_UPDATE_TYPES] = [
  [0; BLOCK_SIZES_ALL],
  [
    0, 0, 0, 106, 90, 90, 97, 67, 59, 70, 28, 30, 38, 16, 16, 16, 0, 0, 44, 50,
    26, 25,
  ],
  [0; BLOCK_SIZES_ALL],
  [
    0, 0, 0, 98, 93, 97, 68, 82, 85, 33, 30, 33, 16, 16, 16, 16, 0, 0, 43, 37,
    26, 16,
  ],
  [
    0, 0, 0, 91, 80, 76, 78, 55, 49, 24, 16, 16, 16, 16, 16, 16, 0, 0, 29, 45,
    16, 38,
  ],
  [0; BLOCK_SIZES_ALL],
  [
    0, 0, 0, 103, 89, 89, 89, 62, 63, 76, 34, 35, 32, 19, 16, 16, 0, 0, 49, 55,
    29, 19,
  ],
];

/// The statistics a frame's search reads from the frames coded before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameMotionStats {
  /// libaom: disable_gm_search_based_on_stats
  pub gm_search_disabled: bool,
  /// libaom: frame_probs.obmc_probs for the frame's update type
  pub obmc_probs: [u8; BLOCK_SIZES_ALL],
}

impl Default for FrameMotionStats {
  fn default() -> Self {
    Self { gm_search_disabled: false, obmc_probs: [0; BLOCK_SIZES_ALL] }
  }
}

impl FrameMotionStats {
  /// Whether OBMC is pruned for a block size.
  ///
  /// libaom: prune_obmc_prob_thresh in motion_mode_rd
  pub fn prunes_obmc<T: Pixel>(
    &self, fi: &FrameInvariants<T>, bsize: BlockSize,
  ) -> bool {
    // libaom: set_good_speed_feature_framesize_dependent at speed 2
    let thresh = if fi.width.min(fi.height) >= 720 { 16 } else { 8 };
    self.obmc_probs[bsize as usize] < thresh
  }
}

/// The statistics carried from frame to frame.
#[derive(Clone, Debug)]
pub struct MotionStats {
  obmc_probs: [[u8; BLOCK_SIZES_ALL]; FRAME_UPDATE_TYPES],
  /// libaom: valid_gm_model_found; `None` until a frame of the type is
  /// coded in the group.
  gm_found: [Option<bool>; FRAME_UPDATE_TYPES],
}

impl Default for MotionStats {
  fn default() -> Self {
    Self { obmc_probs: DEFAULT_OBMC_PROBS, gm_found: [None; FRAME_UPDATE_TYPES] }
  }
}

impl MotionStats {
  /// The statistics for a frame about to be coded. A group restarts at its
  /// altref or at a key frame.
  ///
  /// libaom: av1_compute_global_motion_facade, disable_gm_search_based_on_stats
  pub fn frame<T: Pixel>(
    &mut self, fi: &FrameInvariants<T>,
  ) -> FrameMotionStats {
    let update = update_type(fi);
    if update == KF_UPDATE || update == ARF_UPDATE {
      self.gm_found = [None; FRAME_UPDATE_TYPES];
    }
    let present = |t: usize| self.gm_found[t] != Some(false);
    FrameMotionStats {
      gm_search_disabled: !(present(ARF_UPDATE)
        || present(INTNL_ARF_UPDATE)
        || present(LF_UPDATE)),
      obmc_probs: self.obmc_probs[update],
    }
  }

  /// Fold in a coded frame: whether any reference has a global motion
  /// model, and for each block size how many blocks that could use OBMC did.
  ///
  /// libaom: update_gm_stats, av1_encode_frame (obmc_probs)
  pub fn update<T: Pixel>(
    &mut self, fi: &FrameInvariants<T>, obmc_used: &[[u32; 2]; BLOCK_SIZES_ALL],
  ) {
    let update = update_type(fi);
    let present =
      fi.global_motion.iter().any(|g| g.wmtype != GlobalMVMode::IDENTITY);
    let found = &mut self.gm_found[update];
    *found = Some(found.unwrap_or(false) || present);
    for (prob, used) in self.obmc_probs[update].iter_mut().zip(obmc_used) {
      let sum = used[0] + used[1];
      let new_prob = if sum > 0 { 128 * used[1] / sum } else { 0 };
      *prob = ((u32::from(*prob) + new_prob) >> 1) as u8;
    }
  }
}

/// The OBMC controls of a level.
///
/// SAH: set_obmc_controls
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObmcControls {
  pub max_blk_size_to_refine: usize,
  pub max_blk_size: usize,
  /// 0 and 1 refine at injection and the first stage with a full-pel and a
  /// sub-pel search; 2 is sub-pel only at the first stage; 3 and 4 the same
  /// at the last stage.
  pub refine_level: u8,
  pub trans_face_off: bool,
  pub fpel_search_range: usize,
  pub fpel_search_diag: bool,
}

/// SAH: set_obmc_controls
pub const fn obmc_controls(level: u8) -> Option<ObmcControls> {
  const fn c(
    max_blk_size_to_refine: usize, max_blk_size: usize, refine_level: u8,
    trans_face_off: bool, fpel_search_range: usize, fpel_search_diag: bool,
  ) -> ObmcControls {
    ObmcControls {
      max_blk_size_to_refine,
      max_blk_size,
      refine_level,
      trans_face_off,
      fpel_search_range,
      fpel_search_diag,
    }
  }
  match level {
    1 => Some(c(128, 128, 0, false, 16, true)),
    2 => Some(c(64, 128, 1, false, 16, true)),
    3 => Some(c(32, 128, 1, false, 8, false)),
    4 => Some(c(32, 128, 1, true, 16, true)),
    5 => Some(c(32, 32, 4, true, 8, false)),
    6 => Some(c(16, 16, 4, true, 8, false)),
    _ => None,
  }
}

/// The SAH OBMC level at preset 2, decided once per encode for a sequence quantizer `qp` (0 to 63),
/// with the default `seq_qp_mod` of 2.
///
/// SAH: svt_aom_get_obmc_level
pub const fn obmc_level(qp: u32) -> u8 {
  let level = 5;
  if qp <= 43 {
    level + 2
  } else if qp <= 53 {
    level + 1
  } else if qp > 60 {
    level - 1
  } else {
    level
  }
}

/// SAH: svt_aom_set_wm_controls
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WmControls {
  pub use_wm_for_mvp: bool,
  pub refinement_iterations: usize,
  pub refine_diag: bool,
  /// 0 refines at injection, 1 at the first stage.
  pub refine_level: u8,
  pub lower_band_th: u32,
  pub upper_band_th: u32,
  pub shut_approx_if_not_mds0: bool,
}

/// SAH: svt_aom_set_wm_controls
pub const fn wm_controls(level: u8) -> Option<WmControls> {
  match level {
    1 => Some(WmControls {
      use_wm_for_mvp: true,
      refinement_iterations: 16,
      refine_diag: true,
      refine_level: 0,
      lower_band_th: 0,
      upper_band_th: u16::MAX as u32,
      shut_approx_if_not_mds0: false,
    }),
    2 => Some(WmControls {
      use_wm_for_mvp: true,
      refinement_iterations: 8,
      refine_diag: false,
      refine_level: 1,
      lower_band_th: 0,
      upper_band_th: u16::MAX as u32,
      shut_approx_if_not_mds0: true,
    }),
    3 => Some(WmControls {
      use_wm_for_mvp: true,
      refinement_iterations: 8,
      refine_diag: false,
      refine_level: 1,
      lower_band_th: 1 << 10,
      upper_band_th: u16::MAX as u32,
      shut_approx_if_not_mds0: true,
    }),
    _ => None,
  }
}

/// The SAH warped motion level at preset 2 with at most three hierarchical
/// levels: the base layer refines more. The quantizer banding applies above
/// a sequence quantizer of 55, where it keeps level 1 and lowers level 3.
///
/// SAH: svt_aom_sig_deriv_mode_decision_config_default
pub const fn wm_level(is_base: bool, qp: u32) -> u8 {
  let level = if is_base { 1 } else { 3 };
  if qp > 55 && level != 1 {
    level - 1
  } else {
    level
  }
}

/// The SAH sequence quantizer of an encode.
pub fn sequence_qp<T: Pixel>(fi: &FrameInvariants<T>) -> u32 {
  (fi.config.quantizer as u32 / 4).min(63)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn obmc_levels_follow_the_quantizer_bands() {
    assert_eq!(obmc_level(15), 7);
    assert_eq!(obmc_level(43), 7);
    assert_eq!(obmc_level(44), 6);
    assert_eq!(obmc_level(53), 6);
    assert_eq!(obmc_level(54), 5);
    assert_eq!(obmc_level(60), 5);
    assert_eq!(obmc_level(61), 4);
    assert_eq!(obmc_controls(7), None);
    let six = obmc_controls(6).unwrap();
    assert_eq!((six.max_blk_size, six.refine_level), (16, 4));
    assert!(six.trans_face_off && !six.fpel_search_diag);
  }

  #[test]
  fn wm_levels_follow_the_layer() {
    assert_eq!(wm_level(true, 15), 1);
    assert_eq!(wm_level(false, 15), 3);
    assert_eq!(wm_level(true, 60), 1);
    assert_eq!(wm_level(false, 60), 2);
    let base = wm_controls(1).unwrap();
    assert_eq!((base.refinement_iterations, base.refine_level), (16, 0));
    let other = wm_controls(3).unwrap();
    assert_eq!((other.lower_band_th, other.refine_level), (1024, 1));
  }

  fn frame(frame_type: FrameType, pyramid_level: u64) -> FrameInvariants<u8> {
    use crate::api::EncoderConfig;
    use crate::encoder::Sequence;
    use std::sync::Arc;
    let config = Arc::new(EncoderConfig {
      width: 64,
      height: 64,
      ..Default::default()
    });
    let sequence = Arc::new(Sequence::new(&config));
    let mut fi = FrameInvariants::new(config, sequence);
    fi.frame_type = frame_type;
    fi.pyramid_level = pyramid_level;
    fi
  }

  // libaom: update_obmc_frameprobs halves the distance to each frame's rate.
  #[test]
  fn obmc_probs_move_halfway_to_the_frame_rate() {
    let mut stats = MotionStats::default();
    let leaf = frame(FrameType::INTER, 2);
    let mut used = [[0u32; 2]; BLOCK_SIZES_ALL];
    used[BlockSize::BLOCK_8X8 as usize] = [3, 1];
    used[BlockSize::BLOCK_16X16 as usize] = [0, 5];
    stats.update(&leaf, &used);
    let probs = stats.frame(&leaf).obmc_probs;
    assert_eq!(probs[BlockSize::BLOCK_8X8 as usize], (106 + 32) / 2);
    assert_eq!(probs[BlockSize::BLOCK_16X16 as usize], (97 + 128) / 2);
    // No blocks count as a rate of zero.
    assert_eq!(probs[BlockSize::BLOCK_8X16 as usize], 90 / 2);
    // Other update types keep their own probabilities.
    let arf = frame(FrameType::INTER, 0);
    assert_eq!(stats.frame(&arf).obmc_probs, DEFAULT_OBMC_PROBS[ARF_UPDATE]);
    // A size that stops using OBMC falls under the threshold of 8 after four
    // frames: 70, 35, 17, 8, 4.
    let mut unused = [[0u32; 2]; BLOCK_SIZES_ALL];
    unused[BlockSize::BLOCK_32X32 as usize] = [10, 0];
    let mut fading = MotionStats::default();
    for _ in 0..3 {
      fading.update(&leaf, &unused);
    }
    assert!(!fading.frame(&leaf).prunes_obmc(&leaf, BlockSize::BLOCK_32X32));
    fading.update(&leaf, &unused);
    assert!(fading.frame(&leaf).prunes_obmc(&leaf, BlockSize::BLOCK_32X32));
    assert!(!stats.frame(&leaf).prunes_obmc(&leaf, BlockSize::BLOCK_8X8));
  }

  // libaom: global motion is searched until each of the altref, internal
  // altref and leaf has been coded without a model in the group.
  #[test]
  fn gm_search_stops_once_every_level_found_none() {
    let used = [[0u32; 2]; BLOCK_SIZES_ALL];
    let mut stats = MotionStats::default();
    let arf = frame(FrameType::INTER, 0);
    let mid = frame(FrameType::INTER, 1);
    let leaf = frame(FrameType::INTER, 2);
    assert!(!stats.frame(&arf).gm_search_disabled);
    stats.update(&arf, &used);
    assert!(!stats.frame(&mid).gm_search_disabled);
    stats.update(&mid, &used);
    assert!(!stats.frame(&leaf).gm_search_disabled);
    stats.update(&leaf, &used);
    assert!(stats.frame(&leaf).gm_search_disabled);
    // A model in any of them keeps the search on.
    let mut with_model = frame(FrameType::INTER, 2);
    with_model.global_motion[0].wmtype = GlobalMVMode::ROTZOOM;
    stats.update(&with_model, &used);
    assert!(!stats.frame(&leaf).gm_search_disabled);
    // The next altref starts a new group.
    stats.update(&leaf, &used);
    let mut fresh = MotionStats::default();
    fresh.update(&leaf, &used);
    fresh.update(&mid, &used);
    assert!(fresh.frame(&leaf).gm_search_disabled == false);
    fresh.update(&arf, &used);
    assert!(fresh.frame(&leaf).gm_search_disabled);
    assert!(!fresh.frame(&arf).gm_search_disabled);
  }
}
