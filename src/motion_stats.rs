// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! How much of the motion mode and global motion search a frame runs: the
//! per-preset levels of local warped motion, and the statistics of earlier
//! frames that prune OBMC and global motion.

use crate::api::FrameType;
use crate::encoder::FrameInvariants;
use crate::partition::{BlockSize, GlobalMVMode};
use crate::util::Pixel;

const BLOCK_SIZES_ALL: usize = BlockSize::BLOCK_SIZES_ALL;

/// libaom: FRAME_UPDATE_TYPES
const FRAME_UPDATE_TYPES: usize = 7;
pub(crate) const KF_UPDATE: usize = 0;
pub(crate) const LF_UPDATE: usize = 1;
pub(crate) const ARF_UPDATE: usize = 3;
const INTNL_ARF_UPDATE: usize = 6;

/// The libaom frame update type of a frame of the pyramid: the anchor of a
/// group is the altref, a frame coded ahead of its display is an internal
/// altref, and a frame shown when it is coded is a leaf.
///
/// libaom: get_frame_update_type, set_multi_layer_params
pub(crate) fn update_type<T: Pixel>(fi: &FrameInvariants<T>) -> usize {
  if fi.frame_type == FrameType::KEY {
    KF_UPDATE
  } else if fi.pyramid_level == 0 {
    ARF_UPDATE
  } else if !fi.show_frame {
    INTNL_ARF_UPDATE
  } else {
    LF_UPDATE
  }
}

/// Whether a frame is a key frame or an altref.
///
/// libaom: frame_is_kf_gf_arf
pub fn is_boosted<T: Pixel>(fi: &FrameInvariants<T>) -> bool {
  matches!(update_type(fi), KF_UPDATE | ARF_UPDATE)
}

/// Whether a frame is boosted or an internal altref.
///
/// libaom: is_boosted_arf2_bwd_type in
/// set_good_speed_features_framesize_independent
pub(crate) fn is_boosted_arf2<T: Pixel>(fi: &FrameInvariants<T>) -> bool {
  is_boosted(fi) || update_type(fi) == INTNL_ARF_UPDATE
}

// libaom: default_obmc_probs
const DEFAULT_OBMC_PROBS: [[u8; BLOCK_SIZES_ALL]; FRAME_UPDATE_TYPES] = [
  [0; BLOCK_SIZES_ALL],
  [
    0, 0, 0, 106, 90, 90, 97, 67, 59, 70, 28, 30, 38, 16, 16, 16, 0, 0, 44,
    50, 26, 25,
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
    0, 0, 0, 103, 89, 89, 89, 62, 63, 76, 34, 35, 32, 19, 16, 16, 0, 0, 49,
    55, 29, 19,
  ],
];

/// How many translation candidates, best RD first, go on to the OBMC search.
/// `None` searches OBMC for every candidate: key frames and altrefs.
///
/// libaom: motion_mode_for_winner_cand at speed 2, num_winner_motion_modes
pub fn motion_mode_winners<T: Pixel>(
  fi: &FrameInvariants<T>,
) -> Option<usize> {
  match update_type(fi) {
    KF_UPDATE | ARF_UPDATE => None,
    INTNL_ARF_UPDATE => Some(10),
    _ => Some(3),
  }
}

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
    Self {
      obmc_probs: DEFAULT_OBMC_PROBS,
      gm_found: [None; FRAME_UPDATE_TYPES],
    }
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
    &mut self, fi: &FrameInvariants<T>,
    obmc_used: &[[u32; 2]; BLOCK_SIZES_ALL],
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

/// The SAH warped motion level at preset 2 of a frame in temporal layer
/// `layer` of a mini-GOP with `levels` hierarchical levels. Above a sequence
/// quantizer of 55 every level but 1 drops by one.
///
/// SAH: svt_aom_sig_deriv_mode_decision_config_default
pub const fn wm_level(layer: u64, levels: u64, qp: u32) -> u8 {
  let level = if levels <= 3 {
    if layer == 0 {
      1
    } else {
      3
    }
  } else if layer <= 1 {
    2
  } else {
    3
  };
  if qp > 55 && level != 1 {
    level - 1
  } else {
    level
  }
}

/// The SAH hierarchical levels of a frame's mini-GOP. The default 4-frame
/// pyramid has two.
///
/// SAH: hierarchical_levels
pub fn hierarchical_levels<T: Pixel>(fi: &FrameInvariants<T>) -> u64 {
  match fi.deep_group {
    Some((len, _)) if len > 1 => crate::api::deep::ceil_log2(len),
    Some(_) => 1,
    None => 2,
  }
}

/// The SAH sequence quantizer of an encode.
pub fn sequence_qp<T: Pixel>(fi: &FrameInvariants<T>) -> u32 {
  (crate::seq_qp::sequence_quantizer(&fi.config) as u32 / 4).min(63)
}

#[cfg(test)]
pub(crate) mod tests {
  use super::*;

  #[test]
  fn wm_levels_follow_the_layer() {
    assert_eq!(wm_level(0, 2, 15), 1);
    assert_eq!(wm_level(1, 2, 15), 3);
    assert_eq!(wm_level(0, 2, 60), 1);
    assert_eq!(wm_level(2, 3, 60), 2);
    // Four or more levels: the base and first layer share level 2.
    assert_eq!(wm_level(0, 5, 15), 2);
    assert_eq!(wm_level(1, 4, 15), 2);
    assert_eq!(wm_level(2, 5, 15), 3);
    assert_eq!(wm_level(0, 5, 60), 1);
    assert_eq!(wm_level(4, 5, 60), 2);
    let base = wm_controls(1).unwrap();
    assert_eq!((base.refinement_iterations, base.refine_level), (16, 0));
    let other = wm_controls(3).unwrap();
    assert_eq!((other.lower_band_th, other.refine_level), (1024, 1));
  }

  /// A frame of the default 4-frame pyramid, where level 1 is coded ahead
  /// of its display.
  fn frame(frame_type: FrameType, pyramid_level: u64) -> FrameInvariants<u8> {
    use crate::api::EncoderConfig;
    use crate::encoder::Sequence;
    use std::sync::Arc;
    let config =
      Arc::new(EncoderConfig { width: 64, height: 64, ..Default::default() });
    let sequence = Arc::new(Sequence::new(&config));
    let mut fi = FrameInvariants::new(config, sequence);
    fi.frame_type = frame_type;
    fi.pyramid_level = pyramid_level;
    fi.show_frame = pyramid_level != 1;
    fi
  }

  // libaom: set_multi_layer_params codes internal altrefs ahead of their
  // display and leaves when shown.
  #[test]
  fn deep_layers_map_to_update_types() {
    let deep = |level: u64, show_frame: bool| {
      let mut fi = frame(FrameType::INTER, level);
      fi.show_frame = show_frame;
      fi.deep_group = Some((32, 1));
      fi
    };
    assert_eq!(update_type(&deep(0, false)), ARF_UPDATE);
    assert!(is_boosted(&deep(0, false)));
    for level in 1..=4 {
      assert_eq!(update_type(&deep(level, false)), INTNL_ARF_UPDATE);
      assert!(!is_boosted(&deep(level, false)));
    }
    assert_eq!(update_type(&deep(5, true)), LF_UPDATE);
    assert_eq!(hierarchical_levels(&deep(5, true)), 5);
    assert_eq!(hierarchical_levels(&frame(FrameType::INTER, 2)), 2);
  }

  /// The frames of a deep group of `len` frames, in coding order, without
  /// the Show Existing Frame entries.
  pub(crate) fn deep_group(len: u64) -> Vec<FrameInvariants<u8>> {
    crate::api::deep::plan_group(len)
      .into_iter()
      .filter(|gf| !gf.show_existing_frame)
      .map(|gf| {
        let mut fi = frame(FrameType::INTER, gf.level);
        fi.intra_only = false;
        fi.show_frame = gf.show_frame;
        fi.deep_group = Some((len, gf.offset));
        fi
      })
      .collect()
  }

  // libaom: frame_is_kf_gf_arf and is_boosted_arf2_bwd_type follow the
  // update type, so a group shallower than the deepest pyramid keeps its
  // leaves apart from its internal altrefs.
  #[test]
  fn shallow_deep_group_classifies_by_update_type() {
    use crate::api::deep::MAX_PYRAMID_DEPTH;
    let group = deep_group(4);
    let classes: Vec<_> = group
      .iter()
      .map(|fi| {
        (
          fi.pyramid_level,
          update_type(fi),
          is_boosted(fi),
          is_boosted_arf2(fi),
        )
      })
      .collect();
    assert_eq!(
      classes,
      [
        (0, ARF_UPDATE, true, true),
        (1, INTNL_ARF_UPDATE, false, true),
        (2, LF_UPDATE, false, false),
        (2, LF_UPDATE, false, false),
      ]
    );
    assert!(group.iter().all(|fi| fi.pyramid_level < MAX_PYRAMID_DEPTH));
    // A two-frame group: the shown frame at level 1 is a leaf.
    let pair = deep_group(2);
    assert_eq!(pair.len(), 2);
    assert_eq!(update_type(&pair[1]), LF_UPDATE);
    assert!(!is_boosted_arf2(&pair[1]));
  }

  // libaom: frame_is_kf_gf_arf boosts key frames without a pyramid.
  #[test]
  fn key_frames_are_boosted_without_a_pyramid() {
    use crate::api::internal::InterConfig;
    use crate::api::EncoderConfig;
    use crate::encoder::Sequence;
    use std::sync::Arc;
    let config = Arc::new(EncoderConfig {
      width: 64,
      height: 64,
      low_latency: true,
      ..Default::default()
    });
    assert_eq!(InterConfig::new(&config).pyramid_depth, 0);
    let sequence = Arc::new(Sequence::new(&config));
    let mut fi = FrameInvariants::<u8>::new(config, sequence);
    fi.frame_type = FrameType::KEY;
    fi.pyramid_level = 0;
    fi.show_frame = true;
    assert_eq!(update_type(&fi), KF_UPDATE);
    assert!(is_boosted(&fi));
    assert!(is_boosted_arf2(&fi));
  }

  // libaom: motion_mode_for_winner_cand is off on boosted frames, 1 on
  // internal altrefs and 2 on leaves at speed 2.
  #[test]
  fn obmc_winners_follow_the_update_type() {
    assert_eq!(motion_mode_winners(&frame(FrameType::KEY, 0)), None);
    assert_eq!(motion_mode_winners(&frame(FrameType::INTER, 0)), None);
    assert_eq!(motion_mode_winners(&frame(FrameType::INTER, 1)), Some(10));
    assert_eq!(motion_mode_winners(&frame(FrameType::INTER, 2)), Some(3));
    assert_eq!(motion_mode_winners(&frame(FrameType::INTER, 3)), Some(3));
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
