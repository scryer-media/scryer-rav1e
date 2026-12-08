// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Deep hierarchical frame groups.
//!
//! A group covers the `len` input frames after its base frame (the anchor of
//!  the previous group, or a keyframe). Its last frame, the anchor, is coded
//!  first at level 0 and predicted from the base. Every interval between two
//!  coded frames is then split at its midpoint, which is coded one level
//!  deeper and predicted from both ends, until every frame is coded. Frames
//!  coded before their display time are hidden and later shown with Show
//!  Existing Frame.
//!
//! Groups are 32 frames long, or 16 where the motion in the source calls
//!  for it, and powers of two before a keyframe or the end of the stream (see
//!  [`DeepState::choose_group_len`]). Each frame takes its references from a
//!  fixed table per group depth, temporal layer and position, over slots
//!  that rotate per layer (see [`DeepState::plan`]).

use crate::frame::Frame;
use crate::partition::{INTER_REFS_PER_FRAME, REF_FRAMES};
use crate::util::{CastFromPrimitive, Pixel};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// The deepest pyramid level below the anchor of a group.
pub(crate) const MAX_PYRAMID_DEPTH: u64 = 5;
/// The longest group, in input frames.
pub(crate) const MAX_GROUP_LEN: u64 = 1 << MAX_PYRAMID_DEPTH;
/// The lookahead distance of the scene change detector.
/// This is the distance used by the default 4-frame pyramid, so scene cuts
///  are detected the same way with and without deep groups.
pub(crate) const SCENECUT_LOOKAHEAD_DISTANCE: u64 = 5;

/// The full-search range of motion estimation scales with the distance to the
///  nearest reference, up to this factor.
const ME_RANGE_SCALE_MAX: u64 = 8;
/// References are kept within this order hint distance, so their relative
///  distance is exact with 8 order hint bits.
const MAX_REF_DISTANCE: u64 = 127;

/// One frame of a group, in coding order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GroupFrame {
  /// The frame's display position after the base frame, in `1..=len`.
  pub(crate) offset: u64,
  /// The pyramid level; 0 for the anchor.
  pub(crate) level: u64,
  /// The level of the default 4-frame pyramid whose quantizer the frame
  ///  takes (see [`rc_level`]); 0 for Show Existing Frame entries.
  pub(crate) rc_level: u64,
  /// Whether this shows a frame coded earlier in the group.
  pub(crate) show_existing_frame: bool,
  /// Whether the frame is shown when it is coded.
  pub(crate) show_frame: bool,
  /// The offset of the nearest lower-level past frame (0 is the base).
  pub(crate) past: u64,
  /// The offset of the nearest lower-level future frame, if any.
  pub(crate) future: Option<u64>,
}

/// Returns the coding order of a group of `len` frames, including the Show
///  Existing Frame entries.
///
/// For `len == 4` this is the default 4-frame pyramid: 4 and 2 hidden, 1,
///  2 shown again, 3, 4 shown again.
pub(crate) fn plan_group(len: u64) -> Vec<GroupFrame> {
  assert!((1..=MAX_GROUP_LEN).contains(&len));

  // (offset, level, height, past, future) in coding order.
  type Coded = (u64, u64, u64, u64, Option<u64>);
  let mut coded: Vec<Coded> = Vec::with_capacity(len as usize);
  coded.push((len, 0, ceil_log2(len), 0, None));
  fn split(a: u64, c: u64, level: u64, coded: &mut Vec<Coded>) {
    if c - a < 2 {
      return;
    }
    let m = a + (c - a) / 2;
    coded.push((m, level, ceil_log2(c - a) - 1, a, Some(c)));
    split(a, m, level + 1, coded);
    split(m, c, level + 1, coded);
  }
  split(0, len, 1, &mut coded);

  let mut levels = [0u64; MAX_GROUP_LEN as usize + 1];
  let mut is_coded = [false; MAX_GROUP_LEN as usize + 1];
  let mut displayed = 0;
  let mut frames = Vec::with_capacity(2 * len as usize);
  for (offset, level, height, past, future) in coded {
    is_coded[offset as usize] = true;
    levels[offset as usize] = level;
    let show_frame = offset == displayed + 1;
    frames.push(GroupFrame {
      offset,
      level,
      rc_level: rc_level(height),
      show_existing_frame: false,
      show_frame,
      past,
      future,
    });
    if show_frame {
      displayed += 1;
      while displayed < len && is_coded[displayed as usize + 1] {
        displayed += 1;
        frames.push(GroupFrame {
          offset: displayed,
          level: levels[displayed as usize],
          rc_level: 0,
          show_existing_frame: true,
          show_frame: true,
          past: 0,
          future: None,
        });
      }
    }
  }
  debug_assert_eq!(displayed, len);
  frames
}

/// The smallest `n` with `2^n >= x`, for `x >= 1`.
pub(crate) const fn ceil_log2(x: u64) -> u64 {
  (u64::BITS - (x - 1).leading_zeros()) as u64
}

/// The level of the default 4-frame pyramid whose quantizer offset a frame
///  takes, from its height: the number of levels of frames coded below it
///  in its part of the group (0 for frames no other frame of the group
///  references).
///
/// The default pyramid codes a P frame every four frames, the frame midway
///  between two of them (B0) one quantizer step coarser, and the two frames
///  left (B1) one step coarser again. A deep group keeps that cadence of
///  quantizers: its leaves take the B1 offset, the frames one level above
///  them the B0 offset, and every frame further up the P offset. These are
///  the frames at every fourth position, where the default pyramid codes its
///  P frames; the deep group predicts them from both sides and from up to a
///  group apart instead.
///
/// Halving the quantizer gap to the leaves once per level
///  (libaom: get_active_best_quality) leaves most frames of a 32-frame group
///  within a fraction of a step of the leaves instead.
pub(crate) const fn rc_level(height: u64) -> u64 {
  match height {
    0 => 2,
    1 => 1,
    _ => 0,
  }
}

/// A planned output frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DeepFrame {
  pub(crate) input_frameno: u64,
  pub(crate) level: u64,
  /// See [`GroupFrame::rc_level`].
  pub(crate) rc_level: u64,
  /// The index of this output frame in its group.
  pub(crate) idx_in_group_output: u64,
  pub(crate) show_frame: bool,
  pub(crate) show_existing_frame: bool,
  /// The slot the frame is stored in, or 0 for a frame no later frame
  ///  references.
  pub(crate) refresh_frame_flags: u32,
  /// The slot holding the frame (the one shown, for Show Existing Frame).
  pub(crate) frame_to_show_map_idx: u32,
  pub(crate) ref_frames: [u8; INTER_REFS_PER_FRAME],
  /// The reference type whose saved state seeds the entropy coder.
  pub(crate) primary_ref_frame: u32,
  /// Whether compound prediction from a past and a future frame is allowed.
  pub(crate) reference_select: bool,
  pub(crate) me_range_scale: u8,
  /// The length of the frame's group.
  pub(crate) group_len: u64,
  /// The frame's display position after the base frame, in `1..=group_len`.
  pub(crate) offset: u64,
}

/// The content of a reference slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
  input_frameno: u64,
  /// The temporal layer of the frame.
  layer: u64,
}

/// The slots of the reference structure: the three latest level-0 frames
///  rotate through slots 0 to 2, the two latest level-1 frames through slots
///  3 and 4, and levels 2, 3 and 4 have one slot each.
const LAY1_OFF: usize = 3;
const LAY2_OFF: usize = 5;
const LAY3_OFF: usize = 6;
const LAY4_OFF: usize = 7;

/// Reference types, in the order of `ref_frames`.
const LAST: usize = 0;
const LAST2: usize = 1;
const LAST3: usize = 2;
const GOLD: usize = 3;
const BWD: usize = 4;
const ALT2: usize = 5;
const ALT: usize = 6;

/// Plans groups and tracks the reference slots they leave behind.
pub(crate) struct DeepState {
  slots: [Option<Slot>; REF_FRAMES],
  /// The slot of the latest level-0 frame.
  lay0_toggle: usize,
  /// The latest level-1 frame is in slot `LAY1_OFF + lay1_toggle`.
  lay1_toggle: usize,
  /// The input frame number of the latest anchor or keyframe.
  pub(crate) base: u64,
  /// The input frame number of the current keyframe.
  pub(crate) gop_start: u64,
  /// Whether the first keyframe was planned.
  pub(crate) started: bool,
  /// Planned frames, in coding order, that have no `FrameInvariants` yet.
  pub(crate) pending: VecDeque<DeepFrame>,
  /// The length of the latest planned group.
  pub(crate) last_group_len: u64,
  /// Whether a full window may be split into two groups.
  dg: bool,
  /// The luma size of the source.
  width: usize,
  height: usize,
  /// The number of full windows since the keyframe, counting the latest.
  windows_in_gop: u64,
  /// The depth of the last group of the latest full window.
  prev_levels: u64,
  /// The base of the second group of a split window, until it is planned.
  split_second: Option<u64>,
  /// The split decision of the window after a base, once evaluated.
  dg_cache: Option<(u64, bool)>,
}

impl DeepState {
  /// `dg` enables splitting a 32-frame window into two 16-frame groups of
  ///  a source of `width` x `height` luma pixels.
  pub(crate) fn new(dg: bool, width: usize, height: usize) -> Self {
    DeepState {
      slots: [None; REF_FRAMES],
      lay0_toggle: 0,
      lay1_toggle: 0,
      base: 0,
      gop_start: 0,
      started: false,
      pending: VecDeque::new(),
      last_group_len: MAX_GROUP_LEN,
      dg,
      width,
      height,
      windows_in_gop: 0,
      prev_levels: MAX_PYRAMID_DEPTH,
      split_second: None,
      dg_cache: None,
    }
  }

  /// Records a keyframe, which refreshes every slot.
  // SAH: set_key_frame_rps
  pub(crate) fn start_gop(&mut self, input_frameno: u64) {
    debug_assert!(self.pending.is_empty());
    let slot = Slot { input_frameno, layer: 0 };
    self.slots = [Some(slot); REF_FRAMES];
    self.lay0_toggle = 0;
    self.lay1_toggle = 0;
    self.base = input_frameno;
    self.gop_start = input_frameno;
    self.started = true;
    // SAH: set_mini_gop_structure (a window holding a keyframe restarts the
    //  count)
    self.windows_in_gop = 0;
    self.split_second = None;
  }

  fn find_slot(&self, input_frameno: u64) -> Option<usize> {
    self
      .slots
      .iter()
      .position(|s| s.map(|s| s.input_frameno) == Some(input_frameno))
  }

  fn picture(&self, slot: usize) -> u64 {
    self.slots[slot].expect("slots are filled by the keyframe").input_frameno
  }

  /// The reference slots of a frame at temporal layer `layer` and display
  ///  index `pic_idx` (offset - 1) of a group of `2^levels` frames, and the
  ///  slot the frame is stored in. Advances the slot rotation.
  ///
  /// `cut_short` marks the single frame left before a keyframe or the end
  ///  of the stream, coded at layer 1 of a 2-frame group with the low-delay
  ///  slot rotation.
  // SAH: av1_generate_rps_info
  fn rps(
    &mut self, levels: u64, layer: u64, pic_idx: u64, cut_short: bool,
  ) -> ([usize; INTER_REFS_PER_FRAME], Option<usize>) {
    let mut t0 = self.lay0_toggle;
    let mut t1 = self.lay1_toggle;
    if cut_short && layer > 0 {
      // Low-delay decoding order: the level-0 rotation is assumed done.
      t0 = (t0 + 1) % 3;
      if levels >= 2 && pic_idx < (1 << levels) / 2 - 1 {
        t1 = 1 - t1;
      }
    }
    let b2 = t0;
    let b1 = (t0 + 2) % 3;
    let b0 = (t0 + 1) % 3;
    let l11 = LAY1_OFF + t1;
    let l10 = LAY1_OFF + (1 - t1);
    let (l2, l3, l4) = (LAY2_OFF, LAY3_OFF, LAY4_OFF);

    // [LAST, LAST2, LAST3, GOLDEN, BWDREF, ALTREF2, ALTREF]
    let refs = match (levels, layer, pic_idx) {
      (1, 0, _) => [b2, b0, b2, b2, b2, b1, b2],
      (1, 1, _) => [b1, l11, b0, b1, b2, l10, b2],

      (2, 0, _) => [b2, b0, b2, b2, b2, b1, b2],
      (2, 1, _) => [b1, l11, b0, b1, b2, b2, b2],
      (2, 2, 0) => [b1, l10, b0, b1, l11, b2, l11],
      (2, 2, 2) => [l11, b1, l2, l11, b2, b2, b2],

      (3, 0, _) => [b2, b0, b2, b2, b2, b1, b2],
      (3, 1, _) => [b1, l11, b0, b1, b2, b2, b2],
      (3, 2, 1) => [b1, l2, l10, b0, l11, b2, l11],
      (3, 2, 5) => [l11, l2, b1, l10, b2, b2, b2],
      (3, 3, 0) => [b1, l10, l3, b1, l2, l11, b2],
      (3, 3, 2) => [l2, b1, l3, l2, l11, b2, l11],
      (3, 3, 4) => [l11, b1, l3, l11, l2, b2, l2],
      (3, 3, 6) => [l2, l11, l3, l2, b2, b2, b2],

      (4, 0, _) => [b2, b0, l11, b2, b2, b1, l10],
      (4, 1, _) => [b1, l11, b0, b1, b2, l2, b2],
      (4, 2, 3) => [b1, l2, l10, b0, l11, b2, l3],
      (4, 2, 11) => [l11, l2, b1, l3, b2, l4, l10],
      (4, 3, 1) => [b1, l3, l10, b0, l2, l11, b2],
      (4, 3, 5) => [l2, l3, b1, l10, l11, b2, l4],
      (4, 3, 9) => [l11, l3, b1, l10, l2, b2, l2],
      (4, 3, 13) => [l2, l3, l11, b1, b2, l4, b2],
      (4, 4, 0) => [b1, l10, l4, b0, l3, l2, l11],
      (4, 4, 2) => [l3, b1, l4, l10, l2, l11, b2],
      (4, 4, 4) => [l2, b1, l4, l10, l3, l11, b2],
      (4, 4, 6) => [l3, l2, l4, b1, l11, b2, l10],
      (4, 4, 8) => [l11, b1, l4, l10, l3, l2, b2],
      (4, 4, 10) => [l3, l11, l4, b1, l2, b2, l2],
      (4, 4, 12) => [l2, l11, l4, b1, l3, b2, l3],
      (4, 4, 14) => [l3, l2, l4, l11, b2, b1, b2],

      (5, 0, _) => [b2, b1, b0, b2, b2, l11, b2],
      (5, 1, _) => [b1, l11, b0, l10, b2, l2, l3],
      (5, 2, 7) => [b1, l2, l10, b1, l11, b2, l3],
      (5, 2, 23) => [l11, l2, b1, l11, b2, l4, l10],
      (5, 3, 3) => [b1, l3, l10, b0, l2, l11, b2],
      (5, 3, 11) => [l2, l3, b1, l10, l11, b2, l11],
      (5, 3, 19) => [l11, l3, b1, l11, l2, b2, l2],
      (5, 3, 27) => [l2, l3, l11, b1, b2, b0, b2],
      (5, 4, 1) => [b1, l4, l10, b2, l3, l2, l11],
      (5, 4, 5) => [l3, l4, b1, l10, l2, l11, b2],
      (5, 4, 9) => [l2, l4, b1, l10, l3, l11, b2],
      (5, 4, 13) => [l3, l4, l2, b1, l11, b2, l11],
      (5, 4, 17) => [l11, l4, b1, l10, l3, l2, b2],
      (5, 4, 21) => [l3, l4, l11, b1, l2, b2, l2],
      (5, 4, 25) => [l2, l4, l11, b1, l3, b2, l3],
      (5, 4, 29) => [l3, l4, l2, l11, b2, b1, b0],
      (5, 5, 0) => [b1, l10, l11, b2, l4, l3, l2],
      (5, 5, 2) => [l4, b1, l10, b2, l3, l2, l11],
      (5, 5, 4) => [l3, b1, l10, l3, l4, l2, l11],
      (5, 5, 6) => [l4, l3, b1, l4, l2, l11, b2],
      (5, 5, 8) => [l2, b1, l10, l2, l4, l3, l11],
      (5, 5, 10) => [l4, l2, b1, l10, l3, l11, b2],
      (5, 5, 12) => [l3, l2, b1, l10, l4, l11, b2],
      (5, 5, 14) => [l4, l3, l2, l10, l11, b2, b1],
      (5, 5, 16) => [l11, b1, l10, b2, l4, l3, l2],
      (5, 5, 18) => [l4, l11, b1, l10, l3, l2, b2],
      (5, 5, 20) => [l3, l11, b1, l10, l4, l2, b2],
      (5, 5, 22) => [l4, l3, l11, b1, l2, b2, b0],
      (5, 5, 24) => [l2, l11, b1, l10, l4, l3, b2],
      (5, 5, 26) => [l4, l2, l11, b1, l3, b2, b0],
      (5, 5, 28) => [l3, l2, l11, b1, l4, b2, b0],
      (5, 5, 30) => [l4, l3, l2, b1, b2, l11, b0],
      _ => unreachable!("no frame at {:?}", (levels, layer, pic_idx)),
    };

    // SAH: svt_aom_is_pic_used_as_ref (frames of the top layer of 32-frame
    //  groups are not stored)
    let refresh = match layer {
      0 => {
        self.lay0_toggle = (self.lay0_toggle + 1) % 3;
        Some(self.lay0_toggle)
      }
      1 => {
        self.lay1_toggle = 1 - self.lay1_toggle;
        Some(LAY1_OFF + self.lay1_toggle)
      }
      _ if layer == MAX_PYRAMID_DEPTH => None,
      2 => Some(LAY2_OFF),
      3 => Some(LAY3_OFF),
      4 => Some(LAY4_OFF),
      _ => unreachable!(),
    };
    (refs, refresh)
  }

  /// The number of reference types of the past (LAST..GOLDEN) and future
  ///  (BWDREF..ALTREF) lists in use: each list ends before the first type
  ///  repeating a picture listed before it.
  // SAH: set_ref_list_counts
  fn ref_list_counts(
    &self, refs: &[usize; INTER_REFS_PER_FRAME], cut_short: bool,
  ) -> (usize, usize) {
    let pic = |t: usize| self.picture(refs[t]);
    let mut list0 = 1;
    'list0: for i in LAST2..=GOLD {
      for j in LAST..i {
        if pic(i) == pic(j) {
          break 'list0;
        }
      }
      list0 += 1;
    }
    if cut_short {
      return (list0, 0);
    }
    let mut list1 = 0;
    'list1: for i in BWD..=ALT {
      // BWDREF may repeat LAST, as it does on level 0.
      let first = if i == BWD { LAST2 } else { LAST };
      for j in first..i {
        if j <= GOLD && j + 1 > list0 {
          continue;
        }
        if pic(i) == pic(j) {
          break 'list1;
        }
      }
      list1 += 1;
    }
    (list0, list1)
  }

  /// Plans a group of `len` frames after `base`, appending its frames to
  ///  `pending`. `len` is a power of two.
  // SAH: get_pred_struct_for_all_frames, av1_generate_rps_info
  pub(crate) fn plan(&mut self, len: u64) {
    assert!(self.started);
    assert!(len.is_power_of_two() && len <= MAX_GROUP_LEN);
    let base = self.base;
    let anchor = base + len;
    let group = plan_group(len);
    // SAH: handle_incomplete_picture_window_map (a single frame left before
    //  a keyframe or the end of the stream is coded as a low-delay frame)
    let cut_short = len == 1;
    let levels = if cut_short { 1 } else { ceil_log2(len) };

    // SAH: set_mini_gop_structure (window counting for the split bias)
    if self.split_second == Some(base) {
      debug_assert_eq!(len, MAX_GROUP_LEN / 2);
      self.split_second = None;
    } else if len == MAX_GROUP_LEN
      || (len == MAX_GROUP_LEN / 2 && self.dg_cache == Some((base, true)))
    {
      self.windows_in_gop += 1;
      if len < MAX_GROUP_LEN {
        self.split_second = Some(anchor);
      }
      self.prev_levels = levels;
    }

    for (idx, gf) in group.iter().enumerate() {
      let input_frameno = base + gf.offset;
      if gf.show_existing_frame {
        let slot = self
          .find_slot(input_frameno)
          .expect("hidden frames are kept until shown");
        self.pending.push_back(DeepFrame {
          input_frameno,
          level: gf.level,
          rc_level: gf.rc_level,
          idx_in_group_output: idx as u64,
          show_frame: true,
          show_existing_frame: true,
          refresh_frame_flags: 0,
          frame_to_show_map_idx: slot as u32,
          ref_frames: [slot as u8; INTER_REFS_PER_FRAME],
          primary_ref_frame: 0,
          reference_select: false,
          me_range_scale: 1,
          group_len: len,
          offset: gf.offset,
        });
        continue;
      }

      let layer = if cut_short { 1 } else { gf.level };
      let (mut refs, refresh) =
        self.rps(levels, layer, gf.offset - 1, cut_short);
      // SAH: prune_refs
      let (list0, list1) = self.ref_list_counts(&refs, cut_short);
      if list0 < 4 {
        refs[GOLD] = refs[LAST];
      }
      if list0 < 3 {
        refs[LAST3] = refs[LAST];
      }
      if list0 < 2 {
        refs[LAST2] = refs[LAST];
      }
      if list1 < 1 {
        refs[BWD] = refs[LAST];
      }
      if list1 < 3 {
        refs[ALT] = refs[BWD];
      }
      if list1 < 2 {
        refs[ALT2] = refs[BWD];
      }

      let past_input = base + gf.past;
      let future_input = gf.future.map(|f| base + f);
      debug_assert_eq!(self.picture(refs[LAST]), past_input);
      debug_assert!(
        future_input.is_none()
          || Some(self.picture(refs[BWD])) == future_input
      );
      debug_assert!(refs.iter().all(|&r| {
        self.picture(r).abs_diff(input_frameno) <= MAX_REF_DISTANCE
      }));

      // SAH: the primary reference is the first listed picture of the
      //  highest temporal layer not above the frame's own.
      let mut primary = 0;
      let mut max_layer = None;
      for (t, &r) in refs.iter().enumerate() {
        let l = self.slots[r].unwrap().layer;
        if l <= layer && max_layer.map_or(true, |m| l > m) {
          max_layer = Some(l);
          primary = t;
        }
      }

      let ref_frames = refs.map(|r| r as u8);
      let refresh_frame_flags = refresh.map_or(0, |slot| {
        self.slots[slot] = Some(Slot { input_frameno, layer });
        1 << slot
      });
      debug_assert!(refresh.is_some() || gf.show_frame);

      let nearest = future_input.map_or(input_frameno - past_input, |f| {
        (input_frameno - past_input).min(f - input_frameno)
      });
      self.pending.push_back(DeepFrame {
        input_frameno,
        level: gf.level,
        rc_level: gf.rc_level,
        idx_in_group_output: idx as u64,
        show_frame: gf.show_frame,
        show_existing_frame: false,
        refresh_frame_flags,
        frame_to_show_map_idx: refresh_frame_flags.trailing_zeros() % 8,
        ref_frames,
        primary_ref_frame: primary as u32,
        reference_select: future_input.is_some(),
        me_range_scale: nearest.clamp(1, ME_RANGE_SCALE_MAX) as u8,
        group_len: len,
        offset: gf.offset,
      });
    }
    self.base = anchor;
    self.last_group_len = len;
  }

  /// The percentage of the window's prediction error below which the mean
  ///  error of its halves splits it: a window after a full 32-frame group
  ///  of the same keyframe interval splits less readily.
  // SAH: calc_mini_gop_activity (the window count includes this window)
  fn split_bias(&self) -> u64 {
    if self.windows_in_gop + 1 > 1 && self.prev_levels == MAX_PYRAMID_DEPTH {
      25
    } else {
      75
    }
  }

  /// Chooses the length of the next group, at most `len_cap`, the number of
  ///  frames before the next keyframe or the end of the stream, capped at
  ///  [`MAX_GROUP_LEN`].
  ///
  /// The frames after the base form windows of 32 frames, coded as one
  ///  group, or as two groups of 16 when the motion across the window is
  ///  high but follows its two halves (see [`split_window`]). Fewer frames
  ///  before a keyframe or the end of the stream are coded in groups of the
  ///  powers of two they add up to, longest first.
  ///
  /// The frames `base + 1..=base + len_cap` must be in `frame_q`.
  // SAH: initialize_mini_gop_activity_array, generate_picture_window_split,
  //  handle_incomplete_picture_window_map
  pub(crate) fn choose_group_len<T: Pixel>(
    &mut self, frame_q: &BTreeMap<u64, Option<Arc<Frame<T>>>>, len_cap: u64,
    bit_depth: usize,
  ) -> u64 {
    assert!((1..=MAX_GROUP_LEN).contains(&len_cap));
    let base = self.base;
    if self.split_second == Some(base) {
      return MAX_GROUP_LEN / 2;
    }
    if len_cap < MAX_GROUP_LEN {
      return 1 << (u64::BITS - 1 - len_cap.leading_zeros());
    }
    if !self.dg {
      return MAX_GROUP_LEN;
    }
    let split = match self.dg_cache {
      Some((b, split)) if b == base => split,
      _ => {
        let (w, h) = (self.width, self.height);
        let plane = |f: u64| {
          DgPlane::new(frame_q[&f].as_ref().unwrap().as_ref(), w, h, bit_depth)
        };
        // SAH: eval_sub_mini_gop
        let start = plane(base + 1);
        let mid = plane(base + MAX_GROUP_LEN / 2);
        let end = plane(base + MAX_GROUP_LEN);
        let top = early_hme(&end, &start);
        let sub1 = early_hme(&end, &mid);
        let sub0 = early_hme(&mid, &start);
        let split = split_window(&top, &sub0, &sub1, self.split_bias());
        self.dg_cache = Some((base, split));
        split
      }
    };
    if split {
      MAX_GROUP_LEN / 2
    } else {
      MAX_GROUP_LEN
    }
  }
}

/// Motion statistics of one frame against another, per 64x64 block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DgStats {
  /// The mean block SAD, at sixteenth resolution.
  pub(crate) norm_dist: u64,
  /// The percentage of blocks whose SAD exceeds 30 per pixel.
  pub(crate) perc_cplx: u64,
  /// The percentage of blocks with nonzero motion.
  pub(crate) perc_active: u64,
  /// The balance of block motion pointing outwards over motion pointing
  ///  inwards, as a percentage of the blocks.
  pub(crate) mv_in_out_count: i64,
}

/// The 32-frame window is split into two 16-frame groups when nearly every
///  block moves across it (`top`) without both halves agreeing that only
///  part of the picture moves, and either the halves predict much better
///  than the whole window (moderate, smooth motion) or the motion of both
///  halves points outwards (a zoom in).
// SAH: calc_mini_gop_activity
pub(crate) fn split_window(
  top: &DgStats, sub0: &DgStats, sub1: &DgStats, bias: u64,
) -> bool {
  const HIGH_DIST_TH: u64 = 16 * 16 * 18;
  const LOW_DIST_TH: u64 = 16 * 16 * 2;
  let cond1 = top.perc_active >= 95
    && !(sub0.perc_active >= 95 && sub1.perc_active < 75)
    && !(sub0.perc_active < 75 && sub1.perc_active >= 95);
  let cond2 = top.norm_dist > LOW_DIST_TH
    && sub0.norm_dist < HIGH_DIST_TH
    && sub1.norm_dist < HIGH_DIST_TH
    && top.perc_cplx > 0
    && sub0.perc_cplx < 25
    && sub1.perc_cplx < 25
    && (sub0.norm_dist + sub1.norm_dist) / 2 < bias * top.norm_dist / 100;
  // The two halves' counts: end from mid, and mid from start.
  let (c1, c2) = (sub1.mv_in_out_count, sub0.mv_in_out_count);
  let cond3 = c1.min(c2) > 40 && c1.max(c2) > 55;
  cond1 && (cond2 || cond3)
}

/// The border of [`DgPlane`], in sixteenth-resolution pixels.
const DG_BORDER: usize = 16;

/// 8-bit luma at a quarter of the width and height, with a border that
///  repeats the edge pixels.
// SAH: svt_aom_downsample_2d_c, pad_input_picture
pub(crate) struct DgPlane {
  data: Box<[u8]>,
  stride: usize,
  /// The size without the border.
  w: usize,
  h: usize,
  /// The luma size of the source.
  src_w: usize,
  src_h: usize,
}

impl DgPlane {
  /// The luma of the source, `src_w` x `src_h` pixels, is padded to a
  ///  multiple of 8 by repeating its last row and column, and halved twice
  ///  by rounded 2x2 averages of its 8 most significant bits.
  pub(crate) fn new<T: Pixel>(
    frame: &Frame<T>, src_w: usize, src_h: usize, bit_depth: usize,
  ) -> Self {
    let luma = &frame.planes[0];
    let aw = (src_w + 7) & !7;
    let ah = (src_h + 7) & !7;
    let shift = bit_depth - 8;
    let px = |x: usize, y: usize| -> u32 {
      (u32::cast_from(luma.p(x.min(src_w - 1), y.min(src_h - 1))) >> shift)
        as u32
    };
    let (qw, qh) = (aw / 2, ah / 2);
    let mut quarter = vec![0u8; qw * qh];
    for y in 0..qh {
      for x in 0..qw {
        let s = px(2 * x, 2 * y)
          + px(2 * x + 1, 2 * y)
          + px(2 * x, 2 * y + 1)
          + px(2 * x + 1, 2 * y + 1);
        quarter[y * qw + x] = ((s + 2) >> 2) as u8;
      }
    }
    let (w, h) = (qw / 2, qh / 2);
    let stride = w + 2 * DG_BORDER;
    let mut data = vec![0u8; stride * (h + 2 * DG_BORDER)];
    let q = |x: usize, y: usize| quarter[y * qw + x] as u32;
    for y in 0..h {
      for x in 0..w {
        let s = q(2 * x, 2 * y)
          + q(2 * x + 1, 2 * y)
          + q(2 * x, 2 * y + 1)
          + q(2 * x + 1, 2 * y + 1);
        data[(y + DG_BORDER) * stride + x + DG_BORDER] = ((s + 2) >> 2) as u8;
      }
    }
    for y in DG_BORDER..DG_BORDER + h {
      let row = &mut data[y * stride..(y + 1) * stride];
      let (l, r) = (row[DG_BORDER], row[DG_BORDER + w - 1]);
      row[..DG_BORDER].fill(l);
      row[DG_BORDER + w..].fill(r);
    }
    for y in 0..DG_BORDER {
      data
        .copy_within(DG_BORDER * stride..(DG_BORDER + 1) * stride, y * stride);
      let last = (DG_BORDER + h - 1) * stride;
      data.copy_within(last..last + stride, (DG_BORDER + h + y) * stride);
    }
    DgPlane { data: data.into_boxed_slice(), stride, w, h, src_w, src_h }
  }

  /// The 16x16 block SAD of `self` at (x, y) against `refs` at (rx, ry),
  ///  in pixels from the top left corner inside the border.
  fn sad16(
    &self, x: isize, y: isize, refs: &DgPlane, rx: isize, ry: isize,
  ) -> u32 {
    let b = DG_BORDER as isize;
    let mut sad = 0u32;
    for j in 0..16 {
      let a = ((y + j + b) * self.stride as isize + x + b) as usize;
      let r = ((ry + j + b) * refs.stride as isize + rx + b) as usize;
      sad += self.data[a..a + 16]
        .iter()
        .zip(&refs.data[r..r + 16])
        .map(|(&p, &q)| (p as i32 - q as i32).unsigned_abs())
        .sum::<u32>();
    }
    sad
  }
}

/// The motion statistics of `src` against `refs`, from a full search of
///  each 64x64 block at sixteenth resolution.
// SAH: early_hme, dg_detector_hme_level0, early_hme_b64
pub(crate) fn early_hme(src: &DgPlane, refs: &DgPlane) -> DgStats {
  // SAH: svt_aom_derive_input_resolution (the 360p and 480p ranges)
  let size = src.src_w * src.src_h;
  let sa = if size < 0x4CE00 {
    16
  } else if size < 0xA1400 {
    64
  } else {
    128
  };
  let pad = DG_BORDER as isize - 1;
  let rw = refs.w as isize;
  let rh = refs.h as isize;
  let bw = (src.w * 4).div_ceil(64);
  let bh = (src.h * 4).div_ceil(64);
  let (mut tot_dist, mut cplx, mut active, mut in_vectors) =
    (0u64, 0, 0, 0i64);
  for by in 0..bh {
    for bx in 0..bw {
      let org_x = (bx * 16) as isize;
      let org_y = (by * 16) as isize;
      let mut sa_w = (sa + 7) & !7;
      let mut sa_h = sa;
      let mut ox = -(sa_w >> 1);
      let mut oy = -(sa_h >> 1);
      // The left edge moves in; the width is left as it was.
      if org_x + ox < -pad {
        ox = -pad - org_x;
      }
      if org_x + ox > rw - 1 {
        ox -= org_x + ox - (rw - 1);
      }
      if org_x + ox + sa_w > rw {
        sa_w = (sa_w - (org_x + ox + sa_w - rw)).max(1);
      }
      if sa_w >= 8 {
        sa_w &= !7;
      }
      if org_y + oy < -pad {
        oy = -pad - org_y;
      }
      if org_y + oy > rh - 1 {
        oy -= org_y + oy - (rh - 1);
      }
      if org_y + oy + sa_h > rh {
        sa_h = (sa_h - (org_y + oy + sa_h - rh)).max(1);
      }
      // SAH: svt_sad_loop_kernel_c
      let mut best = 0xff_ffffu32;
      let (mut mx, mut my) = (0isize, 0isize);
      for yi in 0..sa_h {
        for xi in 0..sa_w {
          let sad =
            src.sad16(org_x, org_y, refs, org_x + ox + xi, org_y + oy + yi);
          if sad < best {
            best = sad;
            (mx, my) = (xi, yi);
          }
        }
      }
      let mv_x = (mx + ox) * 4;
      let mv_y = (my + oy) * 4;
      tot_dist += best as u64;
      cplx += (best > 16 * 16 * 30) as u64;
      active += (mv_x != 0 || mv_y != 0) as u64;
      // Whether the vector points away from the centre of the picture.
      if by < bh / 2 {
        in_vectors -= mv_y.signum() as i64;
      } else if by > bh / 2 {
        in_vectors += mv_y.signum() as i64;
      }
      if bx < bw / 2 {
        in_vectors -= mv_x.signum() as i64;
      } else if bx > bw / 2 {
        in_vectors += mv_x.signum() as i64;
      }
    }
  }
  let n = (bw * bh) as u64;
  DgStats {
    norm_dist: tot_dist / n,
    perc_cplx: cplx * 100 / n,
    perc_active: active * 100 / n,
    mv_in_out_count: in_vectors * 100 / n as i64,
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::util::ChromaSampling;

  fn stats(
    norm_dist: u64, perc_cplx: u64, perc_active: u64, mv_in_out_count: i64,
  ) -> DgStats {
    DgStats { norm_dist, perc_cplx, perc_active, mv_in_out_count }
  }

  #[test]
  fn split_window_conditions() {
    let top = stats(1000, 5, 100, 0);
    let half = stats(400, 0, 100, 0);
    // The halves predict at 40% of the window: below 75%, not below 25%.
    assert!(split_window(&top, &half, &half, 75));
    assert!(!split_window(&top, &half, &half, 25));
    // Nearly every block must move across the window.
    assert!(!split_window(&stats(1000, 5, 94, 0), &half, &half, 75));
    // One half still and the other moving: no split.
    let still = stats(400, 0, 74, 0);
    assert!(!split_window(&top, &half, &still, 75));
    assert!(!split_window(&top, &still, &half, 75));
    // A small window error, a complex half or no complex block: no split.
    assert!(!split_window(&stats(512, 5, 100, 0), &half, &half, 75));
    assert!(!split_window(&top, &stats(400, 25, 100, 0), &half, 75));
    assert!(!split_window(&stats(1000, 0, 100, 0), &half, &half, 75));
    assert!(!split_window(&top, &stats(4608, 0, 100, 0), &half, 75));
    // Outward motion in both halves splits whatever the errors.
    let still_top = stats(0, 0, 100, 0);
    let out = |mv| stats(0, 0, 100, mv);
    assert!(split_window(&still_top, &out(41), &out(56), 25));
    assert!(split_window(&still_top, &out(56), &out(41), 25));
    assert!(!split_window(&still_top, &out(40), &out(56), 25));
    assert!(!split_window(&still_top, &out(55), &out(55), 25));
  }

  fn lens_before_key(remaining: u64) -> Vec<u64> {
    let frame_q = BTreeMap::<u64, Option<Arc<Frame<u8>>>>::new();
    let mut state = DeepState::new(true, 64, 64);
    state.start_gop(0);
    let mut lens = Vec::new();
    let mut left = remaining;
    while left > 0 {
      let len = state.choose_group_len(&frame_q, left, 8);
      state.plan(len);
      state.pending.clear();
      lens.push(len);
      left -= len;
    }
    lens
  }

  #[test]
  fn incomplete_window_split() {
    // The binary digits of the frames left, longest group first.
    assert_eq!(lens_before_key(1), [1]);
    assert_eq!(lens_before_key(3), [2, 1]);
    assert_eq!(lens_before_key(13), [8, 4, 1]);
    assert_eq!(lens_before_key(22), [16, 4, 2]);
    assert_eq!(lens_before_key(31), [16, 8, 4, 2, 1]);
  }

  #[test]
  fn split_bias() {
    let frame_q = BTreeMap::<u64, Option<Arc<Frame<u8>>>>::new();
    let mut state = DeepState::new(true, 64, 64);
    state.start_gop(0);
    let bias = DeepState::split_bias;
    // The first window of a keyframe is judged with the weak bias.
    assert_eq!(bias(&state), 75);
    state.dg_cache = Some((0, false));
    assert_eq!(state.choose_group_len(&frame_q, 32, 8), 32);
    state.plan(32);
    assert_eq!(bias(&state), 25);
    // A split window plans its second half without a new decision, and
    //  the window after it is judged with the weak bias again.
    state.dg_cache = Some((32, true));
    assert_eq!(state.choose_group_len(&frame_q, 32, 8), 16);
    state.plan(16);
    assert_eq!(state.choose_group_len(&frame_q, 32, 8), 16);
    state.plan(16);
    assert_eq!((state.windows_in_gop, state.prev_levels), (2, 4));
    assert_eq!(bias(&state), 75);
    state.dg_cache = Some((64, false));
    state.plan(32);
    assert_eq!(bias(&state), 25);
    // A keyframe restarts the count.
    state.pending.clear();
    state.start_gop(96);
    assert_eq!(bias(&state), 75);
  }

  /// A frame of pseudo-random luma whose first 16 columns are flat, and
  ///  the same frame moved right by 8 pixels.
  fn moved_pair<T: Pixel>(bit_depth: usize) -> (Frame<T>, Frame<T>) {
    let (w, h) = (256, 128);
    let mut seed = 7u32;
    let mut values = vec![0u16; w * h];
    for y in 0..h {
      for x in 0..w {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        values[y * w + x] = if x < 16 { 128 } else { (seed >> 24) as u16 };
      }
    }
    let low = (1 << (bit_depth - 8)) - 1;
    let fill = |shift: usize| {
      let mut f = Frame::<T>::new_with_padding(w, h, ChromaSampling::Cs420, 0);
      let stride = f.planes[0].cfg.stride;
      let data = f.planes[0].data_origin_mut();
      for y in 0..h {
        for x in 0..w {
          let v = values[y * w + x.saturating_sub(shift)];
          data[y * stride + x] = T::cast_from((v << (bit_depth - 8)) | low);
        }
      }
      f
    };
    (fill(0), fill(8))
  }

  #[test]
  fn early_hme_follows_motion() {
    let check = |a: &DgPlane, b: &DgPlane| {
      // 4x2 blocks of 64x64, each found exactly 2 sixteenth-resolution
      //  pixels to the left. Columns left of the middle point inwards (+1),
      //  the one right of it outwards (-1): +1 per row, of 8 blocks.
      assert_eq!(early_hme(b, a), stats(0, 0, 100, 25));
      // Nothing moves against itself.
      assert_eq!(early_hme(a, a), stats(0, 0, 0, 0));
    };
    let (f0, f1) = moved_pair::<u8>(8);
    let (a, b) =
      (DgPlane::new(&f0, 256, 128, 8), DgPlane::new(&f1, 256, 128, 8));
    check(&a, &b);
    // 10-bit sources use their 8 most significant bits.
    let (g0, g1) = moved_pair::<u16>(10);
    let (c, d) =
      (DgPlane::new(&g0, 256, 128, 10), DgPlane::new(&g1, 256, 128, 10));
    assert_eq!(a.data, c.data);
    assert_eq!(b.data, d.data);
    check(&c, &d);
  }

  #[test]
  fn dg_plane_pads_and_averages() {
    // 10x6 pixels: padded to 16x8 by repeating the last column and row,
    //  then two rounded 2x2 averages give 4x2.
    let mut f = Frame::<u8>::new_with_padding(10, 6, ChromaSampling::Cs420, 0);
    let stride = f.planes[0].cfg.stride;
    let data = f.planes[0].data_origin_mut();
    for y in 0..8 {
      for x in 0..16 {
        // Pixels outside 10x6 must not be read.
        data[y * stride + x] =
          if x < 10 && y < 6 { (x * 10 + y) as u8 } else { 255 };
      }
    }
    let p = DgPlane::new(&f, 10, 6, 8);
    let at =
      |x: usize, y: usize| p.data[(y + DG_BORDER) * p.stride + x + DG_BORDER];
    assert_eq!((p.w, p.h), (4, 2));
    // The 2x2 averages, from the source clamped to 10x6.
    let q = |x: usize, y: usize| -> u32 {
      let p = |x: usize, y: usize| (10 * x.min(9) + y.min(5)) as u32;
      (p(2 * x, 2 * y)
        + p(2 * x + 1, 2 * y)
        + p(2 * x, 2 * y + 1)
        + p(2 * x + 1, 2 * y + 1)
        + 2)
        >> 2
    };
    let s = |x: usize, y: usize| -> u8 {
      ((q(2 * x, 2 * y)
        + q(2 * x + 1, 2 * y)
        + q(2 * x, 2 * y + 1)
        + q(2 * x + 1, 2 * y + 1)
        + 2)
        >> 2) as u8
    };
    assert_eq!(q(0, 0), 6);
    assert_eq!(q(4, 2), 90);
    assert_eq!(q(7, 3), 95);
    for y in 0..2 {
      for x in 0..4 {
        assert_eq!(at(x, y), s(x, y));
      }
    }
    assert_eq!([at(0, 0), at(3, 1)], [17, 95]);
    // The border repeats the edges.
    let raw = |x: usize, y: usize| p.data[y * p.stride + x];
    assert_eq!(raw(0, 0), at(0, 0));
    assert_eq!(raw(p.stride - 1, DG_BORDER + 1), at(3, 1));
    assert_eq!(raw(DG_BORDER + 2, p.h + 2 * DG_BORDER - 1), at(2, 1));
  }
}
