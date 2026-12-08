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
//! The group length is chosen per group from the motion in the source (see
//!  [`DeepState::choose_group_len`]), up to [`MAX_GROUP_LEN`] frames or the
//!  room a keyframe or the end of the stream leaves.

use crate::frame::Frame;
use crate::partition::{INTER_REFS_PER_FRAME, REF_FRAMES};
use crate::util::{CastFromPrimitive, Pixel};
use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;

/// The deepest pyramid level below the anchor of a group.
pub(crate) const MAX_PYRAMID_DEPTH: u64 = 5;
/// The longest group, in input frames.
pub(crate) const MAX_GROUP_LEN: u64 = 1 << MAX_PYRAMID_DEPTH;
/// The shortest group the adaptive length selection picks.
/// Shorter groups only occur before a keyframe or the end of the stream.
pub(crate) const MIN_ADAPTIVE_GROUP_LEN: u64 = 4;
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
const fn ceil_log2(x: u64) -> u64 {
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
}

/// The content of a reference slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
  input_frameno: u64,
  level: u64,
  /// The coding sequence number of the frame.
  coded: u64,
}

/// Plans groups and tracks the reference slots they leave behind.
pub(crate) struct DeepState {
  slots: [Option<Slot>; REF_FRAMES],
  coded: u64,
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
  /// Motion analysis of input frames from `base` on.
  stats: BTreeMap<u64, FrameStats>,
}

impl DeepState {
  pub(crate) fn new() -> Self {
    DeepState {
      slots: [None; REF_FRAMES],
      coded: 0,
      base: 0,
      gop_start: 0,
      started: false,
      pending: VecDeque::new(),
      last_group_len: MAX_GROUP_LEN,
      stats: BTreeMap::new(),
    }
  }

  /// Records a keyframe, which refreshes every slot.
  pub(crate) fn start_gop(&mut self, input_frameno: u64) {
    debug_assert!(self.pending.is_empty());
    self.coded += 1;
    let slot = Slot { input_frameno, level: 0, coded: self.coded };
    self.slots = [Some(slot); REF_FRAMES];
    self.base = input_frameno;
    self.gop_start = input_frameno;
    self.started = true;
    // Motion across a keyframe is never used.
    self.stats = self.stats.split_off(&input_frameno);
    if let Some(stats) = self.stats.get_mut(&input_frameno) {
      stats.mvs = None;
    }
  }

  fn find_slot(&self, input_frameno: u64) -> Option<usize> {
    self
      .slots
      .iter()
      .position(|s| s.map(|s| s.input_frameno) == Some(input_frameno))
  }

  /// Picks the slot a new frame is stored in.
  /// Slots holding a frame in `needed` keep it, unless another slot holds the
  ///  same frame. Otherwise empty slots are used first, then duplicate
  ///  copies, then the frame farthest from the frames still to be coded
  ///  (`upcoming`), so the pictures later frames list as references stay.
  /// Level-0 frames (keyframes and anchors) count as half as far, since
  ///  their quality makes them useful from further away. Ties evict the
  ///  deeper level, then the older frame.
  fn choose_slot(&self, needed: &[u64], upcoming: &[u64]) -> usize {
    type Key = (u8, std::cmp::Reverse<u64>, std::cmp::Reverse<u64>, u64);
    let mut best: Option<(Key, usize)> = None;
    for (i, slot) in self.slots.iter().enumerate() {
      let key = match slot {
        None => (0, std::cmp::Reverse(0), std::cmp::Reverse(0), 0),
        Some(s) => {
          let duplicate = self.slots.iter().enumerate().any(|(j, o)| {
            j != i && o.map(|o| o.input_frameno) == Some(s.input_frameno)
          });
          if duplicate {
            (1, std::cmp::Reverse(0), std::cmp::Reverse(0), s.coded)
          } else if needed.contains(&s.input_frameno) {
            continue;
          } else {
            let distance = upcoming
              .iter()
              .map(|&u| u.abs_diff(s.input_frameno))
              .min()
              .unwrap_or(0);
            let distance = if s.level == 0 { distance / 2 } else { distance };
            (
              2,
              std::cmp::Reverse(distance),
              std::cmp::Reverse(s.level),
              s.coded,
            )
          }
        }
      };
      if best.map_or(true, |(k, _)| key < k) {
        best = Some((key, i));
      }
    }
    best.expect("a group never needs more than 7 reference slots").1
  }

  /// Builds the reference lists of the frame `input_frameno` at `level`,
  ///  whose nearest lower-level neighbours are `past` and `future`.
  ///
  /// Every distinct picture the slots hold within [`MAX_REF_DISTANCE`] is a
  ///  candidate.
  /// - LAST is the nearest lower-level past frame; LAST2 and LAST3 are the
  ///   next past frames, lower levels first, then by distance.
  /// - GOLDEN is a long-term, high-quality picture: the keyframe if it is
  ///   held, otherwise the oldest held anchor; failing that, the next past
  ///   frame.
  /// - BWDREF, ALTREF2 and ALTREF are the nearest three future frames, from
  ///   near to far. A frame without a future frame (an anchor) lists further
  ///   past frames there instead.
  ///
  /// Types left without a distinct picture repeat LAST (or BWDREF), which
  ///  motion estimation and RDO search only once.
  /// The primary reference frame, whose saved entropy coding state seeds
  ///  this frame's, is the listed picture of the closest level, then the
  ///  most recently coded one.
  fn ref_lists(
    &self, input_frameno: u64, level: u64, past: u64, future: Option<u64>,
  ) -> ([u8; INTER_REFS_PER_FRAME], u32) {
    // Distinct pictures: (input_frameno, slot).
    let mut pictures: Vec<(Slot, usize)> = Vec::with_capacity(REF_FRAMES);
    for (i, slot) in self.slots.iter().enumerate() {
      let Some(s) = *slot else { continue };
      if s.input_frameno == input_frameno
        || s.input_frameno.abs_diff(input_frameno) > MAX_REF_DISTANCE
        || pictures.iter().any(|(p, _)| p.input_frameno == s.input_frameno)
      {
        continue;
      }
      pictures.push((s, i));
    }
    let slot_of = |f: u64| {
      pictures
        .iter()
        .find(|(p, _)| p.input_frameno == f)
        .map(|&(_, i)| i)
        .expect("nearest references are kept")
    };

    let mut pasts: Vec<(Slot, usize)> = pictures
      .iter()
      .copied()
      .filter(|(p, _)| {
        p.input_frameno < input_frameno && p.input_frameno != past
      })
      .collect();
    pasts.sort_by_key(|(p, _)| {
      (p.level >= level, input_frameno - p.input_frameno)
    });
    let golden = pasts
      .iter()
      .position(|(p, _)| p.input_frameno == self.gop_start)
      .or_else(|| {
        pasts
          .iter()
          .enumerate()
          .filter(|(_, (p, _))| p.level == 0)
          .min_by_key(|(_, (p, _))| p.input_frameno)
          .map(|(i, _)| i)
      })
      .map(|i| pasts.remove(i).1);
    let mut pasts = pasts.into_iter().map(|(_, i)| i);
    let last = slot_of(past);
    let last2 = pasts.next().unwrap_or(last);
    let last3 = pasts.next().unwrap_or(last);
    let golden = golden.or_else(|| pasts.next()).unwrap_or(last);

    let [bwd, alt2, alt] = if let Some(future) = future {
      let mut futures: Vec<(u64, usize)> = pictures
        .iter()
        .filter(|(p, _)| p.input_frameno > input_frameno)
        .map(|&(p, i)| (p.input_frameno, i))
        .collect();
      futures.sort_unstable();
      debug_assert_eq!(futures.first().map(|f| f.0), Some(future));
      let f = |n: usize| futures.get(n).map(|f| f.1);
      let bwd = slot_of(future);
      [bwd, f(1).unwrap_or(bwd), f(2).or(f(1)).unwrap_or(bwd)]
    } else {
      [
        pasts.next().unwrap_or(last),
        pasts.next().unwrap_or(last),
        pasts.next().unwrap_or(last),
      ]
    };

    let ref_frames =
      [last, last2, last3, golden, bwd, alt2, alt].map(|slot| slot as u8);
    let primary = (0..INTER_REFS_PER_FRAME)
      .min_by_key(|&t| {
        let s = self.slots[ref_frames[t] as usize].unwrap();
        (s.level.abs_diff(level), std::cmp::Reverse(s.coded))
      })
      .unwrap();
    (ref_frames, primary as u32)
  }

  /// Plans a group of `len` frames after `base`, appending its frames to
  ///  `pending`.
  ///
  /// Frames that no later frame references (the leaves of the pyramid) are
  ///  not stored, which leaves the slots to the pictures that are.
  pub(crate) fn plan(&mut self, len: u64) {
    assert!(self.started);
    let base = self.base;
    let anchor = base + len;
    let group = plan_group(len);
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
        });
        continue;
      }

      let past_input = base + gf.past;
      let future_input = gf.future.map(|f| base + f);
      let (ref_frames, primary_ref_frame) =
        self.ref_lists(input_frameno, gf.level, past_input, future_input);

      // Frames that later frames of this group reference or show, and the
      //  anchor, which the next group's anchor references.
      let later = &group[idx + 1..];
      let mut needed = Vec::with_capacity(2 * later.len() + 1);
      needed.push(anchor);
      // Positions still to be coded, including the next group's anchor
      //  (assumed as far as this one).
      let mut upcoming = Vec::with_capacity(later.len() + 1);
      upcoming.push(anchor + len);
      for later in later {
        if later.show_existing_frame {
          needed.push(base + later.offset);
        } else {
          needed.push(base + later.past);
          if let Some(f) = later.future {
            needed.push(base + f);
          }
          upcoming.push(base + later.offset);
        }
      }
      let referenced = input_frameno == anchor
        || later.iter().any(|l| {
          !l.show_existing_frame
            && (l.past == gf.offset || l.future == Some(gf.offset))
        });
      let refresh_frame_flags = if referenced {
        let slot = self.choose_slot(&needed, &upcoming);
        self.coded += 1;
        self.slots[slot] =
          Some(Slot { input_frameno, level: gf.level, coded: self.coded });
        1 << slot
      } else {
        debug_assert!(gf.show_frame);
        0
      };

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
        primary_ref_frame,
        reference_select: future_input.is_some(),
        me_range_scale: nearest.clamp(1, ME_RANGE_SCALE_MAX) as u8,
      });
    }
    self.base = anchor;
    self.last_group_len = len;
    self.stats = self.stats.split_off(&anchor);
  }

  /// Chooses the length of the next group, at most `len_cap`.
  ///
  /// The rule: a group of length `len` is used when the frames `len` apart
  ///  still predict each other well, which is judged on 4x downscaled luma
  ///  with a cheap block motion search that follows the frame-to-frame
  ///  motion. Otherwise the length is halved (to the next lower power of
  ///  two), down to [`MIN_ADAPTIVE_GROUP_LEN`]. A span is rejected when
  ///  - its long-range prediction error is a large share of the intra
  ///    activity of the anchor (high or unpredictable motion),
  ///  - its long-range prediction error is much larger than across its two
  ///    halves (motion that does not follow a steady trajectory), or
  ///  - the mean luma changes quickly between two frames or across the span
  ///    (flashes and fades).
  /// Static scenes and steady motion thus get the longest groups. The rule
  ///  only looks at the source, so it does not depend on the quantizer, and
  ///  both passes of a two-pass encode make the same choices.
  ///
  /// The frames `base..=base + len_cap` must be in `frame_q`, unless they
  ///  were analysed before.
  pub(crate) fn choose_group_len<T: Pixel>(
    &mut self, frame_q: &BTreeMap<u64, Option<Arc<Frame<T>>>>, len_cap: u64,
    bit_depth: usize,
  ) -> u64 {
    let base = self.base;
    for input_frameno in base..=base + len_cap {
      if self.stats.contains_key(&input_frameno) {
        continue;
      }
      let frame = frame_q[&input_frameno].as_ref().unwrap();
      let mut stats = FrameStats::new(frame, bit_depth);
      if input_frameno > self.gop_start {
        if let Some(prev) = self.stats.get(&(input_frameno - 1)) {
          stats.mvs = Some(stats.track_motion(prev));
        }
      }
      self.stats.insert(input_frameno, stats);
    }

    let mut len = len_cap;
    while len > MIN_ADAPTIVE_GROUP_LEN && !self.span_is_coherent(base, len) {
      // The largest power of two below len.
      len = 1 << (63 - (len - 1).leading_zeros());
      len = len.max(MIN_ADAPTIVE_GROUP_LEN);
    }
    len
  }

  /// Whether `base + len` is predictable enough from `base` to be the anchor
  ///  of a group.
  fn span_is_coherent(&self, base: u64, len: u64) -> bool {
    let end = base + len;
    let first = &self.stats[&base];
    let last = &self.stats[&end];

    // Flashes and fades.
    let mut prev_mean = first.mean;
    for input_frameno in base + 1..=end {
      let mean = self.stats[&input_frameno].mean;
      if mean.abs_diff(prev_mean) > FLASH_MEAN_DELTA {
        return false;
      }
      prev_mean = mean;
    }
    if last.mean.abs_diff(first.mean) > FADE_MEAN_DELTA {
      return false;
    }

    let nblocks = (last.bw * last.bh) as u64;
    if nblocks == 0 {
      return true;
    }
    let floor = nblocks * COST_FLOOR_PER_BLOCK;
    let (Some(top), Some(left), Some(right)) = (
      self.span_cost(base, end),
      self.span_cost(base, base + len / 2),
      self.span_cost(base + len / 2, end),
    ) else {
      return true;
    };
    if top <= floor {
      // Static content predicts well over any distance.
      return true;
    }
    let intra = last.intra.max(floor);
    if top * SPAN_INTRA_RATIO_DEN > intra * SPAN_INTRA_RATIO_NUM {
      return false;
    }
    let halves = ((left + right) / 2).max(floor);
    top * SPAN_GROWTH_DEN <= halves * SPAN_GROWTH_NUM
  }

  /// The block prediction error of `end` from `start`, following the
  ///  accumulated frame-to-frame motion, or None without motion data.
  fn span_cost(&self, start: u64, end: u64) -> Option<u64> {
    let cur = &self.stats[&end];
    let refs = &self.stats[&start];
    let nblocks = cur.bw * cur.bh;
    let mut trajectory = vec![(0i32, 0i32); nblocks];
    for input_frameno in start + 1..=end {
      let mvs = self.stats[&input_frameno].mvs.as_ref()?;
      for (t, mv) in trajectory.iter_mut().zip(mvs.iter()) {
        t.0 += mv.0 as i32;
        t.1 += mv.1 as i32;
      }
    }
    let mut cost = 0u64;
    for by in 0..cur.bh {
      for bx in 0..cur.bw {
        let t = trajectory[by * cur.bw + bx];
        let (_, sad) =
          cur.search(refs, bx, by, &[t, (0, 0)], &SPAN_SEARCH_STEPS);
        cost += sad as u64;
      }
    }
    Some(cost)
  }
}

/// Block size of the motion analysis, in downscaled pixels (32 pixels at
///  full resolution).
const BLK: usize = 8;
/// Motion vectors of the analysis are limited to this many downscaled
///  pixels in each direction.
const MAX_MV: i32 = 64;
/// Diamond search step sizes between consecutive frames, and when refining
///  the accumulated motion across a span.
const TRACK_SEARCH_STEPS: [i32; 4] = [8, 4, 2, 1];
const SPAN_SEARCH_STEPS: [i32; 3] = [4, 2, 1];
/// The most moves per diamond step size.
const SEARCH_ITERATIONS: usize = 4;

/// A span is rejected when its prediction error exceeds this share of the
///  intra activity of its anchor.
const SPAN_INTRA_RATIO_NUM: u64 = 1;
const SPAN_INTRA_RATIO_DEN: u64 = 2;
/// A span is rejected when its prediction error exceeds this multiple of the
///  mean error across its two halves.
const SPAN_GROWTH_NUM: u64 = 2;
const SPAN_GROWTH_DEN: u64 = 1;
/// Errors below this level per block are treated as noise.
/// Downscaled pixels are sums of 16 8-bit pixels, so this is one 8-bit
///  level per pixel of the block.
const COST_FLOOR_PER_BLOCK: u64 = (BLK * BLK * 16) as u64;
/// The largest change of mean luma between two frames, and across a span,
///  in 8-bit levels scaled by 16.
const FLASH_MEAN_DELTA: u32 = 6 * 16;
const FADE_MEAN_DELTA: u32 = 12 * 16;

/// Motion analysis of one input frame.
struct FrameStats {
  /// The luma plane downscaled by 4 in each direction; each pixel is the
  ///  sum of 16 pixels, scaled to 8 bits.
  plane: Box<[u16]>,
  w: usize,
  h: usize,
  /// The number of analysis blocks in each direction.
  bw: usize,
  bh: usize,
  /// The mean of `plane`.
  mean: u32,
  /// The sum over blocks of the absolute deviation from the block mean.
  intra: u64,
  /// The motion of each block relative to the previous frame.
  mvs: Option<Box<[(i16, i16)]>>,
}

impl FrameStats {
  fn new<T: Pixel>(frame: &Frame<T>, bit_depth: usize) -> Self {
    let luma = &frame.planes[0];
    let stride = luma.cfg.stride;
    let data = luma.data_origin();
    let w = luma.cfg.width / 4;
    let h = luma.cfg.height / 4;
    let shift = bit_depth - 8;
    let mut plane = vec![0u16; w * h].into_boxed_slice();
    let mut total = 0u64;
    for y in 0..h {
      for x in 0..w {
        let mut sum = 0u32;
        for row in data[(4 * y) * stride..].chunks(stride).take(4) {
          for &p in &row[4 * x..4 * x + 4] {
            sum += u32::cast_from(p);
          }
        }
        let v = (sum >> shift) as u16;
        plane[y * w + x] = v;
        total += v as u64;
      }
    }
    let mean = if w * h > 0 { (total / (w * h) as u64) as u32 } else { 0 };
    let bw = w / BLK;
    let bh = h / BLK;
    let mut intra = 0u64;
    for by in 0..bh {
      for bx in 0..bw {
        let px = |i: usize, j: usize| plane[(by * BLK + j) * w + bx * BLK + i];
        let mut sum = 0u32;
        for j in 0..BLK {
          for i in 0..BLK {
            sum += px(i, j) as u32;
          }
        }
        let m = (sum / (BLK * BLK) as u32) as i32;
        for j in 0..BLK {
          for i in 0..BLK {
            intra += (px(i, j) as i32 - m).unsigned_abs() as u64;
          }
        }
      }
    }
    FrameStats { plane, w, h, bw, bh, mean, intra, mvs: None }
  }

  /// The SAD of block (bx, by) of this frame against `refs` displaced by
  ///  `mv`, or None if the displaced block leaves the frame.
  fn sad(
    &self, refs: &FrameStats, bx: usize, by: usize, mv: (i32, i32),
  ) -> Option<u32> {
    let x0 = (bx * BLK) as i32;
    let y0 = (by * BLK) as i32;
    let rx = x0 + mv.0;
    let ry = y0 + mv.1;
    if mv.0.abs() > MAX_MV
      || mv.1.abs() > MAX_MV
      || rx < 0
      || ry < 0
      || rx as usize + BLK > refs.w
      || ry as usize + BLK > refs.h
    {
      return None;
    }
    let mut sad = 0u32;
    for j in 0..BLK {
      let a = &self.plane[(y0 as usize + j) * self.w + x0 as usize..][..BLK];
      let b = &refs.plane[(ry as usize + j) * refs.w + rx as usize..][..BLK];
      for (&p, &q) in a.iter().zip(b.iter()) {
        sad += (p as i32 - q as i32).unsigned_abs();
      }
    }
    Some(sad)
  }

  /// Finds the best motion of block (bx, by) against `refs`, starting from
  ///  the best of `candidates` and refining with a diamond search.
  fn search(
    &self, refs: &FrameStats, bx: usize, by: usize, candidates: &[(i32, i32)],
    steps: &[i32],
  ) -> ((i32, i32), u32) {
    let mut best = ((0, 0), self.sad(refs, bx, by, (0, 0)).unwrap());
    for &c in candidates {
      if let Some(sad) = self.sad(refs, bx, by, c) {
        if sad < best.1 {
          best = (c, sad);
        }
      }
    }
    for &step in steps {
      for _ in 0..SEARCH_ITERATIONS {
        let center = best.0;
        for d in [(step, 0), (-step, 0), (0, step), (0, -step)] {
          let mv = (center.0 + d.0, center.1 + d.1);
          if let Some(sad) = self.sad(refs, bx, by, mv) {
            if sad < best.1 {
              best = (mv, sad);
            }
          }
        }
        if best.0 == center {
          break;
        }
      }
    }
    best
  }

  /// The motion of each block relative to the previous frame.
  fn track_motion(&self, prev: &FrameStats) -> Box<[(i16, i16)]> {
    let mut mvs = vec![(0i16, 0i16); self.bw * self.bh].into_boxed_slice();
    if prev.w != self.w || prev.h != self.h {
      return mvs;
    }
    for by in 0..self.bh {
      for bx in 0..self.bw {
        let i = by * self.bw + bx;
        let mut candidates = [(0, 0); 3];
        if bx > 0 {
          let m = mvs[i - 1];
          candidates[0] = (m.0 as i32, m.1 as i32);
        }
        if by > 0 {
          let m = mvs[i - self.bw];
          candidates[1] = (m.0 as i32, m.1 as i32);
        }
        if let Some(prev_mvs) = prev.mvs.as_ref() {
          let m = prev_mvs[i];
          candidates[2] = (m.0 as i32, m.1 as i32);
        }
        let (mv, _) =
          self.search(prev, bx, by, &candidates, &TRACK_SEARCH_STEPS);
        mvs[i] = (mv.0 as i16, mv.1 as i16);
      }
    }
    mvs
  }
}
