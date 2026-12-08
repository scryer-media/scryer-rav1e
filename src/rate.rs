// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use std::cmp;

use crate::api::color::ChromaSampling;
use crate::api::ContextInner;
use crate::encoder::TEMPORAL_DELIMITER;
use crate::firstpass::{FirstPassStats, FP_STATS_NFIELDS};
use crate::quantize::{ac_q, dc_q, select_ac_qi, select_dc_qi};
use crate::util::{
  bexp64, bexp_q24, blog64, clamp, q24_to_q57, q57, q57_to_q24, Pixel,
};

mod aom;

// The number of frame sub-types for which we track distinct parameters.
// This does not include FRAME_SUBTYPE_SEF, because we don't need to do any
//  parameter tracking for Show Existing Frame frames.
// The sub-types are the keyframe, then one per pyramid level: P (level 0)
//  and B0..B4 (levels 1..5).
// The default 4-frame pyramid only uses levels 0..2; deep pyramids use all
//  six levels.
pub const FRAME_NSUBTYPES: usize = 7;

pub const FRAME_SUBTYPE_I: usize = 0;
pub const FRAME_SUBTYPE_P: usize = 1;
#[allow(unused)]
pub const FRAME_SUBTYPE_B0: usize = 2;
#[allow(unused)]
pub const FRAME_SUBTYPE_B1: usize = 3;
#[allow(unused)]
pub const FRAME_SUBTYPE_B2: usize = 4;
#[allow(unused)]
pub const FRAME_SUBTYPE_B3: usize = 5;
#[allow(unused)]
pub const FRAME_SUBTYPE_B4: usize = 6;
pub const FRAME_SUBTYPE_SEF: usize = 7;

const PASS_SINGLE: i32 = 0;
const PASS_1: i32 = 1;
const PASS_2: i32 = 2;
const PASS_2_PLUS_1: i32 = 3;

// Magic value at the start of the 2-pass stats file
const TWOPASS_MAGIC: i32 = 0x50324156;
// Version 1 of the 2-pass stats file tracks 4 frame sub-types (I, P, B0, B1)
//  and codes Show Existing Frame frames as sub-type 4.
// It is written by the default 4-frame pyramid, so its files stay readable by
//  (and identical to) earlier encoders.
const TWOPASS_VERSION_V1: i32 = 1;
const TWOPASS_NSUBTYPES_V1: usize = 4;
// Version 2 tracks all FRAME_NSUBTYPES sub-types and codes Show Existing Frame
//  frames as FRAME_SUBTYPE_SEF. It is written when deep pyramids are enabled.
const TWOPASS_VERSION_V2: i32 = 2;
// Version 3 has the layout of version 2, and each frame packet also carries
//  the first-pass statistics of its source frame (FirstPassStats).
const TWOPASS_VERSION_V3: i32 = 3;
// 4 byte magic + 4 byte version + 4 byte TU count + 4 byte SEF frame count
//  + nsubtypes*(4 byte frame count + 1 byte exp + 8 byte scale_sum)
const fn twopass_header_sz(nsubtypes: usize) -> usize {
  16 + nsubtypes * (4 + 1 + 8)
}
// The largest summary size of any supported version.
pub(crate) const TWOPASS_HEADER_SZ: usize = twopass_header_sz(FRAME_NSUBTYPES);
// 4 byte frame type (show_frame and fti jointly coded) + 4 byte log_scale_q24
const TWOPASS_PACKET_SZ: usize = 8;
// Version 3 adds FP_STATS_NFIELDS 8 byte IEEE doubles.
const TWOPASS_PACKET_SZ_V3: usize = TWOPASS_PACKET_SZ + 8 * FP_STATS_NFIELDS;
// The frame packet size of a stats file of the given version.
const fn twopass_packet_sz(version: i32) -> usize {
  if version >= TWOPASS_VERSION_V3 {
    TWOPASS_PACKET_SZ_V3
  } else {
    TWOPASS_PACKET_SZ
  }
}
// The largest summary or frame packet of any supported version.
const TWOPASS_BUF_SZ: usize = if TWOPASS_HEADER_SZ > TWOPASS_PACKET_SZ_V3 {
  TWOPASS_HEADER_SZ
} else {
  TWOPASS_PACKET_SZ_V3
};

// The number of frame sub-types stored in a 2-pass stats file of the given
//  version, or None if the version is unknown.
const fn twopass_nsubtypes(version: i64) -> Option<usize> {
  match version {
    v if v == TWOPASS_VERSION_V1 as i64 => Some(TWOPASS_NSUBTYPES_V1),
    v if v == TWOPASS_VERSION_V2 as i64 || v == TWOPASS_VERSION_V3 as i64 => {
      Some(FRAME_NSUBTYPES)
    }
    _ => None,
  }
}

const SEF_BITS: i64 = 24;

// The scale of AV1 quantizer tables (relative to the pixel domain), i.e., Q3.
pub(crate) const QSCALE: i32 = 3;

// We clamp the actual I and B frame delays to a minimum of 10 to work
//  within the range of values where later incrementing the delay works as
//  designed.
// 10 is not an exact choice, but rather a good working trade-off.
const INTER_DELAY_TARGET_MIN: i32 = 10;

// The base quantizer for a frame is adjusted based on the frame type using the
//  formula (log_qp*mqp + dqp), where log_qp is the base-2 logarithm of the
//  "linear" quantizer (the actual factor by which coefficients are divided).
// Because log_qp has an implicit offset built in based on the scale of the
//  coefficients (which depends on the pixel bit depth and the transform
//  scale), we normalize the quantizer to the equivalent for 8-bit pixels with
//  orthonormal transforms for the purposes of rate modeling.
const MQP_Q12: &[i32; FRAME_NSUBTYPES] = &[
  // TODO: Use a const function once f64 operations in const functions are
  //  stable.
  (1.0 * (1 << 12) as f64) as i32,
  (1.0 * (1 << 12) as f64) as i32,
  (1.0 * (1 << 12) as f64) as i32,
  (1.0 * (1 << 12) as f64) as i32,
  (1.0 * (1 << 12) as f64) as i32,
  (1.0 * (1 << 12) as f64) as i32,
  (1.0 * (1 << 12) as f64) as i32,
];

// The ratio 33_810_170.0 / 86_043_287.0 was derived by approximating the median
// of a change of 15 quantizer steps in the quantizer tables.
const DQP_STEP: f64 = 33_810_170.0 / 86_043_287.0;

// Per-sub-type quantizer offsets for the default 4-frame pyramid.
// Only I, P, B0 and B1 occur in that structure; the remaining entries continue
//  the same progression and are never used.
const DQP_Q57: &[i64; FRAME_NSUBTYPES] = &[
  (-DQP_STEP * (1i64 << 57) as f64) as i64,
  (0.0 * (1i64 << 57) as f64) as i64,
  (DQP_STEP * (1i64 << 57) as f64) as i64,
  (2.0 * DQP_STEP * (1i64 << 57) as f64) as i64,
  (3.0 * DQP_STEP * (1i64 << 57) as f64) as i64,
  (4.0 * DQP_STEP * (1i64 << 57) as f64) as i64,
  (5.0 * DQP_STEP * (1i64 << 57) as f64) as i64,
];

// The quantizer of each deep sub-type, as a ratio to the quantizer of the
//  frames above level 0: the keyframe, then pyramid levels 0 to 5.
// These are the per-frame weights SVT-AV1 applies to six-layer mini-GOPs
//  when it derives each frame's quantizer from TPL: the step is scaled by
//  sqrt(r0) and a weight of 0.75 for intra frames (whose r0 it first divides
//  by 0.7), 0.9 for the base layer and 1 for every other layer.
// Here the temporal RDO lookahead supplies the sqrt(r0) term: it lowers the
//  quantizer of each frame by the importance of its blocks to later frames
//  (see `new_from_log_q`), so only the weights remain.
const DEEP_Q_RATIO: [f64; FRAME_NSUBTYPES] =
  [0.896_421, 0.9, 1.0, 1.0, 1.0, 1.0, 1.0];

// Per-sub-type quantizer offsets for deep pyramids, Q57.
// Frames above level 0 use the offset of the deepest level of the 4-frame
//  pyramid (FRAME_SUBTYPE_B1).
fn deep_dqp_q57() -> [i64; FRAME_NSUBTYPES] {
  let leaf = 2.0 * DQP_STEP;
  DEEP_Q_RATIO.map(|r| ((leaf + r.log2()) * (1i64 << 57) as f64) as i64)
}

// For 8-bit-depth inter frames, log_q_y is derived from log_target_q with a
//  linear model:
//  log_q_y = log_target_q + (log_target_q >> 32) * Q_MODEL_MUL + Q_MODEL_ADD
// Derivation of the linear models:
//  https://github.com/xiph/rav1e/blob/d02bdbd3b0b7b2cb9fc301031cc6a4e67a567a5c/doc/quantizer-weight-analysis.ipynb
#[rustfmt::skip]
const Q_MODEL_ADD: [i64; 4] = [
  // 4:2:0
  -0x24_4FE7_ECB3_DD90,
  // 4:2:2
  -0x37_41DA_38AD_0924,
  // 4:4:4
  -0x70_83BD_A626_311C,
  // 4:0:0
  0,
];
#[rustfmt::skip]
const Q_MODEL_MUL: [i64; 4] = [
  // 4:2:0
  0x8A0_50DD,
  // 4:2:2
  0x887_7666,
  // 4:4:4
  0x8D4_A712,
  // 4:0:0
  0,
];

#[rustfmt::skip]
const ROUGH_TAN_LOOKUP: &[u16; 18] = &[
     0,   358,   722,  1098,  1491,  1910,
  2365,  2868,  3437,  4096,  4881,  5850,
  7094,  8784, 11254, 15286, 23230, 46817
];

// A digital approximation of a 2nd-order low-pass Bessel follower.
// We use this for rate control because it has fast reaction time, but is
//  critically damped.
pub struct IIRBessel2 {
  c: [i32; 2],
  g: i32,
  x: [i32; 2],
  y: [i32; 2],
}

// alpha is Q24 in the range [0,0.5).
// The return value is 5.12.
fn warp_alpha(alpha: i32) -> i32 {
  let i = ((alpha * 36) >> 24).min(16);
  let t0 = ROUGH_TAN_LOOKUP[i as usize];
  let t1 = ROUGH_TAN_LOOKUP[i as usize + 1];
  let d = alpha * 36 - (i << 24);
  ((((t0 as i64) << 32) + (((t1 - t0) << 8) as i64) * (d as i64)) >> 32) as i32
}

// Compute Bessel filter coefficients with the specified delay.
// Return: Filter parameters (c[0], c[1], g).
fn iir_bessel2_get_parameters(delay: i32) -> (i32, i32, i32) {
  // This borrows some code from an unreleased version of Postfish.
  // See the recipe at http://unicorn.us.com/alex/2polefilters.html for details
  //  on deriving the filter coefficients.
  // alpha is Q24
  let alpha = (1 << 24) / delay;
  // warp is 7.12 (5.12? the max value is 70386 in Q12).
  let warp = warp_alpha(alpha).max(1) as i64;
  // k1 is 9.12 (6.12?)
  let k1 = 3 * warp;
  // k2 is 16.24 (11.24?)
  let k2 = k1 * warp;
  // d is 16.15 (10.15?)
  let d = ((((1 << 12) + k1) << 12) + k2 + 256) >> 9;
  // a is 0.32, since d is larger than both 1.0 and k2
  let a = (k2 << 23) / d;
  // ik2 is 25.24
  let ik2 = (1i64 << 48) / k2;
  // b1 is Q56; in practice, the integer ranges between -2 and 2.
  let b1 = 2 * a * (ik2 - (1i64 << 24));
  // b2 is Q56; in practice, the integer ranges between -2 and 2.
  let b2 = (1i64 << 56) - ((4 * a) << 24) - b1;
  // All of the filter parameters are Q24.
  (
    ((b1 + (1i64 << 31)) >> 32) as i32,
    ((b2 + (1i64 << 31)) >> 32) as i32,
    ((a + 128) >> 8) as i32,
  )
}

impl IIRBessel2 {
  pub fn new(delay: i32, value: i32) -> IIRBessel2 {
    let (c0, c1, g) = iir_bessel2_get_parameters(delay);
    IIRBessel2 { c: [c0, c1], g, x: [value, value], y: [value, value] }
  }

  // Re-initialize Bessel filter coefficients with the specified delay.
  // This does not alter the x/y state, but changes the reaction time of the
  //  filter.
  // Altering the time constant of a reactive filter without altering internal
  //  state is something that has to be done carefully, but our design operates
  //  at high enough delays and with small enough time constant changes to make
  //  it safe.
  pub fn reinit(&mut self, delay: i32) {
    let (c0, c1, g) = iir_bessel2_get_parameters(delay);
    self.c[0] = c0;
    self.c[1] = c1;
    self.g = g;
  }

  pub fn update(&mut self, x: i32) -> i32 {
    let c0 = self.c[0] as i64;
    let c1 = self.c[1] as i64;
    let g = self.g as i64;
    let x0 = self.x[0] as i64;
    let x1 = self.x[1] as i64;
    let y0 = self.y[0] as i64;
    let y1 = self.y[1] as i64;
    let ya =
      ((((x as i64) + x0 * 2 + x1) * g + y0 * c0 + y1 * c1 + (1i64 << 23))
        >> 24) as i32;
    self.x[1] = self.x[0];
    self.x[0] = x;
    self.y[1] = self.y[0];
    self.y[0] = ya;
    ya
  }
}

#[derive(Copy, Clone)]
struct RCFrameMetrics {
  // The log base 2 of the scale factor for this frame in Q24 format.
  log_scale_q24: i32,
  // The frame type from pass 1
  fti: usize,
  // Whether or not the frame was hidden in pass 1
  show_frame: bool,
  // The first-pass statistics of the source frame (version 3 files only;
  //  None for Show Existing Frame frames).
  fp: Option<FirstPassStats>,
  // TODO: The input frame number corresponding to this frame in the input.
  // input_frameno: u32
  // TODO vfr: PTS
}

impl RCFrameMetrics {
  const fn new() -> RCFrameMetrics {
    RCFrameMetrics { log_scale_q24: 0, fti: 0, show_frame: false, fp: None }
  }
}

/// Rate control pass summary
///
/// It contains encoding information related to the whole previous
/// encoding pass.
#[derive(Debug, Default, Clone)]
pub struct RCSummary {
  pub(crate) ntus: i32,
  nframes: [i32; FRAME_NSUBTYPES + 1],
  exp: [u8; FRAME_NSUBTYPES],
  scale_sum: [i64; FRAME_NSUBTYPES],
  pub(crate) total: i32,
  // The number of frame sub-types in the stats file this summary was read
  //  from (0 if unknown).
  file_nsubtypes: usize,
  // The version of the stats file this summary was read from (0 if unknown).
  file_version: i32,
}

// Backing storage to deserialize Summary and Per-Frame pass data
//
// Can store up to a full header size since it is the largest of the two
// packet kinds.
pub(crate) struct RCDeserialize {
  // The current byte position in the frame metrics buffer.
  pass2_buffer_pos: usize,
  // In pass 2, this represents the number of bytes that are available in the
  //  input buffer.
  pass2_buffer_fill: usize,
  // Buffer for current frame metrics in pass 2.
  pass2_buffer: [u8; TWOPASS_BUF_SZ],
  // The number of frame sub-types in the stats file being read.
  // Frame packets code Show Existing Frame frames as this value.
  file_nsubtypes: usize,
  // The version of the stats file being read.
  file_version: i32,
}

impl Default for RCDeserialize {
  fn default() -> Self {
    RCDeserialize {
      pass2_buffer: [0; TWOPASS_BUF_SZ],
      pass2_buffer_pos: 0,
      pass2_buffer_fill: 0,
      file_nsubtypes: TWOPASS_NSUBTYPES_V1,
      file_version: TWOPASS_VERSION_V1,
    }
  }
}

impl RCDeserialize {
  // Fill the backing storage by reading enough bytes from the
  // buf slice until goal bytes are available for parsing.
  //
  // goal must be at most TWOPASS_BUF_SZ.
  pub(crate) fn buffer_fill(
    &mut self, buf: &[u8], consumed: usize, goal: usize,
  ) -> usize {
    let mut consumed = consumed;
    while self.pass2_buffer_fill < goal && consumed < buf.len() {
      self.pass2_buffer[self.pass2_buffer_fill] = buf[consumed];
      self.pass2_buffer_fill += 1;
      consumed += 1;
    }
    consumed
  }

  // Read the next n bytes as i64.
  // n must be within 1 and 8
  fn unbuffer_val(&mut self, n: usize) -> i64 {
    let mut bytes = n;
    let mut ret = 0;
    let mut shift = 0;
    while bytes > 0 {
      bytes -= 1;
      ret |= (self.pass2_buffer[self.pass2_buffer_pos] as i64) << shift;
      self.pass2_buffer_pos += 1;
      shift += 8;
    }
    ret
  }

  // The summary size announced by the version field of a buffered header.
  // Requires at least 8 buffered bytes.
  // Unknown versions report the version 1 size, and are rejected when the
  //  header is parsed.
  fn buffered_header_sz(&self) -> usize {
    debug_assert!(self.pass2_buffer_fill >= 8);
    let version = i32::from_le_bytes([
      self.pass2_buffer[4],
      self.pass2_buffer[5],
      self.pass2_buffer[6],
      self.pass2_buffer[7],
    ]);
    twopass_header_sz(
      twopass_nsubtypes(version as i64).unwrap_or(TWOPASS_NSUBTYPES_V1),
    )
  }

  // The frame packet size of the stats file being read.
  const fn packet_sz(&self) -> usize {
    twopass_packet_sz(self.file_version)
  }

  // Read metrics for the next frame.
  fn parse_metrics(&mut self) -> Result<RCFrameMetrics, String> {
    debug_assert!(self.pass2_buffer_fill >= self.packet_sz());
    let ft_val = self.unbuffer_val(4);
    let show_frame = (ft_val >> 31) != 0;
    let mut fti = (ft_val & 0x7FFFFFFF) as usize;
    // Make sure the frame type is valid.
    if fti > self.file_nsubtypes {
      return Err("Invalid frame type".to_string());
    }
    if fti == self.file_nsubtypes {
      fti = FRAME_SUBTYPE_SEF;
    }
    let log_scale_q24 = self.unbuffer_val(4) as i32;
    let fp = if self.file_version >= TWOPASS_VERSION_V3 {
      let mut f = [0.; FP_STATS_NFIELDS];
      for v in f.iter_mut() {
        *v = f64::from_bits(self.unbuffer_val(8) as u64);
      }
      // Show Existing Frame frames carry a negative frame number.
      (f[0] >= 0.).then(|| FirstPassStats::from_fields(&f))
    } else {
      None
    };
    Ok(RCFrameMetrics { log_scale_q24, fti, show_frame, fp })
  }

  // Read the summary header data.
  pub(crate) fn parse_summary(&mut self) -> Result<RCSummary, String> {
    // check the magic value and version number.
    if self.unbuffer_val(4) != TWOPASS_MAGIC as i64 {
      return Err("Magic value mismatch".to_string());
    }
    let version = self.unbuffer_val(4);
    let nsubtypes = twopass_nsubtypes(version)
      .ok_or_else(|| "Version number mismatch".to_string())?;
    let mut s = RCSummary {
      ntus: self.unbuffer_val(4) as i32,
      file_nsubtypes: nsubtypes,
      file_version: version as i32,
      ..Default::default()
    };

    // Make sure the file claims to have at least one TU.
    // Otherwise we probably got the placeholder data from an aborted
    //  pass 1.
    if s.ntus < 1 {
      return Err("No TUs found in first pass summary".to_string());
    }
    let mut total: i32 = 0;
    // The frame counts of the stored sub-types, then of the SEF frames.
    for fti in (0..nsubtypes).chain(std::iter::once(FRAME_SUBTYPE_SEF)) {
      let n = self.unbuffer_val(4) as i32;
      if n < 0 {
        return Err("Got negative frame count".to_string());
      }
      total = total
        .checked_add(n)
        .ok_or_else(|| "Frame count too large".to_string())?;

      s.nframes[fti] = n;
    }

    // We can't have more TUs than frames.
    if s.ntus > total {
      return Err("More TUs than frames".to_string());
    }

    s.total = total;

    for exp in s.exp[..nsubtypes].iter_mut() {
      *exp = self.unbuffer_val(1) as u8;
    }
    // Sub-types the file does not track use the exponent of the deepest one
    //  it does.
    let last_exp = s.exp[nsubtypes - 1];
    for exp in s.exp[nsubtypes..].iter_mut() {
      *exp = last_exp;
    }

    for scale_sum in s.scale_sum[..nsubtypes].iter_mut() {
      *scale_sum = self.unbuffer_val(8);
      if *scale_sum < 0 {
        return Err("Got negative scale sum".to_string());
      }
    }
    Ok(s)
  }
}

pub struct RCState {
  // The target bit-rate in bits per second.
  target_bitrate: i32,
  // The number of TUs over which to distribute the reservoir usage.
  // We use TUs because in our leaky bucket model, we only add bits to the
  //  reservoir on TU boundaries.
  reservoir_frame_delay: i32,
  // Whether or not the reservoir_frame_delay was explicitly specified by the
  //  user, or is the default value.
  reservoir_frame_delay_is_set: bool,
  // The maximum quantizer index to allow (for the luma AC coefficients, other
  //  quantizers will still be adjusted to match).
  maybe_ac_qi_max: Option<u8>,
  // The minimum quantizer index to allow (for the luma AC coefficients).
  ac_qi_min: u8,
  // Will we drop frames to meet bitrate requirements?
  drop_frames: bool,
  // Do we respect the maximum reservoir fullness?
  cap_overflow: bool,
  // Can the reservoir go negative?
  cap_underflow: bool,
  // The log of the first-pass base quantizer.
  pass1_log_base_q: i64,
  // Two-pass mode state.
  // PASS_SINGLE => 1-pass encoding.
  // PASS_1 => 1st pass of 2-pass encoding.
  // PASS_2 => 2nd pass of 2-pass encoding.
  // PASS_2_PLUS_1 => 2nd pass of 2-pass encoding, but also emitting pass 1
  //  data again.
  twopass_state: i32,
  // Second-pass rate correction factor by frame subtype: the damped ratio of
  //  the bits coded to the model's estimate at the coded quantizer.
  // SAH: get_rate_correction_factor keys VBR factors by temporal layer, with
  //  key frames apart; the subtype index is that level (I, then P on the base
  //  layer, then B0 and deeper on layers 1 and up).
  pass2_rcf: [f64; FRAME_NSUBTYPES],
  // Target bits earned for displayed frames minus all bits actually coded.
  // Unlike virtual buffer fullness this stream balance is never clipped.
  pass2_balance: i64,
  // Bits from large unexpected undershoots, fed back within a few frames.
  pass2_balance_fast: i64,
  // All bits coded so far in the second pass.
  pass2_actual_bits: i64,
  // Nominal bits of the frames coded since the window reached the end of
  //  the stream, minus the targets they were given. The outstanding error
  //  against those targets is pass2_balance - pass2_drift.
  pass2_drift: i64,
  // Whether a frame has been coded against a per-frame second-pass target.
  pass2_tail: bool,
  // SAH: extend_minq, extend_maxq and extend_minq_fast, the quantizer index
  //  steps that widen the active quality range while the stream drifts.
  pass2_extend_minq: i32,
  pass2_extend_maxq: i32,
  pass2_extend_minq_fast: i32,
  // SAH: rolling_target_bits and rolling_actual_bits.
  pass2_rolling_target_bits: i64,
  pass2_rolling_actual_bits: i64,
  // SAH: is_short_clip
  pass2_short_clip: bool,
  // SAH: rc_factor, the weight on the first-pass model when the section
  //  quantizer of a group is chosen, from the drift so far.
  pass2_rc_factor: f64,
  // SAH: rc->active_best_quality, the last coded base quantizer index at or
  //  above each pyramid level.
  pass2_active_best: [i32; MAX_ARF_LAYERS + 1],
  // SAH: hierarchical_levels, the number of pyramid levels below the base.
  pass2_hierarchical_levels: usize,
  // SAH: max_frame_bandwidth
  max_frame_bandwidth: i64,
  // The whole first-pass record, in coding order, when the second pass has
  //  no finite buffer.
  pass2_stats: Vec<RCFrameMetrics>,
  // The index in pass2_stats of the frame being coded.
  pass2_stats_pos: usize,
  // The group allocation over pass2_stats.
  pass2_gop: Option<Box<Pass2Gop>>,
  // libaom: RATE_CONTROL::base_frame_target of the frame being coded, from
  //  its group's allocation.
  pass2_frame_base: Option<i64>,
  // The libaom two-pass rate control, which drives a second pass that reads
  //  a version 3 stats file.
  pass2_aom: Option<Box<aom::AomPass2>>,
  frame_width: i32,
  frame_height: i32,
  max_key_frame_interval: i32,
  // The log of the number of pixels in a frame in Q57 format.
  log_npixels: i64,
  // The target average bits per Temporal Unit (input frame).
  bits_per_tu: i64,
  // The current bit reservoir fullness (bits available to be used).
  reservoir_fullness: i64,
  // The target buffer fullness.
  // This is where we'd like to be by the last keyframe that appears in the
  //  next reservoir_frame_delay frames.
  reservoir_target: i64,
  // The maximum buffer fullness (total size of the buffer).
  reservoir_max: i64,
  // The log of estimated scale factor for the rate model in Q57 format.
  //
  // TODO: Convert to Q23 or figure out a better way to avoid overflow
  // once 2-pass mode is introduced, if required.
  log_scale: [i64; FRAME_NSUBTYPES],
  // The exponent used in the rate model in Q6 format.
  exp: [u8; FRAME_NSUBTYPES],
  // The log of an estimated scale factor used to obtain the real framerate,
  //  for VFR sources or, e.g., 12 fps content doubled to 24 fps, etc.
  // TODO vfr: log_vfr_scale: i64,
  // Second-order lowpass filters to track scale and VFR.
  scalefilter: [IIRBessel2; FRAME_NSUBTYPES],
  // TODO vfr: vfrfilter: IIRBessel2,
  // The number of frames of each type we have seen, for filter adaptation
  //  purposes.
  // These are only 32 bits to guarantee that we can sum the scales over the
  //  whole file without overflow in a 64-bit int.
  // That limits us to 2.268 years at 60 fps (minus 33% with re-ordering).
  nframes: [i32; FRAME_NSUBTYPES + 1],
  inter_delay: [i32; FRAME_NSUBTYPES - 1],
  inter_delay_target: i32,
  // The total accumulated estimation bias.
  rate_bias: i64,
  // The number of (non-Show Existing Frame) frames that have been encoded.
  nencoded_frames: i64,
  // The number of Show Existing Frames that have been emitted.
  nsef_frames: i64,
  // Buffer for current frame metrics in pass 1.
  pass1_buffer: [u8; TWOPASS_BUF_SZ],
  // Whether or not the user has retrieved the pass 1 data for the last frame.
  // For PASS_1 or PASS_2_PLUS_1 encoding, this is set to false after each
  //  frame is encoded, and must be set to true by calling twopass_out() before
  //  the next frame can be encoded.
  pub pass1_data_retrieved: bool,
  // Marks whether or not the user has retrieved the summary data at the end of
  //  the encode.
  pass1_summary_retrieved: bool,
  // Whether or not the user has provided enough data to encode in the second
  //  pass.
  // For PASS_2 or PASS_2_PLUS_1 encoding, this is set to false after each
  //  frame, and must be set to true by calling twopass_in() before the next
  //  frame can be encoded.
  pass2_data_ready: bool,
  // TODO: Add a way to force the next frame to be a keyframe in 2-pass mode.
  // Right now we are relying on keyframe detection to detect the same
  //  keyframes.
  // The metrics for the previous frame.
  prev_metrics: RCFrameMetrics,
  // The first-pass statistics of the source frame being coded, to be written
  //  with its pass 1 metrics.
  pass1_fp: Option<FirstPassStats>,
  // The metrics for the current frame.
  cur_metrics: RCFrameMetrics,
  // The buffered metrics for future frames.
  frame_metrics: Vec<RCFrameMetrics>,
  // The total number of frames still in use in the circular metric buffer.
  nframe_metrics: usize,
  // The index of the current frame in the circular metric buffer.
  frame_metrics_head: usize,
  // Data deserialization
  des: RCDeserialize,
  // The quantizer offset of each frame sub-type, Q57.
  dqp: [i64; FRAME_NSUBTYPES],
  // The number of frame sub-types written to the 2-pass stats.
  // This selects the stats file version.
  twopass_nsubtypes: usize,
  // The TU count encoded so far.
  ntus: i32,
  // The TU count for the whole file.
  ntus_total: i32,
  // The remaining TU count.
  ntus_left: i32,
  // The frame count of each frame subtype in the whole file.
  nframes_total: [i32; FRAME_NSUBTYPES + 1],
  // The sum of those counts.
  nframes_total_total: i32,
  // The number of frames of each subtype yet to be processed.
  nframes_left: [i32; FRAME_NSUBTYPES + 1],
  // The sum of the scale values for each frame subtype.
  scale_sum: [i64; FRAME_NSUBTYPES],
  // The number of TUs represented by the current scale sums.
  scale_window_ntus: i32,
  // The frame count of each frame subtype in the current scale window.
  scale_window_nframes: [i32; FRAME_NSUBTYPES + 1],
  // The sum of the scale values for each frame subtype in the current window.
  scale_window_sum: [i64; FRAME_NSUBTYPES],
}

// TODO: Separate qi values for each color plane.
pub struct QuantizerParameters {
  // The full-precision, unmodulated log quantizer upon which our modulated
  //  quantizer indices are based.
  // This is only used to limit sudden quality changes from frame to frame, and
  //  as such is not adjusted when we encounter buffer overrun or underrun.
  pub log_base_q: i64,
  // The full-precision log quantizer modulated by the current frame type upon
  //  which our quantizer indices are based (including any adjustments to
  //  prevent buffer overrun or underrun).
  // This is used when estimating the scale parameter once we know the actual
  //  bit usage of a frame.
  pub log_target_q: i64,
  pub dc_qi: [u8; 3],
  pub ac_qi: [u8; 3],
  pub lambda: f64,
  pub dist_scale: [f64; 3],
  // The second-pass frame target this quantizer was chosen for, when the
  //  remaining stream error is corrected per frame.
  pub(crate) pass2_target: Option<Pass2Target>,
  // The log of the model's estimate of this frame's bits at its quantizer,
  //  before the rate correction factor, in the second pass.
  pub(crate) pass2_log_estimate: Option<i64>,
  // What the recode loop needs, for a frame coded against a second-pass
  //  target.
  pub(crate) pass2_recode: Option<Pass2Recode>,
}

/// A second-pass frame target and the parts it was built from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pass2Target {
  // This frame's share of the nominal budget of the remaining frames.
  pub base: i64,
  // The base plus the bounded correction for the outstanding error.
  pub target: i64,
  // The part of the correction taken from the fast undershoot pool.
  pub fast_extra: i64,
}

// SAH: VBR_PCT_ADJUSTMENT_LIMIT
const VBR_PCT_ADJUSTMENT_LIMIT: i64 = 50;
// SAH: HIGH_UNDERSHOOT_RATIO
const HIGH_UNDERSHOOT_RATIO: i64 = 2;
// SAH: MIN_BPB_FACTOR
const MIN_BPB_FACTOR: f64 = 0.005;
// SAH: MAX_BPB_FACTOR
const MAX_BPB_FACTOR: f64 = 50.0;
// SAH: FRAME_OVERHEAD_BITS
const FRAME_OVERHEAD_BITS: i64 = 200;

// SAH: av1_rc_update_rate_correction_factors
// Moves a rate correction factor toward the ratio of the bits a frame coded
//  to the bits the model, scaled by that factor, expected at its quantizer.
//  The step is damped by how far off the estimate was, in whole percent.
fn update_rate_correction_factor(
  rate_correction_factor: f64, estimated_bits: i64, bits: i64,
) -> f64 {
  // SAH: av1_estimate_bits_at_q
  let projected = ((estimated_bits as f64 * rate_correction_factor) as i64)
    .max(FRAME_OVERHEAD_BITS);
  let mut correction_factor: i64 = 100;
  if projected > FRAME_OVERHEAD_BITS {
    correction_factor = 100 * bits / projected;
  }
  correction_factor = correction_factor.max(25);
  let adjustment_limit =
    0.25 + 0.5 * (0.01 * correction_factor as f64).log10().abs().min(1.0);
  let mut rate_correction_factor = rate_correction_factor;
  if correction_factor > 101 {
    correction_factor =
      (100.0 + (correction_factor - 100) as f64 * adjustment_limit) as i64;
    rate_correction_factor =
      (rate_correction_factor * correction_factor as f64 / 100.0)
        .min(MAX_BPB_FACTOR);
  } else if correction_factor < 99 {
    let mut tmp_corr_fac = 100.0 / correction_factor as f64;
    tmp_corr_fac = 1.0 + (tmp_corr_fac - 1.0) * adjustment_limit;
    tmp_corr_fac = 1.0 / tmp_corr_fac;
    correction_factor = (100.0 * tmp_corr_fac) as i64;
    rate_correction_factor =
      (rate_correction_factor * correction_factor as f64 / 100.0)
        .max(MIN_BPB_FACTOR);
  }
  rate_correction_factor.clamp(MIN_BPB_FACTOR, MAX_BPB_FACTOR)
}

// The binary log of a rate correction factor in Q57, so it multiplies the
//  model's bits the way the references multiply av1_estimate_bits_at_q.
fn log_rate_correction_factor(rate_correction_factor: f64) -> i64 {
  (rate_correction_factor.log2() * (1u64 << 57) as f64) as i64
}

// SAH: vbr_rate_correction
// Moves this frame's target toward clearing the outstanding error
//  `off_target` (positive when bits are left to spend), spread over at most
//  the next 16 frames and capped at half the frame's own target, then adds
//  the fast undershoot pool for frames that are not key, golden or ARF.
fn vbr_rate_correction(
  base: i64, off_target: i64, frames_left: i32, off_target_fast: i64,
  avg_frame_bandwidth: i64, kf_gf_arf: bool,
) -> Pass2Target {
  let mut target = base;
  let frame_window = i64::from(frames_left.min(16));
  if frame_window > 0 {
    let max_delta = (off_target / frame_window)
      .saturating_abs()
      .min(target * VBR_PCT_ADJUSTMENT_LIMIT / 100);
    target += if off_target >= 0 { max_delta } else { -max_delta };
  }
  let mut fast_extra = 0;
  if !kf_gf_arf && off_target_fast != 0 {
    let one_frame_bits = avg_frame_bandwidth.max(target);
    fast_extra = off_target_fast
      .min(one_frame_bits)
      .min((one_frame_bits / 8).max(off_target_fast / 8));
    target += fast_extra;
  }
  Pass2Target { base, target, fast_extra }
}

// SAH: svt_av1_twopass_postencode_update
// The percentage error of the outstanding balance against the bits coded so
//  far.
fn rate_error_estimate(off_target: i64, total_actual_bits: i64) -> i64 {
  if total_actual_bits != 0 {
    (off_target.saturating_mul(100) / total_actual_bits).clamp(-100, 100)
  } else {
    0
  }
}

// SAH: svt_av1_twopass_postencode_update
// Feeds a large unexpected undershoot of a frame that is not key, golden or
//  ARF back quickly through the fast pool, bounded by four frames' bits.
fn fast_undershoot_pool(
  off_target_fast: i64, base: i64, projected: i64, rate_error_estimate: i64,
  avg_frame_bandwidth: i64,
) -> i64 {
  let fast_extra_thresh = base / HIGH_UNDERSHOOT_RATIO;
  if projected < fast_extra_thresh && rate_error_estimate > 0 {
    (off_target_fast + fast_extra_thresh - projected)
      .min(4 * avg_frame_bandwidth)
  } else {
    off_target_fast
  }
}

// SAH: recode_tolerance
const RECODE_TOLERANCE: i64 = 25;
// SAH: MINQ_ADJ_LIMIT
const MINQ_ADJ_LIMIT: i32 = 48;
// SAH: MAX_MB_RATE
const MAX_MB_RATE: i64 = 250;
// SAH: MAXRATE_1080P
const MAXRATE_1080P: i64 = 2_025_000;
// SAH: vbrmax_section, the default of vbr_max_section_pct
const VBR_MAX_SECTION_PCT: i64 = 2000;
// SAH: under_shoot_pct, the VBR default
const UNDER_SHOOT_PCT: i64 = 50;
// SAH: over_shoot_pct, the default
const OVER_SHOOT_PCT: i64 = 25;
// SAH: is_short_clip, set when the first pass counted fewer frames than this
const SHORT_CLIP_FRAMES: i32 = 200;
// SAH: RC_FACTOR_MIN
const RC_FACTOR_MIN: f64 = 0.75;
// SAH: RC_FACTOR_MAX
const RC_FACTOR_MAX: f64 = 2.0;
// SAH: MAX_ARF_LAYERS
const MAX_ARF_LAYERS: usize = 6;
// SAH: svt_av1_non_base_qindex_weight_ref
const NON_BASE_QINDEX_WEIGHT_REF: [i32; 6] = [100, 100, 100, 100, 100, 100];
// SAH: svt_av1_non_base_qindex_weight_wq
const NON_BASE_QINDEX_WEIGHT_WQ: [i32; 6] = [100, 100, 300, 100, 100, 100];

// SAH: calculate_active_worst_quality
// The weight that corrects the first-pass model of a group for the drift so
//  far: the outstanding error in percent of one second's bits moves it, by
//  less on undershoot than on overshoot.
fn group_rc_factor(off_target: i64, target_bitrate: i64) -> f64 {
  if target_bitrate <= 0 {
    return 1.0;
  }
  let rate_error =
    (off_target.saturating_mul(100) / target_bitrate).clamp(-100, 100) as f64;
  if rate_error > 0.0 {
    ((100.0 - rate_error) / 100.0).max(RC_FACTOR_MIN)
  } else {
    ((100.0 - rate_error) / 100.0).min(RC_FACTOR_MAX)
  }
}

// SAH: av1_rc_update_framerate
// The largest size a frame may have before it is recoded whatever its type.
fn max_frame_bandwidth(
  frame_width: i32, frame_height: i32, avg_frame_bandwidth: i64,
) -> i64 {
  let mbs =
    i64::from((frame_width + 15) / 16) * i64::from((frame_height + 15) / 16);
  (mbs * MAX_MB_RATE)
    .max(MAXRATE_1080P)
    .max(avg_frame_bandwidth.saturating_mul(VBR_MAX_SECTION_PCT) / 100)
}

// libaom: frame_max_bits
fn frame_max_bits(avg_frame_bandwidth: i64, max_frame_bandwidth: i64) -> i64 {
  (avg_frame_bandwidth.saturating_mul(VBR_MAX_SECTION_PCT) / 100)
    .clamp(0, max_frame_bandwidth)
}

// libaom: NORMAL_BOOST
const NORMAL_BOOST: f64 = 100.0;
// libaom: BOOST_FACTOR
const BOOST_FACTOR: f64 = 12.5;
// libaom: GF_MAX_BOOST
const GF_MAX_BOOST: f64 = 90.0;
// libaom: GF_MIN_BOOST
const GF_MIN_BOOST: i32 = 50;
// libaom: MIN_DECAY_FACTOR
const MIN_DECAY_FACTOR: f64 = 0.01;
// libaom: KF_MAX_FRAME_BOOST, the VBR kf_max_boost of get_kf_boost_score
const KF_MAX_FRAME_BOOST: f64 = 128.0;
// libaom: MIN_KF_BOOST
const MIN_KF_BOOST: i32 = 600;
// libaom: MIN_STATIC_KF_BOOST
const MIN_STATIC_KF_BOOST: i32 = 5400;
// libaom: STATIC_KF_GROUP_FLOAT_THRESH
const STATIC_KF_GROUP_FLOAT_THRESH: f64 = 0.99;
// libaom: vbrbias, the default of bias_pct
const VBR_BIAS: f64 = 50.0;
// libaom: vbrmin_section, the default of minsection_pct
const VBR_MIN_SECTION_PCT: f64 = 0.0;
// libaom: layer_fraction in allocate_gf_group_bits
const LAYER_FRACTION: [f64; MAX_ARF_LAYERS + 1] =
  [1.0, 0.70, 0.55, 0.60, 0.60, 1.0, 1.0];

// libaom: DOUBLE_DIVIDE_CHECK
fn double_divide_check(x: f64) -> f64 {
  if x < 0.0 {
    x - 0.000001
  } else {
    x + 0.000001
  }
}

/// The fields of a first-pass frame record that the references' group
///  allocation reads, for one displayed frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FirstPassFrame {
  // libaom: FIRSTPASS_STATS::intra_error
  intra_error: f64,
  // libaom: FIRSTPASS_STATS::coded_error
  coded_error: f64,
  // libaom: FIRSTPASS_STATS::sr_coded_error
  sr_coded_error: f64,
  // libaom: FIRSTPASS_STATS::pcnt_inter - FIRSTPASS_STATS::pcnt_motion
  zero_motion_pct: f64,
  // libaom: get_zero_motion_factor
  zero_motion_factor: f64,
  // libaom: get_prediction_decay_rate
  decay_rate: f64,
  // libaom: GF_GROUP_STATS::this_frame_mv_in_out
  mv_in_out: f64,
}

// libaom: av1_convert_qindex_to_q
fn convert_qindex_to_q(qindex: i32, bit_depth: usize) -> f64 {
  f64::from(ac_q(qindex.clamp(0, 255) as u8, 0, bit_depth).get())
    / f64::from(4 << (bit_depth - 8))
}

// libaom: calculate_modified_err_new, with an active area of 1
fn calculate_modified_err(
  av_err: f64, coded_error: f64, modified_error_min: f64,
  modified_error_max: f64,
) -> f64 {
  let modified_error = av_err
    * (coded_error / double_divide_check(av_err)).powf(VBR_BIAS / 100.0);
  modified_error.clamp(modified_error_min, modified_error_max)
}

// libaom: calc_frame_boost, with an active area of 1
fn calc_frame_boost(
  frame: &FirstPassFrame, lq: f64, max_boost: f64, scale_max_boost: bool,
) -> f64 {
  let boost_q_correction = (0.5 + lq * 0.015).min(1.5);
  let mut max_boost = max_boost;
  let mut frame_boost =
    frame.intra_error / double_divide_check(frame.coded_error);
  frame_boost *= BOOST_FACTOR * boost_q_correction;
  if frame.mv_in_out > 0.0 {
    frame_boost += frame_boost * (frame.mv_in_out * 2.0);
    if scale_max_boost {
      max_boost += max_boost * (frame.mv_in_out * 2.0);
    }
  } else {
    frame_boost += frame_boost * (frame.mv_in_out / 2.0);
  }
  frame_boost.min(max_boost * boost_q_correction)
}

// libaom: av1_calc_arf_boost, with no flash frames and no projection
// `forward` starts at the ARF; `backward` ends with the frame before it and
//  is read from its end. Either may be shorter than the frame counts when
//  the stats end.
fn calc_arf_boost(
  forward: &[FirstPassFrame], backward: &[FirstPassFrame], f_frames: i32,
  b_frames: i32, lq: f64,
) -> i32 {
  let mut boost_score = NORMAL_BOOST;
  let mut decay_accumulator = 1.0f64;
  for frame in forward.iter().take(f_frames.max(0) as usize) {
    decay_accumulator =
      (decay_accumulator * frame.decay_rate).max(MIN_DECAY_FACTOR);
    boost_score +=
      decay_accumulator * calc_frame_boost(frame, lq, GF_MAX_BOOST, true);
  }
  let mut arf_boost = boost_score as i32;
  boost_score = 0.0;
  decay_accumulator = 1.0;
  for frame in backward.iter().rev().take(b_frames.max(0) as usize) {
    decay_accumulator =
      (decay_accumulator * frame.decay_rate).max(MIN_DECAY_FACTOR);
    boost_score +=
      decay_accumulator * calc_frame_boost(frame, lq, GF_MAX_BOOST, true);
  }
  arf_boost += boost_score as i32;
  arf_boost.max((b_frames + f_frames) * GF_MIN_BOOST)
}

// libaom: calc_kf_frame_boost, with an active area of 1
fn calc_kf_frame_boost(
  frame: &FirstPassFrame, lq: f64, sr_accumulator: &mut f64, max_boost: f64,
) -> f64 {
  let boost_q_correction = (0.5 + lq * 0.015).min(2.0);
  let mut frame_boost = frame.intra_error
    / double_divide_check(frame.coded_error + *sr_accumulator);
  *sr_accumulator += frame.sr_coded_error - frame.coded_error;
  *sr_accumulator = sr_accumulator.max(0.0);
  frame_boost = (frame_boost + 40.0) * boost_q_correction;
  frame_boost.min(max_boost * boost_q_correction)
}

// libaom: get_kf_boost_score and the boost clamps of find_next_key_frame
// `frames` are the frames of the key frame group after the key frame.
fn kf_boost(
  frames: &[FirstPassFrame], kf_raw_err: f64, lq: f64, max_gf_interval: i32,
  frames_to_key: i32,
) -> i32 {
  let mut boost_score = 0.0;
  let mut zero_motion_accumulator = 1.0f64;
  let mut sr_accumulator = 0.0;
  for (i, frame) in
    frames.iter().take((frames_to_key - 1).max(0) as usize).enumerate()
  {
    if i > 0 {
      zero_motion_accumulator =
        zero_motion_accumulator.min(frame.zero_motion_factor);
    } else {
      zero_motion_accumulator = frame.zero_motion_pct;
    }
    if sr_accumulator < kf_raw_err * 1.50 && i as i32 <= max_gf_interval * 2 {
      let zm_factor = 0.75 + zero_motion_accumulator / 2.0;
      if i < 2 {
        sr_accumulator = 0.0;
      }
      boost_score += calc_kf_frame_boost(
        frame,
        lq,
        &mut sr_accumulator,
        KF_MAX_FRAME_BOOST,
      ) * zm_factor;
    }
  }
  let mut kf_boost = boost_score as i32;
  if zero_motion_accumulator > STATIC_KF_GROUP_FLOAT_THRESH
    && frames_to_key > 8
  {
    kf_boost = kf_boost.max(MIN_STATIC_KF_BOOST);
  } else {
    kf_boost = kf_boost.max(frames_to_key * 3).max(MIN_KF_BOOST);
  }
  kf_boost
}

// libaom: calculate_boost_bits
fn calculate_boost_bits(
  frame_count: i32, boost: i32, total_group_bits: i64,
) -> i64 {
  let mut boost = boost;
  if boost == 0 || total_group_bits <= 0 {
    return 0;
  }
  if frame_count <= 0 {
    return total_group_bits.min(i64::from(i32::MAX));
  }
  let mut allocation_chunks = frame_count * 100 + boost;
  if boost > 1023 {
    let divisor = boost >> 10;
    boost /= divisor;
    allocation_chunks /= divisor;
  }
  (i64::from(boost) * total_group_bits / i64::from(allocation_chunks))
    .clamp(0, i64::from(i32::MAX))
}

// libaom: calculate_total_gf_group_bits
fn calculate_total_gf_group_bits(
  kf_group_bits: i64, kf_group_error_left: f64, gf_group_err: f64,
  max_bits: i64, baseline_gf_interval: i32,
) -> i64 {
  let mut total_group_bits = if kf_group_bits > 0 && kf_group_error_left > 0.0
  {
    (kf_group_bits as f64 * (gf_group_err / kf_group_error_left)) as i64
  } else {
    0
  };
  total_group_bits = total_group_bits.clamp(0, kf_group_bits.max(0));
  total_group_bits
    .min(max_bits.saturating_mul(i64::from(baseline_gf_interval)))
}

// libaom: allocate_gf_group_bits
// `depths` gives, for each frame of the group in coding order, its pyramid
//  layer depth (the ARF on 1), or None for a show-existing frame. Returns
//  each frame's bits.
fn allocate_gf_group_bits(
  gf_group_bits: i64, gf_arf_bits: i64, num_frames: i32,
  depths: &[Option<usize>], use_arf: bool,
) -> Vec<i64> {
  let mut total_group_bits = gf_group_bits;
  let mut gf_arf_bits = gf_arf_bits;
  if use_arf {
    total_group_bits -= gf_arf_bits;
  }
  let base_frame_bits = (total_group_bits / i64::from(num_frames.max(1)))
    .clamp(0, i64::from(i32::MAX));
  let max_layer_depth =
    depths.iter().flatten().copied().max().unwrap_or(0).min(MAX_ARF_LAYERS);
  let is_arf = |depth: usize| use_arf && depth < max_layer_depth;
  let mut layer_frames = [0i64; MAX_ARF_LAYERS + 1];
  for &depth in depths.iter().flatten() {
    if is_arf(depth) {
      layer_frames[depth] += 1;
    }
  }
  let max_arf_layer = max_layer_depth.saturating_sub(1);
  let mut layer_extra_bits = [0i64; MAX_ARF_LAYERS + 1];
  for i in 1..=max_arf_layer {
    let fraction = if i == max_arf_layer { 1.0 } else { LAYER_FRACTION[i] };
    layer_extra_bits[i] =
      ((gf_arf_bits as f64 * fraction) / layer_frames[i].max(1) as f64) as i64;
    gf_arf_bits -= (gf_arf_bits as f64 * fraction) as i64;
  }
  depths
    .iter()
    .map(|depth| match *depth {
      Some(depth) if is_arf(depth) => {
        base_frame_bits.saturating_add(layer_extra_bits[depth])
      }
      Some(_) => base_frame_bits,
      None => 0,
    })
    .collect()
}

// The display position of each frame of a first-pass record, in coding
//  order: a shown frame is displayed when coded, a hidden frame by the next
//  show-existing frame that is not claimed by a frame hidden after it.
fn display_order(stats: &[RCFrameMetrics]) -> Vec<usize> {
  let mut disp = vec![0; stats.len()];
  let mut hidden = Vec::new();
  let mut tu = 0usize;
  for (pos, m) in stats.iter().enumerate() {
    if m.fti == FRAME_SUBTYPE_SEF {
      if let Some(h) = hidden.pop() {
        disp[h] = tu;
      }
      disp[pos] = tu;
      tu += 1;
    } else if m.show_frame {
      disp[pos] = tu;
      tu += 1;
    } else {
      hidden.push(pos);
    }
  }
  for h in hidden {
    disp[h] = tu.saturating_sub(1);
  }
  disp
}

/// The group allocation state of a second pass that holds the whole
///  first-pass record.
// libaom: TWO_PASS and GF_GROUP::bit_allocation
#[derive(Clone, Debug, Default)]
struct Pass2Gop {
  // The display position of each frame of the record, in coding order.
  disp: Vec<usize>,
  // The first-pass frame displayed at each position.
  frames: Vec<FirstPassFrame>,
  // libaom: calculate_modified_err of each displayed frame
  modified_err: Vec<f64>,
  // libaom: TWO_PASS::modified_error_left
  modified_error_left: f64,
  // libaom: TWO_PASS::kf_group_bits
  kf_group_bits: i64,
  // libaom: TWO_PASS::kf_group_error_left
  kf_group_error_left: f64,
  // The display positions of the current key frame and of the next one.
  kf_disp: usize,
  next_kf_disp: usize,
  // The display position of the last ARF of the key frame group, if any.
  last_arf_disp: Option<usize>,
  // libaom: PRIMARY_RATE_CONTROL::avg_frame_qindex[INTER_FRAME]
  avg_inter_qindex: i32,
  // libaom: GF_GROUP::bit_allocation, for each frame of the record in
  //  coding order.
  alloc: Vec<Option<i64>>,
}

// SAH: av1_rc_compute_frame_size_bounds
// The coded sizes below and above which a frame counts as missing its
//  target, with the zero upper limit that recode_loop_update_q lifts to 1.
fn frame_size_bounds(
  frame_target: i64, max_frame_bandwidth: i64,
) -> (i64, i64) {
  let tolerance = (RECODE_TOLERANCE * frame_target / 100).max(100);
  let under = (frame_target - tolerance).max(0);
  let over = (frame_target + tolerance).min(max_frame_bandwidth);
  (under, if over == 0 { 1 } else { over })
}

// SAH: recode_loop_test
// Whether a frame should be coded again, at the ALLOW_RECODE_KFARFGF level
//  SAH selects for VBR at preset 2: key, golden and ARF frames recode when
//  outside their size bounds, any other frame only when it reaches the
//  maximum frame size.
fn recode_loop_test(
  projected: i64, high_limit: i64, low_limit: i64, q: i32, maxq: i32,
  minq: i32, kf_gf_arf: bool, max_frame_bandwidth: i64,
) -> bool {
  if projected >= max_frame_bandwidth || kf_gf_arf {
    (projected > high_limit && q < maxq) || (projected < low_limit && q > minq)
  } else {
    false
  }
}

/// The per-frame state of the second-pass recode loop.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RecodeLoop {
  q_low: i32,
  q_high: i32,
  undershoot_seen: bool,
  overshoot_seen: bool,
  loop_count: i32,
}

/// What a second-pass frame needs to pick a new quantizer in its recode
///  loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Pass2Recode {
  log_cur_scale: i64,
  log_isqrt_mean_scale: i64,
  bit_depth: usize,
  chroma_sampling: ChromaSampling,
  // SAH: rc->active_worst_quality, the section quantizer before the extension.
  active_worst: i32,
  // SAH: top_index, the active worst quality.
  top_index: i32,
  // SAH: bottom_index, the active best quality.
  bottom_index: i32,
}

const Q57_SQUARE_EXP_SCALE: f64 =
  (2.0 * ::std::f64::consts::LN_2) / ((1i64 << 57) as f64);

// Daala style log-offset for chroma quantizers
// TODO: Optimal offsets for more configurations than just BT.709
fn chroma_offset(
  log_target_q: i64, chroma_sampling: ChromaSampling,
) -> (i64, i64) {
  let x = log_target_q.max(0);
  // Gradient optimized for CIEDE2000+PSNR on subset3
  let y = match chroma_sampling {
    ChromaSampling::Cs400 => 0,
    ChromaSampling::Cs420 => (x >> 2) + (x >> 6), // 0.266
    ChromaSampling::Cs422 => (x >> 3) + (x >> 4) - (x >> 7), // 0.180
    ChromaSampling::Cs444 => (x >> 4) + (x >> 5) + (x >> 8), // 0.098
  };
  // blog64(7) - blog64(4); blog64(5) - blog64(4)
  (0x19D_5D9F_D501_0B37 - y, 0xA4_D3C2_5E68_DC58 - y)
}

impl QuantizerParameters {
  fn new_from_log_q(
    log_base_q: i64, log_target_q: i64, bit_depth: usize,
    chroma_sampling: ChromaSampling, is_intra: bool,
    log_isqrt_mean_scale: i64,
  ) -> QuantizerParameters {
    let scale = log_isqrt_mean_scale + q57(QSCALE + bit_depth as i32 - 8);

    let mut log_q_y = log_target_q;
    if !is_intra && bit_depth == 8 {
      log_q_y = log_target_q
        + (log_target_q >> 32) * Q_MODEL_MUL[chroma_sampling as usize]
        + Q_MODEL_ADD[chroma_sampling as usize];
    }

    let quantizer = bexp64(log_q_y + scale);
    let (offset_u, offset_v) =
      chroma_offset(log_q_y + log_isqrt_mean_scale, chroma_sampling);
    let mono = chroma_sampling == ChromaSampling::Cs400;
    let log_q_u = log_q_y + offset_u;
    let log_q_v = log_q_y + offset_v;
    let quantizer_u = bexp64(log_q_u + scale);
    let quantizer_v = bexp64(log_q_v + scale);
    let lambda = (::std::f64::consts::LN_2 / 6.0)
      * (((log_target_q + log_isqrt_mean_scale) as f64)
        * Q57_SQUARE_EXP_SCALE)
        .exp();

    let scale = |q| bexp64((log_target_q - q) * 2 + q57(16)) as f64 / 65536.;
    let dist_scale = [scale(log_q_y), scale(log_q_u), scale(log_q_v)];

    let base_q_idx = select_ac_qi(quantizer, bit_depth).max(1);

    // delta_q only gets 6 bits + a sign bit, so it can differ by 63 at most.
    let min_qi = base_q_idx.saturating_sub(63).max(1);
    let max_qi = base_q_idx.saturating_add(63);
    let clamp_qi = |qi: u8| qi.clamp(min_qi, max_qi);

    QuantizerParameters {
      log_base_q,
      log_target_q,
      // TODO: Allow lossless mode; i.e. qi == 0.
      dc_qi: [
        clamp_qi(select_dc_qi(quantizer, bit_depth)),
        if mono { 0 } else { clamp_qi(select_dc_qi(quantizer_u, bit_depth)) },
        if mono { 0 } else { clamp_qi(select_dc_qi(quantizer_v, bit_depth)) },
      ],
      ac_qi: [
        base_q_idx,
        if mono { 0 } else { clamp_qi(select_ac_qi(quantizer_u, bit_depth)) },
        if mono { 0 } else { clamp_qi(select_ac_qi(quantizer_v, bit_depth)) },
      ],
      lambda,
      dist_scale,
      pass2_target: None,
      pass2_log_estimate: None,
      pass2_recode: None,
    }
  }

  // The base quantizer index new_from_log_q picks for a log quantizer.
  fn base_qindex(
    log_target_q: i64, bit_depth: usize, chroma_sampling: ChromaSampling,
    is_intra: bool, log_isqrt_mean_scale: i64,
  ) -> u8 {
    let scale = log_isqrt_mean_scale + q57(QSCALE + bit_depth as i32 - 8);
    let mut log_q_y = log_target_q;
    if !is_intra && bit_depth == 8 {
      log_q_y = log_target_q
        + (log_target_q >> 32) * Q_MODEL_MUL[chroma_sampling as usize]
        + Q_MODEL_ADD[chroma_sampling as usize];
    }
    select_ac_qi(bexp64(log_q_y + scale), bit_depth).max(1)
  }
}

impl RCState {
  pub fn new(
    frame_width: i32, frame_height: i32, framerate_num: i64,
    framerate_den: i64, target_bitrate: i32, maybe_ac_qi_max: Option<u8>,
    ac_qi_min: u8, max_key_frame_interval: i32,
    maybe_reservoir_frame_delay: Option<i32>, deep_pyramids: bool,
  ) -> RCState {
    // The default buffer size is set equal to 1.5x the keyframe interval, or 240
    //  frames; whichever is smaller, with a minimum of 12.
    // For user set values, we enforce a minimum of 12.
    // The interval is short enough to allow reaction, but long enough to allow
    //  looking into the next GOP (avoiding the case where the last frames
    //  before an I-frame get starved), in most cases.
    // The 12 frame minimum gives us some chance to distribute bit estimation
    //  errors in the worst case.
    let reservoir_frame_delay = maybe_reservoir_frame_delay
      .unwrap_or_else(|| ((max_key_frame_interval * 3) >> 1).min(240))
      .max(12);
    // TODO: What are the limits on these?
    let npixels = (frame_width as i64) * (frame_height as i64);
    // Insane framerates or frame sizes mean insane bitrates.
    // Let's not get carried away.
    // We also subtract 16 bits from each temporal unit to account for the
    //  temporal delimiter, whose bits are not included in the frame sizes
    //  reported to update_state().
    // TODO: Support constraints imposed by levels.
    let bits_per_tu = clamp(
      (target_bitrate as i64) * framerate_den / framerate_num,
      40,
      0x4000_0000_0000,
    ) - (TEMPORAL_DELIMITER.len() * 8) as i64;
    let reservoir_max = bits_per_tu * (reservoir_frame_delay as i64);
    // Start with a buffer fullness and fullness target of 50%.
    let reservoir_target = (reservoir_max + 1) >> 1;
    // Pick exponents and initial scales for quantizer selection.
    let ibpp = npixels / bits_per_tu;
    // These have been derived by encoding many clips at every quantizer
    // and running a piecewise-linear regression in binary log space.
    let (i_exp, i_log_scale) = if ibpp < 1 {
      (48u8, blog64(36) - q57(QSCALE))
    } else if ibpp < 4 {
      (61u8, blog64(55) - q57(QSCALE))
    } else {
      (77u8, blog64(129) - q57(QSCALE))
    };
    let (p_exp, p_log_scale) = if ibpp < 2 {
      (69u8, blog64(32) - q57(QSCALE))
    } else if ibpp < 139 {
      (104u8, blog64(84) - q57(QSCALE))
    } else {
      (83u8, blog64(19) - q57(QSCALE))
    };
    let (b0_exp, b0_log_scale) = if ibpp < 2 {
      (84u8, blog64(30) - q57(QSCALE))
    } else if ibpp < 92 {
      (120u8, blog64(68) - q57(QSCALE))
    } else {
      (68u8, blog64(4) - q57(QSCALE))
    };
    let (b1_exp, b1_log_scale) = if ibpp < 2 {
      (87u8, blog64(27) - q57(QSCALE))
    } else if ibpp < 126 {
      (139u8, blog64(84) - q57(QSCALE))
    } else {
      (61u8, blog64(1) - q57(QSCALE))
    };

    // Each sub-type starts from the model of the default sub-type whose
    //  frames are as far from their nearest reference: P for 4 frames or
    //  more, B0 for 2 and B1 for 1.
    // The default pyramid uses I, P, B0 and B1; in deep groups level l is
    //  2^(5 - l) frames from its nearest reference, so levels 0 to 3 start
    //  from P, level 4 from B0 and level 5 from B1.
    let (i, p, b0, b1) = (
      (i_exp, i_log_scale),
      (p_exp, p_log_scale),
      (b0_exp, b0_log_scale),
      (b1_exp, b1_log_scale),
    );
    let models = if deep_pyramids {
      [i, p, p, p, p, b0, b1]
    } else {
      [i, p, b0, b1, b1, b1, b1]
    };
    let exp = models.map(|m| m.0);
    let log_scale = models.map(|m| m.1);

    // TODO: Add support for "golden" P frames.
    RCState {
      target_bitrate,
      reservoir_frame_delay,
      reservoir_frame_delay_is_set: maybe_reservoir_frame_delay.is_some(),
      maybe_ac_qi_max,
      ac_qi_min,
      drop_frames: false,
      cap_overflow: true,
      cap_underflow: false,
      pass1_log_base_q: 0,
      twopass_state: PASS_SINGLE,
      pass2_rcf: [1.0; FRAME_NSUBTYPES],
      pass2_balance: 0,
      pass2_balance_fast: 0,
      pass2_actual_bits: 0,
      pass2_drift: 0,
      pass2_tail: false,
      pass2_extend_minq: 0,
      pass2_extend_maxq: 0,
      pass2_extend_minq_fast: 0,
      pass2_rolling_target_bits: bits_per_tu,
      pass2_rolling_actual_bits: bits_per_tu,
      pass2_short_clip: false,
      pass2_rc_factor: 1.0,
      pass2_active_best: [0; MAX_ARF_LAYERS + 1],
      // The default pyramid codes P, B0 and B1; deep groups P and B0 to B4.
      pass2_hierarchical_levels: if deep_pyramids { 5 } else { 2 },
      max_frame_bandwidth: max_frame_bandwidth(
        frame_width,
        frame_height,
        bits_per_tu,
      ),
      pass2_stats: Vec::new(),
      pass2_stats_pos: 0,
      pass2_gop: None,
      pass2_frame_base: None,
      pass2_aom: None,
      frame_width,
      frame_height,
      max_key_frame_interval,
      log_npixels: blog64(npixels),
      bits_per_tu,
      reservoir_fullness: reservoir_target,
      reservoir_target,
      reservoir_max,
      log_scale,
      exp,
      scalefilter: std::array::from_fn(|fti| {
        let delay =
          if fti == FRAME_SUBTYPE_I { 4 } else { INTER_DELAY_TARGET_MIN };
        IIRBessel2::new(delay, q57_to_q24(log_scale[fti]))
      }),
      // TODO VFR
      nframes: [0; FRAME_NSUBTYPES + 1],
      inter_delay: [INTER_DELAY_TARGET_MIN; FRAME_NSUBTYPES - 1],
      inter_delay_target: reservoir_frame_delay >> 1,
      rate_bias: 0,
      nencoded_frames: 0,
      nsef_frames: 0,
      pass1_buffer: [0; TWOPASS_BUF_SZ],
      pass1_data_retrieved: true,
      pass1_summary_retrieved: false,
      pass2_data_ready: false,
      prev_metrics: RCFrameMetrics::new(),
      pass1_fp: None,
      cur_metrics: RCFrameMetrics::new(),
      frame_metrics: Vec::new(),
      nframe_metrics: 0,
      frame_metrics_head: 0,
      ntus: 0,
      ntus_total: 0,
      ntus_left: 0,
      nframes_total: [0; FRAME_NSUBTYPES + 1],
      nframes_total_total: 0,
      nframes_left: [0; FRAME_NSUBTYPES + 1],
      scale_sum: [0; FRAME_NSUBTYPES],
      scale_window_ntus: 0,
      scale_window_nframes: [0; FRAME_NSUBTYPES + 1],
      scale_window_sum: [0; FRAME_NSUBTYPES],
      des: RCDeserialize::default(),
      dqp: if deep_pyramids { deep_dqp_q57() } else { *DQP_Q57 },
      // Version 3 files track all sub-types.
      twopass_nsubtypes: FRAME_NSUBTYPES,
    }
  }

  // The size of the 2-pass summary this encoder writes.
  pub(crate) const fn summary_size(&self) -> usize {
    twopass_header_sz(self.twopass_nsubtypes)
  }

  // The 2-pass stats file version this encoder writes.
  const fn twopass_version(&self) -> i32 {
    TWOPASS_VERSION_V3
  }

  // Whether this encoder writes pass 1 data, and so needs the first-pass
  //  statistics of each source frame.
  pub(crate) const fn writes_first_pass(&self) -> bool {
    self.twopass_state == PASS_1 || self.twopass_state == PASS_2_PLUS_1
  }

  // Set the first-pass statistics of the source frame about to be coded.
  pub(crate) fn set_pass1_fp(&mut self, fp: Option<FirstPassStats>) {
    self.pass1_fp = fp;
  }

  pub(crate) fn select_first_pass_qi(
    &self, bit_depth: usize, fti: usize, chroma_sampling: ChromaSampling,
  ) -> QuantizerParameters {
    // Adjust the quantizer for the frame type, result is Q57:
    let log_q = ((self.pass1_log_base_q + (1i64 << 11)) >> 12)
      * (MQP_Q12[fti] as i64)
      + self.dqp[fti];
    QuantizerParameters::new_from_log_q(
      self.pass1_log_base_q,
      log_q,
      bit_depth,
      chroma_sampling,
      fti == 0,
      0,
    )
  }

  // TODO: Separate quantizers for Cb and Cr.
  #[profiling::function]
  pub(crate) fn select_qi<T: Pixel>(
    &self, ctx: &ContextInner<T>, output_frameno: u64, fti: usize,
    maybe_prev_log_base_q: Option<i64>, log_isqrt_mean_scale: i64,
  ) -> QuantizerParameters {
    // Is rate control active?
    if self.target_bitrate <= 0 {
      // Rate control is not active.
      // Derive quantizer directly from frame type.
      let bit_depth = ctx.config.bit_depth;
      let chroma_sampling = ctx.config.chroma_sampling;
      let (log_base_q, log_q) =
        self.calc_flat_quantizer(ctx.config.quantizer as u8, bit_depth, fti);
      QuantizerParameters::new_from_log_q(
        log_base_q,
        log_q,
        bit_depth,
        chroma_sampling,
        fti == 0,
        log_isqrt_mean_scale,
      )
    } else {
      if self.pass2_v3() {
        return self.select_qi_aom(
          ctx,
          output_frameno,
          fti,
          log_isqrt_mean_scale,
        );
      }
      let mut nframes: [i32; FRAME_NSUBTYPES + 1] = [0; FRAME_NSUBTYPES + 1];
      let mut log_scale: [i64; FRAME_NSUBTYPES] = self.log_scale;
      let mut reservoir_tus = self.reservoir_frame_delay.min(self.ntus_left);
      let mut reservoir_frames = 0;
      let terminal = self.is_second_pass() && reservoir_tus == self.ntus_left;
      let mut log_cur_scale = (self.scalefilter[fti].y[0] as i64) << 33;
      match self.twopass_state {
        // First pass of 2-pass mode: use a fixed base quantizer.
        PASS_1 => {
          return self.select_first_pass_qi(
            ctx.config.bit_depth,
            fti,
            ctx.config.chroma_sampling,
          );
        }
        // Second pass of 2-pass mode: we know exactly how much of each frame
        //  type there is in the current buffer window, and have estimates for
        //  the scales.
        PASS_2 | PASS_2_PLUS_1 => {
          let mut scale_window_sum: [i64; FRAME_NSUBTYPES] =
            self.scale_window_sum;
          let mut scale_window_nframes: [i32; FRAME_NSUBTYPES + 1] =
            self.scale_window_nframes;
          // Intentionally exclude Show Existing Frame frames from this.
          for ftj in 0..FRAME_NSUBTYPES {
            reservoir_frames += scale_window_nframes[ftj];
          }
          // Once the window reaches the end of the stream it holds exactly
          //  the remaining frames; no padding past the end is added.
          if !self.frame_metrics.is_empty() && reservoir_tus < self.ntus_left {
            let mut fm_tail = self.frame_metrics_head + self.nframe_metrics;
            if fm_tail >= self.frame_metrics.len() {
              fm_tail -= self.frame_metrics.len();
            }
            let mut fmi = fm_tail;
            loop {
              if fmi == 0 {
                fmi += self.frame_metrics.len();
              }
              fmi -= 1;
              // Stop before we remove the first frame.
              if fmi == self.frame_metrics_head {
                break;
              }
              // If we find a keyframe, remove it and everything past it.
              if self.frame_metrics[fmi].fti == FRAME_SUBTYPE_I {
                while fmi != fm_tail {
                  let m = &self.frame_metrics[fmi];
                  let ftj = m.fti;
                  scale_window_nframes[ftj] -= 1;
                  if ftj < FRAME_NSUBTYPES {
                    scale_window_sum[ftj] -= bexp_q24(m.log_scale_q24);
                    reservoir_frames -= 1;
                  }
                  if m.show_frame {
                    reservoir_tus -= 1;
                  }
                  fmi += 1;
                  if fmi >= self.frame_metrics.len() {
                    fmi = 0;
                  }
                }
                // And stop scanning backwards.
                break;
              }
            }
          }
          nframes = scale_window_nframes;
          // If we're not using the same frame type as in pass 1 (because
          //  someone changed some encoding parameters), remove that scale
          //  estimate.
          // We'll add a replacement for the correct frame type below.
          let current =
            self.pass2_data_ready && output_frameno == ctx.output_frameno;
          if current && self.cur_metrics.fti != fti {
            nframes[self.cur_metrics.fti] -= 1;
            nframes[fti] += 1;
            scale_window_nframes[self.cur_metrics.fti] -= 1;
            if self.cur_metrics.fti != FRAME_SUBTYPE_SEF {
              scale_window_sum[self.cur_metrics.fti] -=
                bexp_q24(self.cur_metrics.log_scale_q24);
            } else {
              reservoir_frames += 1;
            }
          } else if current {
            log_cur_scale = q24_to_q57(self.cur_metrics.log_scale_q24);
          }

          // Blend in the low-pass filtered scale according to how many
          //  frames of each type we need to add compared to the actual sums in
          //  our window.
          for ftj in 0..FRAME_NSUBTYPES {
            let scale = scale_window_sum[ftj]
              + bexp_q24(self.scalefilter[ftj].y[0])
                * (nframes[ftj] - scale_window_nframes[ftj]) as i64;
            log_scale[ftj] = if nframes[ftj] > 0 {
              blog64(scale) - blog64(nframes[ftj] as i64) - q57(24)
            } else {
              -self.log_npixels
            };
          }
          if !current && nframes[fti] > 0 {
            log_cur_scale = log_scale[fti];
          }
        }
        // Single pass.
        _ => {
          // Figure out how to re-distribute bits so that we hit our fullness
          //  target before the last keyframe in our current buffer window
          //  (after the current frame), or the end of the buffer window,
          //  whichever comes first.
          // Count the various types and classes of frames.
          let (guessed_reservoir_frames, guessed_reservoir_tus) =
            ctx.guess_frame_subtypes(&mut nframes, self.reservoir_frame_delay);
          reservoir_frames = guessed_reservoir_frames;
          reservoir_tus = guessed_reservoir_tus;
          // TODO: Scale for VFR.
        }
      }
      // Find a target quantizer that meets our rate target for the
      //  specific mix of frame types we'll have over the next
      //  reservoir_frame frames.
      // We model the rate<->quantizer relationship as
      //  rate = scale*(quantizer**-exp)
      // In this case, we have our desired rate, an exponent selected in
      //  setup, and a scale that's been measured over our frame history,
      //  so we're solving for the quantizer.
      // Exponentiation with arbitrary exponents is expensive, so we work
      //  in the binary log domain (binary exp and log aren't too bad):
      //  rate = exp2(log2(scale) - log2(quantizer)*exp)
      // There's no easy closed form solution, so we bisection searh for it.
      let bit_depth = ctx.config.bit_depth;
      let chroma_sampling = ctx.config.chroma_sampling;
      // TODO: Proper handling of lossless.
      let log_q_min = blog64(ac_q(self.ac_qi_min, 0, bit_depth).get() as i64)
        - q57(QSCALE + bit_depth as i32 - 8);
      // The AC quantizer tables map to values larger than the DC quantizer
      //  tables, so we use that as the upper bound to make sure we can use
      //  the full table if needed.
      let log_q_max = blog64(
        ac_q(self.maybe_ac_qi_max.unwrap_or(255), 0, bit_depth).get() as i64,
      ) - q57(QSCALE + bit_depth as i32 - 8);
      let solve = |rate_total: i64, log_bias: [i64; FRAME_NSUBTYPES]| {
        self.solve_log_base_q(
          rate_total, &nframes, &log_scale, log_bias, log_q_min, log_q_max,
        )
      };
      let nominal = i64::from(reservoir_tus) * self.bits_per_tu;
      let mut pass2_target = None;
      let mut section_q = None;
      let mut log_base_q = if terminal {
        // Every remaining frame is in the window, so the nominal budget
        //  apportioned by the measured first-pass scales gives this frame its
        //  base target; the outstanding error then moves that target by a
        //  bounded amount instead of being spent on whatever frames are left.
        // libaom: av1_twopass_postencode_update charges bits_left with the
        //  frame target, not the coded size, so the error stays out of the
        //  allocation.
        // libaom: av1_twopass_postencode_update charges bits_left with each
        //  frame's target, so the budget left is the nominal bits of the
        //  remaining frames plus what earlier targets left unallocated.
        let nominal = nominal.saturating_add(self.pass2_drift);
        // Each subtype's first-pass model is priced with the rate correction
        //  factor its coded frames taught, so the frames share the bits by
        //  what they cost when coded, as SAH shares them by coded first-pass
        //  sizes.
        let log_rcf =
          self.pass2_rcf.map(|rcf| log_rate_correction_factor(rcf));
        let log_base_q = solve(nominal, log_rcf);
        let log_q = ((log_base_q + (1i64 << 11)) >> 12)
          * (MQP_Q12[fti] as i64)
          + self.dqp[fti];
        // SAH: calculate_active_worst_quality finds the section quantizer
        //  at which the bits the frames left would cost, scaled by the drift
        //  weight of the group, fit the bits left.
        let log_rc_factor = log_rate_correction_factor(self.pass2_rc_factor);
        let log_section_base_q =
          solve(nominal, log_rcf.map(|log_rcf| log_rcf + log_rc_factor));
        // SAH keeps one worst quality for every frame of the group, the one
        //  its least boosted frames are coded at; here that is the index the
        //  section quantizer gives the deepest subtype left.
        section_q = (0..FRAME_NSUBTYPES)
          .filter(|&ftj| nframes[ftj] > 0 || ftj == fti)
          .map(|ftj| {
            let log_q = ((log_section_base_q + (1i64 << 11)) >> 12)
              * (MQP_Q12[ftj] as i64)
              + self.dqp[ftj];
            i32::from(QuantizerParameters::base_qindex(
              log_q,
              bit_depth,
              chroma_sampling,
              ftj == FRAME_SUBTYPE_I,
              log_isqrt_mean_scale,
            ))
          })
          .max();
        // libaom: av1_setup_target_rate takes the frame's share of its
        //  group's allocation; without the whole first-pass record the
        //  model prices the frame instead.
        let base = self.pass2_frame_base.unwrap_or_else(|| {
          bexp64(
            log_cur_scale + log_rcf[fti] + self.log_npixels
              - ((log_q + 32) >> 6) * (self.exp[fti] as i64),
          )
          .max(1)
        });
        let frame = vbr_rate_correction(
          base,
          self.pass2_balance.saturating_sub(self.pass2_drift),
          self.ntus_left,
          self.pass2_balance_fast,
          self.bits_per_tu,
          fti <= FRAME_SUBTYPE_P,
        );
        pass2_target = Some(frame);
        // Pick the quantizer at which this frame's model bits, scaled by its
        //  rate correction factor, meet its target.
        // SAH: av1_rc_regulate_q
        let exp = i128::from(self.exp[fti]);
        if exp > 0 && MQP_Q12[fti] > 0 {
          let log_q_exp = i128::from(log_cur_scale)
            + i128::from(log_rate_correction_factor(self.pass2_rcf[fti]))
            + i128::from(self.log_npixels)
            - i128::from(blog64(frame.target.max(1)));
          let log_q = ((log_q_exp + (exp >> 1)) / exp) << 6;
          // Undo the subtype modulation to get the base quantizer.
          let log_base_q =
            ((log_q - i128::from(self.dqp[fti])) << 12) / MQP_Q12[fti] as i128;
          log_base_q.clamp(i128::from(log_q_min), i128::from(log_q_max)) as i64
        } else {
          log_base_q
        }
      } else {
        // If we've been missing our target, add a penalty term.
        let rate_bias = (self.rate_bias / (self.nencoded_frames + 100))
          * (reservoir_frames as i64);
        // rate_total is the total bits available over the next
        //  reservoir_tus TUs.
        solve(
          self.reservoir_fullness - self.reservoir_target
            + rate_bias
            + nominal,
          [0; FRAME_NSUBTYPES],
        )
      };
      // If this was not one of the initial frames, limit the change in
      //  base quantizer to within [0.8*Q, 1.2*Q] where Q is the previous
      //  frame's base quantizer.
      // The second pass has no such limit: SAH: rc_pick_q_and_bounds bounds
      //  a VBR frame's quantizer by the active best and worst quality of its
      //  section, never by the previous frame's.
      if let Some(prev_log_base_q) = maybe_prev_log_base_q {
        if !self.is_second_pass() {
          log_base_q = clamp(
            log_base_q,
            prev_log_base_q - 0xA4_D3C2_5E68_DC58,
            prev_log_base_q + 0xA4_D3C2_5E68_DC58,
          );
        }
      }
      // Modulate base quantizer by frame type.
      let mut log_q = ((log_base_q + (1i64 << 11)) >> 12)
        * (MQP_Q12[fti] as i64)
        + self.dqp[fti];
      let mut pass2_recode = None;
      if let (Some(section_q), Some(frame)) = (section_q, pass2_target) {
        let mut recode = self.pass2_active_quality(
          fti,
          section_q,
          log_cur_scale,
          log_isqrt_mean_scale,
          bit_depth,
          chroma_sampling,
        );
        // SAH: get_q
        let q = i32::from(QuantizerParameters::base_qindex(
          log_q,
          bit_depth,
          chroma_sampling,
          fti == 0,
          log_isqrt_mean_scale,
        ));
        let mut bounded = q;
        if bounded > recode.top_index
          && frame.target < self.max_frame_bandwidth
        {
          bounded = recode.top_index;
        }
        bounded = bounded.max(recode.bottom_index);
        // SAH: rc_pick_q_and_bounds lifts the worst quality to a frame
        //  targeting the maximum frame size.
        if frame.target >= self.max_frame_bandwidth {
          recode.top_index = recode.top_index.max(bounded);
        }
        if bounded != q {
          log_q = self.log_q_for_qindex(bounded, fti, &recode);
          log_base_q = self.unmodulate(log_q, fti, log_base_q);
        }
        pass2_recode = Some(recode);
      }
      // The above allocation looks only at the total rate we'll accumulate
      //  in the next reservoir_frame_delay frames.
      // However, we could overflow the bit reservoir on the very next
      //  frame.
      // Check for that here if we're not using a soft target.
      if self.cap_overflow {
        // Allow 3% of the buffer for prediction error.
        // This should be plenty, and we don't mind if we go a bit over.
        // We only want to keep these bits from being completely wasted.
        let margin = (self.reservoir_max + 31) >> 5;
        // We want to use at least this many bits next frame.
        let soft_limit = self.reservoir_fullness + self.bits_per_tu
          - (self.reservoir_max - margin);
        if soft_limit > 0 {
          let log_soft_limit = blog64(soft_limit);
          // If we're predicting we won't use that many bits...
          // TODO: When using frame re-ordering, we should include the rate
          //  for all of the frames in the current TU.
          // When there is more than one frame, there will be no direct
          //  solution for the required adjustment, however.
          let log_scale_pixels = log_cur_scale + self.log_npixels;
          let exp = self.exp[fti] as i64;
          let mut log_q_exp = ((log_q + 32) >> 6) * exp;
          if log_scale_pixels - log_q_exp < log_soft_limit {
            // Scale the adjustment based on how far into the margin we are.
            log_q_exp += ((log_scale_pixels - log_soft_limit - log_q_exp)
              >> 32)
              * ((margin.min(soft_limit) << 32) / margin);
            log_q = ((log_q_exp + (exp >> 1)) / exp) << 6;
          }
        }
      }
      // We just checked we don't overflow the reservoir next frame, now
      //  check we don't underflow and bust the budget (when not using a
      //  soft target).
      // The second pass has no such limit: neither SAH nor libaom bounds a
      //  VBR two-pass frame by a buffer, only by its active quality and the
      //  maximum frame size.
      if self.maybe_ac_qi_max.is_none() && !self.is_second_pass() {
        // Compute the maximum number of bits we can use in the next frame.
        // Allow 50% of the rate for a single frame for prediction error.
        // This may not be enough for keyframes or sudden changes in
        //  complexity.
        let log_hard_limit =
          blog64(self.reservoir_fullness + (self.bits_per_tu >> 1));
        // If we're predicting we'll use more than this...
        // TODO: When using frame re-ordering, we should include the rate
        //  for all of the frames in the current TU.
        // When there is more than one frame, there will be no direct
        //  solution for the required adjustment, however.
        let log_scale_pixels = log_cur_scale + self.log_npixels;
        let exp = self.exp[fti] as i64;
        let mut log_q_exp = ((log_q + 32) >> 6) * exp;
        if log_scale_pixels - log_q_exp > log_hard_limit {
          // Force the target to hit our limit exactly.
          log_q_exp = log_scale_pixels - log_hard_limit;
          log_q = ((log_q_exp + (exp >> 1)) / exp) << 6;
          // If that target is unreasonable, oh well; we'll have to drop.
        }
      }

      if let Some(qi_max) = self.maybe_ac_qi_max {
        let (max_log_base_q, max_log_q) =
          self.calc_flat_quantizer(qi_max, ctx.config.bit_depth, fti);
        log_base_q = cmp::min(log_base_q, max_log_base_q);
        log_q = cmp::min(log_q, max_log_q);
      }
      if self.ac_qi_min > 0 {
        let (min_log_base_q, min_log_q) =
          self.calc_flat_quantizer(self.ac_qi_min, ctx.config.bit_depth, fti);
        log_base_q = cmp::max(log_base_q, min_log_base_q);
        log_q = cmp::max(log_q, min_log_q);
      }
      let mut qps = QuantizerParameters::new_from_log_q(
        log_base_q,
        log_q,
        bit_depth,
        chroma_sampling,
        fti == 0,
        log_isqrt_mean_scale,
      );
      qps.pass2_target = pass2_target;
      qps.pass2_recode = pass2_recode;
      if self.is_second_pass() && fti < FRAME_NSUBTYPES {
        qps.pass2_log_estimate =
          Some(self.log_estimate(fti, log_cur_scale, qps.log_target_q));
      }
      qps
    }
  }

  // The base quantizer at which the model, with each subtype's log bias,
  //  prices `nframes` frames of each subtype at `rate_total` bits.
  fn solve_log_base_q(
    &self, rate_total: i64, nframes: &[i32; FRAME_NSUBTYPES + 1],
    log_scale: &[i64; FRAME_NSUBTYPES], log_bias: [i64; FRAME_NSUBTYPES],
    log_q_min: i64, log_q_max: i64,
  ) -> i64 {
    let mut log_qlo = log_q_min;
    let mut log_qhi = log_q_max;
    let mut log_base_q = (log_qlo + log_qhi) >> 1;
    while log_qlo < log_qhi {
      // Count bits contributed by each frame type using the model.
      let mut bits = 0i64;
      for ftj in 0..FRAME_NSUBTYPES {
        // Modulate base quantizer by frame type.
        let log_q = ((log_base_q + (1i64 << 11)) >> 12)
          * (MQP_Q12[ftj] as i64)
          + self.dqp[ftj];
        // All the fields here are Q57 except for the exponent, which is
        //  Q6.
        bits += (nframes[ftj] as i64)
          * bexp64(
            log_scale[ftj] + log_bias[ftj] + self.log_npixels
              - ((log_q + 32) >> 6) * (self.exp[ftj] as i64),
          );
      }
      // The number of bits for Show Existing Frame frames is constant.
      bits += (nframes[FRAME_SUBTYPE_SEF] as i64) * SEF_BITS;
      let diff = bits - rate_total;
      if diff > 0 {
        log_qlo = log_base_q + 1;
      } else if diff < 0 {
        log_qhi = log_base_q - 1;
      } else {
        break;
      }
      log_base_q = (log_qlo + log_qhi) >> 1;
    }
    log_base_q
  }

  // Computes a quantizer directly from the frame type and base quantizer index,
  // without consideration for rate control.
  fn calc_flat_quantizer(
    &self, base_qi: u8, bit_depth: usize, fti: usize,
  ) -> (i64, i64) {
    // TODO: Rename "quantizer" something that indicates it is a quantizer
    //  index, and move it somewhere more sensible (or choose a better way to
    //  parameterize a "quality" configuration parameter).

    // We use the AC quantizer as the source quantizer since its quantizer
    //  tables have unique entries, while the DC tables do not.
    let ac_quantizer = ac_q(base_qi, 0, bit_depth).get() as i64;
    // Pick the nearest DC entry since an exact match may be unavailable.
    let dc_qi = select_dc_qi(ac_quantizer, bit_depth);
    let dc_quantizer = dc_q(dc_qi, 0, bit_depth).get() as i64;
    // Get the log quantizers as Q57.
    let log_ac_q = blog64(ac_quantizer) - q57(QSCALE + bit_depth as i32 - 8);
    let log_dc_q = blog64(dc_quantizer) - q57(QSCALE + bit_depth as i32 - 8);
    // Target the midpoint of the chosen entries.
    let log_base_q = (log_ac_q + log_dc_q + 1) >> 1;
    // Adjust the quantizer for the frame type, result is Q57:
    let log_q = ((log_base_q + (1i64 << 11)) >> 12) * (MQP_Q12[fti] as i64)
      + self.dqp[fti];
    (log_base_q, log_q)
  }

  #[profiling::function]
  pub fn update_state(
    &mut self, bits: i64, fti: usize, show_frame: bool, log_target_q: i64,
    trial: bool, droppable: bool,
  ) -> bool {
    if trial {
      assert!(self.needs_trial_encode(fti));
      assert!(bits > 0);
    }
    let mut dropped = false;
    // Update rate control only if rate control is active.
    if self.target_bitrate > 0 {
      let mut estimated_bits = 0;
      let mut bits = bits;
      let mut droppable = droppable;
      let mut log_scale = q57(-64);
      // Drop frames is also disabled for now in the case of infinite-buffer
      //  two-pass mode.
      if !self.drop_frames
        || fti == FRAME_SUBTYPE_SEF
        || (self.twopass_state == PASS_2
          || self.twopass_state == PASS_2_PLUS_1)
          && !self.frame_metrics.is_empty()
      {
        droppable = false;
      }
      if fti == FRAME_SUBTYPE_SEF {
        debug_assert!(bits == SEF_BITS);
        debug_assert!(show_frame);
        // Please don't make trial encodes of a SEF.
        debug_assert!(!trial);
        estimated_bits = SEF_BITS;
        self.nsef_frames += 1;
      } else {
        let log_q_exp = ((log_target_q + 32) >> 6) * (self.exp[fti] as i64);
        let prev_log_scale = self.log_scale[fti];
        if bits <= 0 {
          // We didn't code any blocks in this frame.
          bits = 0;
          dropped = true;
        // TODO: Adjust VFR rate based on drop count.
        } else {
          // Compute the estimated scale factor for this frame type.
          let log_bits = blog64(bits);
          log_scale = (log_bits - self.log_npixels + log_q_exp).min(q57(16));
          estimated_bits =
            bexp64(prev_log_scale + self.log_npixels - log_q_exp);
          if !trial {
            self.nencoded_frames += 1;
          }
        }
      }
      let log_scale_q24 = q57_to_q24(log_scale);
      // Special two-pass processing.
      if self.twopass_state == PASS_2 || self.twopass_state == PASS_2_PLUS_1 {
        if !trial {
          if fti == FRAME_SUBTYPE_SEF {
            let pos = self.pass2_stats_pos;
            if let Some(aom) = self.pass2_aom.as_mut() {
              aom.show_existing(pos, bits);
            }
          }
          // Move the current metrics back one frame.
          self.prev_metrics = self.cur_metrics;
          // Back out the last frame's statistics from the sliding window.
          let ftj = self.prev_metrics.fti;
          self.nframes_left[ftj] -= 1;
          self.scale_window_nframes[ftj] -= 1;
          if ftj < FRAME_NSUBTYPES {
            self.scale_window_sum[ftj] -=
              bexp_q24(self.prev_metrics.log_scale_q24);
          }
          if self.prev_metrics.show_frame {
            self.ntus_left -= 1;
            self.scale_window_ntus -= 1;
          }
          // Free the corresponding entry in the circular buffer.
          if !self.frame_metrics.is_empty() {
            self.nframe_metrics -= 1;
            self.frame_metrics_head += 1;
            if self.frame_metrics_head >= self.frame_metrics.len() {
              self.frame_metrics_head = 0;
            }
          }
          // Mark us ready for the next 2-pass packet.
          self.pass2_data_ready = false;
          // With the whole record buffered, the next frame's packet is
          //  already here.
          if self.frame_metrics.is_empty() && !self.pass2_stats.is_empty() {
            self.pass2_stats_pos += 1;
            if let Some(&m) = self.pass2_stats.get(self.pass2_stats_pos) {
              self.cur_metrics = m;
              self.pass2_data_ready = true;
            }
          }
          // Update state, so the user doesn't have to keep calling
          //  twopass_in() after they've fed in all the data when we're using
          //  a finite buffer.
          self.twopass_in(None).unwrap_or(0);
        }
      }
      if self.twopass_state == PASS_1 || self.twopass_state == PASS_2_PLUS_1 {
        // Pass 1 mode: save the metrics for this frame.
        self.prev_metrics.log_scale_q24 = log_scale_q24;
        self.prev_metrics.fti = fti;
        self.prev_metrics.show_frame = show_frame;
        self.prev_metrics.fp =
          if fti == FRAME_SUBTYPE_SEF { None } else { self.pass1_fp.take() };
        self.pass1_data_retrieved = false;
      }
      // Common to all passes:
      if fti != FRAME_SUBTYPE_SEF && bits > 0 {
        // If this is the first example of the given frame type we've seen,
        //  we immediately replace the default scale factor guess with the
        //  estimate we just computed using the first frame.
        if trial || self.nframes[fti] <= 0 {
          let f = &mut self.scalefilter[fti];
          let x = log_scale_q24;
          f.x[0] = x;
          f.x[1] = x;
          f.y[0] = x;
          f.y[1] = x;
          self.log_scale[fti] = log_scale;
        // TODO: Duplicate regular P frame state for first golden P frame.
        } else {
          // Lengthen the time constant for the inter filters as we collect
          //  more frame statistics, until we reach our target.
          if fti > 0
            && self.inter_delay[fti - 1] < self.inter_delay_target
            && self.nframes[fti] >= self.inter_delay[fti - 1]
          {
            self.inter_delay[fti - 1] += 1;
            self.scalefilter[fti].reinit(self.inter_delay[fti - 1]);
          }
          // Update the low-pass scale filter for this frame type regardless
          //  of whether or not we will ultimately drop this frame.
          self.log_scale[fti] =
            q24_to_q57(self.scalefilter[fti].update(log_scale_q24));
        }
        // If this frame busts our budget, it must be dropped.
        if droppable && self.reservoir_fullness + self.bits_per_tu < bits {
          // TODO: Adjust VFR rate based on drop count.
          bits = 0;
          dropped = true;
        } else {
          // TODO: Update a low-pass filter to estimate the "real" frame rate
          //  taking timestamps and drops into account.
          // This is only done if the frame is coded, as it needs the final
          //  count of dropped frames.
        }
      }
      if !trial {
        // Increment the frame count for filter adaptation purposes.
        if !trial && self.nframes[fti] < i32::MAX {
          self.nframes[fti] += 1;
        }
        if self.is_second_pass() {
          // SAH: svt_av1_twopass_postencode_update accrues target minus
          //  actual coded bits; the target here is the nominal bits of each
          //  displayed frame.
          let earned = if show_frame { self.bits_per_tu } else { 0 };
          self.pass2_balance =
            self.pass2_balance.saturating_add(earned - bits);
          self.pass2_actual_bits = self.pass2_actual_bits.saturating_add(bits);
          if fti == FRAME_SUBTYPE_SEF && self.pass2_tail {
            // A show-existing packet is allocated its fixed size, or no
            //  share of its group's allocation.
            // libaom: allocate_gf_group_bits gives overlay frames 0 bits.
            let base = if self.pass2_gop.is_some() { 0 } else { SEF_BITS };
            self.pass2_drift = self.pass2_drift.saturating_add(earned - base);
          }
        }
        self.reservoir_fullness -= bits;
        if show_frame {
          self.reservoir_fullness += self.bits_per_tu;
          // TODO: Properly account for temporal delimiter bits.
        }
        // If we're too quick filling the buffer and overflow is capped, that
        //  rate is lost forever.
        if self.cap_overflow {
          self.reservoir_fullness =
            self.reservoir_fullness.min(self.reservoir_max);
        }
        // If we're too quick draining the buffer and underflow is capped,
        //  don't try to make up that rate later.
        if self.cap_underflow {
          self.reservoir_fullness = self.reservoir_fullness.max(0);
        }
        // Adjust the bias for the real bits we've used.
        self.rate_bias += estimated_bits - bits;
      }
    }
    dropped
  }

  // The log of the model's bits for a frame at a log quantizer, before the
  //  rate correction factor.
  fn log_estimate(
    &self, fti: usize, log_cur_scale: i64, log_target_q: i64,
  ) -> i64 {
    log_cur_scale + self.log_npixels
      - ((log_target_q + 32) >> 6) * (self.exp[fti] as i64)
  }

  // SAH: rc->best_quality; a lossy frame keeps index 1 or above.
  fn best_quality(&self) -> i32 {
    i32::from(self.ac_qi_min.max(1))
  }

  // SAH: rc->worst_quality
  fn worst_quality(&self) -> i32 {
    i32::from(self.maybe_ac_qi_max.unwrap_or(255))
  }

  // The base quantizer that a subtype's modulation maps to a log quantizer.
  fn unmodulate(&self, log_q: i64, fti: usize, fallback: i64) -> i64 {
    if MQP_Q12[fti] > 0 {
      (((i128::from(log_q) - i128::from(self.dqp[fti])) << 12)
        / MQP_Q12[fti] as i128) as i64
    } else {
      fallback
    }
  }

  // The middle of the range of log quantizers whose base quantizer index is
  //  `qindex`, so a recode codes exactly the index it chose.
  fn log_q_for_qindex(
    &self, qindex: i32, fti: usize, recode: &Pass2Recode,
  ) -> i64 {
    let qindex_at = |log_q: i64| {
      i32::from(QuantizerParameters::base_qindex(
        log_q,
        recode.bit_depth,
        recode.chroma_sampling,
        fti == 0,
        recode.log_isqrt_mean_scale,
      ))
    };
    // The smallest log quantizer whose index reaches `target`.
    let first_reaching = |target: i32| {
      let mut lo = q57(-16);
      let mut hi = q57(16);
      while lo < hi {
        let mid = lo + ((hi - lo) >> 1);
        if qindex_at(mid) >= target {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      lo
    };
    let lo = first_reaching(qindex);
    let hi = first_reaching(qindex + 1);
    if hi > lo {
      lo + ((hi - 1 - lo) >> 1)
    } else {
      lo
    }
  }

  // SAH: rc_pick_q_and_bounds
  // The active best and worst quality of a second-pass frame. The worst is
  //  the index at which the frames left fit the bits left, by the subtype's
  //  modulation; a frame above the base layer takes as its best a blend of
  //  the last index coded one pyramid level up and that worst.
  fn pass2_active_quality(
    &self, fti: usize, section_q: i32, log_cur_scale: i64,
    log_isqrt_mean_scale: i64, bit_depth: usize,
    chroma_sampling: ChromaSampling,
  ) -> Pass2Recode {
    let best = self.best_quality();
    let worst = self.worst_quality();
    let active_worst = section_q.clamp(best, worst);
    let mut active_worst_quality = active_worst;
    let mut active_best_quality = best;
    // The pyramid level of a subtype is its index: I on 0, P on 1, then B0
    //  and deeper.
    let pyramid_level = fti;
    if fti > FRAME_SUBTYPE_P && pyramid_level <= MAX_ARF_LAYERS {
      let levels = self.pass2_hierarchical_levels;
      let w1 = NON_BASE_QINDEX_WEIGHT_REF[levels];
      let w2 = NON_BASE_QINDEX_WEIGHT_WQ[levels];
      active_best_quality = (w1
        * (self.pass2_active_best[pyramid_level - 1] + 1)
        + w2 * active_worst_quality
        + (w1 + w2) / 2)
        / (w1 + w2);
    }
    // SAH: adjust_active_best_and_worst_quality_org
    let extend_minq = self.pass2_extend_minq + self.pass2_extend_minq_fast;
    let leaf = fti == FRAME_SUBTYPE_P + self.pass2_hierarchical_levels;
    if fti == FRAME_SUBTYPE_I
      || (fti <= FRAME_SUBTYPE_B0 && self.pass2_short_clip)
      || (!leaf && !self.pass2_short_clip)
    {
      active_best_quality -= extend_minq;
      active_worst_quality += self.pass2_extend_maxq / 2;
    } else {
      active_best_quality -= extend_minq / 2;
      active_worst_quality += self.pass2_extend_maxq;
    }
    active_worst_quality = active_worst_quality.max(active_best_quality);
    active_best_quality = active_best_quality.clamp(best, worst);
    active_worst_quality =
      active_worst_quality.clamp(active_best_quality, worst);
    Pass2Recode {
      log_cur_scale,
      log_isqrt_mean_scale,
      bit_depth,
      chroma_sampling,
      active_worst,
      top_index: active_worst_quality,
      bottom_index: active_best_quality,
    }
  }

  // SAH: av1_rc_regulate_q
  // The index in [bottom, top] at which the frame's model bits, scaled by
  //  its rate correction factor, meet the target.
  fn regulate_q(
    &self, fti: usize, target: i64, recode: &Pass2Recode, bottom: i32,
    top: i32,
  ) -> i32 {
    let exp = i128::from(self.exp[fti]).max(1);
    let log_q_exp = i128::from(recode.log_cur_scale)
      + i128::from(log_rate_correction_factor(self.pass2_rcf[fti]))
      + i128::from(self.log_npixels)
      - i128::from(blog64(target.max(1)));
    let log_q = (((log_q_exp + (exp >> 1)) / exp) << 6)
      .clamp(i128::from(q57(-16)), i128::from(q57(16))) as i64;
    let q = i32::from(QuantizerParameters::base_qindex(
      log_q,
      recode.bit_depth,
      recode.chroma_sampling,
      fti == 0,
      recode.log_isqrt_mean_scale,
    ));
    q.clamp(bottom, top.max(bottom))
  }

  // SAH: av1_rc_update_rate_correction_factors, called in the recode loop
  // libaom: av1_rc_update_rate_correction_factors with is_encode_stage = 1
  fn update_pass2_rcf(&mut self, fti: usize, log_estimate: i64, bits: i64) {
    self.pass2_rcf[fti] = update_rate_correction_factor(
      self.pass2_rcf[fti],
      bexp64(log_estimate.min(q57(62))),
      bits,
    );
  }

  // SAH: get_regulated_q_overshoot
  fn regulated_q_overshoot(
    &mut self, fti: usize, qps: &QuantizerParameters, bits: i64, q_low: i32,
    q_high: i32,
  ) -> i32 {
    let (Some(recode), Some(frame), Some(log_estimate)) =
      (qps.pass2_recode, qps.pass2_target, qps.pass2_log_estimate)
    else {
      return q_low;
    };
    self.update_pass2_rcf(fti, log_estimate, bits);
    let top = q_high.max(recode.top_index);
    let mut q_regulated =
      self.regulate_q(fti, frame.target, &recode, recode.bottom_index, top);
    let mut retries = 0;
    while q_regulated < q_low && retries < 10 {
      self.update_pass2_rcf(fti, log_estimate, bits);
      q_regulated =
        self.regulate_q(fti, frame.target, &recode, recode.bottom_index, top);
      retries += 1;
    }
    q_regulated
  }

  // SAH: get_regulated_q_undershoot
  fn regulated_q_undershoot(
    &mut self, fti: usize, qps: &QuantizerParameters, bits: i64, q_high: i32,
  ) -> i32 {
    let (Some(recode), Some(frame), Some(log_estimate)) =
      (qps.pass2_recode, qps.pass2_target, qps.pass2_log_estimate)
    else {
      return q_high;
    };
    let (bottom, top) = (recode.bottom_index, recode.top_index);
    self.update_pass2_rcf(fti, log_estimate, bits);
    let mut q_regulated =
      self.regulate_q(fti, frame.target, &recode, bottom, top);
    let mut retries = 0;
    while q_regulated > q_high && retries < 10 {
      self.update_pass2_rcf(fti, log_estimate, bits);
      q_regulated = self.regulate_q(fti, frame.target, &recode, bottom, top);
      retries += 1;
    }
    q_regulated
  }

  /// Decides whether a second-pass frame coded at `qps` to `bits` bits must
  ///  be coded again, and returns the quantizer for that attempt.
  /// The caller codes the frame again from the same state with the returned
  ///  quantizer and calls this again with the new size, until it returns
  ///  `None`; the last attempt is the one kept.
  // SAH: recode_loop_decision_maker, recode_loop_update_q
  // libaom: encode_with_recode_loop, recode_loop_update_q
  pub(crate) fn pass2_recode(
    &mut self, qps: &QuantizerParameters, fti: usize, bits: i64,
    state: &mut RecodeLoop,
  ) -> Option<QuantizerParameters> {
    let (recode, frame) = (qps.pass2_recode?, qps.pass2_target?);
    if fti >= FRAME_NSUBTYPES {
      return None;
    }
    if let Some(aom) = self.pass2_aom.as_mut() {
      let q = aom.recode(i32::from(qps.ac_qi[0]), bits, state)?;
      return Some(self.aom_qps(q, fti, &recode, qps));
    }
    let q = i32::from(qps.ac_qi[0]);
    if state.loop_count == 0 {
      state.q_low = recode.bottom_index;
      state.q_high = recode.top_index;
    }
    let last_q = q;
    let mut q = q;
    let (under, over) =
      frame_size_bounds(frame.target, self.max_frame_bandwidth);
    let is_intra = fti == FRAME_SUBTYPE_I;
    if recode_loop_test(
      bits,
      over,
      under,
      q,
      state.q_high.max(recode.top_index),
      recode.bottom_index,
      fti <= FRAME_SUBTYPE_P,
      self.max_frame_bandwidth,
    ) {
      let log_estimate = qps.pass2_log_estimate.unwrap_or(0);
      if bits > frame.target {
        // Special case if the projected size is > the max allowed.
        if q == state.q_high && bits >= self.max_frame_bandwidth {
          // SAH: av1_find_qindex
          let q_val_high =
            f64::from(ac_q(state.q_high as u8, 0, recode.bit_depth).get())
              * (bits as f64 / self.max_frame_bandwidth as f64);
          let (best, worst) = (self.best_quality(), self.worst_quality());
          state.q_high = (best..=worst)
            .find(|&qi| {
              f64::from(ac_q(qi as u8, 0, recode.bit_depth).get())
                >= q_val_high
            })
            .unwrap_or(worst);
        }
        // Raise q_low to at least the current value.
        state.q_low = (q + 1).min(state.q_high);
        if state.undershoot_seen
          || state.loop_count > 2
          || (state.loop_count == 2 && !is_intra)
        {
          self.update_pass2_rcf(fti, log_estimate, bits);
          q = (state.q_high + state.q_low + 1) / 2;
        } else if state.loop_count == 2 && is_intra {
          let q_mid = (state.q_high + state.q_low + 1) / 2;
          let q_regulated = self.regulated_q_overshoot(
            fti,
            qps,
            bits,
            state.q_low,
            state.q_high,
          );
          q = (q_mid + q_regulated + 1) / 2;
        } else {
          q = self.regulated_q_overshoot(
            fti,
            qps,
            bits,
            state.q_low,
            state.q_high,
          );
        }
        state.overshoot_seen = true;
      } else {
        // Lower q_high to below the current value.
        state.q_high = (q - 1).max(state.q_low);
        if state.overshoot_seen
          || state.loop_count > 2
          || (state.loop_count == 2 && !is_intra)
        {
          self.update_pass2_rcf(fti, log_estimate, bits);
          q = (state.q_high + state.q_low) / 2;
        } else if state.loop_count == 2 && is_intra {
          let q_mid = (state.q_high + state.q_low) / 2;
          let q_regulated =
            self.regulated_q_undershoot(fti, qps, bits, state.q_high);
          q = (q_mid + q_regulated) / 2;
        } else {
          q = self.regulated_q_undershoot(fti, qps, bits, state.q_high);
        }
        state.undershoot_seen = true;
      }
      q = q.clamp(state.q_low, state.q_high.max(state.q_low));
    }
    // SAH: clamp_qindex
    q = q.clamp(self.best_quality(), self.worst_quality());
    if q == last_q {
      return None;
    }
    state.loop_count += 1;
    let log_target_q = self.log_q_for_qindex(q, fti, &recode);
    let mut next = QuantizerParameters::new_from_log_q(
      self.unmodulate(log_target_q, fti, qps.log_base_q),
      log_target_q,
      recode.bit_depth,
      recode.chroma_sampling,
      fti == 0,
      recode.log_isqrt_mean_scale,
    );
    next.pass2_target = qps.pass2_target;
    next.pass2_recode = qps.pass2_recode;
    next.pass2_log_estimate =
      Some(self.log_estimate(fti, recode.log_cur_scale, log_target_q));
    Some(next)
  }

  /// Learns from a calibration encode of a second-pass frame coded at
  ///  `qps` to `bits` bits, before its quantizer is chosen again.
  // SAH: av1_rc_update_rate_correction_factors, called at the encode stage
  //  for an attempt at the frame
  // libaom: av1_rc_update_rate_correction_factors with is_encode_stage = 1
  pub(crate) fn pass2_trial(
    &mut self, qps: &QuantizerParameters, fti: usize, bits: i64,
  ) {
    if let Some(log_estimate) = qps.pass2_log_estimate {
      if fti < FRAME_NSUBTYPES && bits > 0 {
        self.update_pass2_rcf(fti, log_estimate, bits);
      }
    }
  }

  /// Sets the drift weight of the section model for a group that starts
  ///  with a frame of subtype `fti`, before that frame's quantizer is chosen.
  // SAH: calculate_active_worst_quality
  pub(crate) fn pass2_begin_frame(
    &mut self, fti: usize, bit_depth: usize, chroma_sampling: ChromaSampling,
  ) {
    if self.pass2_v3() {
      self.pass2_aom_begin_frame(bit_depth);
      return;
    }
    if self.is_second_pass() && fti <= FRAME_SUBTYPE_P {
      self.pass2_rc_factor = group_rc_factor(
        self.pass2_balance.saturating_sub(self.pass2_drift),
        i64::from(self.target_bitrate),
      );
    }
    self.pass2_frame_base = None;
    if !self.is_second_pass()
      || self.target_bitrate <= 0
      || !self.frame_metrics.is_empty()
      || self.pass2_stats.is_empty()
      || self.pass2_stats.len() < self.nframes_total_total as usize
    {
      return;
    }
    let pos = self.pass2_stats_pos;
    if pos >= self.pass2_stats.len() {
      return;
    }
    if self.pass2_gop.is_none() {
      self.pass2_gop =
        Some(Box::new(self.pass2_gop_init(bit_depth, chroma_sampling)));
    }
    match self.pass2_stats[pos].fti {
      FRAME_SUBTYPE_I => self.pass2_kf_group(pos, bit_depth),
      FRAME_SUBTYPE_P => self.pass2_gf_group(pos, bit_depth),
      _ => {}
    }
    self.pass2_frame_base =
      self.pass2_gop.as_ref().and_then(|gop| gop.alloc[pos]);
  }

  // libaom: the first-pass record fields read by the group allocation,
  //  taken from a rav1e first-pass record, which holds only each frame's
  //  subtype, whether it is shown and its model scale.
  // - coded_error: the frame's bits under the first-pass model at one
  //   common quantizer, `log_q`, with no subtype modulation; a
  //   show-existing frame displays the error of the frame it shows.
  // - intra_error: the coded_error of the key frame that starts the
  //   frame's key frame group, as no other frame has an intra cost.
  // - sr_coded_error: coded_error, as there is no second reference error.
  // - pcnt_inter - pcnt_motion and get_zero_motion_factor: 0.5, as there are
  //   no motion counts, which gives get_kf_boost_score a zm_factor of 1.
  // - get_prediction_decay_rate: 1.0, as there are no motion or second
  //   reference counts.
  // - this_frame_mv_in_out: 0.0, as there are no motion vectors.
  // Returns the display position of each frame of the record and the
  //  fields of each displayed frame.
  fn pass2_first_pass_frames(
    &self, log_q: i64,
  ) -> (Vec<usize>, Vec<FirstPassFrame>) {
    let stats = &self.pass2_stats;
    let disp = display_order(stats);
    let ndisp = disp.iter().map(|&d| d + 1).max().unwrap_or(0);
    let coded_error = |m: &RCFrameMetrics| {
      bexp64(
        (q24_to_q57(m.log_scale_q24) + self.log_npixels
          - ((log_q + 32) >> 6) * (self.exp[m.fti] as i64))
          .min(q57(62)),
      ) as f64
    };
    let mut frames = vec![FirstPassFrame::default(); ndisp];
    let mut intra_error = 0.0;
    for (pos, m) in stats.iter().enumerate() {
      if m.fti >= FRAME_NSUBTYPES {
        continue;
      }
      let error = coded_error(m);
      if m.fti == FRAME_SUBTYPE_I {
        intra_error = error;
      }
      frames[disp[pos]] = FirstPassFrame {
        intra_error,
        coded_error: error,
        sr_coded_error: error,
        zero_motion_pct: 0.5,
        zero_motion_factor: 0.5,
        decay_rate: 1.0,
        mv_in_out: 0.0,
      };
    }
    (disp, frames)
  }

  // libaom: av1_init_second_pass sets up the modified error of the record,
  //  and process_first_pass_stats the first average inter quantizer.
  fn pass2_gop_init(
    &self, bit_depth: usize, chroma_sampling: ChromaSampling,
  ) -> Pass2Gop {
    // The quantizer at which the first-pass model prices the whole record
    //  at the whole budget.
    let log_q_min = blog64(ac_q(self.ac_qi_min, 0, bit_depth).get() as i64)
      - q57(QSCALE + bit_depth as i32 - 8);
    let log_q_max = blog64(
      ac_q(self.maybe_ac_qi_max.unwrap_or(255), 0, bit_depth).get() as i64,
    ) - q57(QSCALE + bit_depth as i32 - 8);
    let nframes = self.nframes_total;
    let mut log_scale = [0i64; FRAME_NSUBTYPES];
    let mut scale_sum = [0i64; FRAME_NSUBTYPES];
    for m in &self.pass2_stats {
      if m.fti < FRAME_NSUBTYPES {
        scale_sum[m.fti] += bexp_q24(m.log_scale_q24);
      }
    }
    for ftj in 0..FRAME_NSUBTYPES {
      log_scale[ftj] = if nframes[ftj] > 0 {
        blog64(scale_sum[ftj]) - blog64(nframes[ftj] as i64) - q57(24)
      } else {
        -self.log_npixels
      };
    }
    let log_base_q = self.solve_log_base_q(
      i64::from(self.ntus_total) * self.bits_per_tu,
      &nframes,
      &log_scale,
      [0; FRAME_NSUBTYPES],
      log_q_min,
      log_q_max,
    );
    let (disp, frames) = self.pass2_first_pass_frames(log_base_q);
    // libaom: av1_init_second_pass
    let count = frames.len().max(1) as f64;
    let av_err = frames.iter().map(|f| f.coded_error).sum::<f64>() / count;
    let modified_error_min = av_err * VBR_MIN_SECTION_PCT / 100.0;
    let modified_error_max = av_err * VBR_MAX_SECTION_PCT as f64 / 100.0;
    let modified_err: Vec<f64> = frames
      .iter()
      .map(|f| {
        calculate_modified_err(
          av_err,
          f.coded_error,
          modified_error_min,
          modified_error_max,
        )
      })
      .collect();
    let modified_error_left = modified_err.iter().sum();
    // libaom: process_first_pass_stats sets avg_frame_qindex[INTER_FRAME]
    //  to the worst quality of the whole record; here that is the index the
    //  quantizer gives the deepest subtype coded.
    let avg_inter_qindex = (0..FRAME_NSUBTYPES)
      .filter(|&ftj| nframes[ftj] > 0)
      .map(|ftj| {
        let log_q = ((log_base_q + (1i64 << 11)) >> 12)
          * (MQP_Q12[ftj] as i64)
          + self.dqp[ftj];
        i32::from(QuantizerParameters::base_qindex(
          log_q,
          bit_depth,
          chroma_sampling,
          ftj == FRAME_SUBTYPE_I,
          0,
        ))
      })
      .max()
      .unwrap_or(0);
    Pass2Gop {
      alloc: vec![None; disp.len()],
      disp,
      frames,
      modified_err,
      modified_error_left,
      avg_inter_qindex,
      ..Default::default()
    }
  }

  // The longest group rav1e codes, in frames.
  fn max_gf_interval(&self) -> i32 {
    1 << self.pass2_hierarchical_levels
  }

  // libaom: find_next_key_frame, from the key frame at `pos` of the record.
  fn pass2_kf_group(&mut self, pos: usize, bit_depth: usize) {
    let bits_left = (i64::from(self.ntus_left) * self.bits_per_tu)
      .saturating_add(self.pass2_drift)
      .max(0);
    let max_bits = frame_max_bits(self.bits_per_tu, self.max_frame_bandwidth);
    let max_gf_interval = self.max_gf_interval();
    let next_kf_pos = (pos + 1..self.pass2_stats.len())
      .find(|&p| self.pass2_stats[p].fti == FRAME_SUBTYPE_I);
    let Some(gop) = self.pass2_gop.as_deref_mut() else { return };
    let ndisp = gop.frames.len();
    let k = gop.disp[pos].min(ndisp.saturating_sub(1));
    let next_k =
      next_kf_pos.map_or(ndisp, |p| gop.disp[p]).clamp(k + 1, ndisp);
    let frames_to_key = (next_k - k) as i32;
    let kf_group_err: f64 = gop.modified_err[k..next_k].iter().sum();
    let kf_mod_err = gop.modified_err[k];
    gop.kf_group_bits = if bits_left > 0 && gop.modified_error_left > 0.0 {
      ((bits_left as f64 * (kf_group_err / gop.modified_error_left)) as i64)
        .min(max_bits.saturating_mul(i64::from(frames_to_key)))
    } else {
      0
    }
    .max(0);
    let lq = convert_qindex_to_q(gop.avg_inter_qindex, bit_depth);
    let kf_boost = kf_boost(
      &gop.frames[k + 1..next_k],
      gop.frames[k].intra_error,
      lq,
      max_gf_interval,
      frames_to_key,
    );
    let kf_bits =
      calculate_boost_bits(frames_to_key - 1, kf_boost, gop.kf_group_bits);
    gop.kf_group_bits -= kf_bits;
    gop.alloc[pos] = Some(kf_bits);
    gop.kf_group_error_left = kf_group_err - kf_mod_err;
    gop.modified_error_left -= kf_group_err;
    gop.kf_disp = k;
    gop.next_kf_disp = next_k;
    gop.last_arf_disp = None;
  }

  // libaom: define_gf_group, set_gop_bits_boost and av1_gop_bit_allocation,
  //  for the group that starts with the P frame at `pos` of the record and
  //  runs to the next P or key frame.
  fn pass2_gf_group(&mut self, pos: usize, bit_depth: usize) {
    let max_bits = frame_max_bits(self.bits_per_tu, self.max_frame_bandwidth);
    let stats = &self.pass2_stats;
    let end = (pos + 1..stats.len())
      .find(|&p| stats[p].fti <= FRAME_SUBTYPE_P)
      .unwrap_or(stats.len());
    let depths: Vec<Option<usize>> = stats[pos..end]
      .iter()
      .map(|m| (m.fti < FRAME_NSUBTYPES).then_some(m.fti))
      .collect();
    // The P frame is the group's ARF when it is shown later.
    let use_arf = !stats[pos].show_frame;
    let Some(gop) = self.pass2_gop.as_deref_mut() else { return };
    let a = gop.disp[pos];
    let is_intra_only = gop.last_arf_disp.is_none();
    let s0 = gop.last_arf_disp.unwrap_or(gop.kf_disp);
    if a <= s0 || a >= gop.frames.len() {
      return;
    }
    // libaom: baseline_gf_interval
    let i = (a - s0) as i32;
    let ext_len = i - i32::from(is_intra_only);
    let mut gf_group_err: f64 = gop.modified_err[s0..a].iter().sum();
    if is_intra_only {
      gf_group_err -= gop.modified_err[s0];
    }
    let frames_to_key = gop.next_kf_disp.saturating_sub(s0) as i32;
    let gfu_boost = if use_arf {
      let forward_frames = if frames_to_key - i >= ext_len {
        ext_len
      } else {
        (frames_to_key - i).max(0)
      };
      let lq = convert_qindex_to_q(gop.avg_inter_qindex, bit_depth);
      calc_arf_boost(
        &gop.frames[a..],
        &gop.frames[..a],
        forward_frames,
        ext_len,
        lq,
      )
    } else {
      0
    };
    let gf_group_bits = calculate_total_gf_group_bits(
      gop.kf_group_bits,
      gop.kf_group_error_left,
      gf_group_err,
      max_bits,
      i,
    );
    gop.kf_group_error_left -= gf_group_err;
    let num_frames = (i - i32::from(is_intra_only)).max(1);
    let gf_arf_bits =
      calculate_boost_bits(num_frames, gfu_boost, gf_group_bits);
    let alloc = allocate_gf_group_bits(
      gf_group_bits,
      gf_arf_bits,
      num_frames,
      &depths,
      use_arf,
    );
    for (j, bits) in alloc.into_iter().enumerate() {
      gop.alloc[pos + j] = Some(bits);
    }
    gop.last_arf_disp = Some(a);
  }

  /// Settles the fast undershoot pool after the final encode of a frame
  ///  whose quantizer was chosen for a second-pass frame target.
  /// Call it after `update_state` for that encode.
  pub(crate) fn pass2_postencode(
    &mut self, qps: &QuantizerParameters, fti: usize, show_frame: bool,
    bits: i64,
  ) {
    if let Some(aom) = self.pass2_aom.as_mut() {
      let _ = (fti, show_frame);
      aom.postencode(i32::from(qps.ac_qi[0]), bits);
      return;
    }
    // SAH: svt_av1_rc_postencode_update updates the factor of every coded
    //  frame except overlays, which rav1e codes as fixed-size show-existing
    //  packets that never reach here.
    if let Some(log_estimate) = qps.pass2_log_estimate {
      if fti < FRAME_NSUBTYPES && bits > 0 {
        self.pass2_rcf[fti] = update_rate_correction_factor(
          self.pass2_rcf[fti],
          bexp64(log_estimate.min(q57(62))),
          bits,
        );
      }
    }
    let Some(frame) = qps.pass2_target else { return };
    // SAH: svt_av1_twopass_postencode_update accrues the frame's target
    //  minus its coded size; the coded size is already in pass2_balance
    //  against the frame's nominal bits, so record the difference.
    let earned = if show_frame { self.bits_per_tu } else { 0 };
    self.pass2_drift = self.pass2_drift.saturating_add(earned - frame.base);
    self.pass2_tail = true;
    let leaf = fti == FRAME_SUBTYPE_P + self.pass2_hierarchical_levels;
    if let Some(gop) = self.pass2_gop.as_deref_mut() {
      // libaom: av1_twopass_postencode_update
      if fti != FRAME_SUBTYPE_I {
        gop.kf_group_bits = (gop.kf_group_bits - frame.base).max(0);
      }
      // libaom: av1_rc_postencode_update averages the quantizer of frames
      //  that are not key, golden, ARF or internal ARF frames.
      if leaf {
        gop.avg_inter_qindex =
          (3 * gop.avg_inter_qindex + i32::from(qps.ac_qi[0]) + 2) >> 2;
      }
    }
    // libaom: av1_twopass_postencode_update subtracts the fast bits this
    //  frame used once it is coded, so a trial encode cannot spend them.
    self.pass2_balance_fast -= frame.fast_extra;
    let estimate = rate_error_estimate(
      self.pass2_balance.saturating_sub(self.pass2_drift),
      self.pass2_actual_bits,
    );
    // SAH: svt_av1_rc_postencode_update keeps rolling monitors of target
    //  and actual bits outside key frames.
    if fti != FRAME_SUBTYPE_I {
      self.pass2_rolling_target_bits =
        (self.pass2_rolling_target_bits * 3 + frame.target + 2) >> 2;
      self.pass2_rolling_actual_bits =
        (self.pass2_rolling_actual_bits * 3 + bits + 2) >> 2;
    }
    if fti > FRAME_SUBTYPE_P && fti < FRAME_NSUBTYPES {
      self.pass2_balance_fast = fast_undershoot_pool(
        self.pass2_balance_fast,
        frame.base,
        bits,
        estimate,
        self.bits_per_tu,
      );
    }
    let Some(recode) = qps.pass2_recode else { return };
    // SAH: svt_av1_twopass_postencode_update
    // Update the active best quality pyramid.
    let pyramid_level = fti.min(MAX_ARF_LAYERS);
    for active_best in &mut self.pass2_active_best[pyramid_level..] {
      *active_best = i32::from(qps.ac_qi[0]);
    }
    // If the rate control is drifting, consider adjusting min or max q.
    let off_target = self.pass2_balance.saturating_sub(self.pass2_drift);
    // Every displayed frame earns its nominal bits, so the balance plus the
    //  bits coded is the total target.
    let total_target_bits =
      self.pass2_balance.saturating_add(self.pass2_actual_bits);
    let estimate_target =
      if self.pass2_actual_bits != 0 && total_target_bits != 0 {
        off_target.saturating_mul(100) / total_target_bits
      } else {
        0
      };
    let maxq_adj_limit = self.worst_quality() - recode.active_worst;
    let rolling_target = self.pass2_rolling_target_bits;
    let rolling_actual = self.pass2_rolling_actual_bits;
    if estimate > UNDER_SHOOT_PCT {
      // Undershoot.
      self.pass2_extend_maxq -= 1;
      if rolling_target >= rolling_actual {
        self.pass2_extend_minq += 1;
      }
    } else if estimate < -OVER_SHOOT_PCT {
      // Overshoot.
      self.pass2_extend_minq -= 1;
      if rolling_target < rolling_actual {
        self.pass2_extend_maxq += if !self.pass2_short_clip {
          1
        } else if estimate_target < -100 {
          10
        } else {
          2
        };
      }
    } else {
      // Adjustment for extreme local overshoot.
      if bits > 2 * frame.base && bits > 2 * self.bits_per_tu {
        self.pass2_extend_maxq += 1;
      }
      // Unwind undershoot or overshoot adjustment.
      if rolling_target < rolling_actual {
        self.pass2_extend_minq -= 1;
      } else if rolling_target > rolling_actual {
        self.pass2_extend_maxq -= 1;
      }
    }
    self.pass2_extend_minq = self.pass2_extend_minq.clamp(0, MINQ_ADJ_LIMIT);
    if !self.pass2_short_clip {
      self.pass2_extend_maxq =
        self.pass2_extend_maxq.clamp(0, maxq_adj_limit.max(0));
    }
    // Feed a big and unexpected undershoot back in quickly through min q.
    if fti > FRAME_SUBTYPE_P && fti < FRAME_NSUBTYPES {
      let minq_fast_limit = MINQ_ADJ_LIMIT - self.pass2_extend_minq;
      if bits < frame.base / HIGH_UNDERSHOOT_RATIO && estimate > 0 {
        if self.bits_per_tu != 0 {
          self.pass2_extend_minq_fast =
            (self.pass2_balance_fast * 8 / self.bits_per_tu)
              .clamp(0, i64::from(i32::MAX)) as i32;
        }
        self.pass2_extend_minq_fast =
          self.pass2_extend_minq_fast.min(minq_fast_limit);
      } else if self.pass2_balance_fast != 0 {
        self.pass2_extend_minq_fast =
          self.pass2_extend_minq_fast.min(minq_fast_limit);
      } else {
        self.pass2_extend_minq_fast = 0;
      }
    }
  }

  pub(crate) const fn is_second_pass(&self) -> bool {
    matches!(self.twopass_state, PASS_2 | PASS_2_PLUS_1)
  }

  pub const fn needs_trial_encode(&self, fti: usize) -> bool {
    self.target_bitrate > 0
      && self.nframes[fti] == 0
      && self.pass2_aom.is_none()
  }

  /// Whether the second pass reads a version 3 stats file, whose
  ///  first-pass record drives the libaom two-pass rate control. Older
  ///  files keep the rate control of the section model.
  fn pass2_v3(&self) -> bool {
    self.is_second_pass()
      && self.target_bitrate > 0
      && self.des.file_version >= TWOPASS_VERSION_V3
      && self.frame_metrics.is_empty()
  }

  // Builds the libaom state once the whole record is here, and runs the
  //  second-pass decisions for the frame about to be coded.
  fn pass2_aom_begin_frame(&mut self, bit_depth: usize) {
    let total = self.nframes_total_total as usize;
    if self.pass2_aom.is_none() && total > 0 && self.pass2_stats.len() == total
    {
      self.pass2_aom = aom::AomPass2::new(
        &self.pass2_stats,
        self.frame_width,
        self.frame_height,
        bit_depth,
        self.bits_per_tu,
        self.max_key_frame_interval,
        self.best_quality(),
        self.worst_quality(),
      )
      .map(Box::new);
    }
    let pos = self.pass2_stats_pos;
    let show = self.pass2_stats.get(pos).map_or(true, |m| m.show_frame);
    if let Some(aom) = self.pass2_aom.as_mut() {
      aom.begin_frame(pos, show);
    }
  }

  // The quantizer of a frame of a second pass driven by libaom.
  // libaom: av1_rc_pick_q_and_bounds
  fn select_qi_aom<T: Pixel>(
    &self, ctx: &ContextInner<T>, output_frameno: u64, fti: usize,
    log_isqrt_mean_scale: i64,
  ) -> QuantizerParameters {
    let bit_depth = ctx.config.bit_depth;
    let chroma_sampling = ctx.config.chroma_sampling;
    let current =
      self.pass2_data_ready && output_frameno == ctx.output_frameno;
    let pick = if current {
      self.pass2_aom.as_ref().and_then(|aom| aom.current_pick())
    } else {
      None
    };
    let q = match (&pick, &self.pass2_aom) {
      (Some(p), _) => p.q,
      (None, Some(aom)) => aom.lookahead_q(fti),
      (None, None) => (self.best_quality() + self.worst_quality()) / 2,
    };
    let recode = Pass2Recode {
      log_cur_scale: 0,
      log_isqrt_mean_scale,
      bit_depth,
      chroma_sampling,
      active_worst: pick.map_or(q, |p| p.active_worst),
      top_index: pick.map_or(q, |p| p.top),
      bottom_index: pick.map_or(q, |p| p.bottom),
    };
    let log_q = self.log_q_for_qindex(q, fti, &recode);
    let mut qps = QuantizerParameters::new_from_log_q(
      self.unmodulate(log_q, fti, log_q),
      log_q,
      bit_depth,
      chroma_sampling,
      fti == 0,
      log_isqrt_mean_scale,
    );
    if let Some(p) = pick {
      if fti < FRAME_NSUBTYPES {
        qps.pass2_target = Some(Pass2Target {
          base: p.base,
          target: p.target,
          fast_extra: p.fast_extra,
        });
        qps.pass2_recode = Some(recode);
      }
    }
    qps
  }

  // The quantizer parameters of a recode at index `q`.
  fn aom_qps(
    &self, q: i32, fti: usize, recode: &Pass2Recode, qps: &QuantizerParameters,
  ) -> QuantizerParameters {
    let log_q = self.log_q_for_qindex(q, fti, recode);
    let mut next = QuantizerParameters::new_from_log_q(
      self.unmodulate(log_q, fti, qps.log_base_q),
      log_q,
      recode.bit_depth,
      recode.chroma_sampling,
      fti == 0,
      recode.log_isqrt_mean_scale,
    );
    next.pass2_target = qps.pass2_target;
    next.pass2_recode = qps.pass2_recode;
    next
  }

  pub(crate) const fn ready(&self) -> bool {
    match self.twopass_state {
      PASS_SINGLE => true,
      PASS_1 => self.pass1_data_retrieved,
      PASS_2 => self.pass2_data_ready,
      _ => self.pass1_data_retrieved && self.pass2_data_ready,
    }
  }

  fn buffer_val(&mut self, val: i64, bytes: usize, cur_pos: usize) -> usize {
    let mut val = val;
    let mut bytes = bytes;
    let mut cur_pos = cur_pos;
    while bytes > 0 {
      bytes -= 1;
      self.pass1_buffer[cur_pos] = val as u8;
      cur_pos += 1;
      val >>= 8;
    }
    cur_pos
  }

  pub(crate) fn select_pass1_log_base_q<T: Pixel>(
    &self, ctx: &ContextInner<T>, output_frameno: u64,
  ) -> i64 {
    assert_eq!(self.twopass_state, PASS_SINGLE);
    self.select_qi(ctx, output_frameno, FRAME_SUBTYPE_I, None, 0).log_base_q
  }

  // Initialize the first pass and emit a placeholder summary
  pub(crate) fn init_first_pass(
    &mut self, maybe_pass1_log_base_q: Option<i64>,
  ) {
    if let Some(pass1_log_base_q) = maybe_pass1_log_base_q {
      assert_eq!(self.twopass_state, PASS_SINGLE);
      // Pick first-pass qi for scale calculations.
      self.pass1_log_base_q = pass1_log_base_q;
    } else {
      debug_assert!(self.twopass_state == PASS_2);
    }
    self.twopass_state += PASS_1;
  }

  // Prepare a placeholder summary
  fn emit_placeholder_summary(&mut self) -> &[u8] {
    // Fill in dummy summary values.
    let mut cur_pos = 0;
    let summary_size = self.summary_size();
    cur_pos = self.buffer_val(TWOPASS_MAGIC as i64, 4, cur_pos);
    cur_pos = self.buffer_val(self.twopass_version() as i64, 4, cur_pos);
    cur_pos = self.buffer_val(0, summary_size - 8, cur_pos);
    debug_assert!(cur_pos == summary_size);
    self.pass1_data_retrieved = true;
    &self.pass1_buffer[..cur_pos]
  }

  // Frame-specific pass data
  pub(crate) fn emit_frame_data(&mut self) -> Option<&[u8]> {
    let mut cur_pos = 0;
    let fti = self.prev_metrics.fti;
    if fti < FRAME_NSUBTYPES {
      self.scale_sum[fti] += bexp_q24(self.prev_metrics.log_scale_q24);
    }
    if self.prev_metrics.show_frame {
      self.ntus += 1;
    }
    // If we have encoded too many frames, prevent us from reaching the
    //  ready state required to encode more.
    if self.nencoded_frames + self.nsef_frames >= i32::MAX as i64 {
      None?
    }
    // Show Existing Frame frames are coded as the number of sub-types.
    let file_fti = if fti == FRAME_SUBTYPE_SEF {
      self.twopass_nsubtypes
    } else {
      debug_assert!(fti < self.twopass_nsubtypes);
      fti
    };
    cur_pos = self.buffer_val(
      ((self.prev_metrics.show_frame as i64) << 31) | file_fti as i64,
      4,
      cur_pos,
    );
    cur_pos =
      self.buffer_val(self.prev_metrics.log_scale_q24 as i64, 4, cur_pos);
    // Show Existing Frame frames carry a negative frame number.
    let fields = match self.prev_metrics.fp {
      Some(fp) => fp.to_fields(),
      None => {
        let mut f = [0.; FP_STATS_NFIELDS];
        f[0] = -1.;
        f
      }
    };
    for v in fields {
      cur_pos = self.buffer_val(v.to_bits() as i64, 8, cur_pos);
    }
    debug_assert!(cur_pos == twopass_packet_sz(self.twopass_version()));
    self.pass1_data_retrieved = true;
    Some(&self.pass1_buffer[..cur_pos])
  }

  // Summary of the whole encoding process.
  pub(crate) fn emit_summary(&mut self) -> &[u8] {
    let mut cur_pos = 0;
    let nsubtypes = self.twopass_nsubtypes;
    cur_pos = self.buffer_val(TWOPASS_MAGIC as i64, 4, cur_pos);
    cur_pos = self.buffer_val(self.twopass_version() as i64, 4, cur_pos);
    cur_pos = self.buffer_val(self.ntus as i64, 4, cur_pos);
    for fti in (0..nsubtypes).chain(std::iter::once(FRAME_SUBTYPE_SEF)) {
      cur_pos = self.buffer_val(self.nframes[fti] as i64, 4, cur_pos);
    }
    for fti in 0..nsubtypes {
      cur_pos = self.buffer_val(self.exp[fti] as i64, 1, cur_pos);
    }
    for fti in 0..nsubtypes {
      cur_pos = self.buffer_val(self.scale_sum[fti], 8, cur_pos);
    }
    debug_assert!(cur_pos == self.summary_size());
    self.pass1_summary_retrieved = true;
    &self.pass1_buffer[..cur_pos]
  }

  // Emit either summary or frame-specific data depending on the previous call
  pub(crate) fn twopass_out(
    &mut self, done_processing: bool,
  ) -> Option<&[u8]> {
    if !self.pass1_data_retrieved {
      if self.twopass_state != PASS_1 && self.twopass_state != PASS_2_PLUS_1 {
        Some(self.emit_placeholder_summary())
      } else {
        self.emit_frame_data()
      }
    } else if done_processing && !self.pass1_summary_retrieved {
      Some(self.emit_summary())
    } else {
      // The data for this frame has already been retrieved.
      None
    }
  }

  // Initialize the rate control for second pass encoding
  pub(crate) fn init_second_pass(&mut self) {
    if self.twopass_state == PASS_SINGLE || self.twopass_state == PASS_1 {
      // Initialize the second pass.
      self.twopass_state += PASS_2;
      // If the user requested a finite buffer, reserve the space required for
      //  it.
      if self.reservoir_frame_delay_is_set {
        debug_assert!(self.reservoir_frame_delay > 0);
        // reservoir_frame_delay counts in TUs, but RCFrameMetrics are stored
        //  per frame (including Show Existing Frame frames).
        // When re-ordering, we will have more frames than TUs.
        // How many more?
        // That depends on the re-ordering scheme used.
        // Doubling the number of TUs and adding a fixed latency equal to the
        //  maximum number of reference frames we can store should be
        //  sufficient for any reasonable scheme, and keeps this code from
        //  depending too closely on the details of the scheme currently used
        //  by rav1e.
        let nmetrics = (self.reservoir_frame_delay as usize) * 2 + 8;
        self.frame_metrics.reserve_exact(nmetrics);
        self.frame_metrics.resize(nmetrics, RCFrameMetrics::new());
      }
    }
  }

  pub(crate) fn setup_second_pass(&mut self, s: &RCSummary) {
    self.ntus_total = s.ntus;
    self.ntus_left = s.ntus;
    self.nframes_total = s.nframes;
    self.nframes_left = s.nframes;
    self.nframes_total_total = s.nframes.iter().sum();
    // SAH: is_short_clip counts the frames of the first pass.
    self.pass2_short_clip = s.ntus < SHORT_CLIP_FRAMES;
    if self.frame_metrics.is_empty() {
      self.reservoir_frame_delay = s.ntus;
      self.scale_window_nframes = self.nframes_total;
      self.scale_window_sum = s.scale_sum;
      self.reservoir_max =
        self.bits_per_tu * (self.reservoir_frame_delay as i64);
      self.reservoir_target = (self.reservoir_max + 1) >> 1;
      self.reservoir_fullness = self.reservoir_target;
    } else {
      self.reservoir_frame_delay = self.reservoir_frame_delay.min(s.ntus);
    }
    self.exp = s.exp;
    if s.file_nsubtypes != 0 {
      self.des.file_nsubtypes = s.file_nsubtypes;
    }
    if s.file_version != 0 {
      self.des.file_version = s.file_version;
    }
  }

  // Parse the rate control summary
  //
  // It returns the amount of data consumed in the process or
  // an empty error on parsing failure.
  fn twopass_parse_summary(&mut self, buf: &[u8]) -> Result<usize, String> {
    // Read the magic and version first: the version gives the summary size.
    let mut consumed = self.des.buffer_fill(buf, 0, 8);
    if self.des.pass2_buffer_fill < 8 {
      return Ok(consumed);
    }
    let summary_size = self.des.buffered_header_sz();
    consumed = self.des.buffer_fill(buf, consumed, summary_size);
    if self.des.pass2_buffer_fill >= summary_size {
      self.des.pass2_buffer_pos = 0;

      let s = self.des.parse_summary()?;

      self.setup_second_pass(&s);

      // Got a valid header.
      // Set up pass 2.
      // Clear the header data from the buffer to make room for the
      //  packet data.
      self.des.pass2_buffer_fill = 0;
    }

    Ok(consumed)
  }

  // Return the size of the first buffer twopass_in expects
  //
  // It is the summary size (constant) + the number of frame data packets
  // (variable depending on the configuration) it needs to starts encoding.
  pub(crate) fn twopass_first_packet_size(&self) -> usize {
    let frames_needed = if !self.frame_metrics.is_empty() {
      // If we're not using whole-file buffering, we need at least one
      //  frame per buffer slot.
      self.reservoir_frame_delay as usize
    } else {
      // Otherwise we need just one.
      1
    };

    // The summary of a different version than the one we write is accepted
    //  too; any extra or missing bytes are accounted for as they are
    //  consumed.
    self.summary_size()
      + frames_needed * twopass_packet_sz(self.twopass_version())
  }

  // Return the number of frame data packets to be parsed before
  // the encoding process can continue.
  pub(crate) fn twopass_in_frames_needed(&self) -> i32 {
    if self.target_bitrate <= 0 {
      return 0;
    }
    if self.frame_metrics.is_empty() {
      // SAH: svt_av1_init_second_pass / libaom: av1_init_second_pass
      //  read the whole stats record before the first frame.
      let total = self.nframes_total_total as usize;
      if total > 0 && self.pass2_stats.len() < total {
        return (total - self.pass2_stats.len()) as i32;
      }
      return i32::from(!self.pass2_data_ready);
    }
    let mut cur_scale_window_nframes = 0;
    let mut cur_nframes_left = 0;
    for fti in 0..=FRAME_NSUBTYPES {
      cur_scale_window_nframes += self.scale_window_nframes[fti];
      cur_nframes_left += self.nframes_left[fti];
    }

    (self.reservoir_frame_delay - self.scale_window_ntus)
      .clamp(0, cur_nframes_left - cur_scale_window_nframes)
  }

  // SAH: svt_av1_init_second_pass / libaom: av1_init_second_pass
  fn pass2_whole_file_push(
    &mut self, m: RCFrameMetrics,
  ) -> Result<(), String> {
    let total = self.nframes_total_total as usize;
    if total == 0 {
      self.cur_metrics = m;
      self.pass2_data_ready = true;
      return Ok(());
    }
    if self.pass2_stats.len() >= total {
      return Err("Read more frames than the summary holds".to_string());
    }
    self.pass2_stats.push(m);
    if self.pass2_stats.len() == total {
      if let Some(&cur) = self.pass2_stats.get(self.pass2_stats_pos) {
        self.cur_metrics = cur;
        self.pass2_data_ready = true;
      }
    }
    Ok(())
  }

  pub(crate) fn parse_frame_data_packet(
    &mut self, buf: &[u8],
  ) -> Result<(), String> {
    let packet_sz = self.des.packet_sz();
    if buf.len() != packet_sz {
      return Err("Incorrect buffer size".to_string());
    }

    self.des.buffer_fill(buf, 0, packet_sz);
    self.des.pass2_buffer_pos = 0;
    let m = self.des.parse_metrics()?;
    self.des.pass2_buffer_fill = 0;

    if self.frame_metrics.is_empty() {
      // We're using a whole-file buffer.
      self.pass2_whole_file_push(m)?;
    } else {
      // Safety check
      let frames_needed = self.twopass_in_frames_needed();

      if frames_needed > 0 {
        if self.nframe_metrics >= self.frame_metrics.len() {
          return Err(
            "Read too many frames without finding enough TUs".to_string(),
          );
        }

        let mut fmi = self.frame_metrics_head + self.nframe_metrics;
        if fmi >= self.frame_metrics.len() {
          fmi -= self.frame_metrics.len();
        }
        self.nframe_metrics += 1;
        self.frame_metrics[fmi] = m;
        // And accumulate the statistics over the window.
        self.scale_window_nframes[m.fti] += 1;
        if m.fti < FRAME_NSUBTYPES {
          self.scale_window_sum[m.fti] += bexp_q24(m.log_scale_q24);
        }
        if m.show_frame {
          self.scale_window_ntus += 1;
        }
        if frames_needed == 1 {
          self.pass2_data_ready = true;
          self.cur_metrics = self.frame_metrics[self.frame_metrics_head];
        }
      } else {
        return Err("No frames needed".to_string());
      }
    }

    Ok(())
  }

  // Parse the rate control per-frame data
  //
  // If no buffer is passed return the amount of data it expects
  // to consume next.
  //
  // If a properly sized buffer is passed it returns the amount of data
  // consumed in the process or an empty error on parsing failure.
  fn twopass_parse_frame_data(
    &mut self, maybe_buf: Option<&[u8]>, mut consumed: usize,
  ) -> Result<usize, String> {
    {
      if self.frame_metrics.is_empty() {
        // We're using a whole-file buffer.
        if let Some(buf) = maybe_buf {
          while !self.pass2_data_ready {
            let packet_sz = self.des.packet_sz();
            consumed = self.des.buffer_fill(buf, consumed, packet_sz);
            if self.des.pass2_buffer_fill >= packet_sz {
              self.des.pass2_buffer_pos = 0;
              // Read metrics for the next frame.
              let m = self.des.parse_metrics()?;
              // Clear the buffer for the next frame.
              self.des.pass2_buffer_fill = 0;
              self.pass2_whole_file_push(m)?;
            } else {
              // Go back for more data.
              break;
            }
          }
        } else {
          let needed = self.twopass_in_frames_needed().max(1) as usize;
          return Ok(
            self.des.packet_sz() * needed - self.des.pass2_buffer_fill,
          );
        }
      } else {
        // We're using a finite buffer.
        let mut cur_scale_window_nframes = 0;
        let mut cur_nframes_left = 0;

        for fti in 0..=FRAME_NSUBTYPES {
          cur_scale_window_nframes += self.scale_window_nframes[fti];
          cur_nframes_left += self.nframes_left[fti];
        }

        let mut frames_needed = self.twopass_in_frames_needed();
        while frames_needed > 0 {
          if let Some(buf) = maybe_buf {
            let packet_sz = self.des.packet_sz();
            consumed = self.des.buffer_fill(buf, consumed, packet_sz);
            if self.des.pass2_buffer_fill >= packet_sz {
              self.des.pass2_buffer_pos = 0;
              // Read the metrics for the next frame.
              let m = self.des.parse_metrics()?;
              // Add them to the circular buffer.
              if self.nframe_metrics >= self.frame_metrics.len() {
                return Err(
                  "Read too many frames without finding enough TUs"
                    .to_string(),
                );
              }
              let mut fmi = self.frame_metrics_head + self.nframe_metrics;
              if fmi >= self.frame_metrics.len() {
                fmi -= self.frame_metrics.len();
              }
              self.nframe_metrics += 1;
              self.frame_metrics[fmi] = m;
              // And accumulate the statistics over the window.
              self.scale_window_nframes[m.fti] += 1;
              cur_scale_window_nframes += 1;
              if m.fti < FRAME_NSUBTYPES {
                self.scale_window_sum[m.fti] += bexp_q24(m.log_scale_q24);
              }
              if m.show_frame {
                self.scale_window_ntus += 1;
              }
              frames_needed = (self.reservoir_frame_delay
                - self.scale_window_ntus)
                .clamp(0, cur_nframes_left - cur_scale_window_nframes);
              // Clear the buffer for the next frame.
              self.des.pass2_buffer_fill = 0;
            } else {
              // Go back for more data.
              break;
            }
          } else {
            return Ok(
              self.des.packet_sz() * (frames_needed as usize)
                - self.des.pass2_buffer_fill,
            );
          }
        }
        // If we've got all the frames we need, fill in the current metrics.
        // We're ready to go.
        if frames_needed <= 0 {
          self.cur_metrics = self.frame_metrics[self.frame_metrics_head];
          // Mark us ready for the next frame.
          self.pass2_data_ready = true;
        }
      }
    }

    Ok(consumed)
  }

  // If called without a buffer it will return the size of the next
  // buffer it expects.
  //
  // If called with a buffer it will consume it fully.
  // It returns Ok(0) if the buffer had been parsed or Err(())
  // if the buffer hadn't been enough or other errors happened.
  pub(crate) fn twopass_in(
    &mut self, maybe_buf: Option<&[u8]>,
  ) -> Result<usize, String> {
    let mut consumed = 0;
    self.init_second_pass();
    // If we haven't got a valid summary header yet, try to parse one.
    if self.nframes_total[FRAME_SUBTYPE_I] == 0 {
      self.pass2_data_ready = false;
      if let Some(buf) = maybe_buf {
        consumed = self.twopass_parse_summary(buf)?
      } else {
        return Ok(self.twopass_first_packet_size());
      }
    }
    if self.nframes_total[FRAME_SUBTYPE_I] > 0 {
      if self.nencoded_frames + self.nsef_frames
        >= self.nframes_total_total as i64
      {
        // We don't want any more data after the last frame, and we don't want
        //  to allow any more frames to be encoded.
        self.pass2_data_ready = false;
      } else if !self.pass2_data_ready {
        return self.twopass_parse_frame_data(maybe_buf, consumed);
      }
    }
    Ok(consumed)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn twopass_trial_only_for_first_frame_of_subtype() {
    // The references re-fit the bits model after each coded frame instead of
    //  re-measuring the final frame, so only a subtype's first frame, which
    //  has no measured scale yet, takes a trial encode.
    let mut rc = RCState::new(64, 64, 30, 1, 180_000, None, 0, 30, None, true);
    rc.nframes[FRAME_SUBTYPE_P] = 2;
    rc.nframes_left[FRAME_SUBTYPE_P] = 1;
    rc.nframes_left[FRAME_SUBTYPE_SEF] = 3;
    for pass in [PASS_SINGLE, PASS_2, PASS_2_PLUS_1] {
      rc.twopass_state = pass;
      assert!(!rc.needs_trial_encode(FRAME_SUBTYPE_P));
      assert!(rc.needs_trial_encode(FRAME_SUBTYPE_B0));
    }
  }

  fn assert_close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
  }

  #[test]
  fn twopass_rate_correction_factor_update() {
    // Twice the estimate: 200%, damped by 0.25 + 0.5 * log10(2) = 0.4005 to
    //  140%.
    assert_close(update_rate_correction_factor(1.0, 10_000, 20_000), 1.4);
    // Half the estimate: 100 / 50 = 2, 1 + 1 * 0.4005 = 1.4005, and
    //  1 / 1.4005 = 0.714 truncates to 71%.
    assert_close(update_rate_correction_factor(1.0, 10_000, 5_000), 0.71);
    // A tenth is clamped to 25%: limit 0.25 + 0.5 * log10(4) = 0.5510,
    //  1 + 3 * 0.5510 = 2.6531, and 1 / 2.6531 = 0.3769 truncates to 37%.
    assert_close(update_rate_correction_factor(1.0, 10_000, 1_000), 0.37);
    // The factor scales the estimate: 21000 / (2 * 10000) = 105%, damped by
    //  0.25 + 0.5 * log10(1.05) = 0.2606 to 101.3, truncated to 101%.
    assert_close(update_rate_correction_factor(2.0, 10_000, 21_000), 2.02);
    // Within 99..=101% the factor stays.
    assert_close(update_rate_correction_factor(1.0, 10_000, 10_090), 1.0);
    assert_close(update_rate_correction_factor(1.0, 10_000, 9_950), 1.0);
    // An estimate at the frame overhead floor is not a measurement.
    assert_close(update_rate_correction_factor(1.0, 150, 90_000), 1.0);
    // 2500% is damped by the full limit 0.75 to 1900%, then capped at 50.
    assert_close(update_rate_correction_factor(40.0, 1_000, 1_000_000), 50.0);
    // And the floor holds on the way down.
    assert_close(update_rate_correction_factor(0.006, 10_000_000, 1), 0.005);
  }

  #[test]
  fn twopass_rate_correction_factor_multiplies_estimate() {
    assert_eq!(log_rate_correction_factor(1.0), 0);
    assert_eq!(log_rate_correction_factor(2.0), 1 << 57);
    assert_eq!(log_rate_correction_factor(0.5), -(1 << 57));
  }

  fn target(
    base: i64, off: i64, left: i32, fast: i64, avg: i64, kf_gf_arf: bool,
  ) -> (i64, i64) {
    let t = vbr_rate_correction(base, off, left, fast, avg, kf_gf_arf);
    assert_eq!(t.base, base);
    (t.target, t.fast_extra)
  }

  #[test]
  fn twopass_vbr_rate_correction_bounds_each_frame() {
    // Spread over 16 of 40 frames left: 48000 / 16 = 3000, under the cap.
    assert_eq!(target(10_000, 48_000, 40, 0, 8_000, false), (13_000, 0));
    // 240000 / 16 = 15000 is capped at 50% of the 10000 target.
    assert_eq!(target(10_000, -240_000, 40, 0, 8_000, false), (5_000, 0));
    // Four frames left: 12000 / 4 = 3000.
    assert_eq!(target(10_000, 12_000, 4, 0, 8_000, true), (13_000, 0));
    // The last frame still only moves by half its target.
    assert_eq!(target(10_000, -1_000_000, 1, 0, 8_000, false), (5_000, 0));
    assert_eq!(target(10_000, 1_000_000, 1, 0, 8_000, false), (15_000, 0));
    // No frames left in the stats: no correction.
    assert_eq!(target(10_000, 50_000, 0, 0, 8_000, false), (10_000, 0));
    // The division truncates toward zero before the absolute value.
    assert_eq!(target(10_000, -17, 16, 0, 8_000, false), (9_999, 0));
    assert_eq!(target(10_000, -15, 16, 0, 8_000, false), (10_000, 0));
  }

  #[test]
  fn twopass_vbr_rate_correction_fast_pool() {
    // one_frame_bits = max(8000, 10000) = 10000; min(20000, 10000) = 10000;
    //  min(10000, max(10000 / 8, 20000 / 8)) = 2500.
    assert_eq!(target(10_000, 0, 40, 20_000, 8_000, false), (12_500, 2_500));
    // Key, golden and ARF frames do not draw on the pool.
    assert_eq!(target(10_000, 0, 40, 20_000, 8_000, true), (10_000, 0));
    // A small pool is spent at once: min(1000, max(1250, 125)) = 1000.
    assert_eq!(target(10_000, 0, 40, 1_000, 8_000, false), (11_000, 1_000));
    // The pool is added after the bounded correction:
    //  target 5000, one_frame_bits = max(8000, 5000) = 8000,
    //  min(64000, 8000) = 8000, min(8000, max(1000, 8000)) = 8000.
    assert_eq!(
      target(10_000, -240_000, 40, 64_000, 8_000, false),
      (13_000, 8_000)
    );
  }

  #[test]
  fn twopass_rate_error_estimate_and_fast_pool() {
    assert_eq!(rate_error_estimate(5_000, 100_000), 5);
    assert_eq!(rate_error_estimate(99, 10_000), 0);
    assert_eq!(rate_error_estimate(-150, 10_000), -1);
    assert_eq!(rate_error_estimate(-3_000_000, 1_000_000), -100);
    assert_eq!(rate_error_estimate(3_000_000, 1_000_000), 100);
    assert_eq!(rate_error_estimate(123, 0), 0);
    // Threshold is half the base target: 5000 - 2000 = 3000 joins the pool.
    assert_eq!(fast_undershoot_pool(0, 10_000, 2_000, 3, 8_000), 3_000);
    // The pool holds at most four average frames.
    assert_eq!(fast_undershoot_pool(31_000, 10_000, 2_000, 3, 8_000), 32_000);
    // No undershoot of the stream, or no large undershoot of the frame.
    assert_eq!(fast_undershoot_pool(700, 10_000, 2_000, 0, 8_000), 700);
    assert_eq!(fast_undershoot_pool(700, 10_000, 5_000, 9, 8_000), 700);
  }

  #[test]
  fn twopass_max_frame_bandwidth() {
    // 120 x 68 macroblocks at 250 bits is 2,040,000, above the 1080p floor.
    assert_eq!(max_frame_bandwidth(1920, 1080, 9_000), 2_040_000);
    // 40 x 23 macroblocks give 230,000 and the floor 2,025,000; 2000% of a
    //  200,000-bit average frame is 4,000,000.
    assert_eq!(max_frame_bandwidth(640, 360, 200_000), 4_000_000);
    // 4 x 4 macroblocks: the 1080p floor.
    assert_eq!(max_frame_bandwidth(64, 64, 6_000), 2_025_000);
  }

  #[test]
  fn twopass_frame_size_bounds() {
    // 25% of 10,000 either side.
    assert_eq!(frame_size_bounds(10_000, 2_025_000), (7_500, 12_500));
    // The tolerance is at least 100 bits.
    assert_eq!(frame_size_bounds(200, 2_025_000), (100, 300));
    assert_eq!(frame_size_bounds(0, 2_025_000), (0, 100));
    // The upper bound stops at the maximum frame size.
    assert_eq!(
      frame_size_bounds(3_000_000, 2_025_000),
      (2_250_000, 2_025_000)
    );
    // A zero upper bound is lifted to 1.
    assert_eq!(frame_size_bounds(0, 0), (0, 1));
  }

  #[test]
  fn twopass_recode_loop_test() {
    let mfb = 2_025_000;
    // Key, golden and ARF frames recode outside their bounds while q can
    //  still move that way.
    assert!(recode_loop_test(13_000, 12_500, 7_500, 100, 150, 50, true, mfb));
    assert!(!recode_loop_test(13_000, 12_500, 7_500, 150, 150, 50, true, mfb));
    assert!(recode_loop_test(7_000, 12_500, 7_500, 100, 150, 50, true, mfb));
    assert!(!recode_loop_test(7_000, 12_500, 7_500, 50, 150, 50, true, mfb));
    assert!(!recode_loop_test(10_000, 12_500, 7_500, 100, 150, 50, true, mfb));
    // Other frames recode only at the maximum frame size.
    assert!(!recode_loop_test(
      13_000, 12_500, 7_500, 100, 150, 50, false, mfb
    ));
    assert!(!recode_loop_test(7_000, 12_500, 7_500, 100, 150, 50, false, mfb));
    assert!(recode_loop_test(mfb, 12_500, 7_500, 100, 150, 50, false, mfb));
  }

  #[test]
  fn twopass_group_rc_factor() {
    // No drift: the model as it is.
    assert_close(group_rc_factor(0, 180_000), 1.0);
    // Bits left over: 10% of a second's bits gives 0.9, and the weight stops
    //  at 0.75.
    assert_close(group_rc_factor(18_000, 180_000), 0.9);
    assert_close(group_rc_factor(90_000, 180_000), 0.75);
    // Overspent: 50% gives 1.5; the error is truncated to whole percent and
    //  clamped to 100, so the weight stops at 2.
    assert_close(group_rc_factor(-90_000, 180_000), 1.5);
    assert_close(group_rc_factor(-179_999, 180_000), 1.99);
    assert_close(group_rc_factor(-360_000, 180_000), 2.0);
  }

  // A second-pass P frame coded at base index 100 with the given active
  //  quality bounds, whose target is what the model expects at that index.
  fn recode_frame(rc: &RCState, bottom: i32, top: i32) -> QuantizerParameters {
    let fti = FRAME_SUBTYPE_P;
    let recode = Pass2Recode {
      log_cur_scale: rc.log_scale[fti],
      log_isqrt_mean_scale: 0,
      bit_depth: 8,
      chroma_sampling: ChromaSampling::Cs420,
      active_worst: top,
      top_index: top,
      bottom_index: bottom,
    };
    let log_q = rc.log_q_for_qindex(100, fti, &recode);
    let mut qps = QuantizerParameters::new_from_log_q(
      rc.unmodulate(log_q, fti, 0),
      log_q,
      8,
      ChromaSampling::Cs420,
      false,
      0,
    );
    assert_eq!(qps.ac_qi[0], 100);
    let log_estimate = rc.log_estimate(fti, recode.log_cur_scale, log_q);
    let estimate = bexp64(log_estimate);
    // Well above the frame overhead, so the factor learns from it.
    assert!(estimate > 4 * FRAME_OVERHEAD_BITS, "{estimate}");
    qps.pass2_recode = Some(recode);
    qps.pass2_target =
      Some(Pass2Target { base: estimate, target: estimate, fast_extra: 0 });
    qps.pass2_log_estimate = Some(log_estimate);
    qps
  }

  fn second_pass_rc() -> RCState {
    let mut rc = RCState::new(64, 64, 30, 1, 180_000, None, 0, 30, None, true);
    rc.twopass_state = PASS_2;
    rc
  }

  #[test]
  fn twopass_recode_within_bounds_or_at_limit() {
    let mut rc = second_pass_rc();
    let p = FRAME_SUBTYPE_P;
    let qps = recode_frame(&rc, 50, 150);
    let target = qps.pass2_target.unwrap().target;
    // Within 25% of the target: kept.
    let mut state = RecodeLoop::default();
    assert!(rc.pass2_recode(&qps, p, target * 5 / 4, &mut state).is_none());
    // The lower bound is the ceiling of 75%.
    assert!(rc
      .pass2_recode(&qps, p, (3 * target + 3) / 4, &mut state)
      .is_none());
    // Twice the target at the worst quality allowed: kept, since q_high is
    //  the top index and the frame is below the maximum frame size.
    let qps = recode_frame(&rc, 50, 100);
    let mut state = RecodeLoop::default();
    assert!(rc.pass2_recode(&qps, p, 2 * target, &mut state).is_none());
    // A B frame twice its target is not recoded at all.
    let qps = recode_frame(&rc, 50, 150);
    let mut state = RecodeLoop::default();
    assert!(rc
      .pass2_recode(&qps, FRAME_SUBTYPE_B0, 2 * target, &mut state)
      .is_none());
    assert_eq!(state.loop_count, 0);
    assert_close(rc.pass2_rcf[p], 1.0);
  }

  #[test]
  fn twopass_recode_overshoot_then_settle() {
    let mut rc = second_pass_rc();
    let p = FRAME_SUBTYPE_P;
    let qps = recode_frame(&rc, 50, 150);
    let target = qps.pass2_target.unwrap().target;
    let mut state = RecodeLoop::default();
    // Twice the estimate: the factor goes to 1.4 (see
    //  twopass_rate_correction_factor_update), q_low rises past 100, and the
    //  regulated index, which needs fewer bits, lies in 101..=150.
    let next = rc.pass2_recode(&qps, p, 2 * target, &mut state).unwrap();
    let q = i32::from(next.ac_qi[0]);
    assert!((101..=150).contains(&q), "{q}");
    assert_eq!((state.q_low, state.q_high), (101, 150));
    assert!(state.overshoot_seen && !state.undershoot_seen);
    assert_eq!(state.loop_count, 1);
    assert_close(rc.pass2_rcf[p], 1.4);
    assert_eq!(next.pass2_target, qps.pass2_target);
    // The second attempt lands within bounds: the loop ends there.
    assert!(rc.pass2_recode(&next, p, target, &mut state).is_none());
  }

  #[test]
  fn twopass_recode_undershoot() {
    let mut rc = second_pass_rc();
    let p = FRAME_SUBTYPE_P;
    let qps = recode_frame(&rc, 50, 150);
    let target = qps.pass2_target.unwrap().target;
    let mut state = RecodeLoop::default();
    // Half the estimate, rounded up so it is 50% in whole percent: the factor
    //  goes to 0.71, q_high drops below 100 and the index lies in 50..=99.
    let next = rc.pass2_recode(&qps, p, (target + 1) / 2, &mut state).unwrap();
    let q = i32::from(next.ac_qi[0]);
    assert!((50..=99).contains(&q), "{q}");
    assert_eq!((state.q_low, state.q_high), (50, 99));
    assert!(state.undershoot_seen && !state.overshoot_seen);
    assert_close(rc.pass2_rcf[p], 0.71);
  }

  #[test]
  fn twopass_recode_lifts_q_high_at_max_frame_size() {
    let mut rc = second_pass_rc();
    let p = FRAME_SUBTYPE_P;
    assert_eq!(rc.max_frame_bandwidth, 2_025_000);
    let qps = recode_frame(&rc, 50, 150);
    // An earlier undershoot brought q_high down to the 100 just coded.
    let mut state = RecodeLoop {
      q_low: 50,
      q_high: 100,
      undershoot_seen: true,
      overshoot_seen: false,
      loop_count: 1,
    };
    // At q_high with twice the maximum frame size, q_high moves to the first
    //  index whose AC quantizer reaches 2 x ac_q(100) = 224: index 143 (227;
    //  index 142 is 223). q_low becomes 101, and with both overshoot and
    //  undershoot seen the next index bisects: (143 + 101 + 1) / 2 = 122.
    let next = rc.pass2_recode(&qps, p, 2 * 2_025_000, &mut state).unwrap();
    assert_eq!((state.q_low, state.q_high), (101, 143));
    assert_eq!(next.ac_qi[0], 122);
    assert_eq!(state.loop_count, 2);
  }

  #[test]
  fn twopass_calculate_boost_bits() {
    // 820 x 120000 / (4 x 100 + 820) = 80655.7.
    assert_eq!(calculate_boost_bits(4, 820, 120_000), 80655);
    // A boost over 1023 scales both terms by boost >> 10 = 2:
    //  1024 x 100000 / ((3 x 100 + 2048) / 2) = 87223.2.
    assert_eq!(calculate_boost_bits(3, 2048, 100_000), 87223);
    assert_eq!(calculate_boost_bits(0, 500, 100_000), 100_000);
    assert_eq!(calculate_boost_bits(4, 0, 100_000), 0);
  }

  #[test]
  fn twopass_allocate_gf_group_bits() {
    // Coding order of a 4-frame group: ARF (layer 1), internal ARF (layer
    //  2), leaf, show-existing, leaf, show-existing. The base share is
    //  (10000 - 6000) / 4 = 1000; layer 1 takes 0.70 of the 6000 ARF bits
    //  and the top ARF layer the remaining 1800.
    let depths = [Some(1), Some(2), Some(3), None, Some(3), None];
    assert_eq!(
      allocate_gf_group_bits(10_000, 6_000, 4, &depths, true),
      vec![5200, 2800, 1000, 0, 1000, 0]
    );
    // Without an ARF every coded frame takes the equal share.
    assert_eq!(
      allocate_gf_group_bits(4_000, 0, 4, &[Some(1), Some(3)], false),
      vec![1000, 1000]
    );
  }

  #[test]
  fn twopass_calculate_total_gf_group_bits() {
    // 100000 x 10 / 50 = 20000, capped at 3000 x 4.
    assert_eq!(
      calculate_total_gf_group_bits(100_000, 50.0, 10.0, 3000, 4),
      12000
    );
    assert_eq!(
      calculate_total_gf_group_bits(100_000, 50.0, 10.0, 10_000, 4),
      20000
    );
  }

  fn first_pass_frame(intra_error: f64, coded_error: f64) -> FirstPassFrame {
    FirstPassFrame {
      intra_error,
      coded_error,
      sr_coded_error: coded_error,
      zero_motion_pct: 0.5,
      zero_motion_factor: 0.5,
      decay_rate: 1.0,
      mv_in_out: 0.0,
    }
  }

  #[test]
  fn twopass_calc_arf_boost() {
    // Each frame boosts 1000 / 100 x 12.5 x 0.5 = 62.5, capped at
    //  90 x 0.5 = 45: 100 + 2 x 45 forward and 2 x 45 backward.
    let frames = [first_pass_frame(1000.0, 100.0); 4];
    assert_eq!(calc_arf_boost(&frames[2..], &frames[..2], 2, 2, 0.0), 280);
  }

  #[test]
  fn twopass_kf_boost() {
    // At q 100 the correction is 2.0; each frame boosts
    //  (1000 / 10 + 40) x 2 = 280, capped at 128 x 2 = 256, with a zero
    //  motion factor of 0.75 + 0.5 / 2 = 1. Frames count while their
    //  index is at most twice the longest group.
    let frames = [first_pass_frame(1000.0, 10.0); 9];
    assert_eq!(kf_boost(&frames, 1000.0, 100.0, 4, 10), 9 * 256);
    assert_eq!(kf_boost(&frames, 1000.0, 100.0, 2, 10), 5 * 256);
  }

  #[test]
  fn twopass_display_order() {
    let m = |fti, show_frame| RCFrameMetrics {
      log_scale_q24: 0,
      fti,
      show_frame,
      fp: None,
    };
    let stats = [
      m(FRAME_SUBTYPE_I, true),
      m(FRAME_SUBTYPE_P, false),
      m(FRAME_SUBTYPE_B0, false),
      m(FRAME_SUBTYPE_B0 + 1, true),
      m(FRAME_SUBTYPE_SEF, true),
      m(FRAME_SUBTYPE_B0 + 1, true),
      m(FRAME_SUBTYPE_SEF, true),
    ];
    assert_eq!(display_order(&stats), vec![0, 4, 2, 1, 2, 3, 4]);
  }
}
