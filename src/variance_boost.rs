// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Variance boost: lower the quantizer of 64x64 superblocks whose 8x8
//! luma variance is low, so flat and dark areas keep their detail.
//!
//! Each superblock's quantizer index is coded in the stream with delta-q.
//! The rate-distortion trade-off follows the superblock's quantizer through
//! a per-superblock distortion scale (see [`SbQuantizers::dist_scale`]).

use crate::frame::Plane;
use crate::quantize::{ac_q, dc_q};
use crate::rdo::DistortionScale;
use crate::util::{CastFromPrimitive, Pixel};

/// Superblock edge length in pixels.
const SB_SIZE: usize = 64;
/// 8x8 subblocks in a superblock.
const SUBBLOCKS_IN_SB: usize = 64;
/// 8x8 subblocks in one octile of the sorted variances.
const SUBBLOCKS_IN_OCTILE: usize = SUBBLOCKS_IN_SB / 8;

// SAH: default variance boost settings.
const STRENGTH: usize = 2;
const OCTILE: usize = 5;

// SAH: VAR_BOOST_MAX_DELTAQ_RANGE, VAR_BOOST_MAX_PQ_DELTAQ_RANGE
const MAX_DELTAQ_RANGE: i32 = 80;
const MAX_PQ_DELTAQ_RANGE: i32 = 120;
// SAH: VAR_BOOST_MAX_QSTEP_RATIO_BOOST, VAR_BOOST_MAX_PQ_QSTEP_RATIO_BOOST
const MAX_QSTEP_RATIO_BOOST: f64 = 8.0;
const MAX_PQ_QSTEP_RATIO_BOOST: f64 = 14.0;

/// SAH: VARIANCE_PRECISION
const VARIANCE_PRECISION: u32 = 16;

/// Boost curve: the default curve, or the PQ (HDR) curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
  Default,
  Pq,
}

/// Frame kind used to pick the rate-distortion multiplier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RdFrameKind {
  Key,
  /// A frame at the base of the pyramid.
  AltRef,
  Inter,
}

/// Variance statistics of one superblock.
#[derive(Clone, Debug)]
pub struct SbStats {
  /// Variances of the 64 8x8 subblocks, in raster order.
  pub variances: [f64; SUBBLOCKS_IN_SB],
  /// Variance of the whole superblock.
  pub variance_64x64: f64,
  /// Mean of the whole superblock, scaled by 256.
  pub mean: u64,
}

/// Compute the statistics of one superblock.
///
/// `px(x, y)` returns the 8-bit luma sample at superblock coordinate
/// `(x, y)`, with both in `0..64`.
///
/// Like the reference, each 8x8 mean uses only rows 0, 2, 4 and 6.
// SAH: compute_b64_variance (BLOCK_MEAN_PREC_SUB)
pub fn sb_stats(px: impl Fn(usize, usize) -> u32) -> SbStats {
  let mut mean_8x8 = [0u64; 64];
  let mut msq_8x8 = [0u64; 64];
  for by in 0..8 {
    for bx in 0..8 {
      let mut sum = 0u64;
      let mut sum_sq = 0u64;
      for y in (0..8).step_by(2) {
        for x in 0..8 {
          let p = px(bx * 8 + x, by * 8 + y) as u64;
          sum += p;
          sum_sq += p * p;
        }
      }
      // SAH: svt_compute_sub_mean_8x8_c
      mean_8x8[by * 8 + bx] = sum << 3;
      // SAH: svt_aom_compute_sub_mean_squared_values_c
      msq_8x8[by * 8 + bx] = sum_sq << 11;
    }
  }

  let quad = |v: &[u64], first: usize, stride: usize| {
    (v[first] + v[first + 1] + v[first + stride] + v[first + stride + 1]) >> 2
  };

  let mut mean_16 = [0u64; 16];
  let mut msq_16 = [0u64; 16];
  for r in 0..4 {
    for c in 0..4 {
      let first = 16 * r + 2 * c;
      mean_16[4 * r + c] = quad(&mean_8x8, first, 8);
      msq_16[4 * r + c] = quad(&msq_8x8, first, 8);
    }
  }
  let mut mean_32 = [0u64; 4];
  let mut msq_32 = [0u64; 4];
  for r in 0..2 {
    for c in 0..2 {
      let first = 8 * r + 2 * c;
      mean_32[2 * r + c] = quad(&mean_16, first, 4);
      msq_32[2 * r + c] = quad(&msq_16, first, 4);
    }
  }
  let mean_64 = quad(&mean_32, 0, 2);
  let msq_64 = quad(&msq_32, 0, 2);

  let variance = |msq: u64, mean: u64| {
    msq.wrapping_sub(mean.wrapping_mul(mean)) as f64
      / (1u64 << VARIANCE_PRECISION) as f64
  };

  let mut variances = [0f64; SUBBLOCKS_IN_SB];
  for (v, (&msq, &mean)) in
    variances.iter_mut().zip(msq_8x8.iter().zip(&mean_8x8))
  {
    *v = variance(msq, mean);
  }

  SbStats {
    variances,
    variance_64x64: variance(msq_64, mean_64),
    mean: mean_64,
  }
}

/// Collect the statistics of every superblock of a luma plane, in raster
/// order. Samples outside the visible frame repeat the nearest edge sample.
pub fn frame_sb_stats<T: Pixel>(
  luma: &Plane<T>, width: usize, height: usize, bit_depth: usize,
  sb_width: usize, sb_height: usize,
) -> Vec<SbStats> {
  let stride = luma.cfg.stride;
  let data = luma.data_origin();
  let shift = bit_depth - 8;
  let mut stats = Vec::with_capacity(sb_width * sb_height);
  for sby in 0..sb_height {
    for sbx in 0..sb_width {
      let x0 = sbx * SB_SIZE;
      let y0 = sby * SB_SIZE;
      stats.push(sb_stats(|x, y| {
        let fx = (x0 + x).min(width - 1);
        let fy = (y0 + y).min(height - 1);
        u32::cast_from(data[fy * stride + fx]) >> shift
      }));
    }
  }
  stats
}

// SAH: svt_av1_convert_qindex_to_q_fp8
fn qindex_to_q_fp8(qindex: u8, bit_depth: usize) -> i32 {
  let q = ac_q(qindex, 0, bit_depth).get() as i32;
  match bit_depth {
    8 => q << 6,
    10 => q << 4,
    _ => q << 3,
  }
}

// SAH: svt_av1_compute_qdelta_fp
fn compute_qdelta_fp(
  qstart_fp8: i32, qtarget_fp8: i32, bit_depth: usize,
) -> i32 {
  let index_of = |target: i32| {
    let mut index = 255;
    for i in 0..255u8 {
      index = i as i32;
      if qindex_to_q_fp8(i, bit_depth) >= target {
        break;
      }
    }
    index
  };
  index_of(qtarget_fp8) - index_of(qstart_fp8)
}

/// The qindex boost of one superblock.
// SAH: av1_get_deltaq_sb_variance_boost
pub fn sb_boost(
  base_q_idx: u8, stats: &SbStats, bit_depth: usize, curve: Curve,
) -> i32 {
  let mut ordered = stats.variances;
  ordered.sort_by(|a, b| a.partial_cmp(b).unwrap());

  let mid_idx = OCTILE * SUBBLOCKS_IN_OCTILE - 1;
  let low_idx = (SUBBLOCKS_IN_OCTILE - 1).max(mid_idx - SUBBLOCKS_IN_OCTILE);
  let upp_idx = (SUBBLOCKS_IN_SB - 1).min(mid_idx + SUBBLOCKS_IN_OCTILE);

  let mut variance =
    (ordered[low_idx] + 2.0 * ordered[mid_idx] + ordered[upp_idx]) / 4.0;

  let min_variance = if curve == Curve::Pq { 0.25 } else { 1.0 };
  if variance < min_variance {
    variance = min_variance;
  }

  const STRENGTHS: [f64; 5] = [0.0, 0.4, 0.8, 1.2, 1.8];
  const STRENGTHS_PQ: [f64; 5] = [0.0, 0.65, 1.1, 1.6, 2.5];
  let strength = match curve {
    Curve::Default => STRENGTHS[STRENGTH],
    Curve::Pq => STRENGTHS_PQ[STRENGTH],
  };
  let mut qstep_ratio =
    1.018f64.powf(strength * (-10.0 * variance.log2() + 80.0));

  if curve == Curve::Pq && stats.mean <= 25000 {
    let mean = stats.mean as f64;
    let dark_attenuation_ratio =
      0.25 + 0.75 * ((mean * mean) / (25000.0 * 25000.0));
    let should_protect_block = stats.variance_64x64 > 256.0;
    if !should_protect_block {
      qstep_ratio = (qstep_ratio - 1.0) * dark_attenuation_ratio + 1.0;
    }
  }

  let max_ratio = match curve {
    Curve::Default => MAX_QSTEP_RATIO_BOOST,
    Curve::Pq => MAX_PQ_QSTEP_RATIO_BOOST,
  };
  qstep_ratio = qstep_ratio.clamp(1.0, max_ratio);

  let base_q = qindex_to_q_fp8(base_q_idx, bit_depth);
  let target_q = (base_q as f64 / qstep_ratio) as i32;
  let qdelta = compute_qdelta_fp(base_q, target_q, bit_depth);
  let base = base_q_idx as i32;
  let (boost, max_range) = match curve {
    Curve::Default => ((base + 200) * -qdelta / (255 + 200), MAX_DELTAQ_RANGE),
    Curve::Pq => ((base + 2000) * -qdelta / (255 + 2000), MAX_PQ_DELTAQ_RANGE),
  };
  boost.min(max_range)
}

/// The delta-q resolution for a base quantizer index, as `log2`.
// SAH: get_delta_q_res
pub fn delta_q_res_log2(qindex: u8) -> u8 {
  match qindex {
    160.. => 3,
    120.. => 2,
    80.. => 1,
    _ => 0,
  }
}

/// Apply the boosts and spread the superblock quantizers around their
/// midpoint, which becomes the frame's base quantizer index. Returns the
/// superblock quantizers and the new base.
// SAH: svt_av1_variance_adjust_qp
pub fn adjust_qp(
  base_q_idx: u8, boosts: &[i32], curve: Curve,
) -> (Vec<u8>, u8) {
  let max_range = match curve {
    Curve::Default => MAX_DELTAQ_RANGE,
    Curve::Pq => MAX_PQ_DELTAQ_RANGE,
  };
  let mut min_qindex = 255;
  let mut max_qindex = 0;
  let sb_q: Vec<i32> = boosts
    .iter()
    .map(|&boost| {
      let q = (base_q_idx as i32 - boost).clamp(1, 255);
      min_qindex = min_qindex.min(q);
      max_qindex = max_qindex.max(q);
      q
    })
    .collect();

  let range = (max_qindex - min_qindex).min(max_range);
  let normalized_base_q_idx = min_qindex + (range >> 1);

  let sb_q = sb_q
    .iter()
    .map(|&q| {
      let offset =
        (q - normalized_base_q_idx).min(max_range >> 1).max(-max_range >> 1);
      (normalized_base_q_idx + offset).clamp(1, 255) as u8
    })
    .collect();
  (sb_q, normalized_base_q_idx.clamp(1, 255) as u8)
}

/// Round each superblock quantizer to the delta-q resolution grid that
/// passes through the base quantizer index.
// SAH: svt_av1_normalize_sb_delta_q
pub fn normalize_sb_delta_q(base_q_idx: u8, res_log2: u8, sb_q: &mut [u8]) {
  let res = 1i32 << res_log2;
  if res == 1 {
    return;
  }
  let mask = !(res - 1);
  let remainder = base_q_idx as i32 & !mask;
  let adjustment = (res - remainder) - (res / 2);
  for q in sb_q.iter_mut() {
    let adjusted = (*q as i32 + adjustment).clamp(1, 255);
    let normalized = (adjusted & mask) + remainder;
    *q = if normalized == 0 { res as u8 } else { normalized as u8 };
  }
}

// SAH: def_kf_rd_multiplier, def_arf_rd_multiplier, def_inter_rd_multiplier,
// svt_aom_compute_rd_mult_based_on_qindex
fn rd_mult_based_on_qindex(
  qindex: u8, bit_depth: usize, kind: RdFrameKind,
) -> i64 {
  let q = dc_q(qindex, 0, bit_depth).get() as i64;
  let multiplier = match kind {
    RdFrameKind::Key => 3.3 + 0.0015 * q as f64,
    RdFrameKind::AltRef => 3.25 + 0.0015 * q as f64,
    RdFrameKind::Inter => 3.2 + 0.0015 * q as f64,
  };
  let rdmult = (multiplier * q as f64 * q as f64) as i64;
  let rdmult = match bit_depth {
    8 => rdmult,
    10 => (rdmult + (1 << 3)) >> 4,
    _ => (rdmult + (1 << 7)) >> 8,
  };
  rdmult.clamp(1, i32::MAX as i64)
}

/// The rate-distortion multiplier of a superblock, including the modulation
/// applied when the superblock quantizer differs from the frame's.
// SAH: svt_aom_compute_rd_mult, update_lambda
fn sb_rd_mult(
  qindex: u8, base_q_idx: u8, bit_depth: usize, kind: RdFrameKind,
) -> i64 {
  let rdmult = rd_mult_based_on_qindex(qindex, bit_depth, kind);
  let qdiff = qindex as i32 - base_q_idx as i32;
  let factor = match qdiff {
    ..=-8 => 90,
    -7..=-1 => 115,
    0 => 128,
    1..=8 => 135,
    _ => 150,
  };
  (rdmult * factor) >> 7
}

/// The ratio of the rate-distortion multipliers of a frame coded at
/// `new_q` and at `old_q`.
pub fn frame_rd_mult_ratio(
  new_q: u8, old_q: u8, bit_depth: usize, is_key: bool, pyramid_level: u64,
) -> f64 {
  let kind = if is_key {
    RdFrameKind::Key
  } else if pyramid_level == 0 {
    RdFrameKind::AltRef
  } else {
    RdFrameKind::Inter
  };
  rd_mult_based_on_qindex(new_q, bit_depth, kind) as f64
    / rd_mult_based_on_qindex(old_q, bit_depth, kind) as f64
}

/// Scale for the distortion of a superblock coded at `qindex`, so that
/// minimizing `D * scale + lambda * R` with the frame lambda equals
/// minimizing `D + lambda_sb * R` with the superblock's lambda.
pub fn sb_dist_scale(
  qindex: u8, base_q_idx: u8, bit_depth: usize, kind: RdFrameKind,
) -> DistortionScale {
  let base = sb_rd_mult(base_q_idx, base_q_idx, bit_depth, kind);
  let sb = sb_rd_mult(qindex, base_q_idx, bit_depth, kind);
  DistortionScale::new(base as u64, sb as u64)
}

/// Lookahead propagation statistics of a frame on 8x8 importance blocks:
/// each block's own (intra) cost and the cost that later frames inherit
/// from it.
pub struct TemporalStats<'a> {
  pub intra_costs: &'a [u32],
  pub importances: &'a [f32],
  /// Width and height in 8x8 blocks.
  pub w: usize,
  pub h: usize,
}

/// Superblock and lambda-block sizes in 8x8 importance blocks.
const SB_IN_IMP_B: usize = SB_SIZE / 8;
const TPL_BLOCK_IN_IMP_B: usize = 2;

/// Base rate-distortion multiplier factor of a lambda block.
// SAH: generate_lambda_scaling_factor (c)
const TPL_LAMBDA_BASE: f64 = 1.2;

impl TemporalStats<'_> {
  /// Own cost and inherited cost summed over a rectangle of 8x8 blocks.
  fn sums(&self, x0: usize, y0: usize, w: usize, h: usize) -> (f64, f64) {
    let mut own = 0.0;
    let mut inherited = 0.0;
    for y in y0..(y0 + h).min(self.h) {
      for x in x0..(x0 + w).min(self.w) {
        own += f64::from(self.intra_costs[y * self.w + x]);
        inherited += f64::from(self.importances[y * self.w + x]);
      }
    }
    (own, inherited)
  }

  /// The share of a frame's total cost that is its own, `r0`.
  // SAH: tpl_mc_flow_synthesizer (r0)
  fn r0(&self) -> f64 {
    let (own, inherited) = self.sums(0, 0, self.w, self.h);
    let count = (self.w * self.h).max(1) as f64;
    let max = self.importances.iter().fold(0f32, |m, &v| m.max(v)) as f64;
    if own + inherited <= 0.0 {
      return 1.0;
    }
    // Outliers responsible for most of the propagation make it unreliable.
    if max > (inherited / count) * 100.0 && max > inherited * 0.9 {
      return 1.0;
    }
    own / (own + inherited)
  }
}

/// The share of a rectangle's cost that is its own, `rk`, if it has any.
fn rk(own: f64, inherited: f64) -> Option<f64> {
  (own > 0.0).then(|| own / (own + inherited))
}

/// Propagation results of the reconstruction-based temporal dependency
/// model for one frame.
#[derive(Clone, Debug)]
pub struct TplSbModel {
  /// Propagation strength of each superblock, in raster order.
  pub beta: Vec<f64>,
  /// Rate-distortion multiplier factor of each 16x16 block, in raster order.
  pub factors: Vec<f64>,
  /// Width and height of the 16x16 block grid.
  pub cols: usize,
  pub rows: usize,
  /// Whether the frame is intra coded.
  pub intra: bool,
  /// Whether the model's superblock quantizers are coded with delta-q.
  pub signal: bool,
}

/// The source of the propagation statistics that adjust the superblock
/// quantizers and block lambdas.
pub enum Propagation<'a> {
  /// The lookahead's 8x8 intra costs and importances.
  Lookahead(&'a TemporalStats<'a>),
  /// The temporal dependency model.
  Model(&'a TplSbModel),
}

/// Superblock and 16x16 block propagation strengths.
struct BlockModel {
  beta: Vec<f64>,
  factors: Vec<f64>,
  cols: usize,
  rows: usize,
  is_intra: bool,
}

impl BlockModel {
  fn from_lookahead(
    t: &TemporalStats, n_sb: usize, sb_cols: usize, kind: RdFrameKind,
  ) -> Self {
    let r0 = t.r0();
    let beta = (0..n_sb)
      .map(|i| {
        let (x0, y0) =
          ((i % sb_cols) * SB_IN_IMP_B, (i / sb_cols) * SB_IN_IMP_B);
        let (own, inherited) = t.sums(x0, y0, SB_IN_IMP_B, SB_IN_IMP_B);
        rk(own, inherited).map_or(1.0, |rk| r0 / rk)
      })
      .collect();
    // SAH: generate_lambda_scaling_factor
    let cols = t.w.div_ceil(TPL_BLOCK_IN_IMP_B);
    let rows = t.h.div_ceil(TPL_BLOCK_IN_IMP_B);
    let factors = (0..rows * cols)
      .map(|b| {
        let (x, y) = (b % cols, b / cols);
        let (own, inherited) = t.sums(
          x * TPL_BLOCK_IN_IMP_B,
          y * TPL_BLOCK_IN_IMP_B,
          TPL_BLOCK_IN_IMP_B,
          TPL_BLOCK_IN_IMP_B,
        );
        TPL_LAMBDA_BASE + rk(own, inherited).map_or(0.0, |rk| rk / r0)
      })
      .collect();
    BlockModel {
      beta,
      factors,
      cols,
      rows,
      is_intra: kind == RdFrameKind::Key,
    }
  }

  fn from_model(m: &TplSbModel) -> Self {
    BlockModel {
      beta: m.beta.clone(),
      factors: m.factors.clone(),
      cols: m.cols,
      rows: m.rows,
      is_intra: m.intra,
    }
  }
}

/// The qindex offset for a superblock's propagation strength `beta`.
// SAH: svt_av1_get_deltaq_offset
fn deltaq_offset(
  bit_depth: usize, qindex: u8, beta: f64, is_intra: bool,
) -> i32 {
  let dc = |q: u8| dc_q(q, 0, bit_depth).get() as f64;
  let q = dc(qindex);
  // Use a less aggressive action when lowering q for inter frames.
  let newq = if !is_intra && beta > 1.0 {
    (q / beta.sqrt().sqrt()).round_ties_even()
  } else {
    (q / beta.sqrt()).round_ties_even()
  };
  if newq == q {
    return 0;
  }
  let mut i = qindex;
  if newq < q {
    while i > 0 {
      i -= 1;
      if newq >= dc(i) {
        break;
      }
    }
  } else {
    while i < 255 {
      i += 1;
      if newq <= dc(i) {
        break;
      }
    }
  }
  i as i32 - qindex as i32
}

/// The per-superblock quantizers of a frame.
#[derive(Clone, Debug, Default)]
pub struct SbQuantizers {
  /// The frame's base quantizer index, moved to the middle of the
  /// superblock quantizers.
  pub base_q_idx: u8,
  /// Quantizer index of each superblock, in raster order.
  pub qidx: Vec<u8>,
  /// Distortion scale of each superblock, in raster order.
  pub dist_scale: Vec<DistortionScale>,
  /// Distortion scale of each 16x16 lambda block relative to its
  /// superblock, when propagation statistics tune the block lambdas.
  pub block_scale: Option<Vec<DistortionScale>>,
  /// Width and height of the lambda-block grid.
  pub block_cols: usize,
  pub block_rows: usize,
  /// `log2` of the delta-q resolution.
  pub res_log2: u8,
  /// Whether any superblock quantizer differs from the frame's.
  pub delta_q: bool,
}

impl SbQuantizers {
  /// The scale of a coding block relative to its superblock: the geometric
  /// mean of the scales of the 16x16 lambda blocks it covers. The block
  /// starts at 8x8 importance block `(x, y)` and spans `w`x`h` of them.
  // SAH: svt_aom_set_tuned_blk_lambda
  pub fn coding_block_scale(
    &self, x: usize, y: usize, w: usize, h: usize,
  ) -> Option<DistortionScale> {
    let scales = self.block_scale.as_ref()?;
    let (c0, r0) = (x / TPL_BLOCK_IN_IMP_B, y / TPL_BLOCK_IN_IMP_B);
    let c1 = (x + w).div_ceil(TPL_BLOCK_IN_IMP_B).min(self.block_cols);
    let r1 = (y + h).div_ceil(TPL_BLOCK_IN_IMP_B).min(self.block_rows);
    if c0 >= c1 || r0 >= r1 {
      return None;
    }
    if c1 - c0 == 1 && r1 - r0 == 1 {
      return Some(scales[r0 * self.block_cols + c0]);
    }
    let mut log_sum = 0.0;
    for r in r0..r1 {
      for c in c0..c1 {
        log_sum += f64::from(scales[r * self.block_cols + c]).ln();
      }
    }
    let n = ((r1 - r0) * (c1 - c0)) as f64;
    Some(DistortionScale::from((log_sum / n).exp()))
  }
}

/// Choose the quantizer of every superblock.
///
/// `boost` applies variance boost. `min_segment_delta` is the lowest segment
/// quantizer delta a coded block can use; superblock quantizers are raised so
/// no block reaches qindex 0. `propagation`, when given, adds the
/// propagation-based offset on top of the boost and tunes the lambda of each
/// 16x16 block.
///
/// `frame_q_idx` is the frame's quantizer index before the boost and
/// `seq_q_idx` the encoder's sequence quantizer, which sets the delta-q
/// resolution with variance boost. Without it the resolution is 1.
///
/// Superblock quantizers are coded with delta-q with variance boost, or when
/// the temporal dependency model asks for it. Otherwise only the lambdas
/// follow them.
///
/// Returns `None` when the frame keeps its quantizer and neither delta-q
/// nor block lambdas are used.
// SAH: svt_av1_rc_init_sb_qindex, generate_sb_qindex
pub fn choose_sb_quantizers(
  stats: &[SbStats], sb_cols: usize, frame_q_idx: u8, seq_q_idx: u8,
  bit_depth: usize, curve: Curve, kind: RdFrameKind, min_segment_delta: i16,
  boost: bool, propagation: Option<Propagation>,
) -> Option<SbQuantizers> {
  // Qindex zero must stay lossless.
  if frame_q_idx == 0 {
    return None;
  }
  let (mut qidx, base_q_idx) = if boost {
    let boosts: Vec<i32> = stats
      .iter()
      .map(|s| sb_boost(frame_q_idx, s, bit_depth, curve))
      .collect();
    adjust_qp(frame_q_idx, &boosts, curve)
  } else {
    let Some(Propagation::Model(m)) = &propagation else { return None };
    (vec![frame_q_idx; m.beta.len()], frame_q_idx)
  };
  // SAH: svt_av1_variance_adjust_qp, svt_aom_sb_qp_derivation_tpl_la
  let signal =
    boost || matches!(propagation, Some(Propagation::Model(m)) if m.signal);

  // SAH: svt_aom_sb_qp_derivation_tpl_la, sb_setup_lambda
  let mut lambda_qidx = None;
  let mut block_scale = None;
  let mut block_cols = 0;
  let mut block_rows = 0;
  if let Some(p) = propagation {
    let model = match p {
      Propagation::Lookahead(t) => {
        BlockModel::from_lookahead(t, qidx.len(), sb_cols, kind)
      }
      Propagation::Model(m) => BlockModel::from_model(m),
    };
    for (q, &beta) in qidx.iter_mut().zip(&model.beta) {
      let offset =
        deltaq_offset(bit_depth, *q, beta, model.is_intra).clamp(-35, 35);
      *q = (*q as i32 + offset).clamp(1, 255) as u8;
    }
    // The block lambdas follow the quantizers before normalization.
    lambda_qidx = Some(qidx.clone());

    block_cols = model.cols;
    block_rows = model.rows;
    let factors = &model.factors;
    // Each block's multiplier relative to the geometric mean of its
    // superblock, so the superblock as a whole keeps its own lambda.
    let per_sb = SB_IN_IMP_B / TPL_BLOCK_IN_IMP_B;
    let mut scales = vec![DistortionScale::default(); factors.len()];
    for sby in 0..block_rows.div_ceil(per_sb) {
      for sbx in 0..block_cols.div_ceil(per_sb) {
        let blocks = || {
          (sby * per_sb..((sby + 1) * per_sb).min(block_rows)).flat_map(
            move |y| {
              (sbx * per_sb..((sbx + 1) * per_sb).min(block_cols))
                .map(move |x| y * block_cols + x)
            },
          )
        };
        let n = blocks().count() as f64;
        let geo_mean =
          (blocks().map(|b| factors[b].ln()).sum::<f64>() / n).exp();
        for b in blocks() {
          scales[b] = DistortionScale::from(geo_mean / factors[b]);
        }
      }
    }
    block_scale = Some(scales);
  }

  // Without delta-q every superblock is coded at the frame's quantizer.
  if !signal {
    qidx.fill(base_q_idx);
  }

  // SAH: get_delta_q_res
  let res_log2 = if boost { delta_q_res_log2(seq_q_idx) } else { 0 };
  normalize_sb_delta_q(base_q_idx, res_log2, &mut qidx);

  let res = 1i32 << res_log2;
  for q in qidx.iter_mut() {
    let mut v = *q as i32;
    while v + (min_segment_delta as i32) < 1 && v + res <= 255 {
      v += res;
    }
    *q = v as u8;
  }

  let delta_q = qidx.iter().any(|&q| q != base_q_idx);
  if !delta_q && block_scale.is_none() && base_q_idx == frame_q_idx {
    return None;
  }

  let dist_scale = lambda_qidx
    .as_ref()
    .unwrap_or(&qidx)
    .iter()
    .map(|&q| sb_dist_scale(q, base_q_idx, bit_depth, kind))
    .collect();
  Some(SbQuantizers {
    base_q_idx,
    qidx,
    dist_scale,
    block_scale,
    block_cols,
    block_rows,
    res_log2,
    delta_q,
  })
}

#[cfg(test)]
mod test {
  use super::*;

  fn flat_with_noise(level: u32, amplitude: u32) -> SbStats {
    sb_stats(|x, y| {
      level + ((x * 7 + y * 13) % (amplitude as usize + 1)) as u32
    })
  }

  #[test]
  fn stats_of_flat_block() {
    let s = sb_stats(|_, _| 100);
    assert!(s.variances.iter().all(|&v| v == 0.0));
    assert_eq!(s.variance_64x64, 0.0);
    assert_eq!(s.mean, 100 * 256);
  }

  #[test]
  fn stats_use_even_rows_only() {
    // Odd rows are ignored by the subsampled statistics.
    let s = sb_stats(|_, y| if y % 2 == 1 { 255 } else { 10 });
    assert!(s.variances.iter().all(|&v| v == 0.0));
    assert_eq!(s.mean, 10 * 256);
  }

  #[test]
  fn stats_of_two_level_block() {
    // Columns alternate 0 and 16: per 8x8, mean 8, variance 64.
    let s = sb_stats(|x, _| if x % 2 == 0 { 0 } else { 16 });
    assert!(s.variances.iter().all(|&v| v == 64.0));
    assert_eq!(s.variance_64x64, 64.0);
    assert_eq!(s.mean, 8 * 256);
  }

  #[test]
  fn delta_q_res() {
    assert_eq!(delta_q_res_log2(255), 3);
    assert_eq!(delta_q_res_log2(160), 3);
    assert_eq!(delta_q_res_log2(159), 2);
    assert_eq!(delta_q_res_log2(120), 2);
    assert_eq!(delta_q_res_log2(119), 1);
    assert_eq!(delta_q_res_log2(80), 1);
    assert_eq!(delta_q_res_log2(79), 0);
  }

  #[test]
  fn boost_reference_values() {
    let flat = sb_stats(|_, _| 100);
    let textured = sb_stats(|x, y| ((x * 37 + y * 91) % 256) as u32);
    let mild = flat_with_noise(60, 3);
    for &(base, ref stats, bd, curve, expected) in &[
      (140u8, &flat, 8usize, Curve::Default, EXPECTED[0]),
      (140, &textured, 8, Curve::Default, EXPECTED[1]),
      (140, &mild, 8, Curve::Default, EXPECTED[2]),
      (60, &flat, 8, Curve::Default, EXPECTED[3]),
      (255, &flat, 8, Curve::Default, EXPECTED[4]),
      (140, &flat, 10, Curve::Default, EXPECTED[5]),
      (140, &flat, 10, Curve::Pq, EXPECTED[6]),
      (140, &mild, 10, Curve::Pq, EXPECTED[7]),
    ] {
      assert_eq!(
        sb_boost(base, stats, bd, curve),
        expected,
        "base {base} bd {bd} {curve:?}"
      );
    }
  }

  // Computed independently from the reference arithmetic.
  const EXPECTED: [i32; 8] = [58, 0, 56, 25, 58, 55, 102, 65];

  #[test]
  fn adjust_qp_spreads_around_midpoint() {
    // Boosts beyond the range are clamped to half the range around the
    // midpoint between the lowest and highest superblock quantizer.
    // The midpoint becomes the frame's base quantizer.
    assert_eq!(
      adjust_qp(200, &[0, 10, 100], Curve::Default),
      (vec![180, 180, 100], 140)
    );
    assert_eq!(
      adjust_qp(200, &[0, 10, 30], Curve::Default),
      (vec![200, 190, 170], 185)
    );
    assert_eq!(adjust_qp(20, &[0, 30], Curve::Default), (vec![20, 1], 10));
    // A uniform boost moves the whole frame.
    assert_eq!(
      adjust_qp(150, &[20, 20], Curve::Default),
      (vec![130, 130], 130)
    );
  }

  #[test]
  fn normalize_rounds_to_res_grid() {
    // base 142: remainder 6 for res 8, adjustment -2.
    let mut q = [142u8, 141, 137, 134, 130, 3];
    normalize_sb_delta_q(142, 3, &mut q);
    assert_eq!(q, [142, 142, 134, 134, 134, 6]);
    // A result of 0 becomes the resolution.
    let mut q = [1u8];
    normalize_sb_delta_q(120, 3, &mut q);
    assert_eq!(q, [8]);
  }

  #[test]
  fn dist_scale_follows_quantizer() {
    let same = sb_dist_scale(140, 140, 8, RdFrameKind::Inter);
    assert_eq!(same.0, 1 << 14);
    let lower = sb_dist_scale(100, 140, 8, RdFrameKind::Inter);
    assert!(lower.0 > 1 << 14);
  }

  #[test]
  fn deltaq_offset_follows_beta() {
    // Neutral propagation leaves the quantizer alone.
    assert_eq!(deltaq_offset(8, 140, 1.0, true), 0);
    assert_eq!(deltaq_offset(10, 140, 1.0, false), 0);
    // A block that feeds later frames (beta > 1) gets a lower quantizer,
    // less so in inter frames.
    let intra = deltaq_offset(8, 140, 4.0, true);
    let inter = deltaq_offset(8, 140, 4.0, false);
    assert!(intra < inter && inter < 0, "{intra} {inter}");
    // A block nothing depends on gets a higher one.
    assert!(deltaq_offset(8, 140, 0.25, false) > 0);
    // The result lands on the first qindex whose dc step passes the target.
    let target = (dc_q(140, 0, 8).get() as f64 / 2.0).round_ties_even();
    let q = (140 + intra) as u8;
    assert!(dc_q(q, 0, 8).get() as f64 <= target);
    assert!(dc_q(q + 1, 0, 8).get() as f64 > target);
    // Extremes stop at the qindex range.
    assert_eq!(deltaq_offset(8, 1, 1e6, true), -1);
    assert_eq!(deltaq_offset(8, 250, 1e-6, true), 5);
  }

  fn temporal<'a>(
    own: &'a [u32], inherited: &'a [f32], w: usize,
  ) -> TemporalStats<'a> {
    TemporalStats {
      intra_costs: own,
      importances: inherited,
      w,
      h: own.len() / w,
    }
  }

  #[test]
  fn r0_guards_against_outliers() {
    let own = vec![100u32; 400];
    let even = vec![100f32; 400];
    assert_eq!(temporal(&own, &even, 20).r0(), 0.5);
    let mut spike = vec![0f32; 400];
    spike[7] = 1e6;
    assert_eq!(temporal(&own, &spike, 20).r0(), 1.0);
    assert_eq!(temporal(&[0; 4], &[0.0; 4], 2).r0(), 1.0);
  }

  #[test]
  fn uniform_propagation_changes_nothing() {
    // Two superblocks of 8x8 importance blocks with the same share of
    // propagated cost everywhere: beta is 1 and every lambda block keeps
    // its superblock's lambda.
    let (w, h) = (2 * SB_IN_IMP_B, SB_IN_IMP_B);
    let own = vec![300u32; w * h];
    let inherited = vec![600f32; w * h];
    let t = temporal(&own, &inherited, w);
    let stats = vec![flat_with_noise(60, 3), sb_stats(|_, _| 100)];
    let kind = RdFrameKind::Key;
    let with = choose_sb_quantizers(
      &stats,
      2,
      140,
      140,
      8,
      Curve::Default,
      kind,
      0,
      true,
      Some(Propagation::Lookahead(&t)),
    )
    .unwrap();
    let without = choose_sb_quantizers(
      &stats,
      2,
      140,
      140,
      8,
      Curve::Default,
      kind,
      0,
      true,
      None,
    )
    .unwrap();
    assert_eq!(with.qidx, without.qidx);
    // With block lambdas the superblock lambda follows the quantizer
    // before normalization, without them the coded quantizer.
    let boosts: Vec<i32> =
      stats.iter().map(|s| sb_boost(140, s, 8, Curve::Default)).collect();
    let (before, base) = adjust_qp(140, &boosts, Curve::Default);
    assert_ne!(before, without.qidx);
    for (i, (w, wo)) in
      with.dist_scale.iter().zip(&without.dist_scale).enumerate()
    {
      assert_eq!(w.0, sb_dist_scale(before[i], base, 8, kind).0);
      assert_eq!(wo.0, sb_dist_scale(without.qidx[i], base, 8, kind).0);
    }
    let scales = with.block_scale.as_ref().unwrap();
    assert!(scales.iter().all(|s| s.0 == 1 << 14));
  }

  #[test]
  fn block_lambdas_keep_superblock_geometric_mean() {
    // One superblock whose left half feeds later frames and right half
    // does not: the left half is coded with a lower quantizer offset and
    // its lambda blocks weigh distortion more, the right half less, and
    // the superblock as a whole keeps its own lambda.
    let (w, h) = (SB_IN_IMP_B, SB_IN_IMP_B);
    let own = vec![300u32; w * h];
    let inherited: Vec<f32> =
      (0..w * h).map(|i| if i % w < w / 2 { 2700.0 } else { 0.0 }).collect();
    let t = temporal(&own, &inherited, w);
    let stats = vec![sb_stats(|_, _| 100)];
    let q = choose_sb_quantizers(
      &stats,
      1,
      140,
      140,
      8,
      Curve::Default,
      RdFrameKind::Inter,
      0,
      true,
      Some(Propagation::Lookahead(&t)),
    )
    .unwrap();
    let scales = q.block_scale.as_ref().unwrap();
    assert_eq!(q.block_cols, w / TPL_BLOCK_IN_IMP_B);
    let left = q.coding_block_scale(0, 0, 1, 1).unwrap().0;
    let right = q.coding_block_scale(w - 1, 0, 1, 1).unwrap().0;
    // A coding block covering the whole superblock keeps its lambda.
    let whole = q.coding_block_scale(0, 0, w, h).unwrap().0;
    assert!(whole.abs_diff(1 << 14) <= 2, "{whole}");
    // One covering two lambda blocks of a row takes their geometric mean.
    let pair = q.coding_block_scale(0, 0, 4, 2).unwrap();
    let a = f64::from(q.coding_block_scale(0, 0, 2, 2).unwrap());
    let b = f64::from(q.coding_block_scale(2, 0, 2, 2).unwrap());
    assert!((f64::from(pair) - (a * b).sqrt()).abs() < 1e-3);
    assert!(left > 1 << 14 && right < 1 << 14, "{left} {right}");
    let log_mean = scales
      .iter()
      .map(|s| (s.0 as f64 / f64::from(1 << 14)).ln())
      .sum::<f64>()
      / scales.len() as f64;
    assert!(log_mean.abs() < 1e-3, "{log_mean}");
  }

  /// Four superblocks in a 2x2 layout over an 8x8 grid of 16x16 blocks.
  /// Block (0, 0) feeds later frames twice as much as the rest.
  fn model(intra: bool, signal: bool) -> TplSbModel {
    let mut factors = vec![1.2; 64];
    factors[0] = 2.4;
    TplSbModel {
      beta: vec![4.0, 0.25, 1.0, 1.5],
      factors,
      cols: 8,
      rows: 8,
      intra,
      signal,
    }
  }

  fn choose_with_model(
    stats: &[SbStats], frame_q: u8, boost: bool, m: &TplSbModel,
  ) -> SbQuantizers {
    choose_sb_quantizers(
      stats,
      2,
      frame_q,
      140,
      8,
      Curve::Default,
      RdFrameKind::Key,
      0,
      boost,
      Some(Propagation::Model(m)),
    )
    .unwrap()
  }

  #[test]
  fn model_delta_q_from_beta() {
    // Base qindex 100 has dc step 93.
    // beta 4, intra: target 93 / 2 = 46.5, rounded to even 46; the first
    //   qindex at or below it is 46, offset -54, clamped to -35: 65.
    // beta 0.25: target 186; the first qindex at or above it is 148
    //   (dc 187), offset 48, clamped to 35: 135.
    // beta 1: no change.
    // beta 1.5, intra: target 93 / sqrt(1.5) = 75.93, rounded to 76; the
    //   first qindex at or below it is 83 (dc 76): offset -17.
    let m = model(true, true);
    let q = choose_with_model(&[], 100, false, &m);
    // Without variance boost the resolution is 1 and the base stays.
    assert_eq!(q.qidx, [65, 135, 100, 83]);
    assert_eq!(q.base_q_idx, 100);
    assert_eq!(q.res_log2, 0);
    assert!(q.delta_q);
    // rdmult(100) = 3.4395 * 93^2 = 29748 at factor 128;
    // rdmult(65) = 3.393 * 62^2 = 13042, times 90 >> 7 = 9170 (qdiff -35);
    // scale = 29748 / 9170 in Q14, rounded: 53151.
    assert_eq!(q.dist_scale[0].0, 53151);
    assert_eq!(q.dist_scale[2].0, 1 << 14);
    // Inter frames lower the quantizer less: beta 1.5 gives target
    // 93 / 1.5^0.25 = 84.04, rounded to 84; qindex 93 (dc 84): offset -7.
    let q = choose_with_model(&[], 100, false, &model(false, true));
    assert_eq!(q.qidx[3], 93);
  }

  #[test]
  fn model_without_signal_tunes_lambda_only() {
    let q = choose_with_model(&[], 100, false, &model(true, false));
    // Every superblock is coded at the frame's quantizer ...
    assert_eq!(q.qidx, [100; 4]);
    assert!(!q.delta_q);
    // ... and its lambda follows the model's quantizer.
    assert_eq!(q.dist_scale[0].0, 53151);
    // Block (0, 0) against the geometric mean of its superblock,
    // 1.2 * 2^(1/16): 2^(1/16) / 2 = 0.52214, 8554.8 in Q14. The other
    // blocks of the superblock get 2^(1/16) = 1.04427, 17109.5 in Q14.
    let scales = q.block_scale.as_ref().unwrap();
    assert!(scales[0].0.abs_diff(8555) <= 1, "{}", scales[0].0);
    assert!(scales[1].0.abs_diff(17109) <= 1, "{}", scales[1].0);
    assert!(scales[8 + 3].0.abs_diff(17109) <= 1);
    // Superblock 1 is uniform.
    assert_eq!(scales[4].0, 1 << 14);
  }

  #[test]
  fn model_offsets_follow_variance_boost() {
    // Flat superblocks: a uniform boost of 58 moves the base from 140 to
    // 82 (dc step 75), and the offsets apply on top of it.
    // beta 4: target 37.5, rounded to even 38; qindex 37 (dc 38), offset
    //   -45, clamped: 47.
    // beta 0.25: target 150; qindex 133 (dc 150), offset 51, clamped: 117.
    // beta 1.5: target 75 / sqrt(1.5) = 61.24, rounded to 61; qindex 64.
    // The configured qindex 140 sets a resolution of 4. Base 82 leaves a
    // remainder of 2 and no adjustment, so each quantizer is moved onto
    // 4k + 2: 46, 118, 82, 66.
    let stats = vec![sb_stats(|_, _| 100); 4];
    let q = choose_with_model(&stats, 140, true, &model(true, false));
    assert_eq!(q.base_q_idx, 82);
    assert_eq!(q.res_log2, 2);
    assert_eq!(q.qidx, [46, 118, 82, 66]);
    assert!(q.delta_q);
    // The lambdas follow the quantizers before normalization.
    assert_eq!(
      q.dist_scale[1].0,
      sb_dist_scale(117, 82, 8, RdFrameKind::Key).0
    );
    assert_eq!(
      q.dist_scale[3].0,
      sb_dist_scale(64, 82, 8, RdFrameKind::Key).0
    );
  }

  #[test]
  fn no_model_and_no_boost_changes_nothing() {
    assert!(choose_sb_quantizers(
      &[],
      2,
      100,
      100,
      8,
      Curve::Default,
      RdFrameKind::Key,
      0,
      false,
      None,
    )
    .is_none());
  }
}
