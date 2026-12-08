// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Quantizer-aware, reconstruction-based temporal dependency model.

use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::sync::Arc;

use arrayvec::ArrayVec;

use crate::cpu_features::CpuFeatureLevel;
use crate::frame::*;
use crate::mc::{put_8tap, FilterMode, MotionVector};
use crate::me::RefMEStats;
use crate::partition::IntraEdge;
use crate::predict::rust::{filter_edge, select_ief_strength};
use crate::predict::{
  dispatch_predict_intra, intra_mode_to_angle, PredictionMode,
  PredictionVariant,
};
use crate::quantize::{ac_q, dc_q};
use crate::scan_order::av1_scan_orders;
use crate::tiling::*;
use crate::transform::{
  forward_transform, inverse_transform_add, TxSize, TxType,
};
use crate::util::{Aligned, CastFromPrimitive, Pixel};

const BS: usize = 16;
const BS_PIX: i64 = (BS * BS) as i64;
const MAXQ: usize = 255;
const MINQ: usize = 0;
const TPL_DEP_COST_SCALE_LOG2: u32 = 4;
const AV1_PROB_COST_SHIFT: u32 = 9;
const RDDIV_BITS: u32 = 7;
const TPL_RDMULT_SCALING_FACTOR: i64 = 6;
const SB: usize = 64;
const SB_IN_BS: usize = SB / BS;
const EDGE_HALF: usize = 128;
const EDGE_LEN: usize = 2 * EDGE_HALF + 1;

const TPL_INTRA_MODES: [PredictionMode; 13] = [
  PredictionMode::DC_PRED,
  PredictionMode::V_PRED,
  PredictionMode::H_PRED,
  PredictionMode::D45_PRED,
  PredictionMode::D135_PRED,
  PredictionMode::D113_PRED,
  PredictionMode::D157_PRED,
  PredictionMode::D203_PRED,
  PredictionMode::D67_PRED,
  PredictionMode::SMOOTH_PRED,
  PredictionMode::SMOOTH_V_PRED,
  PredictionMode::SMOOTH_H_PRED,
  PredictionMode::PAETH_PRED,
];

// SAH: tpl_mc_flow_dispenser
const DELTA_RATE_NEW: [[f64; 6]; 6] = [
  [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
  [0.6, 1.0, 1.0, 1.0, 1.0, 1.0],
  [0.6, 0.8, 1.0, 1.0, 1.0, 1.0],
  [0.6, 0.8, 0.9, 1.0, 1.0, 1.0],
  [0.35, 0.6, 0.8, 0.9, 1.0, 1.0],
  [0.35, 0.6, 0.8, 0.9, 0.95, 1.0],
];
// SAH: svt_av1_tpl_hl_islice_div_factor
const ISLICE_DIV: [f64; 6] = [1.0, 2.0, 2.0, 1.0, 1.0, 0.7];
// SAH: svt_av1_r0_weight
const R0_WEIGHT: [f64; 3] = [0.75, 0.9, 1.0];
// SAH: svt_av1_non_base_qindex_weight_ref
const NON_BASE_W_REF: [i64; 6] = [100, 100, 100, 100, 100, 100];
// SAH: svt_av1_non_base_qindex_weight_wq
const NON_BASE_W_WQ: [i64; 6] = [100, 100, 300, 100, 100, 100];

/// Frame update type of a frame in the pyramid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UpdateType {
  Kf,
  Lf,
  Arf,
  IntnlArf,
}

impl UpdateType {
  // SAH: update_lambda
  pub(crate) const fn new(intra: bool, layer: usize, hl: usize) -> Self {
    if intra {
      UpdateType::Kf
    } else if layer == 0 {
      UpdateType::Arf
    } else if layer < hl {
      UpdateType::IntnlArf
    } else {
      UpdateType::Lf
    }
  }
}

fn dcq(qindex: usize, bd: usize) -> i64 {
  dc_q(qindex.min(MAXQ) as u8, 0, bd).get() as i64
}

fn acq(qindex: usize, bd: usize) -> i64 {
  ac_q(qindex.min(MAXQ) as u8, 0, bd).get() as i64
}

// SAH: svt_av1_convert_qindex_to_q
pub(crate) fn convert_qindex_to_q(qindex: usize, bd: usize) -> f64 {
  let q = acq(qindex, bd) as f64;
  match bd {
    8 => q / 4.0,
    10 => q / 16.0,
    _ => q / 64.0,
  }
}

// SAH: svt_av1_compute_qdelta
pub(crate) fn compute_qdelta(qstart: f64, qtarget: f64, bd: usize) -> i32 {
  let mut start = MAXQ;
  for i in 0..MAXQ {
    start = i;
    if convert_qindex_to_q(i, bd) >= qstart {
      break;
    }
  }
  let mut target = MAXQ;
  for i in 0..MAXQ {
    target = i;
    if convert_qindex_to_q(i, bd) >= qtarget {
      break;
    }
  }
  target as i32 - start as i32
}

// SAH: svt_av1_get_q_index_from_qstep_ratio
pub(crate) fn q_index_from_qstep_ratio(
  leaf_qindex: usize, ratio: f64, bd: usize,
) -> usize {
  let target = dcq(leaf_qindex, bd) as f64 * ratio;
  let mut qindex = leaf_qindex;
  if ratio < 1.0 {
    while qindex > MINQ {
      if dcq(qindex, bd) as f64 <= target {
        break;
      }
      qindex -= 1;
    }
  } else {
    while qindex <= MAXQ {
      if dcq(qindex, bd) as f64 >= target {
        break;
      }
      qindex += 1;
    }
  }
  qindex
}

// SAH: svt_aom_compute_rd_mult_based_on_qindex
pub(crate) fn rd_mult_based_on_qindex(
  bd: usize, ut: UpdateType, qindex: usize,
) -> i64 {
  let q = dcq(qindex, bd);
  let qf = q as f64;
  let mult = match ut {
    UpdateType::Kf => 3.3 + 0.0015 * qf,
    UpdateType::Arf => 3.25 + 0.0015 * qf,
    _ => 3.2 + 0.0015 * qf,
  };
  let mut rdmult = (mult * qf * qf) as i64;
  match bd {
    8 => {}
    10 => rdmult = (rdmult + 8) >> 4,
    _ => rdmult = (rdmult + 128) >> 8,
  }
  if rdmult > 0 {
    rdmult.min(i32::MAX as i64)
  } else {
    1
  }
}

// SAH: delta_rate_cost
pub(crate) fn delta_rate_cost(
  delta_rate: i64, recrf_dist: i64, srcrf_dist: i64, pix_num: i64,
) -> i64 {
  let beta = srcrf_dist as f64 / recrf_dist as f64;
  if srcrf_dist <= 128 {
    return delta_rate;
  }
  let dr = (delta_rate >> (TPL_DEP_COST_SCALE_LOG2 + AV1_PROB_COST_SHIFT))
    as f64
    / pix_num as f64;
  let log_den = beta.ln() / 2f64.ln() + 2.0 * dr;
  if log_den > 10f64.ln() / 2f64.ln() {
    let rate_cost =
      ((1.0 / beta).ln() * pix_num as f64 / 2f64.ln() / 2.0) as i64;
    return rate_cost << (TPL_DEP_COST_SCALE_LOG2 + AV1_PROB_COST_SHIFT);
  }
  let num = 2f64.powf(log_den);
  let den = num * beta + (1.0 - beta) * beta;
  let rate_cost = (pix_num as f64 * (num / den).ln() / 2f64.ln() / 2.0) as i64;
  rate_cost << (TPL_DEP_COST_SCALE_LOG2 + AV1_PROB_COST_SHIFT)
}

// SAH: round_floor
const fn round_floor(ref_pos: i64, bsize_pix: i64) -> i64 {
  if ref_pos < 0 {
    -(1 + (-ref_pos - 1) / bsize_pix)
  } else {
    ref_pos / bsize_pix
  }
}

// SAH: get_overlap_area
const fn overlap_area(
  grid_row: i64, grid_col: i64, ref_row: i64, ref_col: i64, block: usize,
) -> i64 {
  let bw = BS as i64;
  let bh = BS as i64;
  let (width, height) = match block {
    0 => (grid_col + bw - ref_col, grid_row + bh - ref_row),
    1 => (ref_col + bw - grid_col, grid_row + bh - ref_row),
    2 => (grid_col + bw - ref_col, ref_row + bh - grid_row),
    _ => (ref_col + bw - grid_col, ref_row + bh - grid_row),
  };
  width * height
}

// SAH: RDCOST
const fn rdcost(rdmult: i64, rate: i64, dist: i64) -> i64 {
  ((rate * rdmult + (1 << (AV1_PROB_COST_SHIFT - 1))) >> AV1_PROB_COST_SHIFT)
    + (dist << RDDIV_BITS)
}

/// Statistics of one 16x16 block of the model.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct TplStats {
  pub srcrf_dist: i64,
  pub recrf_dist: i64,
  pub srcrf_rate: i64,
  pub recrf_rate: i64,
  pub mc_dep_dist: i64,
  pub mc_dep_rate: i64,
  pub mv: MotionVector,
  pub ref_ofn: Option<u64>,
}

/// Grid of 16x16 blocks.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TplGrid {
  pub w: usize,
  pub h: usize,
  pub cols: usize,
  pub rows: usize,
}

impl TplGrid {
  pub(crate) const fn new(w: usize, h: usize) -> Self {
    TplGrid { w, h, cols: w.div_ceil(BS), rows: h.div_ceil(BS) }
  }
  const fn sb_cols(&self) -> usize {
    self.w.div_ceil(SB)
  }
  const fn sb_rows(&self) -> usize {
    self.h.div_ceil(SB)
  }
}

// SAH: tpl_model_update_b
pub(crate) fn tpl_model_update_b(
  cur: &TplStats, by: usize, bx: usize, ref_stats: &mut [TplStats],
  grid: &TplGrid,
) {
  let mv_row = cur.mv.row as i64;
  let mv_col = cur.mv.col as i64;
  // get_fullmv_from_mv
  let full_row = (mv_row + 3 + (mv_row >= 0) as i64) >> 3;
  let full_col = (mv_col + 3 + (mv_col >= 0) as i64) >> 3;
  let ref_pos_row = (by * BS) as i64 + full_row;
  let ref_pos_col = (bx * BS) as i64 + full_col;
  let bs = BS as i64;
  let grid_row_base = round_floor(ref_pos_row, bs) * bs;
  let grid_col_base = round_floor(ref_pos_col, bs) * bs;

  let cur_dep_dist = cur.recrf_dist - cur.srcrf_dist;
  let mc_dep_dist =
    cur.mc_dep_dist * (cur.recrf_dist - cur.srcrf_dist) / cur.recrf_dist;
  let delta_rate = cur.recrf_rate - cur.srcrf_rate;
  let mc_dep_rate =
    delta_rate_cost(cur.mc_dep_rate, cur.recrf_dist, cur.srcrf_dist, BS_PIX);
  let rows_lim = (grid.h.next_multiple_of(8)) as i64;
  let cols_lim = (grid.w.next_multiple_of(8)) as i64;

  for block in 0..4 {
    let grid_row = grid_row_base + bs * (block >> 1) as i64;
    let grid_col = grid_col_base + bs * (block & 1) as i64;
    if grid_row >= 0
      && grid_row < rows_lim
      && grid_col >= 0
      && grid_col < cols_lim
    {
      let ov =
        overlap_area(grid_row, grid_col, ref_pos_row, ref_pos_col, block);
      let idx =
        (grid_row / bs) as usize * grid.cols + (grid_col / bs) as usize;
      let r = &mut ref_stats[idx];
      r.mc_dep_dist += ((cur_dep_dist + mc_dep_dist) * ov) / BS_PIX;
      r.mc_dep_rate += ((delta_rate + mc_dep_rate) * ov) / BS_PIX;
    }
  }
}

/// Model output for one frame.
#[derive(Clone, Debug)]
pub(crate) struct TplFrameResult {
  pub valid: bool,
  pub r0: f64,
  /// Per 64x64 superblock.
  pub beta: Vec<f64>,
  /// Per 16x16 block.
  pub factors: Vec<f64>,
  pub grid: TplGrid,
  /// Number of frames in the model window this result came from.
  pub group_size: usize,
}

// SAH: svt_aom_generate_r0beta
pub(crate) fn generate_r0beta(
  stats: &[TplStats], grid: &TplGrid, base_rdmult: i64, group_size: usize,
) -> TplFrameResult {
  let mut recrf_sum = 0i64;
  let mut delta_sum = 0i64;
  let mut max_dist = 0i64;
  let mut count = 0i64;
  for s in stats.iter() {
    let d = rdcost(base_rdmult, s.mc_dep_rate, s.mc_dep_dist);
    recrf_sum += s.recrf_dist;
    delta_sum += d;
    count += 1;
    max_dist = max_dist.max(d);
  }
  let cost_base = (recrf_sum << RDDIV_BITS) + delta_sum;
  let mut r0 = 0.0;
  let valid = cost_base != 0;
  if valid {
    r0 = (recrf_sum << RDDIV_BITS) as f64 / cost_base as f64;
    if max_dist > (delta_sum / count) * 100 && max_dist > delta_sum * 9 / 10 {
      r0 = 1.0;
    }
  }

  // SAH: generate_lambda_scaling_factor
  let c = 1.2;
  let factors = stats
    .iter()
    .map(|s| {
      let d = rdcost(base_rdmult, s.mc_dep_rate, s.mc_dep_dist);
      if cost_base != 0 && s.recrf_dist > 0 {
        let rk = (s.recrf_dist << RDDIV_BITS) as f64
          / ((s.recrf_dist << RDDIV_BITS) + d) as f64;
        c + rk / r0
      } else {
        c
      }
    })
    .collect::<Vec<_>>();

  let mut beta = vec![1.0; grid.sb_cols() * grid.sb_rows()];
  if valid {
    for sby in 0..grid.sb_rows() {
      for sbx in 0..grid.sb_cols() {
        let mut rs = 0i64;
        let mut ds = 0i64;
        for row in sby * SB_IN_BS..((sby + 1) * SB_IN_BS).min(grid.rows) {
          for col in sbx * SB_IN_BS..((sbx + 1) * SB_IN_BS).min(grid.cols) {
            let s = &stats[row * grid.cols + col];
            rs += s.recrf_dist;
            ds += rdcost(base_rdmult, s.mc_dep_rate, s.mc_dep_dist);
          }
        }
        if rs > 0 {
          let rk =
            (rs << RDDIV_BITS) as f64 / ((rs << RDDIV_BITS) + ds) as f64;
          beta[sby * grid.sb_cols() + sbx] = r0 / rk;
        }
      }
    }
  }
  TplFrameResult { valid, r0, beta, factors, grid: *grid, group_size }
}

/// Which uses of r0 a layer gets: (frame q, superblock quantizers and
/// block lambdas in mode decision, delta-q signalling).
// SAH: svt_aom_initial_rate_control_kernel_iter
pub(crate) const fn r0_flags(
  hl: usize, layer: usize, intra: bool,
) -> (bool, bool, bool) {
  match hl {
    5 => (true, layer <= 3, layer == 0),
    4 => (true, layer <= 2, layer == 0),
    3 => (true, layer <= 1, intra),
    _ => (layer == 0, layer == 0, intra),
  }
}

/// Reference information for the frame-level qindex.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CrfRefs {
  /// Qindex of the first reference in each list.
  pub l0_q: Option<usize>,
  pub l1_q: Option<usize>,
  /// Layer of the first reference in each list.
  pub l0_layer: usize,
  pub l1_layer: Option<usize>,
}

// SAH: crf_qindex_calc
#[allow(clippy::too_many_arguments)]
pub(crate) fn crf_qindex_calc(
  cq: usize, hl: usize, layer: usize, intra: bool, r0: Option<(f64, usize)>,
  refs: CrfRefs, best: usize, worst: usize, bd: usize,
) -> usize {
  let leaf = layer >= hl;
  let mut arf_q = refs.l0_q.unwrap_or(cq);
  if let Some(q1) = refs.l1_q {
    arf_q = arf_q.max(q1);
  }
  let (qps, _, _) = r0_flags(hl, layer, intra);
  let hli = hl.min(5);
  let mut abq;
  match r0.filter(|_| qps) {
    Some((r0, group_size)) => {
      let mut r0 = r0;
      if intra {
        r0 /= ISLICE_DIV[hli];
      }
      let mut weight = R0_WEIGHT[(!intra) as usize + (layer > 0) as usize];
      if !intra && group_size < (2 << hl) {
        weight = (weight + 0.1).min(1.0);
      }
      let ratio = (r0.sqrt() * weight * 1.125).min(weight);
      let q = q_index_from_qstep_ratio(cq, ratio, bd);
      if !intra {
        arf_q = q;
      }
      abq = q.clamp(best, cq);
    }
    None => {
      abq = cq;
      if layer > 0 && !leaf && !intra {
        let ref_layer =
          refs.l1_layer.map_or(refs.l0_layer, |l| l.max(refs.l0_layer));
        abq = arf_q;
        let w1 = NON_BASE_W_REF[hli];
        let w2 = NON_BASE_W_WQ[hli];
        let mut delta = layer as i64 - ref_layer as i64;
        let mut q = abq as i64;
        while delta > 0 {
          q = (w1 * q + w2 * cq as i64 + (w1 + w2) / 2) / (w1 + w2);
          delta -= 1;
        }
        abq = q as usize;
      }
    }
  }
  if layer > 0 {
    abq = abq.max(arf_q);
  }
  abq.clamp(best, worst)
}

// SAH: tpl_mc_flow_dispenser
pub(crate) fn tpl_frame_qindex(
  cq: usize, hl: usize, layer: usize, intra: bool,
) -> usize {
  let q = convert_qindex_to_q(cq, 8);
  let d = if intra {
    compute_qdelta(q, q * 0.25, 8)
  } else {
    compute_qdelta(q, q * DELTA_RATE_NEW[hl.min(5)][layer.min(5)], 8)
  };
  (cq as i32 + d).clamp(0, MAXQ as i32) as usize
}

/// Quantizer of the model.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TplQuant {
  dequant: [i64; 2],
  quant_fp: [i64; 2],
  round_fp: [i64; 2],
  bd: usize,
}

impl TplQuant {
  // libaom: av1_build_quantizer
  pub(crate) fn new(qindex: usize, bd: usize) -> Self {
    let dc = dcq(qindex, bd);
    let ac = acq(qindex, bd);
    TplQuant {
      dequant: [dc, ac],
      quant_fp: [(1 << 16) / dc, (1 << 16) / ac],
      round_fp: [(64 * dc) >> 7, (64 * ac) >> 7],
      bd,
    }
  }
}

// libaom: quantize_fp_helper_c
pub(crate) fn quantize_fp(
  coeff: &[i32; 256], q: &TplQuant, scan: &[u16], qcoeff: &mut [i32; 256],
  dqcoeff: &mut [i32; 256],
) -> usize {
  qcoeff.fill(0);
  dqcoeff.fill(0);
  let mut eob: isize = -1;
  for (i, &rc) in scan.iter().enumerate().take(256) {
    let rc = rc as usize;
    let k = (rc != 0) as usize;
    let c = coeff[rc] as i64;
    let abs = c.abs();
    let mut tmp = 0i64;
    if (abs << 1) >= q.dequant[k] {
      let mut a = abs + q.round_fp[k];
      if q.bd == 8 {
        a = a.clamp(i16::MIN as i64, i16::MAX as i64);
      }
      tmp = (a * q.quant_fp[k]) >> 16;
      if tmp != 0 {
        let sign = if c < 0 { -1 } else { 1 };
        qcoeff[rc] = (sign * tmp) as i32;
        dqcoeff[rc] = (sign * tmp * q.dequant[k]) as i32;
      }
    }
    if tmp != 0 {
      eob = i as isize;
    }
  }
  (eob + 1) as usize
}

// SAH: get_quantize_error
pub(crate) fn block_error(
  coeff: &[i32; 256], dqcoeff: &[i32; 256], bd: usize,
) -> i64 {
  let mut err = 0i64;
  for (&c, &d) in coeff.iter().zip(dqcoeff.iter()) {
    let e = c as i64 - d as i64;
    err += e * e;
  }
  let shift = 2 * (bd as u32 - 8);
  if shift > 0 {
    err = (err + (1 << (shift - 1))) >> shift;
  }
  (err >> 2).max(1)
}

// SAH: rate_estimator
pub(crate) fn rate_estimator(
  qcoeff: &[i32; 256], eob: usize, scan: &[u16],
) -> i64 {
  let mut rate = eob as i64 + 1;
  for &rc in scan.iter().take(eob) {
    let a = qcoeff[rc as usize].unsigned_abs() as i64;
    rate += (63 - (a + 1).leading_zeros() as i64) + (a > 0) as i64;
  }
  rate << AV1_PROB_COST_SHIFT
}

fn satd(coeff: &[i32; 256]) -> i64 {
  coeff.iter().map(|&c| (c as i64).abs()).sum()
}

#[inline]
fn px<T: Pixel>(p: &Plane<T>, x: usize, y: usize) -> i32 {
  i32::cast_from(p.data_origin()[y * p.cfg.stride + x])
}

/// A sample of a padded picture: positions outside it repeat the edge.
#[inline]
fn px_padded<T: Pixel>(p: &Plane<T>, x: isize, y: isize) -> i32 {
  let x = x.clamp(0, p.cfg.width as isize - 1) as usize;
  let y = y.clamp(0, p.cfg.height as isize - 1) as usize;
  px(p, x, y)
}

// SAH: bilinear_filters_2t
const BILINEAR_2T: [[i32; 2]; 8] = [
  [128, 0],
  [112, 16],
  [96, 32],
  [80, 48],
  [64, 64],
  [48, 80],
  [32, 96],
  [16, 112],
];

/// Variance of the source block against the reference block at `mv`,
/// interpolated with the two-tap bilinear filter.
// SAH: svt_aom_sub_pixel_variance16x16_c, svt_aom_variance16x16_c
fn subpel_variance<T: Pixel>(
  src: &Plane<T>, refp: &Plane<T>, x: usize, y: usize, mv: MotionVector,
) -> u32 {
  let fx = BILINEAR_2T[(mv.col & 7) as usize];
  let fy = BILINEAR_2T[(mv.row & 7) as usize];
  let ox = x as isize + (mv.col as isize >> 3);
  let oy = y as isize + (mv.row as isize >> 3);
  let mut first = [0i32; (BS + 1) * BS];
  for r in 0..=BS {
    for c in 0..BS {
      let a = px_padded(refp, ox + c as isize, oy + r as isize);
      let b = px_padded(refp, ox + c as isize + 1, oy + r as isize);
      first[r * BS + c] = (a * fx[0] + b * fx[1] + 64) >> 7;
    }
  }
  let mut sum = 0i64;
  let mut sse = 0i64;
  for r in 0..BS {
    for c in 0..BS {
      let p =
        (first[r * BS + c] * fy[0] + first[(r + 1) * BS + c] * fy[1] + 64)
          >> 7;
      let d = (p - px(src, x + c, y + r)) as i64;
      sum += d;
      sse += d * d;
    }
  }
  (sse - sum * sum / (BS * BS) as i64) as u32
}

/// Refines a full-pel motion vector to quarter-pel precision on the source
/// pictures. Motion vectors cost nothing in the model.
// SAH: tpl_subpel_search, svt_av1_find_best_sub_pixel_tree_pruned
fn tpl_subpel_search<T: Pixel>(
  src: &Plane<T>, refp: &Plane<T>, x: usize, y: usize, w: usize, h: usize,
  mv: MotionVector,
) -> MotionVector {
  // SAH: svt_av1_set_mv_search_range, svt_av1_set_subpel_mv_search_range
  const MAX_FULL_PEL_VAL: i32 = (1 << 10) - 1;
  const MV_UPP: i32 = 1 << 14;
  const INTERP_EXTEND: i32 = 4;
  let aligned_w = ((w + 7) & !7) as i32;
  let aligned_h = ((h + 7) & !7) as i32;
  let (x, y) = (x as i32, y as i32);
  let full =
    |lo: i32, hi: i32| (lo.max(-MAX_FULL_PEL_VAL), hi.min(MAX_FULL_PEL_VAL));
  let (col_min, col_max) =
    full(-(x + BS as i32 + INTERP_EXTEND), aligned_w - x + INTERP_EXTEND);
  let (row_min, row_max) =
    full(-(y + BS as i32 + INTERP_EXTEND), aligned_h - y + INTERP_EXTEND);
  let sub = |v: i32| (v * 8).clamp(-MV_UPP + 1, MV_UPP - 1);
  // The reference stays within the padding the full-pel clamp allows.
  let pad = |lo: i32, hi: i32, pos: i32, len: usize| {
    (
      lo.max((-32 - pos) * 8),
      hi.min((len as i32 - 1 + 32 - BS as i32 - pos) * 8),
    )
  };
  let (col_min, col_max) = pad(sub(col_min), sub(col_max), x, w);
  let (row_min, row_max) = pad(sub(row_min), sub(row_max), y, h);
  let in_range = |m: (i32, i32)| {
    (col_min..=col_max).contains(&m.0) && (row_min..=row_max).contains(&m.1)
  };
  let (bx, by) = (x as usize, y as usize);
  let err = |m: (i32, i32)| {
    subpel_variance(
      src,
      refp,
      bx,
      by,
      MotionVector { row: m.1 as i16, col: m.0 as i16 },
    )
  };
  // SAH: svt_check_better_fast
  let check = |m: (i32, i32), best: &mut (i32, i32), besterr: &mut u32| {
    if !in_range(m) {
      return i32::MAX as u32;
    }
    let cost = err(m);
    if cost < *besterr {
      *besterr = cost;
      *best = m;
    }
    cost
  };

  // The search starts from the full-pel position.
  let mut start = ((mv.col as i32 >> 3) * 8, (mv.row as i32 >> 3) * 8);
  let mut best = start;
  // SAH: svt_upsampled_setup_center_error
  let mut besterr = err(best);
  // Half-pel, then quarter-pel.
  let mut hstep = 4;
  for _ in 0..2 {
    let this = start;
    // SAH: first_level_check_fast
    let left = check((this.0 - hstep, this.1), &mut best, &mut besterr);
    let right = check((this.0 + hstep, this.1), &mut best, &mut besterr);
    let up = check((this.0, this.1 - hstep), &mut best, &mut besterr);
    let down = check((this.0, this.1 + hstep), &mut best, &mut besterr);
    let diag = (
      if left <= right { -hstep } else { hstep },
      if up <= down { -hstep } else { hstep },
    );
    check((this.0 + diag.0, this.1 + diag.1), &mut best, &mut besterr);
    // SAH: second_level_check_fast
    let (tc, tr) = this;
    let (bc, br) = best;
    if tr != br && tc != bc {
      check((bc + diag.0, br), &mut best, &mut besterr);
      check((bc, br + diag.1), &mut best, &mut besterr);
    } else if tr == br && tc != bc {
      check((bc + diag.0, br + hstep), &mut best, &mut besterr);
      check((bc + diag.0, br - hstep), &mut best, &mut besterr);
      check((bc, br - diag.1), &mut best, &mut besterr);
    } else if tr != br && tc == bc {
      check((bc + hstep, br + diag.1), &mut best, &mut besterr);
      check((bc - hstep, br + diag.1), &mut best, &mut besterr);
      check((bc - diag.0, br), &mut best, &mut besterr);
    }
    hstep >>= 1;
    start = best;
  }
  MotionVector { row: best.1 as i16, col: best.0 as i16 }
}

// SAH: svt_aom_update_neighbor_samples_array_open_loop_mb
// Index 0 of `above` and `left` holds the top-left sample.
fn build_edges<T: Pixel>(
  p: &Plane<T>, x: usize, y: usize, w: usize, h: usize, bd: usize,
  above: &mut [i32; 33], left: &mut [i32; 33],
) {
  let base = 1i32 << (bd - 1);
  let n = 2 * BS;
  above.fill(base - 1);
  left.fill(base + 1);
  if x != 0 && y != 0 {
    let v = px(p, x - 1, y - 1);
    above[0] = v;
    left[0] = v;
  } else {
    above[0] = base;
    left[0] = base;
  }
  if x != 0 {
    if y == 0 {
      left[0] = px(p, x - 1, y);
    }
    let count = n.min(h - y);
    for r in 0..count {
      left[r + 1] = px(p, x - 1, y + r);
    }
    for r in BS..n {
      left[r + 1] = left[BS];
    }
  } else if y != 0 {
    let count = n.min(h - y);
    let v = px(p, x, y - 1);
    for l in left.iter_mut().take(count + 1) {
      *l = v;
    }
    above[0] = v;
  }
  if y != 0 {
    let count = n.min(w - x);
    for i in 0..count {
      above[i + 1] = px(p, x + i, y - 1);
    }
    if x != 0 {
      for i in BS..n {
        above[i + 1] = above[BS];
      }
    }
  } else if x != 0 {
    let count = n.min(w - x);
    let v = left[n - count + 1];
    for a in above.iter_mut().take(count + 1) {
      *a = v;
    }
  }
}

const fn is_directional(mode: PredictionMode) -> bool {
  matches!(
    mode,
    PredictionMode::V_PRED
      | PredictionMode::H_PRED
      | PredictionMode::D45_PRED
      | PredictionMode::D135_PRED
      | PredictionMode::D113_PRED
      | PredictionMode::D157_PRED
      | PredictionMode::D203_PRED
      | PredictionMode::D67_PRED
  )
}

// SAH: svt_aom_filter_intra_edge
fn filter_intra_edge<T: Pixel>(
  angle: isize, x: usize, y: usize, above: &mut [i32; 33],
  left: &mut [i32; 33],
) {
  let (need_above, need_left) = if angle <= 90 {
    (true, false)
  } else if angle < 180 {
    (true, true)
  } else {
    (false, true)
  };
  if angle == 90 || angle == 180 {
    return;
  }
  if need_above && need_left {
    // SAH: filter_intra_edge_corner
    let v = (5 * left[1] + 6 * above[0] + 5 * above[1] + 8) >> 4;
    above[0] = v;
    left[0] = v;
  }
  if need_above && y > 0 {
    let strength = select_ief_strength(BS, BS, false, angle - 90);
    let n = BS + 1 + if angle < 90 { BS } else { 0 };
    let mut e: [T; 33] = [T::cast_from(0); 33];
    for (d, &s) in e.iter_mut().zip(above.iter()) {
      *d = T::cast_from(s);
    }
    filter_edge(n, strength, &mut e[..n]);
    for (d, &s) in above.iter_mut().zip(e.iter()).take(n) {
      *d = i32::cast_from(s);
    }
  }
  if need_left && x > 0 {
    let strength = select_ief_strength(BS, BS, false, angle - 180);
    let n = BS + 1 + if angle > 180 { BS } else { 0 };
    let mut e: [T; 33] = [T::cast_from(0); 33];
    for (d, &s) in e.iter_mut().zip(left.iter()) {
      *d = T::cast_from(s);
    }
    filter_edge(n, strength, &mut e[..n]);
    for (d, &s) in left.iter_mut().zip(e.iter()).take(n) {
      *d = i32::cast_from(s);
    }
  }
}

/// The intra edge in dav1d's layout: left samples bottom to top, the
/// top-left sample, then above samples, with `EDGE_HALF` samples either
/// side of a 64-byte aligned top-left, as the x86 kernels load it.
fn edge_buffer<T: Pixel>(
  above: &[i32; 33], left: &[i32; 33],
) -> Aligned<[T; EDGE_LEN]> {
  let mut buf = Aligned::new([T::cast_from(0); EDGE_LEN]);
  for r in 0..EDGE_HALF {
    buf.data[EDGE_HALF - 1 - r] = T::cast_from(left[(r + 1).min(2 * BS)]);
  }
  buf.data[EDGE_HALF] = T::cast_from(above[0]);
  for i in 0..EDGE_HALF {
    buf.data[EDGE_HALF + 1 + i] = T::cast_from(above[(i + 1).min(2 * BS)]);
  }
  buf
}

// SAH: svt_aom_intra_prediction_open_loop_mb
#[allow(clippy::too_many_arguments)]
fn predict_intra<T: Pixel>(
  mode: PredictionMode, nbr: &Plane<T>, x: usize, y: usize, w: usize,
  h: usize, bd: usize, dst: &mut Plane<T>, cpu: CpuFeatureLevel,
) {
  let mut above = [0i32; 33];
  let mut left = [0i32; 33];
  build_edges(nbr, x, y, w, h, bd, &mut above, &mut left);
  let angle = intra_mode_to_angle(mode);
  if is_directional(mode) {
    filter_intra_edge::<T>(angle, x, y, &mut above, &mut left);
  }
  let buf = edge_buffer::<T>(&above, &left);
  let edge = IntraEdge::from_contiguous(&buf.data, EDGE_HALF);
  let variant = match (x > 0, y > 0) {
    (false, false) => PredictionVariant::NONE,
    (true, false) => PredictionVariant::LEFT,
    (false, true) => PredictionVariant::TOP,
    (true, true) => PredictionVariant::BOTH,
  };
  dispatch_predict_intra(
    mode,
    variant,
    &mut dst.as_region_mut(),
    TxSize::TX_16X16,
    bd,
    &[],
    angle,
    None,
    &edge,
    cpu,
  );
}

// SAH: tpl_mc_flow_dispenser_sb_generic
#[allow(clippy::too_many_arguments)]
fn predict_inter<T: Pixel>(
  refp: &Plane<T>, x: usize, y: usize, mv: MotionVector, bd: usize,
  dst: &mut Plane<T>, cpu: CpuFeatureLevel,
) {
  let row_frac = ((mv.row as i32) << 1) & 0xf;
  let col_frac = ((mv.col as i32) << 1) & 0xf;
  let qo = PlaneOffset {
    x: x as isize + (mv.col as isize >> 3) - 3,
    y: y as isize + (mv.row as isize >> 3) - 3,
  };
  let src = refp.slice(qo).clamp().subslice(3, 3);
  put_8tap(
    &mut dst.as_region_mut(),
    src,
    BS,
    BS,
    col_frac,
    row_frac,
    FilterMode::REGULAR,
    FilterMode::REGULAR,
    bd,
    cpu,
  );
}

fn fdct<T: Pixel>(
  src: &Plane<T>, x: usize, y: usize, pred: &Plane<T>, out: &mut [i32; 256],
  bd: usize, cpu: CpuFeatureLevel,
) {
  let mut res = Aligned::new([0i16; 256]);
  for r in 0..BS {
    for c in 0..BS {
      res.data[r * BS + c] = (px(src, x + c, y + r) - px(pred, c, r)) as i16;
    }
  }
  let mut coeffs = Aligned::<[MaybeUninit<T::Coeff>; 256]>::uninit_array();
  forward_transform(
    &res.data,
    &mut coeffs.data,
    BS,
    TxSize::TX_16X16,
    TxType::DCT_DCT,
    bd,
    cpu,
  );
  for (o, c) in out.iter_mut().zip(coeffs.data.iter()) {
    // SAFETY: forward_transform initialized all 256 coefficients.
    *o = unsafe { c.assume_init() }.into();
  }
}

/// Source-pass result of one block.
#[derive(Clone, Copy, Debug)]
struct SrcBlock {
  srcrf_dist: i64,
  srcrf_rate: i64,
  mv: MotionVector,
  best_rf: Option<usize>,
  newmv: bool,
  intra_mode: PredictionMode,
}

/// One reference of a model frame.
pub(crate) struct TplRef<T: Pixel> {
  pub ofn: u64,
  pub mv_index: usize,
  /// Source picture of the reference, used when the model has no copy.
  pub frame: Arc<Frame<T>>,
}

/// One frame of the model window, in coding order.
pub(crate) struct TplFrame<T: Pixel> {
  pub ofn: u64,
  pub intra: bool,
  pub layer: usize,
  /// Hierarchy levels of the frame's mini-GOP.
  pub hl: usize,
  /// Picture the frame is modelled from and later frames search: the
  /// temporally filtered picture when the filter touched the frame.
  // SAH: enhanced_pic, whose luma input_padded_pic shares
  pub source: Arc<Frame<T>>,
  pub refs: ArrayVec<TplRef<T>, 7>,
  pub me: Option<RefMEStats>,
}

/// Encoder-wide parameters of the model.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TplParams {
  pub w: usize,
  pub h: usize,
  pub bd: usize,
  pub cq: usize,
  pub cpu: CpuFeatureLevel,
}

/// What the rate control remembers about a coded frame.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TplCoded {
  pub q: usize,
  pub layer: usize,
  pub input_frameno: u64,
}

/// Model state kept across windows.
pub(crate) struct TplState<T: Pixel> {
  src_cache: BTreeMap<u64, Arc<Vec<Option<SrcBlock>>>>,
  sources: BTreeMap<u64, Arc<Frame<T>>>,
  pub results: BTreeMap<u64, TplFrameResult>,
  pub coded: BTreeMap<u64, TplCoded>,
  pub last_run_ofn: Option<u64>,
}

impl<T: Pixel> Default for TplState<T> {
  fn default() -> Self {
    TplState {
      src_cache: BTreeMap::new(),
      sources: BTreeMap::new(),
      results: BTreeMap::new(),
      coded: BTreeMap::new(),
      last_run_ofn: None,
    }
  }
}

/// Visits the 16x16 blocks in superblock raster order and z-order inside
/// each 64x64 superblock, skipping blocks that are mostly outside the frame.
// SAH: tpl_mc_flow_dispenser
fn for_each_block(grid: &TplGrid, mut f: impl FnMut(usize, usize)) {
  for sby in 0..grid.sb_rows() {
    for sbx in 0..grid.sb_cols() {
      for i in 0..16 {
        let bx = sbx * SB_IN_BS + ((i & 1) + ((i >> 2) & 1) * 2);
        let by = sby * SB_IN_BS + (((i >> 1) & 1) + ((i >> 3) & 1) * 2);
        let x = bx * BS;
        let y = by * BS;
        if x + 8 > grid.w || y + 8 > grid.h {
          continue;
        }
        f(bx, by);
      }
    }
  }
}

impl<T: Pixel> TplState<T> {
  fn ref_source(&self, r: &TplRef<T>) -> Arc<Frame<T>> {
    self.sources.get(&r.ofn).cloned().unwrap_or_else(|| r.frame.clone())
  }

  // SAH: tpl_mc_flow_dispenser_sb_generic
  fn source_pass(
    &self, f: &TplFrame<T>, p: &TplParams,
  ) -> Vec<Option<SrcBlock>> {
    let grid = TplGrid::new(p.w, p.h);
    let qindex = tpl_frame_qindex(p.cq, f.hl, f.layer, f.intra);
    let quant = TplQuant::new(qindex, p.bd);
    let scan = av1_scan_orders[TxSize::TX_16X16 as usize]
      [TxType::DCT_DCT as usize]
      .scan;
    let src = &f.source.planes[0];
    let refs = f.refs.iter().map(|r| self.ref_source(r)).collect::<Vec<_>>();
    let me_guard = f.me.as_ref().map(|m| m.read().expect("poisoned lock"));
    let mut pred = Plane::<T>::new(BS, BS, 0, 0, 0, 0);
    let mut out = vec![None; grid.cols * grid.rows];
    let mut coeff = [0i32; 256];
    let mut best_coeff = [0i32; 256];
    let mut qc = [0i32; 256];
    let mut dqc = [0i32; 256];
    for_each_block(&grid, |bx, by| {
      let x = bx * BS;
      let y = by * BS;
      let mut best_intra = i64::MAX;
      let mut best_mode = PredictionMode::DC_PRED;
      for &mode in TPL_INTRA_MODES.iter() {
        predict_intra(mode, src, x, y, p.w, p.h, p.bd, &mut pred, p.cpu);
        fdct(src, x, y, &pred, &mut coeff, p.bd, p.cpu);
        let cost = satd(&coeff);
        if cost < best_intra {
          best_intra = cost;
          best_mode = mode;
          best_coeff = coeff;
        }
      }
      let mut best_inter = i64::MAX;
      let mut best_rf = None;
      let mut best_mv = MotionVector::default();
      let mut inter_coeff = [0i32; 256];
      if !f.intra {
        if let Some(me) = me_guard.as_ref() {
          for (rf, (r, rsrc)) in f.refs.iter().zip(refs.iter()).enumerate() {
            let stats = &me[r.mv_index];
            let mi_y = (y >> 2).min(stats.rows.saturating_sub(1));
            let mi_x = (x >> 2).min(stats.cols.saturating_sub(1));
            let mv = stats[mi_y][mi_x].mv;
            let lo_c = (-32 - x as i64) * 8;
            let hi_c = (p.w as i64 - 1 + 32 - BS as i64 - x as i64) * 8;
            let lo_r = (-32 - y as i64) * 8;
            let hi_r = (p.h as i64 - 1 + 32 - BS as i64 - y as i64) * 8;
            let mv = MotionVector {
              row: (mv.row as i64).clamp(lo_r, hi_r) as i16,
              col: (mv.col as i64).clamp(lo_c, hi_c) as i16,
            };
            let mv =
              tpl_subpel_search(src, &rsrc.planes[0], x, y, p.w, p.h, mv);
            predict_inter(&rsrc.planes[0], x, y, mv, p.bd, &mut pred, p.cpu);
            fdct(src, x, y, &pred, &mut coeff, p.bd, p.cpu);
            let cost = satd(&coeff);
            if cost < best_inter {
              best_inter = cost;
              best_rf = Some(rf);
              best_mv = mv;
              inter_coeff = coeff;
            }
          }
        }
      }
      let newmv = best_inter < best_intra;
      if newmv {
        best_coeff = inter_coeff;
      }
      let eob = quantize_fp(&best_coeff, &quant, scan, &mut qc, &mut dqc);
      let err = block_error(&best_coeff, &dqc, p.bd);
      let rate = rate_estimator(&qc, eob, scan);
      out[by * grid.cols + bx] = Some(SrcBlock {
        srcrf_dist: err << TPL_DEP_COST_SCALE_LOG2,
        srcrf_rate: rate << TPL_DEP_COST_SCALE_LOG2,
        mv: best_mv,
        best_rf,
        newmv,
        intra_mode: best_mode,
      });
    });
    out
  }

  // SAH: tpl_mc_flow_dispenser
  fn recon_pass(
    &self, f: &TplFrame<T>, src_blocks: &[Option<SrcBlock>], p: &TplParams,
    recon: &BTreeMap<u64, Plane<T>>,
  ) -> (Plane<T>, Vec<TplStats>) {
    let grid = TplGrid::new(p.w, p.h);
    let qindex = tpl_frame_qindex(p.cq, f.hl, f.layer, f.intra);
    let quant = TplQuant::new(qindex, p.bd);
    let scan = av1_scan_orders[TxSize::TX_16X16 as usize]
      [TxType::DCT_DCT as usize]
      .scan;
    let src = &f.source.planes[0];
    let refs = f.refs.iter().map(|r| self.ref_source(r)).collect::<Vec<_>>();
    let mut rec = src.clone();
    let mut pred = Plane::<T>::new(BS, BS, 0, 0, 0, 0);
    let mut stats = vec![TplStats::default(); grid.cols * grid.rows];
    let mut coeff = [0i32; 256];
    let mut qc = [0i32; 256];
    let mut dqc = [0i32; 256];
    let mut dq = Aligned::new([T::Coeff::cast_from(0); 256]);
    for_each_block(&grid, |bx, by| {
      let Some(sb) = src_blocks[by * grid.cols + bx] else { return };
      let x = bx * BS;
      let y = by * BS;
      if sb.newmv {
        let rf = sb.best_rf.unwrap();
        let refp = match recon.get(&f.refs[rf].ofn) {
          Some(r) => r,
          None => &refs[rf].planes[0],
        };
        predict_inter(refp, x, y, sb.mv, p.bd, &mut pred, p.cpu);
      } else {
        predict_intra(
          sb.intra_mode,
          &rec,
          x,
          y,
          p.w,
          p.h,
          p.bd,
          &mut pred,
          p.cpu,
        );
      }
      fdct(src, x, y, &pred, &mut coeff, p.bd, p.cpu);
      let eob = quantize_fp(&coeff, &quant, scan, &mut qc, &mut dqc);
      let err = block_error(&coeff, &dqc, p.bd);
      let rate = rate_estimator(&qc, eob, scan);
      {
        let mut region = rec.region_mut(Area::Rect {
          x: x as isize,
          y: y as isize,
          width: BS,
          height: BS,
        });
        for r in 0..BS {
          for c in 0..BS {
            region[r][c] = pred.data_origin()[r * pred.cfg.stride + c];
          }
        }
        if eob > 0 {
          for (d, &v) in dq.data.iter_mut().zip(dqc.iter()) {
            *d = T::Coeff::cast_from(v);
          }
          inverse_transform_add(
            &dq.data,
            &mut region,
            eob as u16,
            TxSize::TX_16X16,
            TxType::DCT_DCT,
            p.bd,
            p.cpu,
          );
        }
      }
      let mut s = TplStats {
        srcrf_dist: sb.srcrf_dist,
        srcrf_rate: sb.srcrf_rate,
        recrf_dist: err << TPL_DEP_COST_SCALE_LOG2,
        recrf_rate: rate << TPL_DEP_COST_SCALE_LOG2,
        ..Default::default()
      };
      if !sb.newmv {
        s.srcrf_dist = s.recrf_dist;
        s.srcrf_rate = s.recrf_rate;
      }
      s.recrf_dist = s.recrf_dist.max(s.srcrf_dist);
      s.recrf_rate = s.recrf_rate.max(s.srcrf_rate);
      if !f.intra {
        if let Some(rf) = sb.best_rf {
          s.mv = sb.mv;
          s.ref_ofn = Some(f.refs[rf].ofn);
        }
      }
      // SAH: result_model_store
      s.srcrf_dist = s.srcrf_dist.max(1);
      s.recrf_dist = s.recrf_dist.max(1);
      s.srcrf_rate = s.srcrf_rate.max(1);
      s.recrf_rate = s.recrf_rate.max(1);
      stats[by * grid.cols + bx] = s;
    });
    rec.pad(p.w, p.h);
    (rec, stats)
  }

  /// Runs the model over one window of frames in coding order. The first
  /// frame is the one about to be coded.
  // SAH: tpl_mc_flow
  pub(crate) fn run(&mut self, frames: &[TplFrame<T>], p: &TplParams) {
    let Some(first) = frames.first() else { return };
    self.last_run_ofn = Some(first.ofn);
    for f in frames.iter() {
      self.sources.insert(f.ofn, f.source.clone());
    }
    for f in frames.iter() {
      if !self.src_cache.contains_key(&f.ofn) {
        let blocks = self.source_pass(f, p);
        self.src_cache.insert(f.ofn, Arc::new(blocks));
      }
    }
    let grid = TplGrid::new(p.w, p.h);
    let mut recon = BTreeMap::new();
    let mut all_stats = Vec::with_capacity(frames.len());
    for f in frames.iter() {
      let blocks = self.src_cache[&f.ofn].clone();
      let (rec, stats) = self.recon_pass(f, &blocks, p, &recon);
      recon.insert(f.ofn, rec);
      all_stats.push(stats);
    }
    // SAH: tpl_mc_flow_synthesizer
    for i in (0..frames.len()).rev() {
      for by in 0..grid.rows {
        for bx in 0..grid.cols {
          let cur = all_stats[i][by * grid.cols + bx];
          let Some(ref_ofn) = cur.ref_ofn else { continue };
          if cur.recrf_dist == 0 {
            continue;
          }
          if let Some(j) = frames.iter().position(|f| f.ofn == ref_ofn) {
            tpl_model_update_b(&cur, by, bx, &mut all_stats[j], &grid);
          }
        }
      }
    }
    for (f, stats) in frames.iter().zip(all_stats.iter()) {
      let qindex = tpl_frame_qindex(p.cq, f.hl, f.layer, f.intra);
      let ut = UpdateType::new(f.intra, f.layer, f.hl);
      let base_rdmult =
        rd_mult_based_on_qindex(8, ut, qindex) / TPL_RDMULT_SCALING_FACTOR;
      let res = generate_r0beta(stats, &grid, base_rdmult, frames.len());
      self.results.insert(f.ofn, res);
    }
    let keep = |k: &u64| frames.iter().any(|f| f.ofn == *k);
    self.sources.retain(|k, _| keep(k));
    self.src_cache.retain(|k, _| keep(k));
    let first_ofn = first.ofn;
    self.results.retain(|&k, _| k >= first_ofn);
    self.coded.retain(|&k, _| k + 64 >= first_ofn);
  }
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn tpl_model_update_b_matches_hand_computed() {
    let grid = TplGrid::new(64, 64);
    let mut refs = vec![TplStats::default(); grid.cols * grid.rows];
    let cur = TplStats {
      srcrf_dist: 1000,
      recrf_dist: 2000,
      srcrf_rate: 300,
      recrf_rate: 500,
      mc_dep_dist: 400,
      mc_dep_rate: 0,
      mv: MotionVector { row: 32, col: -16 },
      ref_ofn: Some(0),
    };
    tpl_model_update_b(&cur, 1, 1, &mut refs, &grid);
    let d: Vec<_> = refs.iter().map(|s| s.mc_dep_dist).collect();
    let r: Vec<_> = refs.iter().map(|s| s.mc_dep_rate).collect();
    let mut ed = vec![0; 16];
    let mut er = vec![0; 16];
    ed[4] = 112;
    ed[5] = 787;
    ed[8] = 37;
    ed[9] = 262;
    er[4] = 18;
    er[5] = 131;
    er[8] = 6;
    er[9] = 43;
    assert_eq!(d, ed);
    assert_eq!(r, er);

    let mut refs = vec![TplStats::default(); grid.cols * grid.rows];
    let cur = TplStats { mv: MotionVector { row: -24, col: 40 }, ..cur };
    tpl_model_update_b(&cur, 0, 0, &mut refs, &grid);
    let d: Vec<_> = refs.iter().map(|s| s.mc_dep_dist).collect();
    let mut ed = vec![0; 16];
    ed[0] = 1200 * 143 / 256;
    ed[1] = 1200 * 65 / 256;
    assert_eq!(d, ed);
  }

  fn plane_from(w: usize, h: usize, f: impl Fn(usize) -> u16) -> Plane<u16> {
    let mut p = Plane::<u16>::new(w, h, 0, 0, 0, 0);
    let stride = p.cfg.stride;
    let data = p.data_origin_mut();
    for y in 0..h {
      for x in 0..w {
        data[y * stride + x] = f(x);
      }
    }
    p
  }

  #[test]
  fn tpl_subpel_search_finds_half_pel_match() {
    // The reference is x*x per column. The source is its half-pel bilinear
    // interpolation, (x*x + (x+1)*(x+1) + 1) >> 1 = x*x + x + 1.
    let refp = plane_from(64, 32, |x| (x * x) as u16);
    let src = plane_from(64, 32, |x| (x * x + x + 1) as u16);
    let at = |col: i16| {
      subpel_variance(&src, &refp, 16, 0, MotionVector { row: 0, col })
    };
    // Full pel: the error is -(x+1) for x in 16..32 on each of 16 rows, so the
    // variance is 16 * (16*16 - 1) / 12 per row.
    assert_eq!(at(0), 16 * 340);
    // One pixel right: the error is x, the same spread.
    assert_eq!(at(8), 16 * 340);
    assert_eq!(at(4), 0);
    let mv = tpl_subpel_search(
      &src,
      &refp,
      16,
      0,
      64,
      32,
      MotionVector { row: 0, col: 0 },
    );
    assert_eq!(mv, MotionVector { row: 0, col: 4 });
    // A sub-pel start is floored to full pel before the search.
    let mv = tpl_subpel_search(
      &src,
      &refp,
      16,
      0,
      64,
      32,
      MotionVector { row: 3, col: 7 },
    );
    assert_eq!(mv, MotionVector { row: 0, col: 4 });
  }

  #[test]
  fn tpl_delta_rate_cost_matches_hand_computed() {
    let s = TPL_DEP_COST_SCALE_LOG2 + AV1_PROB_COST_SHIFT;
    assert_eq!(delta_rate_cost(0, 2000, 1000, 256), 0);
    assert_eq!(delta_rate_cost(256 << s, 2000, 1000, 256), 86 << s);
    assert_eq!(delta_rate_cost((256 * 4) << s, 2000, 1000, 256), 128 << s);
    assert_eq!(delta_rate_cost(12345, 2000, 100, 256), 12345);
  }

  #[test]
  fn tpl_r0_beta_and_factors_match_hand_computed() {
    let grid = TplGrid::new(128, 16);
    let mut stats = vec![TplStats::default(); grid.cols * grid.rows];
    stats[0] = TplStats {
      recrf_dist: 1000,
      mc_dep_rate: 512,
      mc_dep_dist: 10,
      ..Default::default()
    };
    stats[4] = TplStats { recrf_dist: 3000, ..Default::default() };
    let res = generate_r0beta(&stats, &grid, 100, 8);
    assert!(res.valid);
    let r0 = 512000.0 / 513380.0;
    assert!((res.r0 - r0).abs() < 1e-12);
    let rk_a = 128000.0 / 129380.0;
    assert!((res.factors[0] - (1.2 + rk_a / r0)).abs() < 1e-12);
    assert!((res.factors[4] - (1.2 + 1.0 / r0)).abs() < 1e-12);
    assert!((res.factors[1] - 1.2).abs() < 1e-12);
    assert!((res.beta[0] - r0 / rk_a).abs() < 1e-12);
    assert!((res.beta[1] - r0).abs() < 1e-12);

    let empty = vec![TplStats::default(); grid.cols * grid.rows];
    assert!(!generate_r0beta(&empty, &grid, 100, 8).valid);
  }

  #[test]
  fn tpl_quantize_error_and_rate_match_hand_computed() {
    let scan = av1_scan_orders[TxSize::TX_16X16 as usize]
      [TxType::DCT_DCT as usize]
      .scan;
    let q = TplQuant {
      dequant: [8, 10],
      quant_fp: [8192, 6553],
      round_fp: [4, 5],
      bd: 8,
    };
    let mut coeff = [0i32; 256];
    coeff[scan[0] as usize] = 20;
    coeff[scan[1] as usize] = -23;
    coeff[scan[5] as usize] = 4;
    coeff[scan[7] as usize] = 6;
    let mut qc = [0; 256];
    let mut dqc = [0; 256];
    let eob = quantize_fp(&coeff, &q, scan, &mut qc, &mut dqc);
    assert_eq!(eob, 8);
    assert_eq!(qc[scan[0] as usize], 3);
    assert_eq!(dqc[scan[0] as usize], 24);
    assert_eq!(qc[scan[1] as usize], -2);
    assert_eq!(dqc[scan[1] as usize], -20);
    assert_eq!(qc[scan[5] as usize], 0);
    assert_eq!(qc[scan[7] as usize], 1);
    assert_eq!(block_error(&coeff, &dqc, 8), 14);
    assert_eq!(rate_estimator(&qc, eob, scan), 16 << 9);
  }

  #[test]
  fn tpl_qindex_helpers_are_consistent() {
    for bd in [8, 10] {
      for cq in [20usize, 100, 200] {
        assert_eq!(q_index_from_qstep_ratio(cq, 1.0, bd), cq);
        let q = q_index_from_qstep_ratio(cq, 0.5, bd);
        assert!(dcq(q, bd) as f64 <= dcq(cq, bd) as f64 * 0.5);
        assert!(dcq(q + 1, bd) as f64 > dcq(cq, bd) as f64 * 0.5);
      }
    }
    let q = convert_qindex_to_q(100, 8);
    assert_eq!(compute_qdelta(q, q, 8), 0);
    assert!(compute_qdelta(q, q * 0.6, 8) < 0);
    assert_eq!(tpl_frame_qindex(100, 2, 2, false), 100);
    assert!(
      tpl_frame_qindex(100, 2, 0, false) < tpl_frame_qindex(100, 2, 1, false)
    );
    assert!(
      tpl_frame_qindex(100, 2, 0, true) < tpl_frame_qindex(100, 2, 0, false)
    );
  }

  #[test]
  fn tpl_base_q_idx_parameters_track_qindex() {
    use crate::color::ChromaSampling;
    use crate::rate::QuantizerParameters;
    for bd in [8, 10] {
      for intra in [false, true] {
        let mut prev_lambda = 0.0;
        for q in 1..=255u8 {
          let qp = QuantizerParameters::new_from_base_q_idx(
            q,
            bd,
            ChromaSampling::Cs420,
            intra,
          );
          assert_eq!(qp.ac_qi[0], q);
          // The luma DC index comes from the same quantizer value, so it
          // sits at or above the AC index, within the delta-q range.
          let d = qp.dc_qi[0] as i32 - q as i32;
          assert!((-2..=63).contains(&d), "{q} {:?}", qp.dc_qi);
          assert!(qp.lambda >= prev_lambda);
          prev_lambda = qp.lambda;
        }
      }
    }
  }

  #[test]
  fn tpl_crf_qindex_follows_layers() {
    let refs = CrfRefs {
      l0_q: Some(80),
      l1_q: Some(90),
      l0_layer: 0,
      l1_layer: Some(0),
    };
    // Leaf frame without r0 takes the leaf q, at least the anchor q.
    assert_eq!(crf_qindex_calc(120, 2, 2, false, None, refs, 1, 255, 8), 120);
    // Internal layer interpolates between the anchor q and the leaf q.
    assert_eq!(
      crf_qindex_calc(120, 2, 1, false, None, refs, 1, 255, 8),
      ((100 * 90 + 300 * 120 + 200) / 400) as usize
    );
    // Base layer with r0 lowers q below the leaf q.
    let q = crf_qindex_calc(120, 2, 0, false, Some((0.5, 8)), refs, 1, 255, 8);
    assert!(q < 120);
    assert_eq!(
      q,
      q_index_from_qstep_ratio(120, (0.5f64.sqrt() * 0.9 * 1.125).min(0.9), 8)
    );
  }

  fn intra_edge_is_aligned<T: Pixel>() {
    let above = std::array::from_fn(|i| i as i32);
    let left = std::array::from_fn(|i| 100 + i as i32);
    let buf = edge_buffer::<T>(&above, &left);
    let edge = IntraEdge::from_contiguous(&buf.data, EDGE_HALF);
    // dav1d's edge: 128 samples either side of a 64-byte aligned top-left.
    assert_eq!(edge.top_left_ptr() as usize % 64, 0);
    let (l, tl, a) = edge.as_slices();
    assert_eq!((l.len(), a.len()), (EDGE_HALF, EDGE_HALF));
    assert_eq!(i32::cast_from(tl[0]), 0);
    assert_eq!(i32::cast_from(a[0]), 1);
    assert_eq!(i32::cast_from(l[EDGE_HALF - 1]), 101);
  }

  #[test]
  fn tpl_intra_edge_is_aligned() {
    intra_edge_is_aligned::<u8>();
    intra_edge_is_aligned::<u16>();
  }

  #[test]
  #[cfg(debug_assertions)]
  #[should_panic]
  fn misaligned_intra_edge_fails() {
    let buf = Aligned::new([0u8; EDGE_LEN + 1]);
    let _ = IntraEdge::from_contiguous(&buf.data[1..], EDGE_HALF);
  }

  /// Every mode the propagation statistics try, at every edge variant: the
  /// CPU's intra kernels match the Rust predictor.
  fn intra_kernels_match<T: Pixel>(bd: usize) {
    let (w, h) = (3 * BS, 3 * BS);
    let mut nbr = Plane::<T>::new(w, h, 0, 0, 0, 0);
    let max = (1u16 << bd) - 1;
    for (i, p) in nbr.data.iter_mut().enumerate() {
      *p = T::cast_from((i as u16).wrapping_mul(2654) & max);
    }
    for &mode in TPL_INTRA_MODES.iter() {
      for (x, y) in [(0, 0), (BS, 0), (0, BS), (BS, BS)] {
        let out =
          [CpuFeatureLevel::default(), CpuFeatureLevel::RUST].map(|cpu| {
            let mut pred = Plane::<T>::new(BS, BS, 0, 0, 0, 0);
            predict_intra(mode, &nbr, x, y, w, h, bd, &mut pred, cpu);
            pred
          });
        assert!(out[0].data[..] == out[1].data[..], "{mode:?} at {x}, {y}");
      }
    }
  }

  #[test]
  fn tpl_intra_kernels_match_rust() {
    intra_kernels_match::<u8>(8);
    intra_kernels_match::<u16>(10);
  }
}
