// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Per-frame first-pass statistics measured on 16x16 source blocks.

use crate::frame::Frame;
use crate::quantize::{ac_q, dc_q};
use crate::util::{CastFromPrimitive, Pixel};
use std::sync::Arc;

/// The first-pass statistics of one source frame.
// libaom: FIRSTPASS_STATS
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct FirstPassStats {
  pub frame: f64,
  pub weight: f64,
  pub intra_error: f64,
  pub coded_error: f64,
  pub sr_coded_error: f64,
  pub lt_coded_error: f64,
  pub pcnt_inter: f64,
  pub pcnt_motion: f64,
  pub pcnt_second_ref: f64,
  pub pcnt_neutral: f64,
  pub intra_skip_pct: f64,
  pub inactive_zone_rows: f64,
  pub mvr: f64,
  pub mvr_abs: f64,
  pub mvc: f64,
  pub mvc_abs: f64,
  pub mvrv: f64,
  pub mvcv: f64,
  pub mv_in_out_count: f64,
  pub new_mv_count: f64,
  pub raw_error_stdev: f64,
  pub log_intra_error: f64,
  pub log_coded_error: f64,
}

/// The number of serialized fields of `FirstPassStats`.
pub(crate) const FP_STATS_NFIELDS: usize = 23;

impl FirstPassStats {
  /// The fields in serialization order.
  pub(crate) const fn to_fields(&self) -> [f64; FP_STATS_NFIELDS] {
    [
      self.frame,
      self.weight,
      self.intra_error,
      self.coded_error,
      self.sr_coded_error,
      self.lt_coded_error,
      self.pcnt_inter,
      self.pcnt_motion,
      self.pcnt_second_ref,
      self.pcnt_neutral,
      self.intra_skip_pct,
      self.inactive_zone_rows,
      self.mvr,
      self.mvr_abs,
      self.mvc,
      self.mvc_abs,
      self.mvrv,
      self.mvcv,
      self.mv_in_out_count,
      self.new_mv_count,
      self.raw_error_stdev,
      self.log_intra_error,
      self.log_coded_error,
    ]
  }

  /// The inverse of `to_fields`.
  pub(crate) const fn from_fields(f: &[f64; FP_STATS_NFIELDS]) -> Self {
    FirstPassStats {
      frame: f[0],
      weight: f[1],
      intra_error: f[2],
      coded_error: f[3],
      sr_coded_error: f[4],
      lt_coded_error: f[5],
      pcnt_inter: f[6],
      pcnt_motion: f[7],
      pcnt_second_ref: f[8],
      pcnt_neutral: f[9],
      intra_skip_pct: f[10],
      inactive_zone_rows: f[11],
      mvr: f[12],
      mvr_abs: f[13],
      mvc: f[14],
      mvc_abs: f[15],
      mvrv: f[16],
      mvcv: f[17],
      mv_in_out_count: f[18],
      new_mv_count: f[19],
      raw_error_stdev: f[20],
      log_intra_error: f[21],
      log_coded_error: f[22],
    }
  }
}

// libaom: firstpass.c constants.
const INTRA_MODE_PENALTY: i64 = 1024;
const NEW_MV_MODE_PENALTY: i64 = 32;
const DARK_THRESH: i32 = 64;
const NCOUNT_INTRA_THRESH: i64 = 8192;
const NCOUNT_INTRA_FACTOR: i64 = 3;
const UL_INTRA_THRESH: i64 = 50;
// libaom: MAX_FULL_PEL_VAL
const MAX_FULL_PEL_VAL: i32 = 1023;
// libaom: av1_init_motion_fpf (MAX_FIRST_STEP down to 1)
const FPF_SEARCH_STEPS: usize = 11;
// libaom: AOM_INTERP_EXTEND
const INTERP_EXTEND: i32 = 4;
// libaom: av1_get_enc_border_size with a 128x128 superblock
const ENC_BORDER: i32 = 128 + 32;
// libaom speed 5 first-pass features (av1_set_good_speed_features...).
// libaom: fp_sf.reduce_mv_step_param
const REDUCE_MV_STEP_PARAM: i32 = 4;
// libaom: fp_sf.skip_motion_search_threshold
const SKIP_MOTION_SEARCH_THRESHOLD: i64 = 25;

// libaom: FIRST_PASS_Q
const FIRST_PASS_Q: f64 = 10.0;
// libaom: AV1_PROB_COST_SHIFT
const PROB_COST_SHIFT: u32 = 9;
// libaom: RDDIV_BITS + AV1_PROB_COST_SHIFT - RD_EPB_SHIFT
//  + PIXEL_TRANSFORM_ERROR_SCALE (mv_err_cost)
const MV_ERR_COST_SHIFT: u32 = 7 + 9 - 6 + 4;

// libaom: av1_prob_cost
const PROB_COST: [u16; 129] = [
  512, 506, 501, 495, 489, 484, 478, 473, 467, 462, 456, 451, 446, 441, 435,
  430, 425, 420, 415, 410, 405, 400, 395, 390, 385, 380, 375, 371, 366, 361,
  356, 352, 347, 343, 338, 333, 329, 324, 320, 316, 311, 307, 302, 298, 294,
  289, 285, 281, 277, 273, 268, 264, 260, 256, 252, 248, 244, 240, 236, 232,
  228, 224, 220, 216, 212, 209, 205, 201, 197, 194, 190, 186, 182, 179, 175,
  171, 168, 164, 161, 157, 153, 150, 146, 143, 139, 136, 132, 129, 125, 122,
  119, 115, 112, 109, 105, 102, 99, 95, 92, 89, 86, 82, 79, 76, 73, 70, 66,
  63, 60, 57, 54, 51, 48, 45, 42, 38, 35, 32, 29, 26, 23, 20, 18, 15, 12, 9,
  6, 3, 3,
];

// libaom: av1_cost_symbol_clamped
fn cost_symbol(p15: i32) -> i32 {
  let p15 = p15.clamp(4, 32767); // libaom: EC_MIN_PROB .. CDF_PROB_TOP - 1
  let msb = 31 - (p15 as u32).leading_zeros() as i32;
  let shift = 14 - msb;
  let idx = (((p15 as u32) << shift) - 16320) >> 7;
  PROB_COST[idx as usize] as i32 + (shift << PROB_COST_SHIFT)
}

// libaom: av1_cost_tokens_from_cdf, given the AOM_CDFn arguments
fn costs_from_cdf<const N: usize>(cdf: [i32; N]) -> [i32; N] {
  let mut out = [0; N];
  let mut prev = 0;
  for i in 0..N {
    let cur = if i + 1 < N { cdf[i] } else { 32768 };
    out[i] = cost_symbol(cur - prev);
    prev = cur;
  }
  out
}

/// Motion vector rate terms of the libaom first pass: the default `nmvc`
/// costs at high precision, and the lambdas at `FIRST_PASS_Q`.
// libaom: default_nmv_context, av1_build_nmv_cost_table,
//  av1_initialize_rd_consts, av1_set_sad_per_bit
struct MvCost {
  joint: [i32; 4],
  sign: [i32; 2],
  class: [i32; 11],
  class0: [i32; 2],
  bits: [[i32; 2]; 10],
  class0_fp: [[i32; 4]; 2],
  fp: [i32; 4],
  class0_hp: [i32; 2],
  hp: [i32; 2],
  errorperbit: i64,
  sadperbit: i64,
}

impl MvCost {
  fn new(bit_depth: usize) -> Self {
    // libaom: av1_convert_qindex_to_q
    let qindex_to_q = |qindex: u8| {
      let shift = match bit_depth {
        10 => 16.,
        12 => 64.,
        _ => 4.,
      };
      ac_q(qindex, 0, bit_depth).get() as f64 / shift
    };
    // libaom: find_fp_qindex / av1_find_qindex
    let (mut low, mut high) = (0u8, 255u8);
    while low < high {
      let mid = ((low as u16 + high as u16) >> 1) as u8;
      if qindex_to_q(mid) < FIRST_PASS_Q {
        low = mid + 1;
      } else {
        high = mid;
      }
    }
    let qindex = low;
    // libaom: av1_compute_rd_mult_based_on_qindex with KF_UPDATE (the
    //  first pass leaves the GF group at its zeroed KF_UPDATE entry)
    let q = dc_q(qindex, 0, bit_depth).get() as i64;
    let mut rdmult = ((q * q) as f64 * (3.3 + 0.0015 * q as f64)) as i64;
    rdmult = match bit_depth {
      10 => round_pow2(rdmult, 4),
      12 => round_pow2(rdmult, 8),
      _ => rdmult,
    };
    let rdmult = rdmult.max(1);
    // libaom: av1_set_error_per_bit
    let errorperbit = (rdmult >> 6).max(1);
    // libaom: init_me_luts_bd
    let sadperbit = (0.0418 * qindex_to_q(qindex) + 2.4107) as i64;

    let mut bits = [[0; 2]; 10];
    for (b, &p) in
      bits.iter_mut().zip(&[136, 140, 148, 160, 176, 192, 224, 234, 234, 240])
    {
      *b = costs_from_cdf([128 * p, 0]);
    }
    MvCost {
      joint: costs_from_cdf([4096, 11264, 19328, 0]),
      sign: costs_from_cdf([128 * 128, 0]),
      class: costs_from_cdf([
        28672, 30976, 31858, 32320, 32551, 32656, 32740, 32757, 32762, 32767,
        0,
      ]),
      class0: costs_from_cdf([216 * 128, 0]),
      bits,
      class0_fp: [
        costs_from_cdf([16384, 24576, 26624, 0]),
        costs_from_cdf([12288, 21248, 24128, 0]),
      ],
      fp: costs_from_cdf([8192, 17408, 21248, 0]),
      class0_hp: costs_from_cdf([160 * 128, 0]),
      hp: costs_from_cdf([128 * 128, 0]),
      errorperbit,
      sadperbit,
    }
  }

  // libaom: av1_build_nmv_component_cost_table, evaluated for one value
  //  (1/8 pel) instead of tabulated
  fn component(&self, v: i32) -> i32 {
    if v == 0 {
      return 0;
    }
    let z = v.unsigned_abs() as i32 - 1;
    // libaom: av1_get_mv_class
    let c = if z >= 2 * 4096 {
      10
    } else if z >> 3 == 0 {
      0
    } else {
      31 - ((z >> 3) as u32).leading_zeros() as i32
    };
    let base = if c == 0 { 0 } else { 2 << (c + 2) };
    let offset = z - base;
    let d = (offset >> 3) as usize;
    let f = ((offset >> 1) & 3) as usize;
    let e = (offset & 1) as usize;
    let mut cost = self.sign[(v < 0) as usize] + self.class[c as usize];
    if c == 0 {
      cost += self.class0[d] + self.class0_fp[d][f] + self.class0_hp[e];
    } else {
      for i in 0..c as usize {
        cost += self.bits[i][(d >> i) & 1];
      }
      cost += self.fp[f] + self.hp[e];
    }
    cost
  }

  // libaom: mv_cost
  fn mv_cost(&self, row: i32, col: i32) -> i64 {
    // libaom: av1_get_mv_joint
    let joint = match (row != 0, col != 0) {
      (false, false) => 0,
      (false, true) => 1,
      (true, false) => 2,
      (true, true) => 3,
    };
    (self.joint[joint] + self.component(row) + self.component(col)) as i64
  }
}

/// The reference motion vector the rate terms are measured against.
// libaom: MV_COST_PARAMS
struct MvCostParams<'a> {
  cost: &'a MvCost,
  // 1/8 pel
  ref_mv: Mv,
  full_ref_mv: Mv,
}

impl MvCostParams<'_> {
  // libaom: mvsad_err_cost (MV_COST_ENTROPY)
  fn sad_cost(&self, mv: Mv) -> u32 {
    let c = self.cost.mv_cost(
      (mv.row - self.full_ref_mv.row) * 8,
      (mv.col - self.full_ref_mv.col) * 8,
    );
    round_pow2(c * self.cost.sadperbit, PROB_COST_SHIFT) as u32
  }

  // libaom: mv_err_cost (MV_COST_ENTROPY) of get_mv_from_fullmv(mv)
  fn err_cost(&self, mv: Mv) -> i64 {
    let c = self
      .cost
      .mv_cost(mv.row * 8 - self.ref_mv.row, mv.col * 8 - self.ref_mv.col);
    round_pow2(c * self.cost.errorperbit, MV_ERR_COST_SHIFT)
  }
}

// Replicated border around the copied luma plane; covers the motion vector
//  limits (block fully outside by at most 8 pixels plus the alignment).
const BORDER: usize = 64;

// libaom: DOUBLE_DIVIDE_CHECK
fn double_divide_check(x: f64) -> f64 {
  if x < 0. {
    x - 0.000001
  } else {
    x + 0.000001
  }
}

// libaom: ROUND_POWER_OF_TWO / ROUND_POWER_OF_TWO_64
const fn round_pow2(v: i64, n: u32) -> i64 {
  if n == 0 {
    v
  } else {
    (v + (1 << (n - 1))) >> n
  }
}

/// A luma plane, extended by replication from the frame edges.
struct Luma {
  data: Vec<u16>,
  stride: usize,
}

impl Luma {
  fn from_frame<T: Pixel>(
    frame: &Frame<T>, width: usize, height: usize, aligned_w: usize,
    aligned_h: usize,
  ) -> Self {
    let plane = &frame.planes[0];
    let src = plane.data_origin();
    let src_stride = plane.cfg.stride;
    let stride = aligned_w + 2 * BORDER;
    let rows = aligned_h + 2 * BORDER;
    let mut data = Vec::with_capacity(stride * rows);
    for y in 0..rows {
      let sy = y.saturating_sub(BORDER).min(height - 1);
      let row = &src[sy * src_stride..sy * src_stride + width];
      let left = u16::cast_from(row[0]);
      let right = u16::cast_from(row[width - 1]);
      data.extend(std::iter::repeat(left).take(BORDER));
      data.extend(row.iter().map(|&p| u16::cast_from(p)));
      data.extend(std::iter::repeat(right).take(stride - BORDER - width));
    }
    Luma { data, stride }
  }

  #[inline]
  fn offset(&self, x: i32, y: i32) -> usize {
    (y as isize + BORDER as isize) as usize * self.stride
      + (x as isize + BORDER as isize) as usize
  }
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
struct Mv {
  row: i32,
  col: i32,
}

impl Mv {
  const ZERO: Mv = Mv { row: 0, col: 0 };
  const fn is_zero(self) -> bool {
    self.row == 0 && self.col == 0
  }
}

#[derive(Clone, Copy)]
struct MvLimits {
  row_min: i32,
  row_max: i32,
  col_min: i32,
  col_max: i32,
}

impl MvLimits {
  const fn contains(&self, mv: Mv) -> bool {
    mv.row >= self.row_min
      && mv.row <= self.row_max
      && mv.col >= self.col_min
      && mv.col <= self.col_max
  }

  // libaom: clamp_fullmv
  fn clamp(&self, mv: Mv) -> Mv {
    Mv {
      row: mv.row.clamp(self.row_min, self.row_max),
      col: mv.col.clamp(self.col_min, self.col_max),
    }
  }
}

// libaom: av1_init_motion_fpf
struct SearchSites {
  // [stage][site] for stage radius 1 << stage.
  sites: [[Mv; 13]; FPF_SEARCH_STEPS],
  count: [usize; FPF_SEARCH_STEPS],
}

impl SearchSites {
  fn new() -> Self {
    let mut sites = [[Mv::ZERO; 13]; FPF_SEARCH_STEPS];
    let mut count = [0; FPF_SEARCH_STEPS];
    for (stage, (s, c)) in sites.iter_mut().zip(count.iter_mut()).enumerate()
    {
      let radius = 1i32 << stage;
      let tan_radius = ((0.41 * radius as f64) as i32).max(1);
      *c = if radius == 1 { 8 } else { 12 };
      let mvs = [
        (0, 0),
        (-radius, 0),
        (radius, 0),
        (0, -radius),
        (0, radius),
        (-radius, -tan_radius),
        (radius, tan_radius),
        (-tan_radius, radius),
        (tan_radius, -radius),
        (-radius, tan_radius),
        (radius, -tan_radius),
        (tan_radius, radius),
        (-tan_radius, -radius),
      ];
      for (d, (row, col)) in s.iter_mut().zip(mvs) {
        *d = Mv { row, col };
      }
    }
    SearchSites { sites, count }
  }
}

/// One block's view of the source and a reference for motion search.
struct BlockSearch<'a> {
  src: &'a Luma,
  rf: &'a Luma,
  x: i32,
  y: i32,
  w: usize,
  h: usize,
  bit_depth: usize,
}

impl BlockSearch<'_> {
  fn sad(&self, mv: Mv) -> u32 {
    let s0 = self.src.offset(self.x, self.y);
    let r0 = self.rf.offset(self.x + mv.col, self.y + mv.row);
    let mut sad = 0u32;
    for j in 0..self.h {
      let s = &self.src.data[s0 + j * self.src.stride..][..self.w];
      let r = &self.rf.data[r0 + j * self.rf.stride..][..self.w];
      sad += s
        .iter()
        .zip(r)
        .map(|(&a, &b)| (a as i32 - b as i32).unsigned_abs())
        .sum::<u32>();
    }
    sad
  }

  // libaom: aom_variance / aom_highbd_{8,10,12}_variance; returns
  //  (variance, sse) with the bit-depth rounding of the reference.
  fn variance(&self, mv: Mv) -> (u32, u32) {
    let s0 = self.src.offset(self.x, self.y);
    let r0 = self.rf.offset(self.x + mv.col, self.y + mv.row);
    let mut sse = 0u64;
    let mut sum = 0i64;
    for j in 0..self.h {
      let s = &self.src.data[s0 + j * self.src.stride..][..self.w];
      let r = &self.rf.data[r0 + j * self.rf.stride..][..self.w];
      for (&a, &b) in s.iter().zip(r) {
        let d = a as i64 - b as i64;
        sum += d;
        sse += (d * d) as u64;
      }
    }
    let (sse, sum) = match self.bit_depth {
      10 => (round_pow2(sse as i64, 4), round_pow2(sum, 2)),
      12 => (round_pow2(sse as i64, 8), round_pow2(sum, 4)),
      _ => (sse as i64, sum),
    };
    let n = (self.w * self.h) as i64;
    let var = (sse - sum * sum / n).max(0);
    (var as u32, sse as u32)
  }

  // libaom: get_prediction_error_bitdepth
  fn prediction_error(&self, mv: Mv) -> i64 {
    self.variance(mv).1 as i64
  }

  // libaom: get_mvpred_var_cost
  fn var_cost(&self, mc: &MvCostParams, mv: Mv) -> i64 {
    self.variance(mv).0 as i64 + mc.err_cost(mv)
  }

  // libaom: diamond_search_sad
  fn diamond_search_sad(
    &self, sites: &SearchSites, limits: &MvLimits, mc: &MvCostParams,
    start: Mv, start_sad: u32, search_step: usize,
  ) -> (Mv, usize) {
    let tot_steps = FPF_SEARCH_STEPS - search_step;
    let mut best = start;
    let mut bestsad = start_sad;
    let mut is_off_center = false;
    let mut num_center_steps = 0;
    for step in (0..tot_steps).rev() {
      let site = &sites.sites[step];
      let mut best_site = 0;
      for (idx, d) in site.iter().enumerate().take(sites.count[step] + 1).skip(1)
      {
        let mv = Mv { row: best.row + d.row, col: best.col + d.col };
        if limits.contains(mv) {
          let mut sad = self.sad(mv);
          if sad < bestsad {
            sad += mc.sad_cost(mv);
            if sad < bestsad {
              bestsad = sad;
              best_site = idx;
            }
          }
        }
      }
      if best_site != 0 {
        best.row += site[best_site].row;
        best.col += site[best_site].col;
        is_off_center = true;
      }
      if !is_off_center {
        num_center_steps += 1;
      }
      // The radii of av1_init_motion_fpf all differ, so the reference's
      //  equal-radius skip never fires.
    }
    (best, num_center_steps)
  }

  // libaom: full_pixel_diamond
  fn full_pixel_diamond(
    &self, sites: &SearchSites, limits: &MvLimits, mc: &MvCostParams,
    start: Mv, step_param: usize,
  ) -> Mv {
    let start = limits.clamp(start);
    // libaom: get_start_mvpred_sad_cost
    let start_sad = self.sad(start) + mc.sad_cost(start);
    let (mut best, mut n) =
      self.diamond_search_sad(sites, limits, mc, start, start_sad, step_param);
    let mut bestsme = self.var_cost(mc, best);
    let further_steps = (FPF_SEARCH_STEPS - 1).saturating_sub(step_param);
    while n < further_steps {
      n += 1;
      let (tmp, num00) = self.diamond_search_sad(
        sites,
        limits,
        mc,
        start,
        start_sad,
        step_param + n,
      );
      let thissme = self.var_cost(mc, tmp);
      if thissme < bestsme {
        bestsme = thissme;
        best = tmp;
      }
      if num00 != 0 {
        n += num00;
      }
    }
    best
  }
}

// libaom: FRAME_STATS
#[derive(Default)]
struct FrameStats {
  brightness_factor: f64,
  coded_error: i64,
  image_data_start_row: Option<usize>,
  inter_count: i64,
  intra_error: i64,
  intra_factor: f64,
  intra_skip_count: i64,
  mv_count: i64,
  neutral_count: f64,
  new_mv_count: i64,
  second_ref_count: i64,
  sr_coded_error: i64,
  lt_coded_error: i64,
  sum_in_vectors: i64,
  sum_mvc: i64,
  sum_mvc_abs: i64,
  sum_mvcs: i64,
  sum_mvr: i64,
  sum_mvr_abs: i64,
  sum_mvrs: i64,
}

/// Measures `FirstPassStats` for each source frame in display order, keeping
/// the reference frames the way the first pass of libaom does.
// libaom: av1_first_pass
pub(crate) struct FirstPassAnalyzer {
  width: usize,
  height: usize,
  bit_depth: usize,
  mi_rows: i32,
  mi_cols: i32,
  mb_rows: usize,
  mb_cols: usize,
  step_param: usize,
  sites: SearchSites,
  mv_cost: MvCost,
  frame_number: u64,
  last: Option<Arc<Luma>>,
  golden: Option<Arc<Luma>>,
  last2: Option<Arc<Luma>>,
  sr_update_lag: i32,
}

// libaom: get_search_range
fn get_search_range(width: usize, height: usize) -> i32 {
  let dim = width.min(height).max(4) as i32;
  let mut sr = 0;
  while (dim << sr) < MAX_FULL_PEL_VAL {
    sr += 1;
  }
  sr
}

impl FirstPassAnalyzer {
  pub(crate) fn new(width: usize, height: usize, bit_depth: usize) -> Self {
    // libaom: av1_set_mb_mi (mi units aligned to 8 pixels)
    let mi_cols = (((width + 7) & !7) >> 2) as i32;
    let mi_rows = (((height + 7) & !7) >> 2) as i32;
    let mb_cols = ((mi_cols + 2) >> 2) as usize;
    let mb_rows = ((mi_rows + 2) >> 2) as usize;
    let step_param =
      (REDUCE_MV_STEP_PARAM + get_search_range(width, height)) as usize;
    FirstPassAnalyzer {
      width,
      height,
      bit_depth,
      mi_rows,
      mi_cols,
      mb_rows,
      mb_cols,
      step_param,
      sites: SearchSites::new(),
      mv_cost: MvCost::new(bit_depth),
      frame_number: 0,
      last: None,
      golden: None,
      last2: None,
      sr_update_lag: 0,
    }
  }

  // libaom: get_bsize for a 16x16 first-pass unit
  fn block_dims(&self, unit_row: usize, unit_col: usize) -> (usize, usize) {
    let half_w = 4 * unit_col as i32 + 2 >= self.mi_cols;
    let half_h = 4 * unit_row as i32 + 2 >= self.mi_rows;
    (if half_w { 8 } else { 16 }, if half_h { 8 } else { 16 })
  }

  // libaom: av1_set_mv_row_limits / av1_set_mv_col_limits for the 16x16
  //  unit, intersected with av1_set_mv_search_range around ref_mv.
  fn mv_limits(&self, x: i32, y: i32, ref_mv: Mv) -> MvLimits {
    let row_min =
      (-(y + ENC_BORDER - 2 * INTERP_EXTEND)).max(-(y + 16 + 2 * INTERP_EXTEND));
    let row_max = (self.mi_rows * 4 - y - 16 + ENC_BORDER - 2 * INTERP_EXTEND)
      .min(self.mi_rows * 4 - y + 2 * INTERP_EXTEND);
    let col_min =
      (-(x + ENC_BORDER - 2 * INTERP_EXTEND)).max(-(x + 16 + 2 * INTERP_EXTEND));
    let col_max = (self.mi_cols * 4 - x - 16 + ENC_BORDER - 2 * INTERP_EXTEND)
      .min(self.mi_cols * 4 - x + 2 * INTERP_EXTEND);
    // libaom: av1_set_mv_search_range
    MvLimits {
      row_min: row_min.max(((ref_mv.row + 7) >> 3) - MAX_FULL_PEL_VAL),
      row_max: row_max.min((ref_mv.row >> 3) + MAX_FULL_PEL_VAL),
      col_min: col_min.max(((ref_mv.col + 7) >> 3) - MAX_FULL_PEL_VAL),
      col_max: col_max.min((ref_mv.col >> 3) + MAX_FULL_PEL_VAL),
    }
  }

  // libaom: first_pass_motion_search (ref_mv in 1/8 pel)
  fn motion_search(
    &self, bs: &BlockSearch, ref_mv: Mv, best_mv: &mut Mv,
    best_err: &mut i64,
  ) {
    let limits = self.mv_limits(bs.x, bs.y, ref_mv);
    // libaom: get_fullmv_from_mv (GET_MV_RAWPEL)
    let rawpel = |v: i32| (v + 3 + (v >= 0) as i32) >> 3;
    let start = Mv { row: rawpel(ref_mv.row), col: rawpel(ref_mv.col) };
    let mc = MvCostParams { cost: &self.mv_cost, ref_mv, full_ref_mv: start };
    let mv = bs.full_pixel_diamond(
      &self.sites,
      &limits,
      &mc,
      start,
      self.step_param,
    );
    // libaom: av1_get_mvpred_sse
    let err = bs.prediction_error(mv) + mc.err_cost(mv) + NEW_MV_MODE_PENALTY;
    if err < *best_err {
      *best_err = err;
      *best_mv = mv;
    }
  }

  // libaom: firstpass_intra_prediction (disable_recon: DC_PRED per 4x4 from
  //  source neighbours, luma only)
  fn intra_prediction(
    &self, src: &Luma, unit_row: usize, unit_col: usize,
    src_diff: &mut [i32; 256], stats: &mut FrameStats,
  ) -> i64 {
    let (bw, bh) = self.block_dims(unit_row, unit_col);
    let x0 = unit_col * 16;
    let y0 = unit_row * 16;
    let max_x = self.mi_cols as usize * 4;
    let max_y = self.mi_rows as usize * 4;
    let dc_none = 1i32 << (self.bit_depth - 1);
    for ty in (0..bh).step_by(4) {
      for tx in (0..bw).step_by(4) {
        let x = x0 + tx;
        let y = y0 + ty;
        if x >= max_x || y >= max_y {
          continue;
        }
        let o = src.offset(x as i32, y as i32);
        let s = src.stride;
        let have_top = y > 0;
        let have_left = x > 0;
        let top = || (0..4).map(|i| src.data[o - s + i] as i32).sum::<i32>();
        let left = || (0..4).map(|j| src.data[o + j * s - 1] as i32).sum::<i32>();
        let dc = match (have_top, have_left) {
          (true, true) => (top() + left() + 4) >> 3,
          (true, false) => (top() + 2) >> 2,
          (false, true) => (left() + 2) >> 2,
          (false, false) => dc_none,
        };
        for j in 0..4 {
          for i in 0..4 {
            src_diff[(ty + j) * bw + tx + i] =
              src.data[o + j * s + i] as i32 - dc;
          }
        }
      }
    }
    // libaom: aom_get_mb_ss
    let mut this_intra_error: i64 =
      src_diff.iter().map(|&d| (d as i64) * (d as i64)).sum();
    match self.bit_depth {
      10 => this_intra_error >>= 4,
      12 => this_intra_error >>= 8,
      _ => {}
    }

    if this_intra_error < UL_INTRA_THRESH {
      stats.intra_skip_count += 1;
    } else if unit_col > 0 && stats.image_data_start_row.is_none() {
      stats.image_data_start_row = Some(unit_row);
    }

    let log_intra = (this_intra_error as f64).ln_1p();
    if log_intra < 10.0 {
      stats.intra_factor += 1.0 + ((10.0 - log_intra) * 0.05);
    } else {
      stats.intra_factor += 1.0;
    }

    let mut level_sample = src.data[src.offset(x0 as i32, y0 as i32)] as i32;
    match self.bit_depth {
      10 => level_sample >>= 2,
      12 => level_sample >>= 4,
      _ => {}
    }
    if level_sample < DARK_THRESH && log_intra < 9.0 {
      stats.brightness_factor +=
        1.0 + (0.01 * (DARK_THRESH - level_sample) as f64);
    } else {
      stats.brightness_factor += 1.0;
    }

    this_intra_error += INTRA_MODE_PENALTY;
    stats.intra_error += this_intra_error;
    this_intra_error
  }

  // libaom: accumulate_mv_stats
  fn accumulate_mv_stats(
    &self, best_mv: Mv, mv: Mv, unit_row: usize, unit_col: usize,
    last_non_zero_mv: &mut Mv, stats: &mut FrameStats,
  ) {
    if best_mv.is_zero() {
      return;
    }
    stats.mv_count += 1;
    if best_mv != *last_non_zero_mv {
      stats.new_mv_count += 1;
    }
    *last_non_zero_mv = best_mv;
    let (rows, cols) = (self.mb_rows, self.mb_cols);
    if unit_row < rows / 2 {
      stats.sum_in_vectors -= mv.row.signum() as i64;
    } else if unit_row > rows / 2 {
      stats.sum_in_vectors += mv.row.signum() as i64;
    }
    if unit_col < cols / 2 {
      stats.sum_in_vectors -= mv.col.signum() as i64;
    } else if unit_col > cols / 2 {
      stats.sum_in_vectors += mv.col.signum() as i64;
    }
  }

  // libaom: firstpass_inter_prediction (disable_recon: references are the
  //  previous source frames, so the raw error equals the LAST error)
  #[allow(clippy::too_many_arguments)]
  fn inter_prediction(
    &self, src: &Luma, unit_row: usize, unit_col: usize,
    this_intra_error: i64, raw_motion_err: &mut Vec<i64>, ref_mv: Mv,
    best_mv: &mut Mv, last_non_zero_mv: &mut Mv, stats: &mut FrameStats,
  ) -> i64 {
    let (w, h) = self.block_dims(unit_row, unit_col);
    let x = (unit_col * 16) as i32;
    let y = (unit_row * 16) as i32;
    let block = |rf| BlockSearch {
      src,
      rf,
      x,
      y,
      w,
      h,
      bit_depth: self.bit_depth,
    };
    let last = self.last.as_deref().unwrap();
    let bs = block(last);
    let mut mv = Mv::ZERO;
    let mut motion_error = bs.prediction_error(Mv::ZERO);
    let raw_motion_error = motion_error;
    raw_motion_err.push(raw_motion_error);

    if raw_motion_error > SKIP_MOTION_SEARCH_THRESHOLD {
      self.motion_search(&bs, ref_mv, &mut mv, &mut motion_error);
      if !ref_mv.is_zero() {
        let mut tmp_mv = Mv::ZERO;
        let mut tmp_err = i64::from(i32::MAX);
        self.motion_search(&bs, Mv::ZERO, &mut tmp_mv, &mut tmp_err);
        if tmp_err < motion_error {
          motion_error = tmp_err;
          mv = tmp_mv;
        }
      }
    }

    if self.frame_number > 2 {
      if let Some(last2) = self.last2.as_deref() {
        let bs = block(last2);
        let mut tmp_mv = Mv::ZERO;
        let mut err = bs.prediction_error(Mv::ZERO);
        self.motion_search(&bs, Mv::ZERO, &mut tmp_mv, &mut err);
        stats.lt_coded_error += err.min(this_intra_error);
      }
    }

    let mut gf_motion_error = motion_error;
    let have_golden = self.frame_number > 1 && self.golden.is_some();
    if have_golden {
      let bs = block(self.golden.as_deref().unwrap());
      let mut tmp_mv = Mv::ZERO;
      gf_motion_error = bs.prediction_error(Mv::ZERO);
      self.motion_search(&bs, Mv::ZERO, &mut tmp_mv, &mut gf_motion_error);
    }
    if gf_motion_error < motion_error && gf_motion_error < this_intra_error {
      stats.second_ref_count += 1;
    }
    if have_golden {
      stats.sr_coded_error += gf_motion_error.min(this_intra_error);
    } else {
      stats.sr_coded_error += motion_error;
    }

    *best_mv = Mv::ZERO;
    let mut this_inter_error = this_intra_error;
    if motion_error <= this_intra_error {
      if (this_intra_error - INTRA_MODE_PENALTY) * 9 <= motion_error * 10
        && this_intra_error < 2 * INTRA_MODE_PENALTY
      {
        stats.neutral_count += 1.0;
      } else if this_intra_error > NCOUNT_INTRA_THRESH
        && this_intra_error < NCOUNT_INTRA_FACTOR * motion_error
      {
        stats.neutral_count += motion_error as f64
          / double_divide_check(this_intra_error as f64);
      }
      // libaom: get_mv_from_fullmv
      *best_mv = Mv { row: mv.row * 8, col: mv.col * 8 };
      this_inter_error = motion_error;
      let b = *best_mv;
      stats.sum_mvr += b.row as i64;
      stats.sum_mvr_abs += b.row.abs() as i64;
      stats.sum_mvc += b.col as i64;
      stats.sum_mvc_abs += b.col.abs() as i64;
      stats.sum_mvrs += (b.row as i64) * (b.row as i64);
      stats.sum_mvcs += (b.col as i64) * (b.col as i64);
      stats.inter_count += 1;
      self.accumulate_mv_stats(
        b,
        mv,
        unit_row,
        unit_col,
        last_non_zero_mv,
        stats,
      );
    }
    this_inter_error
  }

  /// Measures the next source frame in display order.
  // libaom: av1_first_pass
  pub(crate) fn analyze<T: Pixel>(&mut self, frame: &Frame<T>) -> FirstPassStats {
    let cur = Arc::new(Luma::from_frame(
      frame,
      self.width,
      self.height,
      self.mb_cols * 16,
      self.mb_rows * 16,
    ));
    let intra_only = self.frame_number == 0;
    let mut stats = FrameStats::default();
    let mut raw_motion_err = Vec::with_capacity(self.mb_rows * self.mb_cols);
    // libaom: TileDataEnc::firstpass_top_mv
    let mut first_top_mv = Mv::ZERO;
    for unit_row in 0..self.mb_rows {
      // libaom: av1_first_pass_row
      let mut best_ref_mv = Mv::ZERO;
      let mut last_mv = Mv::ZERO;
      let mut src_diff = [0i32; 256];
      for unit_col in 0..self.mb_cols {
        if unit_col == 0 {
          last_mv = first_top_mv;
        }
        let this_intra_error = self.intra_prediction(
          &cur,
          unit_row,
          unit_col,
          &mut src_diff,
          &mut stats,
        );
        if !intra_only {
          let mut best_mv = Mv::ZERO;
          let this_inter_error = self.inter_prediction(
            &cur,
            unit_row,
            unit_col,
            this_intra_error,
            &mut raw_motion_err,
            best_ref_mv,
            &mut best_mv,
            &mut last_mv,
            &mut stats,
          );
          best_ref_mv = best_mv;
          if unit_col == 0 {
            first_top_mv = last_mv;
          }
          stats.coded_error += this_inter_error;
        } else {
          stats.sr_coded_error += this_intra_error;
          stats.coded_error += this_intra_error;
          stats.lt_coded_error += this_intra_error;
        }
      }
    }

    // libaom: raw_motion_error_stdev
    let raw_err_stdev = if raw_motion_err.is_empty() {
      0.
    } else {
      let n = raw_motion_err.len() as f64;
      let avg = raw_motion_err.iter().sum::<i64>() as f64 / n;
      (raw_motion_err.iter().map(|&e| (e as f64 - avg).powi(2)).sum::<f64>()
        / n)
        .sqrt()
    };

    let unit_rows = self.mb_rows;
    let unit_cols = self.mb_cols;
    let start_row = match stats.image_data_start_row {
      Some(r) if r <= unit_rows / 2 => r,
      _ => unit_rows / 2,
    };
    if start_row > 0 {
      stats.intra_skip_count = (stats.intra_skip_count
        - (start_row * unit_cols * 2) as i64)
        .max(0);
    }
    let num_mbs = (unit_rows * unit_cols) as f64;
    stats.intra_factor /= num_mbs;
    stats.brightness_factor /= num_mbs;

    // libaom: update_firstpass_stats
    let min_err = 200. * num_mbs.sqrt();
    let mut fps = FirstPassStats {
      frame: self.frame_number as f64,
      weight: stats.intra_factor * stats.brightness_factor,
      coded_error: (stats.coded_error >> 8) as f64 + min_err,
      sr_coded_error: (stats.sr_coded_error >> 8) as f64 + min_err,
      lt_coded_error: (stats.lt_coded_error >> 8) as f64 + min_err,
      intra_error: (stats.intra_error >> 8) as f64 + min_err,
      pcnt_inter: stats.inter_count as f64 / num_mbs,
      pcnt_second_ref: stats.second_ref_count as f64 / num_mbs,
      pcnt_neutral: stats.neutral_count / num_mbs,
      intra_skip_pct: stats.intra_skip_count as f64 / num_mbs,
      inactive_zone_rows: start_row as f64,
      raw_error_stdev: raw_err_stdev,
      ..Default::default()
    };
    if stats.mv_count > 0 {
      let n = stats.mv_count as f64;
      fps.mvr = stats.sum_mvr as f64 / n;
      fps.mvr_abs = stats.sum_mvr_abs as f64 / n;
      fps.mvc = stats.sum_mvc as f64 / n;
      fps.mvc_abs = stats.sum_mvc_abs as f64 / n;
      fps.mvrv = (stats.sum_mvrs as f64
        - (stats.sum_mvr as f64 * stats.sum_mvr as f64 / n))
        / n;
      fps.mvcv = (stats.sum_mvcs as f64
        - (stats.sum_mvc as f64 * stats.sum_mvc as f64 / n))
        / n;
      fps.mv_in_out_count = stats.sum_in_vectors as f64 / (n * 2.);
      fps.new_mv_count = stats.new_mv_count as f64;
      fps.pcnt_motion = n / num_mbs;
    }
    // libaom: normalize_firstpass_stats
    let (f_w, f_h) = (self.width as f64, self.height as f64);
    fps.coded_error /= num_mbs;
    fps.sr_coded_error /= num_mbs;
    fps.lt_coded_error /= num_mbs;
    fps.intra_error /= num_mbs;
    fps.log_coded_error = fps.coded_error.ln_1p();
    fps.log_intra_error = fps.intra_error.ln_1p();
    fps.mvr /= f_h;
    fps.mvr_abs /= f_h;
    fps.mvc /= f_w;
    fps.mvc_abs /= f_w;
    fps.mvrv /= f_h * f_h;
    fps.mvcv /= f_w * f_w;
    fps.new_mv_count /= num_mbs;

    // Reference rotation at the end of av1_first_pass.
    if !intra_only && fps.pcnt_inter < 0.2 {
      self.last2 = self.golden.clone();
    }
    if self.sr_update_lag > 3
      || (self.frame_number > 0
        && fps.pcnt_inter > 0.20
        && fps.intra_error / double_divide_check(fps.coded_error) > 2.0)
    {
      if !intra_only {
        self.golden = self.last.clone();
      }
      self.sr_update_lag = 1;
    } else {
      self.sr_update_lag += 1;
    }
    self.last = Some(cur);
    if self.frame_number == 0 {
      self.golden = self.last.clone();
      self.last2 = self.last.clone();
    }
    self.frame_number += 1;
    fps
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::api::color::ChromaSampling;

  fn frame_from_fn(
    w: usize, h: usize, f: impl Fn(usize, usize) -> u8,
  ) -> Frame<u8> {
    let mut frame = Frame::new_with_padding(w, h, ChromaSampling::Cs420, 0);
    let plane = &mut frame.planes[0];
    let stride = plane.cfg.stride;
    let data = plane.data_origin_mut();
    for y in 0..h {
      for x in 0..w {
        data[y * stride + x] = f(x, y);
      }
    }
    frame
  }

  fn texture(x: usize, y: usize) -> u8 {
    let (x, y) = (x as f64, y as f64);
    let v = 128. + 60. * (x * 0.3).sin() * (y * 0.25).cos()
      + 30. * ((x + y) * 0.11).sin();
    v as u8
  }

  #[test]
  fn first_pass_stats_round_trip_fields() {
    let mut f = [0.; FP_STATS_NFIELDS];
    for (i, v) in f.iter_mut().enumerate() {
      *v = i as f64 * 1.5 - 3.;
    }
    assert_eq!(FirstPassStats::from_fields(&f).to_fields(), f);
  }

  #[test]
  fn first_pass_mv_cost_matches_symbol_costs() {
    // An even split costs one bit (512 in 1/512 bit units).
    assert_eq!(cost_symbol(16384), 512);
    let c = MvCost::new(8);
    assert_eq!(c.mv_cost(0, 0), c.joint[0] as i64);
    // The default sign CDF is even, so the cost is symmetric.
    for v in [8, 16, 64, 512, 4096] {
      assert_eq!(c.component(v), c.component(-v));
    }
    // Larger full-pel vectors cost more.
    assert!(c.component(8) < c.component(64));
    assert!(c.component(64) < c.component(1024));
    assert!(c.errorperbit >= 1 && c.sadperbit >= 2);
  }

  #[test]
  fn first_pass_static_frames_are_inter_with_zero_motion() {
    let (w, h) = (64, 48);
    let frame = frame_from_fn(w, h, texture);
    let mut fp = FirstPassAnalyzer::new(w, h, 8);
    let s0 = fp.analyze(&frame);
    assert_eq!(s0.pcnt_inter, 0.);
    assert_eq!(s0.coded_error, s0.intra_error);
    let s1 = fp.analyze(&frame);
    assert_eq!(s1.pcnt_inter, 1.);
    assert_eq!(s1.pcnt_motion, 0.);
    // Static: only the floor min_err / num_mbs remains.
    let num_mbs = (fp.mb_rows * fp.mb_cols) as f64;
    assert_eq!(s1.coded_error, 200. * num_mbs.sqrt() / num_mbs);
    assert!(s1.intra_error > s1.coded_error, "{s1:?}");
  }

  #[test]
  fn first_pass_finds_a_global_shift() {
    let (w, h) = (128, 96);
    let f0 = frame_from_fn(w, h, texture);
    // The content moves 3 pixels right and 2 down.
    let f1 = frame_from_fn(w, h, |x, y| {
      texture(x.saturating_sub(3), y.saturating_sub(2))
    });
    let mut fp = FirstPassAnalyzer::new(w, h, 8);
    fp.analyze(&f0);
    let s = fp.analyze(&f1);
    assert!(s.pcnt_inter > 0.9, "{s:?}");
    assert!(s.pcnt_motion > 0.9, "{s:?}");
    // Motion vectors point to the reference: -2 rows, -3 cols, in 1/8 pel
    //  normalised by the frame size.
    assert!((s.mvr - (-16. / h as f64)).abs() < 0.2 * 16. / h as f64, "{s:?}");
    assert!((s.mvc - (-24. / w as f64)).abs() < 0.2 * 24. / w as f64, "{s:?}");
    assert!(s.coded_error * 4. < s.intra_error, "{s:?}");
  }
}
