// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Global motion: one rotation and zoom model per reference frame, estimated
//! from feature corners and a dense optical flow, its parameter coding, and
//! the motion vector and warp it gives a block.
//!
//! The estimation follows libaom at its speed 2 settings: the DISFLOW method
//! on FAST-9 corners, RANSAC for ROTZOOM models, two parameter refinement
//! steps and an error advantage threshold of 0.65.

use arrayvec::ArrayVec;

use crate::api::InterConfig;
use crate::context::MI_SIZE;
use crate::encoder::FrameInvariants;
use crate::frame::*;
use crate::header::PRIMARY_REF_NONE;
use crate::mc::MotionVector;
use crate::partition::RefType::*;
use crate::partition::{
  BlockSize, GlobalMVMode, RefType, INTER_REFS_PER_FRAME,
};
use crate::predict::PredictionMode;
use crate::util::*;
use crate::warp::{shear_params, warp_plane, WarpModel};

const WARPEDMODEL_PREC_BITS: u32 = 16;
const ONE: i32 = 1 << WARPEDMODEL_PREC_BITS;

// libaom: mv.h
const SUBEXPFIN_K: u16 = 3;
const GM_TRANS_PREC_BITS: u32 = 6;
const GM_ABS_TRANS_BITS: u32 = 12;
const GM_ABS_TRANS_ONLY_BITS: u32 = GM_ABS_TRANS_BITS - GM_TRANS_PREC_BITS + 3;
const GM_TRANS_PREC_DIFF: u32 = WARPEDMODEL_PREC_BITS - GM_TRANS_PREC_BITS;
const GM_TRANS_ONLY_PREC_DIFF: u32 = WARPEDMODEL_PREC_BITS - 3;
const GM_ALPHA_PREC_BITS: u32 = 15;
const GM_ABS_ALPHA_BITS: u32 = 12;
const GM_ALPHA_PREC_DIFF: u32 = WARPEDMODEL_PREC_BITS - GM_ALPHA_PREC_BITS;
const GM_TRANS_MAX: i32 = 1 << GM_ABS_TRANS_BITS;
const GM_ALPHA_MAX: i32 = 1 << GM_ABS_ALPHA_BITS;

// libaom: set_good_speed_features_framesize_independent
const ERRORADV_TR: f64 = 0.65;
const ERRORADV_EARLY_TR: f64 = 0.70;
const ERRORADV_PROD_TR: f64 = 20000.0;
const NUM_REFINEMENT_STEPS: u32 = 2;
const AV1_PROB_COST_SHIFT: u32 = 9;

// libaom: warped_motion.h
const WARP_ERROR_BLOCK_LOG: usize = 5;
const WARP_ERROR_BLOCK: usize = 1 << WARP_ERROR_BLOCK_LOG;

/// A global motion model of one reference frame.
///
/// libaom: WarpedMotionParams
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalMotion {
  pub wmtype: GlobalMVMode,
  /// libaom: wmmat
  pub mat: [i32; 6],
}

impl GlobalMotion {
  /// libaom: default_warp_params
  pub const IDENTITY: Self =
    Self { wmtype: GlobalMVMode::IDENTITY, mat: [0, 0, ONE, 0, 0, ONE] };
}

impl Default for GlobalMotion {
  fn default() -> Self {
    Self::IDENTITY
  }
}

/// libaom: get_wmtype
fn get_wmtype(mat: &[i32; 6]) -> GlobalMVMode {
  if mat[5] == ONE && mat[4] == 0 && mat[2] == ONE && mat[3] == 0 {
    if mat[1] == 0 && mat[0] == 0 {
      GlobalMVMode::IDENTITY
    } else {
      GlobalMVMode::TRANSLATION
    }
  } else if mat[2] == mat[5] && mat[3] == -mat[4] {
    GlobalMVMode::ROTZOOM
  } else {
    GlobalMVMode::AFFINE
  }
}

/// libaom: convert_to_params, av1_convert_model_to_params
fn convert_model_to_params(params: &[f64; 6]) -> GlobalMotion {
  let mut mat = [0i32; 6];
  for i in 0..2 {
    let v =
      (params[i] * f64::from(1 << GM_TRANS_PREC_BITS) + 0.5).floor() as i32;
    mat[i] = v.clamp(-GM_TRANS_MAX, GM_TRANS_MAX) * (1 << GM_TRANS_PREC_DIFF);
  }
  for i in 2..6 {
    let diag = if i == 2 || i == 5 { 1 << GM_ALPHA_PREC_BITS } else { 0 };
    let v =
      (params[i] * f64::from(1 << GM_ALPHA_PREC_BITS) + 0.5).floor() as i32;
    mat[i] = ((v - diag).clamp(-GM_ALPHA_MAX, GM_ALPHA_MAX) + diag)
      * (1 << GM_ALPHA_PREC_DIFF);
  }
  GlobalMotion { wmtype: get_wmtype(&mat), mat }
}

/// libaom: add_param_offset
fn add_param_offset(idx: usize, value: i32, offset: i32) -> i32 {
  let (scale, max) = if idx < 2 {
    (GM_TRANS_PREC_DIFF, GM_TRANS_MAX)
  } else {
    (GM_ALPHA_PREC_DIFF, GM_ALPHA_MAX)
  };
  let centre = if idx == 2 || idx == 5 { ONE } else { 0 };
  let v = ((value - centre) >> scale) + offset;
  v.clamp(-max, max) * (1 << scale) + centre
}

/// libaom: force_wmtype
fn force_wmtype(gm: &mut GlobalMotion, wmtype: GlobalMVMode) {
  let m = &mut gm.mat;
  if wmtype == GlobalMVMode::IDENTITY {
    m[0] = 0;
    m[1] = 0;
  }
  if wmtype <= GlobalMVMode::TRANSLATION {
    m[2] = ONE;
    m[3] = 0;
  }
  if wmtype <= GlobalMVMode::ROTZOOM {
    m[4] = -m[3];
    m[5] = m[2];
  }
  gm.wmtype = wmtype;
}

/// The coded parameters of a model as `(n, reference, value)` for the
/// signed finite subexponential code, in bitstream order.
///
/// libaom: write_global_motion_params, gm_get_params_cost
pub fn coded_params(
  gm: &GlobalMotion, prev: &GlobalMotion, allow_hp: bool,
) -> ArrayVec<(u16, i16, i16), 6> {
  let mut out = ArrayVec::new();
  let alpha_n = GM_ALPHA_MAX as u16 + 1;
  let alpha = |m: &GlobalMotion, i: usize| {
    let centre = if i == 2 || i == 5 { 1 << GM_ALPHA_PREC_BITS } else { 0 };
    ((m.mat[i] >> GM_ALPHA_PREC_DIFF) - centre) as i16
  };
  let t = gm.wmtype;
  if t >= GlobalMVMode::ROTZOOM {
    out.push((alpha_n, alpha(prev, 2), alpha(gm, 2)));
    out.push((alpha_n, alpha(prev, 3), alpha(gm, 3)));
  }
  if t >= GlobalMVMode::AFFINE {
    out.push((alpha_n, alpha(prev, 4), alpha(gm, 4)));
    out.push((alpha_n, alpha(prev, 5), alpha(gm, 5)));
  }
  if t >= GlobalMVMode::TRANSLATION {
    let lp = u32::from(!allow_hp);
    let (bits, diff) = if t == GlobalMVMode::TRANSLATION {
      (GM_ABS_TRANS_ONLY_BITS - lp, GM_TRANS_ONLY_PREC_DIFF + lp)
    } else {
      (GM_ABS_TRANS_BITS, GM_TRANS_PREC_DIFF)
    };
    let n = (1u16 << bits) + 1;
    for i in 0..2 {
      out.push((n, (prev.mat[i] >> diff) as i16, (gm.mat[i] >> diff) as i16));
    }
  }
  out
}

/// libaom: recenter_nonneg
const fn recenter_nonneg(r: u16, v: u16) -> u16 {
  if v > (r << 1) {
    v
  } else if v >= r {
    (v - r) << 1
  } else {
    ((r - v) << 1) - 1
  }
}

/// libaom: recenter_finite_nonneg
const fn recenter_finite_nonneg(n: u16, r: u16, v: u16) -> u16 {
  if (r << 1) <= n {
    recenter_nonneg(r, v)
  } else {
    recenter_nonneg(n - 1 - r, n - 1 - v)
  }
}

/// libaom: count_primitive_quniform
const fn count_quniform(n: u16, v: u16) -> u32 {
  if n <= 1 {
    return 0;
  }
  let l = 16 - n.leading_zeros();
  let m = (1u32 << l) - n as u32;
  if (v as u32) < m {
    l - 1
  } else {
    l
  }
}

/// libaom: count_primitive_subexpfin
fn count_subexpfin(n: u16, k: u16, v: u16) -> u32 {
  let mut count = 0;
  let mut i = 0;
  let mut mk = 0u16;
  loop {
    let b = if i > 0 { k + i - 1 } else { k };
    let a = 1u16 << b;
    if u32::from(n) <= u32::from(mk) + 3 * u32::from(a) {
      return count + count_quniform(n - mk, v - mk);
    }
    count += 1;
    if v >= mk + a {
      i += 1;
      mk += a;
    } else {
      return count + u32::from(b);
    }
  }
}

/// libaom: aom_count_signed_primitive_refsubexpfin
fn count_signed_refsubexpfin(n: u16, k: u16, r: i16, v: i16) -> u32 {
  let r = (r + (n - 1) as i16) as u16;
  let v = (v + (n - 1) as i16) as u16;
  let n = (n << 1) - 1;
  count_subexpfin(n, k, recenter_finite_nonneg(n, r, v))
}

/// The cost of a model's parameters, in 1/512 bits.
///
/// libaom: gm_get_params_cost
fn params_cost(gm: &GlobalMotion, prev: &GlobalMotion, allow_hp: bool) -> u32 {
  coded_params(gm, prev, allow_hp)
    .iter()
    .map(|&(n, r, v)| count_signed_refsubexpfin(n, SUBEXPFIN_K, r, v))
    .sum::<u32>()
    << AV1_PROB_COST_SHIFT
}

/// libaom: av1_is_enough_erroradvantage
fn is_enough_erroradvantage(adv: f64, cost: u32, tr: f64) -> bool {
  adv < tr && adv * f64::from(cost) < ERRORADV_PROD_TR
}

/// libaom: ROUND_POWER_OF_TWO_SIGNED
const fn round_pow2_signed(v: i32, n: u32) -> i32 {
  if v < 0 {
    -((-v + (1 << (n - 1))) >> n)
  } else {
    (v + (1 << (n - 1))) >> n
  }
}

/// libaom: integer_mv_precision
fn integer_mv_precision(v: i16) -> i16 {
  let m = v % 8;
  let mut v = v - m;
  if m.abs() > 4 {
    v += if m > 0 { 8 } else { -8 };
  }
  v
}

/// The motion vector of a model at the centre of a block.
///
/// libaom: gm_get_motion_vector, block_center_x, block_center_y,
/// convert_to_trans_prec
pub fn global_mv(
  gm: &GlobalMotion, allow_hp: bool, force_integer_mv: bool, bsize: BlockSize,
  frame_bo: crate::context::BlockOffset,
) -> MotionVector {
  let mut mv = match gm.wmtype {
    GlobalMVMode::IDENTITY => return MotionVector::default(),
    // The AV1 specification swaps the two translation components.
    GlobalMVMode::TRANSLATION => MotionVector {
      row: (gm.mat[0] >> GM_TRANS_ONLY_PREC_DIFF) as i16,
      col: (gm.mat[1] >> GM_TRANS_ONLY_PREC_DIFF) as i16,
    },
    _ => {
      let x = (frame_bo.x * MI_SIZE + bsize.width() / 2) as i32 - 1;
      let y = (frame_bo.y * MI_SIZE + bsize.height() / 2) as i32 - 1;
      let m = &gm.mat;
      let xc = (m[2] - ONE) * x + m[3] * y + m[0];
      let yc = m[4] * x + (m[5] - ONE) * y + m[1];
      let prec = |c: i32| {
        if allow_hp {
          round_pow2_signed(c, WARPEDMODEL_PREC_BITS - 3)
        } else {
          round_pow2_signed(c, WARPEDMODEL_PREC_BITS - 2) * 2
        }
      };
      MotionVector { row: prec(yc) as i16, col: prec(xc) as i16 }
    }
  };
  if force_integer_mv {
    mv.row = integer_mv_precision(mv.row);
    mv.col = integer_mv_precision(mv.col);
  }
  mv
}

/// The global motion vectors of a block for its references; a missing second
/// reference gets a zero vector.
///
/// dav1d: refmvs_find (tgmv)
pub fn global_mvs<T: Pixel>(
  fi: &FrameInvariants<T>, ref_frames: [RefType; 2], bsize: BlockSize,
  frame_bo: crate::context::BlockOffset,
) -> [MotionVector; 2] {
  ref_frames.map(|r| {
    if r == NONE_FRAME || r == INTRA_FRAME {
      MotionVector::default()
    } else {
      global_mv(
        &fi.global_motion[r.to_index()],
        fi.allow_high_precision_mv,
        fi.force_integer_mv != 0,
        bsize,
        frame_bo,
      )
    }
  })
}

/// The warp of a GLOBALMV block whose model is not a translation.
///
/// dav1d: mc (gmv_warp_allowed); AV1 spec: motion vector prediction's
/// globalValid and block warp decision
pub fn global_warp<T: Pixel>(
  fi: &FrameInvariants<T>, mode: PredictionMode, ref_frame: RefType,
  bsize: BlockSize,
) -> Option<WarpModel> {
  if mode != PredictionMode::GLOBALMV
    || fi.force_integer_mv != 0
    || bsize.width().min(bsize.height()) < 8
  {
    return None;
  }
  let gm = &fi.global_motion[ref_frame.to_index()];
  if gm.wmtype <= GlobalMVMode::TRANSLATION {
    return None;
  }
  shear_params(&gm.mat).map(|abcd| WarpModel { mat: gm.mat, abcd })
}

/// The models the decoder holds as the reference for this frame's parameter
/// coding.
///
/// AV1 spec: load_previous, setup_past_independence (PrevGmParams);
/// libaom: write_global_motion (cm->prev_frame)
pub fn prev_params<T: Pixel>(
  fi: &FrameInvariants<T>,
) -> [GlobalMotion; INTER_REFS_PER_FRAME] {
  if fi.primary_ref_frame == PRIMARY_REF_NONE {
    return [GlobalMotion::IDENTITY; INTER_REFS_PER_FRAME];
  }
  fi.rec_buffer.frames[fi.ref_frames[fi.primary_ref_frame as usize] as usize]
    .as_ref()
    .map_or([GlobalMotion::IDENTITY; INTER_REFS_PER_FRAME], |r| {
      r.global_motion
    })
}

// Image pyramid

// libaom: pyramid.h
const PYRAMID_PADDING: usize = 16;
const MIN_PYRAMID_SIZE_LOG2: isize = 3;

/// An 8-bit image with replicated borders.
///
/// libaom: PyramidLayer
struct Layer {
  width: usize,
  height: usize,
  stride: usize,
  data: Vec<u8>,
}

impl Layer {
  fn new(width: usize, height: usize) -> Self {
    let stride = width + 2 * PYRAMID_PADDING;
    Self {
      width,
      height,
      stride,
      data: vec![0; stride * (height + 2 * PYRAMID_PADDING)],
    }
  }

  #[inline(always)]
  fn at(&self, x: isize, y: isize) -> i32 {
    let i = (y + PYRAMID_PADDING as isize) as usize * self.stride
      + (x + PYRAMID_PADDING as isize) as usize;
    i32::from(self.data[i])
  }

  fn row(&self, y: usize) -> &[u8] {
    let i = (y + PYRAMID_PADDING) * self.stride + PYRAMID_PADDING;
    &self.data[i..i + self.width]
  }

  fn row_mut(&mut self, y: usize) -> &mut [u8] {
    let i = (y + PYRAMID_PADDING) * self.stride + PYRAMID_PADDING;
    &mut self.data[i..i + self.width]
  }

  /// libaom: aom_fill_border
  fn fill_border(&mut self) {
    let (w, h, s, b) = (self.width, self.height, self.stride, PYRAMID_PADDING);
    for y in b..b + h {
      let row = &mut self.data[y * s..(y + 1) * s];
      let left = row[b];
      let right = row[b + w - 1];
      row[..b].fill(left);
      row[b + w..].fill(right);
    }
    for y in 0..b {
      self.data.copy_within(b * s..(b + 1) * s, y * s);
    }
    for y in b + h..h + 2 * b {
      self.data.copy_within((b + h - 1) * s..(b + h) * s, y * s);
    }
  }

  /// The luma plane at eight bits.
  ///
  /// libaom: fill_pyramid (level 0)
  fn from_plane<T: Pixel>(
    plane: &Plane<T>, width: usize, height: usize, bit_depth: usize,
  ) -> Self {
    let mut l = Self::new(width, height);
    let shift = bit_depth - 8;
    let stride = plane.cfg.stride;
    let src = plane.data_origin();
    for y in 0..height {
      for (d, &s) in l.row_mut(y).iter_mut().zip(&src[y * stride..][..width]) {
        *d = (u16::cast_from(s) >> shift) as u8;
      }
    }
    l.fill_border();
    l
  }

  /// libaom: av1_resize_plane_to_half
  fn half(&self, width: usize, height: usize) -> Self {
    let mut int = vec![0u8; width * height * 2];
    for y in 0..height * 2 {
      down2_symeven(
        &self.row(y)[..width * 2],
        &mut int[y * width..(y + 1) * width],
      );
    }
    let mut out = Self::new(width, height);
    let mut col = vec![0u8; height * 2];
    let mut col2 = vec![0u8; height];
    for x in 0..width {
      for (y, c) in col.iter_mut().enumerate() {
        *c = int[y * width + x];
      }
      down2_symeven(&col, &mut col2);
      for (y, &c) in col2.iter().enumerate() {
        out.row_mut(y)[x] = c;
      }
    }
    out.fill_border();
    out
  }
}

/// libaom: down2_symeven with av1_down2_symeven_half_filter
fn down2_symeven(input: &[u8], output: &mut [u8]) {
  const FILTER: [i32; 4] = [56, 12, -3, -1];
  let len = input.len() as isize;
  for (o, i) in output.iter_mut().zip((0..len).step_by(2)) {
    let mut sum = 1 << 6;
    for (j, &f) in FILTER.iter().enumerate() {
      let j = j as isize;
      sum += (i32::from(input[(i - j).max(0) as usize])
        + i32::from(input[(i + 1 + j).min(len - 1) as usize]))
        * f;
    }
    *o = (sum >> 7).clamp(0, 255) as u8;
  }
}

/// libaom: aom_alloc_pyramid (n_levels), capped at DISFLOW_PYRAMID_LEVELS
fn pyramid_levels(width: usize, height: usize) -> usize {
  let msb = width.min(height).ilog2() as isize;
  (msb - MIN_PYRAMID_SIZE_LOG2).max(1).min(12) as usize
}

/// libaom: aom_compute_pyramid
fn pyramid(level0: Layer, levels: usize) -> Vec<Layer> {
  let (w, h) = (level0.width, level0.height);
  let mut out = vec![level0];
  for level in 1..levels {
    let next = out[level - 1].half(w >> level, h >> level);
    out.push(next);
  }
  out
}

// Corner detection

const FAST_BARRIER: i32 = 18;
const MAX_CORNERS: usize = 4096;
// libaom: make_offsets, as (x, y)
const FAST_CIRCLE: [(isize, isize); 16] = [
  (0, 3),
  (1, 3),
  (2, 2),
  (3, 1),
  (3, 0),
  (3, -1),
  (2, -2),
  (1, -3),
  (0, -3),
  (-1, -3),
  (-2, -2),
  (-3, -1),
  (-3, 0),
  (-3, 1),
  (-2, 2),
  (-1, 3),
];

/// Nine contiguous circle samples all brighter than `p + b` or all darker
/// than `p - b`.
///
/// libaom: the segment test of aom_fast9_detect and fast9_corner_score
fn fast9_is_corner(ring: &[i32; 16], p: i32, b: i32) -> bool {
  let (mut bright, mut dark) = (0u32, 0u32);
  for (i, &v) in ring.iter().enumerate() {
    if v > p + b {
      bright |= 1 << i;
    } else if v < p - b {
      dark |= 1 << i;
    }
  }
  let run = |m: u32| {
    let m = m | (m << 16);
    let mut r = m;
    for s in 1..9 {
      r &= m >> s;
    }
    r & 0xffff != 0
  };
  run(bright) || run(dark)
}

/// libaom: fast9_corner_score
fn fast9_score(ring: &[i32; 16], p: i32, bstart: i32) -> i32 {
  let (mut bmin, mut bmax) = (bstart, 255);
  let mut b = (bmax + bmin) / 2;
  loop {
    if fast9_is_corner(ring, p, b) {
      bmin = b;
    } else {
      bmax = b;
    }
    if bmin == bmax - 1 || bmin == bmax {
      return bmin;
    }
    b = (bmin + bmax) / 2;
  }
}

/// libaom: aom_nonmax_suppression
fn nonmax_suppression(
  corners: &[(isize, isize)], scores: &[i32],
) -> (Vec<(isize, isize)>, Vec<i32>) {
  let n = corners.len();
  let mut out = Vec::new();
  let mut out_scores = Vec::new();
  if n == 0 {
    return (out, out_scores);
  }
  let last_row = corners[n - 1].1;
  let mut row_start = vec![-1isize; last_row as usize + 1];
  let mut prev_row = -1;
  for (i, c) in corners.iter().enumerate() {
    if c.1 != prev_row {
      row_start[c.1 as usize] = i as isize;
      prev_row = c.1;
    }
  }
  let mut point_above = 0usize;
  let mut point_below = 0usize;
  'corners: for i in 0..n {
    let score = scores[i];
    let pos = corners[i];
    if i > 0
      && corners[i - 1].0 == pos.0 - 1
      && corners[i - 1].1 == pos.1
      && scores[i - 1] >= score
    {
      continue;
    }
    if i < n - 1
      && corners[i + 1].0 == pos.0 + 1
      && corners[i + 1].1 == pos.1
      && scores[i + 1] >= score
    {
      continue;
    }
    let near = |x: isize| x == pos.0 - 1 || x == pos.0 || x == pos.0 + 1;
    if pos.1 > 0 && row_start[pos.1 as usize - 1] != -1 {
      if corners[point_above].1 < pos.1 - 1 {
        point_above = row_start[pos.1 as usize - 1] as usize;
      }
      while corners[point_above].1 < pos.1
        && corners[point_above].0 < pos.0 - 1
      {
        point_above += 1;
      }
      let mut j = point_above;
      while corners[j].1 < pos.1 && corners[j].0 <= pos.0 + 1 {
        if near(corners[j].0) && scores[j] >= score {
          continue 'corners;
        }
        j += 1;
      }
    }
    if pos.1 < last_row
      && row_start[pos.1 as usize + 1] != -1
      && point_below < n
    {
      if corners[point_below].1 < pos.1 + 1 {
        point_below = row_start[pos.1 as usize + 1] as usize;
      }
      while point_below < n
        && corners[point_below].1 == pos.1 + 1
        && corners[point_below].0 < pos.0 - 1
      {
        point_below += 1;
      }
      let mut j = point_below;
      while j < n && corners[j].1 == pos.1 + 1 && corners[j].0 <= pos.0 + 1 {
        if near(corners[j].0) && scores[j] >= score {
          continue 'corners;
        }
        j += 1;
      }
    }
    out.push(pos);
    out_scores.push(score);
  }
  (out, out_scores)
}

/// FAST-9 corners after non-maximum suppression, at most the 4096 with the
/// highest scores.
///
/// libaom: compute_corner_list, aom_fast9_detect_nonmax
fn corner_list(l: &Layer) -> Vec<(isize, isize)> {
  let (w, h) = (l.width as isize, l.height as isize);
  let ring =
    |x: isize, y: isize| FAST_CIRCLE.map(|(dx, dy)| l.at(x + dx, y + dy));
  let mut corners = Vec::new();
  let mut scores = Vec::new();
  for y in 3..h - 3 {
    for x in 3..w - 3 {
      let r = ring(x, y);
      let p = l.at(x, y);
      if fast9_is_corner(&r, p, FAST_BARRIER) {
        corners.push((x, y));
        scores.push(fast9_score(&r, p, FAST_BARRIER));
      }
    }
  }
  let (corners, scores) = nonmax_suppression(&corners, &scores);
  if corners.len() <= MAX_CORNERS {
    return corners;
  }
  let mut histogram = [0usize; 256];
  for &s in &scores {
    histogram[s as usize] += 1;
  }
  let mut threshold = -1;
  let mut found = 0;
  for bucket in (0..256).rev() {
    if found + histogram[bucket] > MAX_CORNERS {
      threshold = bucket as i32;
      break;
    }
    found += histogram[bucket];
  }
  corners
    .into_iter()
    .zip(scores)
    .filter(|&(_, s)| s > threshold)
    .map(|(c, _)| c)
    .collect()
}

// Dense optical flow

// libaom: disflow.h, disflow.c
const PATCH: usize = 8;
const PATCH_CENTER: isize = 3;
const DOWNSAMPLE_SHIFT: usize = 3;
const UPSAMPLE_CENTER_OFFSET: isize = 3;
const FLOW_BORDER_OUTER: isize = 2;
const DISFLOW_INTERP_BITS: u32 = 14;
const DISFLOW_DERIV_SCALE_LOG2: u32 = 3;
const DISFLOW_MAX_ITR: usize = 4;
const DISFLOW_STEP_SIZE_THRESHOLD: f64 = 1.0 / 8.0;
const FLOW_UPSCALE_FILTER: [[f64; 4]; 2] = [
  [-3.0 / 128.0, 29.0 / 128.0, 111.0 / 128.0, -9.0 / 128.0],
  [-9.0 / 128.0, 111.0 / 128.0, 29.0 / 128.0, -3.0 / 128.0],
];

/// libaom: get_cubic_kernel_dbl
fn cubic_kernel_dbl(x: f64) -> [f64; 4] {
  let x2 = x * x;
  let x3 = x2 * x;
  [
    -0.5 * x + x2 - 0.5 * x3,
    1.0 - 2.5 * x2 + 1.5 * x3,
    0.5 * x + 2.0 * x2 - 1.5 * x3,
    -0.5 * x2 + 0.5 * x3,
  ]
}

/// libaom: get_cubic_kernel_int
fn cubic_kernel_int(x: f64) -> [i32; 4] {
  cubic_kernel_dbl(x).map(|k| {
    (k * f64::from(1 << DISFLOW_INTERP_BITS)).round_ties_even() as i32
  })
}

/// libaom: get_cubic_value_dbl
fn cubic_value_dbl(p: [f64; 4], k: &[f64; 4]) -> f64 {
  k[0] * p[0] + k[1] * p[1] + k[2] * p[2] + k[3] * p[3]
}

/// libaom: get_cubic_value_int
fn cubic_value_int(p: [i32; 4], k: &[i32; 4]) -> i32 {
  k[0] * p[0] + k[1] * p[1] + k[2] * p[2] + k[3] * p[3]
}

/// libaom: ROUND_POWER_OF_TWO
const fn round_pow2(v: i32, n: u32) -> i32 {
  (v + ((1 << n) >> 1)) >> n
}

/// libaom: sobel_filter
fn sobel(src: &Layer, x: isize, y: isize, dir: bool) -> [i32; PATCH * PATCH] {
  const A: [i32; 3] = [1, 0, -1];
  const B: [i32; 3] = [1, 2, 1];
  let (h, v) = if dir { (A, B) } else { (B, A) };
  let mut tmp = [0i32; PATCH * (PATCH + 2)];
  for yy in 0..PATCH + 2 {
    for xx in 0..PATCH {
      tmp[yy * PATCH + xx] = (0..3)
        .map(|k| {
          h[k] * src.at(x + xx as isize + k as isize - 1, y + yy as isize - 1)
        })
        .sum();
    }
  }
  let mut out = [0i32; PATCH * PATCH];
  for yy in 0..PATCH {
    for xx in 0..PATCH {
      out[yy * PATCH + xx] =
        (0..3).map(|k| v[k] * tmp[(yy + k) * PATCH + xx]).sum();
    }
  }
  out
}

/// libaom: compute_flow_vector
#[allow(clippy::too_many_arguments)]
fn flow_vector(
  src: &Layer, rf: &Layer, width: isize, height: isize, x: isize, y: isize,
  u: f64, v: f64, dx: &[i32; PATCH * PATCH], dy: &[i32; PATCH * PATCH],
) -> [i32; 2] {
  let u_int = u.floor() as isize;
  let v_int = v.floor() as isize;
  let hk = cubic_kernel_int(u - u.floor());
  let vk = cubic_kernel_int(v - v.floor());
  let x0 = (x + u_int).clamp(-9, width);
  let y0 = (y + v_int).clamp(-9, height);
  let mut tmp = [0i32; PATCH * (PATCH + 3)];
  for i in 0..PATCH + 3 {
    let yw = y0 + i as isize - 1;
    for j in 0..PATCH {
      let xw = x0 + j as isize;
      let arr = [
        rf.at(xw - 1, yw),
        rf.at(xw, yw),
        rf.at(xw + 1, yw),
        rf.at(xw + 2, yw),
      ];
      tmp[i * PATCH + j] =
        round_pow2(cubic_value_int(arr, &hk), DISFLOW_INTERP_BITS - 6);
    }
  }
  let mut b = [0i32; 2];
  for i in 0..PATCH {
    for j in 0..PATCH {
      let p = (i + 1) * PATCH + j;
      let arr = [tmp[p - PATCH], tmp[p], tmp[p + PATCH], tmp[p + 2 * PATCH]];
      let warped = round_pow2(
        cubic_value_int(arr, &vk),
        DISFLOW_INTERP_BITS + 6 - DISFLOW_DERIV_SCALE_LOG2,
      );
      let src_px = src.at(x + j as isize, y + i as isize) << 3;
      let dt = warped - src_px;
      b[0] += dx[i * PATCH + j] * dt;
      b[1] += dy[i * PATCH + j] * dt;
    }
  }
  b
}

/// libaom: aom_compute_flow_at_point_c
fn flow_at_point(
  src: &Layer, rf: &Layer, x: isize, y: isize, u: &mut f64, v: &mut f64,
) {
  let (width, height) = (src.width as isize, src.height as isize);
  let dx = sobel(src, x, y, true);
  let dy = sobel(src, x, y, false);
  // libaom: compute_flow_matrix, invert_2x2
  let mut t = [0i32; 4];
  for k in 0..PATCH * PATCH {
    t[0] += dx[k] * dx[k];
    t[1] += dx[k] * dy[k];
    t[3] += dy[k] * dy[k];
  }
  t[0] += 1;
  t[3] += 1;
  t[2] = t[1];
  let m = t.map(f64::from);
  let det = m[0] * m[3] - m[1] * m[2];
  let det_inv = 1.0 / det;
  let inv = [m[3] * det_inv, -m[1] * det_inv, -m[2] * det_inv, m[0] * det_inv];
  for _ in 0..DISFLOW_MAX_ITR {
    let b = flow_vector(src, rf, width, height, x, y, *u, *v, &dx, &dy);
    let step_u = inv[0] * f64::from(b[0]) + inv[1] * f64::from(b[1]);
    let step_v = inv[2] * f64::from(b[0]) + inv[3] * f64::from(b[1]);
    *u += step_u.clamp(-2.0, 2.0);
    *v += step_v.clamp(-2.0, 2.0);
    if step_u.abs() + step_v.abs() < DISFLOW_STEP_SIZE_THRESHOLD {
      break;
    }
  }
}

/// libaom: FlowField
struct FlowField {
  width: usize,
  height: usize,
  stride: usize,
  u: Vec<f64>,
  v: Vec<f64>,
}

impl FlowField {
  fn new(width: usize, height: usize) -> Self {
    let stride = width + 2 * FLOW_BORDER_OUTER as usize;
    let size = stride * (height + 2 * FLOW_BORDER_OUTER as usize);
    Self { width, height, stride, u: vec![0.0; size], v: vec![0.0; size] }
  }

  #[inline(always)]
  const fn idx(&self, i: isize, j: isize) -> usize {
    (i + FLOW_BORDER_OUTER) as usize * self.stride
      + (j + FLOW_BORDER_OUTER) as usize
  }
}

/// libaom: fill_flow_field_borders
fn fill_flow_field_borders(
  f: &mut [f64], flow: &FlowField, width: isize, height: isize,
) {
  if width <= 0 || height <= 0 {
    return;
  }
  for i in 0..height {
    let left = f[flow.idx(i, 0)];
    for j in -FLOW_BORDER_OUTER..0 {
      f[flow.idx(i, j)] = left;
    }
    let right = f[flow.idx(i, width - 1)];
    for j in width..width + FLOW_BORDER_OUTER {
      f[flow.idx(i, j)] = right;
    }
  }
  let len = (width + 2 * FLOW_BORDER_OUTER) as usize;
  let top = flow.idx(0, -FLOW_BORDER_OUTER);
  for i in -FLOW_BORDER_OUTER..0 {
    f.copy_within(top..top + len, flow.idx(i, -FLOW_BORDER_OUTER));
  }
  let bottom = flow.idx(height - 1, -FLOW_BORDER_OUTER);
  for i in height..height + FLOW_BORDER_OUTER {
    f.copy_within(bottom..bottom + len, flow.idx(i, -FLOW_BORDER_OUTER));
  }
}

/// libaom: upscale_flow_component
fn upscale_flow_component(
  f: &mut [f64], flow: &FlowField, width: isize, height: isize,
  tmp: &mut [f64],
) {
  let stride = flow.stride;
  let t = |i: isize, j: usize| (i + FLOW_BORDER_OUTER) as usize * stride + j;
  for i in 0..height {
    for j in 0..width {
      let mut left = 0.0;
      for k in -2..2 {
        left +=
          f[flow.idx(i, j + k)] * FLOW_UPSCALE_FILTER[0][(k + 2) as usize];
      }
      tmp[t(i, 2 * j as usize)] = 2.0 * left;
      let mut right = 0.0;
      for k in -1..3 {
        right +=
          f[flow.idx(i, j + k)] * FLOW_UPSCALE_FILTER[1][(k + 1) as usize];
      }
      tmp[t(i, 2 * j as usize + 1)] = 2.0 * right;
    }
  }
  let w2 = 2 * width as usize;
  for i in -FLOW_BORDER_OUTER..0 {
    tmp.copy_within(t(0, 0)..t(0, 0) + w2, t(i, 0));
  }
  for i in height..height + FLOW_BORDER_OUTER {
    tmp.copy_within(t(height - 1, 0)..t(height - 1, 0) + w2, t(i, 0));
  }
  for i in 0..height {
    for j in 0..w2 {
      let mut top = 0.0;
      for k in -2..2 {
        top += tmp[t(i + k, j)] * FLOW_UPSCALE_FILTER[0][(k + 2) as usize];
      }
      f[flow.idx(2 * i, j as isize)] = top;
      let mut bottom = 0.0;
      for k in -1..3 {
        bottom += tmp[t(i + k, j)] * FLOW_UPSCALE_FILTER[1][(k + 1) as usize];
      }
      f[flow.idx(2 * i + 1, j as isize)] = bottom;
    }
  }
}

/// libaom: compute_flow_field
fn compute_flow_field(src: &[Layer], rf: &[Layer], flow: &mut FlowField) {
  let levels = src.len();
  let mut tmp = if levels >= 2 {
    let h1 = src[1].height >> DOWNSAMPLE_SHIFT;
    vec![0.0; (h1 + 2 * FLOW_BORDER_OUTER as usize) * flow.stride]
  } else {
    Vec::new()
  };
  for level in (1..levels).rev() {
    let (s, r) = (&src[level], &rf[level]);
    let cw = (s.width >> DOWNSAMPLE_SHIFT) as isize;
    let ch = (s.height >> DOWNSAMPLE_SHIFT) as isize;
    for i in 0..ch {
      for j in 0..cw {
        let k = flow.idx(i, j);
        let (mut u, mut v) = (flow.u[k], flow.v[k]);
        let px =
          (j << DOWNSAMPLE_SHIFT) + UPSAMPLE_CENTER_OFFSET - PATCH_CENTER;
        let py =
          (i << DOWNSAMPLE_SHIFT) + UPSAMPLE_CENTER_OFFSET - PATCH_CENTER;
        flow_at_point(s, r, px, py, &mut u, &mut v);
        flow.u[k] = u;
        flow.v[k] = v;
      }
    }
    let mut u = std::mem::take(&mut flow.u);
    let mut v = std::mem::take(&mut flow.v);
    fill_flow_field_borders(&mut u, flow, cw, ch);
    fill_flow_field_borders(&mut v, flow, cw, ch);
    if cw > 0 && ch > 0 {
      upscale_flow_component(&mut u, flow, cw, ch, &mut tmp);
      upscale_flow_component(&mut v, flow, cw, ch, &mut tmp);
    }
    let next_w = (src[level - 1].width >> DOWNSAMPLE_SHIFT) as isize;
    let next_h = (src[level - 1].height >> DOWNSAMPLE_SHIFT) as isize;
    let (uw, uh) = (2 * cw, 2 * ch);
    if next_w > uw {
      for i in 0..uh {
        let k = flow.idx(i, uw);
        u[k] = u[k - 1];
        v[k] = v[k - 1];
      }
    }
    if next_h > uh {
      for j in 0..next_w {
        let k = flow.idx(uh, j);
        u[k] = u[k - flow.stride];
        v[k] = v[k - flow.stride];
      }
    }
    flow.u = u;
    flow.v = v;
  }
}

/// A point in the source frame and where it lies in the reference.
///
/// libaom: Correspondence
#[derive(Clone, Copy, Debug)]
struct Correspondence {
  x: f64,
  y: f64,
  rx: f64,
  ry: f64,
}

/// libaom: bicubic_interp_one
fn bicubic_interp_one(
  arr: &[f64], base: usize, stride: usize, hk: &[f64; 4], vk: &[f64; 4],
) -> f64 {
  let mut tmp = [0.0; 4];
  for (i, t) in tmp.iter_mut().enumerate() {
    let r = base + i * stride - stride - 1;
    *t = cubic_value_dbl([arr[r], arr[r + 1], arr[r + 2], arr[r + 3]], hk);
  }
  cubic_value_dbl(tmp, vk)
}

/// libaom: determine_disflow_correspondence
fn disflow_correspondences(
  src: &Layer, rf: &Layer, corners: &[(isize, isize)], flow: &FlowField,
) -> Vec<Correspondence> {
  let (width, height) = (flow.width as isize, flow.height as isize);
  let mut out = Vec::with_capacity(corners.len());
  for &(x0, y0) in corners {
    let x = x0 - UPSAMPLE_CENTER_OFFSET;
    let y = y0 - UPSAMPLE_CENTER_OFFSET;
    let flow_x = x >> DOWNSAMPLE_SHIFT;
    let flow_y = y >> DOWNSAMPLE_SHIFT;
    if flow_x < 1 || flow_x + 2 >= width || flow_y < 1 || flow_y + 2 >= height
    {
      continue;
    }
    let factor = (1 << DOWNSAMPLE_SHIFT) as f64;
    let hk = cubic_kernel_dbl((x & 7) as f64 / factor);
    let vk = cubic_kernel_dbl((y & 7) as f64 / factor);
    let base = flow.idx(flow_y, flow_x);
    let mut u = bicubic_interp_one(&flow.u, base, flow.stride, &hk, &vk);
    let mut v = bicubic_interp_one(&flow.v, base, flow.stride, &hk, &vk);
    flow_at_point(
      src,
      rf,
      x0 - PATCH_CENTER,
      y0 - PATCH_CENTER,
      &mut u,
      &mut v,
    );
    let (x0, y0) = (x0 as f64, y0 as f64);
    out.push(Correspondence { x: x0, y: y0, rx: x0 + u, ry: y0 + v });
  }
  out
}

/// libaom: av1_compute_global_motion_disflow (before RANSAC)
fn disflow(
  src: &[Layer], rf: &[Layer], corners: &[(isize, isize)],
) -> Option<Vec<Correspondence>> {
  if src.len() != rf.len() {
    return None;
  }
  let (w, h) = (src[0].width, src[0].height);
  if rf[0].width != w || rf[0].height != h {
    return None;
  }
  if w < 1 << DOWNSAMPLE_SHIFT || h < 1 << DOWNSAMPLE_SHIFT {
    return None;
  }
  if corners.is_empty() {
    return None;
  }
  let mut flow = FlowField::new(w >> DOWNSAMPLE_SHIFT, h >> DOWNSAMPLE_SHIFT);
  compute_flow_field(src, rf, &mut flow);
  Some(disflow_correspondences(&src[0], &rf[0], corners, &flow))
}

// RANSAC

// libaom: ransac.c, flow_estimation.h
const RANSAC_MINPTS: usize = 2;
const MINPTS_MULTIPLIER: usize = 5;
const INLIER_THRESHOLD_SQUARED: f64 = 1.25 * 1.25;
const NUM_TRIALS: usize = 20;
const NUM_REFINES: usize = 5;
const MIN_INLIER_PROB: f64 = 0.1;

/// libaom: lcg_next, lcg_randint
fn lcg_randint(state: &mut u32, n: u32) -> u32 {
  *state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
  ((u64::from(*state) * u64::from(n)) >> 32) as u32
}

/// libaom: lcg_pick
fn lcg_pick(n: usize, seed: &mut u32) -> [usize; RANSAC_MINPTS] {
  let mut out = [0; RANSAC_MINPTS];
  for i in 0..RANSAC_MINPTS {
    loop {
      let v = lcg_randint(seed, n as u32) as usize;
      if !out[..i].contains(&v) {
        out[i] = v;
        break;
      }
    }
  }
  out
}

/// libaom: linsolve
fn linsolve<const N: usize>(
  a: &mut [[f64; N]; N], b: &mut [f64; N],
) -> Option<[f64; N]> {
  const TINY_NEAR_ZERO: f64 = 1.0E-16;
  for k in 0..N - 1 {
    for i in (k + 1..N).rev() {
      if a[i - 1][k].abs() < a[i][k].abs() {
        a.swap(i, i - 1);
        b.swap(i, i - 1);
      }
    }
    for i in k..N - 1 {
      if a[k][k].abs() < TINY_NEAR_ZERO {
        return None;
      }
      let c = a[i + 1][k] / a[k][k];
      for j in 0..N {
        a[i + 1][j] -= c * a[k][j];
      }
      b[i + 1] -= c * b[k];
    }
  }
  let mut x = [0.0; N];
  for i in (0..N).rev() {
    if a[i][i].abs() < TINY_NEAR_ZERO {
      return None;
    }
    let mut c = 0.0;
    for j in i + 1..N {
      c += a[i][j] * x[j];
    }
    x[i] = (b[i] - c) / a[i][i];
  }
  Some(x)
}

/// libaom: find_rotzoom, least_squares_accumulate, least_squares_solve
fn find_rotzoom(
  points: &[Correspondence], indices: &[usize],
) -> Option<[f64; 6]> {
  let mut mat = [[0.0; 4]; 4];
  let mut y = [0.0; 4];
  let mut accumulate = |a: [f64; 4], b: f64| {
    for i in 0..4 {
      for j in 0..4 {
        mat[i][j] += a[i] * a[j];
      }
    }
    for i in 0..4 {
      y[i] += a[i] * b;
    }
  };
  for &i in indices {
    let p = &points[i];
    accumulate([1.0, 0.0, p.x, p.y], p.rx);
    accumulate([0.0, 1.0, p.y, -p.x], p.ry);
  }
  let x = linsolve(&mut mat, &mut y)?;
  Some([x[0], x[1], x[2], x[3], -x[3], x[2]])
}

/// libaom: RANSAC_MOTION
#[derive(Clone, Default)]
struct RansacMotion {
  num_inliers: usize,
  sse: f64,
  inliers: Vec<usize>,
}

impl RansacMotion {
  /// libaom: is_better_motion, compare_motions
  fn is_better(&self, other: &Self) -> bool {
    self.num_inliers > other.num_inliers
      || (self.num_inliers == other.num_inliers && self.sse < other.sse)
  }
}

/// libaom: score_affine
fn score_affine(m: &[f64; 6], points: &[Correspondence]) -> RansacMotion {
  let mut out = RansacMotion::default();
  for (i, p) in points.iter().enumerate() {
    let proj_x = m[2] * p.x + m[3] * p.y + m[0];
    let proj_y = m[4] * p.x + m[5] * p.y + m[1];
    let dx = proj_x - p.rx;
    let dy = proj_y - p.ry;
    let sse = dx * dx + dy * dy;
    if sse < INLIER_THRESHOLD_SQUARED {
      out.inliers.push(i);
      out.num_inliers += 1;
      out.sse += sse;
    }
  }
  out
}

/// A fitted model and its inlier points.
///
/// libaom: MotionModel
struct MotionModel {
  params: [f64; 6],
  inliers: Vec<(i32, i32)>,
}

/// One ROTZOOM model by RANSAC, or none when the fit fails.
///
/// libaom: ransac, ransac_internal (one desired motion)
fn ransac(points: &[Correspondence]) -> Option<MotionModel> {
  let n = points.len();
  if n < RANSAC_MINPTS * MINPTS_MULTIPLIER {
    return None;
  }
  let min_inliers = ((MIN_INLIER_PROB * n as f64) as usize).max(RANSAC_MINPTS);
  let mut seed = n as u32;
  let mut best = RansacMotion::default();
  for _ in 0..NUM_TRIALS {
    let indices = lcg_pick(n, &mut seed);
    let Some(params) = find_rotzoom(points, &indices) else {
      continue;
    };
    let current = score_affine(&params, points);
    if current.num_inliers < min_inliers {
      continue;
    }
    if current.is_better(&best) {
      best = current;
    }
  }
  if best.num_inliers == 0 {
    return None;
  }
  let mut params = [0.0; 6];
  for _ in 0..NUM_REFINES {
    params = find_rotzoom(points, &best.inliers)?;
    let current = score_affine(&params, points);
    if current.num_inliers > best.num_inliers {
      best = current;
    } else {
      break;
    }
  }
  let inliers = best
    .inliers
    .iter()
    .map(|&i| {
      let p = &points[i];
      (p.x.round_ties_even() as i32, p.y.round_ties_even() as i32)
    })
    .collect();
  Some(MotionModel { params, inliers })
}

// Model selection and refinement

/// The 32x32 blocks whose error counts.
///
/// libaom: av1_compute_feature_segmentation_map
struct SegmentMap {
  width: usize,
  map: Vec<u8>,
}

impl SegmentMap {
  fn new(width: usize, height: usize, inliers: &[(i32, i32)]) -> Self {
    const FEAT_COUNT_TR: u8 = 3;
    const SEG_COUNT_TR: usize = 48;
    let w = width.div_ceil(WARP_ERROR_BLOCK);
    let h = height.div_ceil(WARP_ERROR_BLOCK);
    let mut map = vec![0u8; w * h];
    for &(x, y) in inliers {
      let i = (y as usize >> WARP_ERROR_BLOCK_LOG) * w
        + (x as usize >> WARP_ERROR_BLOCK_LOG);
      map[i] = map[i].wrapping_add(1);
    }
    let mut count = 0;
    for v in &mut map {
      *v = u8::from(*v >= FEAT_COUNT_TR);
      count += usize::from(*v);
    }
    if count < SEG_COUNT_TR {
      map.fill(1);
    }
    Self { width: w, map }
  }

  fn get(&self, x: usize, y: usize) -> bool {
    self.map
      [(y >> WARP_ERROR_BLOCK_LOG) * self.width + (x >> WARP_ERROR_BLOCK_LOG)]
      != 0
  }
}

/// libaom: generic_sad
fn sad<T: Pixel>(
  a: &Plane<T>, ax: usize, ay: usize, b: &Plane<T>, bx: usize, by: usize,
  w: usize, h: usize,
) -> i64 {
  let (sa, sb) = (a.cfg.stride, b.cfg.stride);
  let (da, db) = (a.data_origin(), b.data_origin());
  let mut sum = 0i64;
  for r in 0..h {
    let ra = &da[(ay + r) * sa + ax..][..w];
    let rb = &db[(by + r) * sb + bx..][..w];
    sum += ra
      .iter()
      .zip(rb)
      .map(|(&p, &q)| i64::from((i32::cast_from(p) - i32::cast_from(q)).abs()))
      .sum::<i64>();
  }
  sum
}

/// The frame dimensions, the source luma and the warp scratch block of one
/// reference's search.
struct ErrorContext<'a, T: Pixel> {
  width: usize,
  height: usize,
  source: &'a Plane<T>,
  seg: &'a SegmentMap,
  tmp: Plane<T>,
}

impl<T: Pixel> ErrorContext<'_, T> {
  /// libaom: segmented_frame_error, highbd_segmented_frame_error
  fn segmented_frame_error(&self, rf: &Plane<T>) -> i64 {
    let mut sum = 0;
    for i in (0..self.height).step_by(WARP_ERROR_BLOCK) {
      for j in (0..self.width).step_by(WARP_ERROR_BLOCK) {
        if !self.seg.get(j, i) {
          continue;
        }
        let w = WARP_ERROR_BLOCK.min(self.width - j);
        let h = WARP_ERROR_BLOCK.min(self.height - i);
        sum += sad(rf, j, i, self.source, j, i, w, h);
      }
    }
    sum
  }

  /// The error of the model's warp of the reference against the source,
  /// or `i64::MAX` once it exceeds `best_error` or when the model cannot
  /// warp.
  ///
  /// libaom: get_warp_error, warp_error, highbd_warp_error
  fn warp_error(
    &mut self, fi: &FrameInvariants<T>, rf: RefType, mat: &[i32; 6],
    best_error: i64,
  ) -> i64 {
    let Some(abcd) = shear_params(mat) else {
      return i64::MAX;
    };
    let model = WarpModel { mat: *mat, abcd };
    let mut sum = 0;
    for i in (0..self.height).step_by(WARP_ERROR_BLOCK) {
      for j in (0..self.width).step_by(WARP_ERROR_BLOCK) {
        if !self.seg.get(j, i) {
          continue;
        }
        let w = WARP_ERROR_BLOCK.min(self.width - j);
        let h = WARP_ERROR_BLOCK.min(self.height - i);
        warp_plane(
          fi,
          0,
          rf,
          &model,
          (j, i),
          &mut self.tmp.as_region_mut(),
          w,
          h,
        );
        sum += sad(&self.tmp, 0, 0, self.source, j, i, w, h);
        if sum > best_error {
          return i64::MAX;
        }
      }
    }
    sum
  }

  /// libaom: av1_refine_integerized_param
  fn refine(
    &mut self, fi: &FrameInvariants<T>, rf: RefType, gm: &mut GlobalMotion,
    ref_frame_error: i64, n_refinements: u32,
  ) -> i64 {
    let wmtype = gm.wmtype;
    let n_params = match wmtype {
      GlobalMVMode::IDENTITY => 0,
      GlobalMVMode::TRANSLATION => 2,
      GlobalMVMode::ROTZOOM => 4,
      GlobalMVMode::AFFINE => 6,
    };
    force_wmtype(gm, wmtype);
    gm.wmtype = get_wmtype(&gm.mat);
    if n_refinements == 0 {
      // The error may stop early once the model cannot be accepted.
      let threshold =
        (ref_frame_error as f64 * ERRORADV_TR).round_ties_even() as i64;
      return self.warp_error(fi, rf, &gm.mat, threshold);
    }
    let threshold =
      (ref_frame_error as f64 * ERRORADV_EARLY_TR).round_ties_even() as i64;
    let mut best_error = self.warp_error(fi, rf, &gm.mat, threshold);
    if best_error > threshold {
      return i64::MAX;
    }
    let mut step = 1 << (n_refinements - 1);
    for _ in 0..n_refinements {
      for p in 0..n_params {
        let mut step_dir = 0;
        let curr = gm.mat[p];
        let mut best_param = curr;
        for dir in [-1, 1] {
          gm.mat[p] = add_param_offset(p, curr, dir * step);
          force_wmtype(gm, wmtype);
          let e = self.warp_error(fi, rf, &gm.mat, best_error);
          if e < best_error {
            best_error = e;
            best_param = gm.mat[p];
            step_dir = dir;
          }
        }
        while step_dir != 0 {
          gm.mat[p] = add_param_offset(p, best_param, step * step_dir);
          force_wmtype(gm, wmtype);
          let e = self.warp_error(fi, rf, &gm.mat, best_error);
          if e < best_error {
            best_error = e;
            best_param = gm.mat[p];
          } else {
            step_dir = 0;
          }
        }
        gm.mat[p] = best_param;
        force_wmtype(gm, wmtype);
      }
      step >>= 1;
    }
    gm.wmtype = get_wmtype(&gm.mat);
    best_error
  }
}

/// The source pyramid and corners shared by every reference of a frame.
struct SourceFeatures {
  pyramid: Vec<Layer>,
  corners: Vec<(isize, isize)>,
}

/// libaom: compute_global_motion_for_ref_frame
fn global_motion_for_ref<T: Pixel>(
  fi: &FrameInvariants<T>, source: &Plane<T>, features: &SourceFeatures,
  rf: RefType, prev: &GlobalMotion,
) -> GlobalMotion {
  let Some(rec) =
    fi.rec_buffer.frames[fi.ref_frames[rf.to_index()] as usize].as_ref()
  else {
    return GlobalMotion::IDENTITY;
  };
  let (w, h) = (fi.width, fi.height);
  let ref_plane = &rec.frame.planes[0];
  let ref_pyramid = pyramid(
    Layer::from_plane(ref_plane, w, h, fi.sequence.bit_depth),
    features.pyramid.len(),
  );
  let Some(model) =
    disflow(&features.pyramid, &ref_pyramid, &features.corners)
      .and_then(|c| ransac(&c))
  else {
    return GlobalMotion::IDENTITY;
  };
  let mut best = GlobalMotion::IDENTITY;
  let mut best_erroradv = ERRORADV_TR;
  let mut gm = convert_model_to_params(&model.params);
  if shear_params(&gm.mat).is_none() || gm.wmtype <= GlobalMVMode::TRANSLATION
  {
    return best;
  }
  let seg = SegmentMap::new(w, h, &model.inliers);
  let mut ctx = ErrorContext {
    width: w,
    height: h,
    source,
    seg: &seg,
    tmp: Plane::new(WARP_ERROR_BLOCK, WARP_ERROR_BLOCK, 0, 0, 0, 0),
  };
  let ref_frame_error = ctx.segmented_frame_error(ref_plane);
  if ref_frame_error == 0 {
    return best;
  }
  let warp_error =
    ctx.refine(fi, rf, &mut gm, ref_frame_error, NUM_REFINEMENT_STEPS);
  if gm.wmtype <= GlobalMVMode::TRANSLATION {
    return best;
  }
  let erroradvantage = warp_error as f64 / ref_frame_error as f64;
  if !is_enough_erroradvantage(
    erroradvantage,
    params_cost(&gm, prev, fi.allow_high_precision_mv),
    ERRORADV_TR,
  ) {
    return best;
  }
  if erroradvantage < best_erroradv {
    best_erroradv = erroradvantage;
    best = gm;
  }
  let _ = best_erroradv;
  best
}

// libaom: get_ref_frame_flags (ref_frame_priority_order)
const REF_PRIORITY: [RefType; INTER_REFS_PER_FRAME] = [
  LAST_FRAME,
  ALTREF_FRAME,
  BWDREF_FRAME,
  GOLDEN_FRAME,
  ALTREF2_FRAME,
  LAST2_FRAME,
  LAST3_FRAME,
];

/// The references to search, past then future, each nearest first, by the
/// name the mode search gives each frame buffer.
///
/// The skip and pruning rules read the name libaom keeps for the buffer,
/// the first in its priority order: libaom turns the other names of a
/// buffer off.
///
/// libaom: update_valid_ref_frames_for_gm, do_gm_search_logic,
/// prune_ref_by_selective_ref_frame, setup_global_motion_info_params
fn search_refs<T: Pixel>(
  fi: &FrameInvariants<T>, inter_cfg: &InterConfig, boosted: bool,
) -> [ArrayVec<RefType, INTER_REFS_PER_FRAME>; 2] {
  // The default structure uses LAST3 only for probs; deep groups list a
  // real reference there.
  let used = |r: RefType| r != LAST3_FRAME || inter_cfg.deep;
  let allowed = inter_cfg.allowed_ref_frames();
  let slot = |r: RefType| fi.ref_frames[r.to_index()];
  let order_hint = |r: RefType| {
    fi.rec_buffer.frames[slot(r) as usize].as_ref().map(|rec| rec.order_hint)
  };
  let before = |r: RefType, anchor: RefType| {
    matches!(
      (order_hint(r), order_hint(anchor)),
      (Some(a), Some(b)) if fi.sequence.get_relative_dist(a, b) < 0
    )
  };
  let mut slots = ArrayVec::<u8, INTER_REFS_PER_FRAME>::new();
  let mut dirs: [ArrayVec<(i32, RefType), INTER_REFS_PER_FRAME>; 2] =
    Default::default();
  for &r in allowed {
    if !used(r) || slots.contains(&slot(r)) {
      continue;
    }
    slots.push(slot(r));
    let name = REF_PRIORITY
      .into_iter()
      .find(|&p| allowed.contains(&p) && used(p) && slot(p) == slot(r))
      .unwrap_or(r);
    // libaom: do_gm_search_logic (GM_REDUCED_REF_SEARCH_SKIP_L2_L3_ARF2)
    if boosted && matches!(name, LAST2_FRAME | LAST3_FRAME | ALTREF2_FRAME) {
      continue;
    }
    // libaom: is_frame_eligible_for_ref_pruning, selective_ref_frame 3
    if !boosted
      && match name {
        LAST2_FRAME | LAST3_FRAME => before(name, GOLDEN_FRAME),
        ALTREF2_FRAME | BWDREF_FRAME => before(name, LAST_FRAME),
        _ => false,
      }
    {
      continue;
    }
    let Some(rec) = fi.rec_buffer.frames[slot(r) as usize].as_ref() else {
      continue;
    };
    if rec.width as usize != fi.width || rec.height as usize != fi.height {
      continue;
    }
    // libaom: a reference above the frame in the pyramid is not searched.
    if rec.pyramid_level > fi.pyramid_level {
      continue;
    }
    let dist = fi.sequence.get_relative_dist(rec.order_hint, fi.order_hint);
    if dist != 0 {
      dirs[usize::from(dist > 0)].push((dist.abs(), r));
    }
  }
  for d in &mut dirs {
    d.sort_by_key(|&(dist, _)| dist);
  }
  if !boosted {
    // libaom: GM_SEARCH_CLOSEST_REFS_ONLY
    if !dirs[1].is_empty() {
      dirs[0].truncate(1);
      dirs[1].truncate(1);
    } else {
      dirs[0].truncate(2);
    }
  }
  dirs.map(|d| d.iter().map(|&(_, r)| r).collect())
}

/// Estimate the global motion of each reference of an inter frame, leaving
/// every other frame and reference at the identity.
///
/// libaom: av1_compute_global_motion_facade, global_motion_estimation,
/// compute_global_motion_for_references
pub fn estimate_global_motion<T: Pixel>(
  fi: &mut FrameInvariants<T>, source: &Frame<T>, inter_cfg: &InterConfig,
) {
  fi.global_motion = [GlobalMotion::IDENTITY; INTER_REFS_PER_FRAME];
  fi.globalmv_transformation_type =
    [GlobalMVMode::IDENTITY; INTER_REFS_PER_FRAME];
  if !fi.config.motion_modes
    || fi.frame_type != crate::api::FrameType::INTER
    || fi.motion_stats.gm_search_disabled
  {
    return;
  }
  // libaom: frame_is_boosted selects GM_REDUCED_REF_SEARCH_SKIP_L2_L3_ARF2
  // without pruning; other frames search the closest references and stop in
  // a direction at the first reference without a model.
  let boosted = crate::motion_stats::is_boosted(fi);
  let dirs = search_refs(fi, inter_cfg, boosted);
  if dirs.iter().all(|d| d.is_empty()) {
    return;
  }
  let (w, h) = (fi.width, fi.height);
  let level0 =
    Layer::from_plane(&source.planes[0], w, h, fi.sequence.bit_depth);
  let corners = corner_list(&level0);
  let features =
    SourceFeatures { pyramid: pyramid(level0, pyramid_levels(w, h)), corners };
  let prev = prev_params(fi);
  let mut found = [GlobalMotion::IDENTITY; INTER_REFS_PER_FRAME];
  for dir in &dirs {
    for &r in dir {
      let gm = global_motion_for_ref(
        fi,
        &source.planes[0],
        &features,
        r,
        &prev[r.to_index()],
      );
      found[r.to_index()] = gm;
      if !boosted && gm.wmtype <= GlobalMVMode::TRANSLATION {
        break;
      }
    }
  }
  fi.global_motion = found;
  fi.globalmv_transformation_type = found.map(|g| g.wmtype);
}

#[cfg(test)]
mod tests {
  use std::sync::Arc;

  use super::*;
  use crate::api::EncoderConfig;
  use crate::context::{BlockOffset, CDFContext};
  use crate::encoder::{ReferenceFrame, Sequence};
  use crate::me::FrameMEStats;

  const W: usize = 248;
  const H: usize = 184;

  // A texture of 8-pixel cells with a gentle ramp inside each cell, so that
  // corner scores differ and non-maximum suppression keeps some of them,
  // sampled at 1/4096-pixel positions.
  fn tex(px: i64, py: i64) -> u8 {
    let (cx, cy) = ((px >> 15) as u32, (py >> 15) as u32);
    let mut h = cx.wrapping_mul(73_856_093) ^ cy.wrapping_mul(19_349_663);
    h ^= h >> 13;
    h = h.wrapping_mul(0x5bd1_e995);
    h ^= h >> 15;
    let (fx, fy) = (((px >> 12) & 7) as u32, ((py >> 12) & 7) as u32);
    (h % 192 + fx * 5 + fy * 3) as u8
  }

  fn src_px(x: usize, y: usize) -> u8 {
    tex((x as i64) << 12, (y as i64) << 12)
  }

  // The source zoomed by 1.03, turned by about 0.6 degrees and moved by
  // (5.5, -3.25).
  fn ref_px(x: usize, y: usize) -> u8 {
    let qx = ((x as i64) << 12) - 22528;
    let qy = ((y as i64) << 12) + 13312;
    tex((3977 * qx - 40 * qy) >> 12, (40 * qx + 3977 * qy) >> 12)
  }

  fn frame(px: fn(usize, usize) -> u8) -> Frame<u8> {
    let mut f = Frame::<u8>::new(W, H, crate::color::ChromaSampling::Cs420);
    let p = &mut f.planes[0];
    let stride = p.cfg.stride;
    let d = p.data_origin_mut();
    for y in 0..H {
      for x in 0..W {
        d[y * stride + x] = px(x, y);
      }
    }
    f
  }

  fn invariants(rf: &Frame<u8>) -> FrameInvariants<u8> {
    let config = Arc::new(EncoderConfig {
      width: W,
      height: H,
      bit_depth: 8,
      ..Default::default()
    });
    let sequence = Arc::new(Sequence::new(&config));
    let mut fi = FrameInvariants::new(config, sequence);
    fi.ref_frames = [0; INTER_REFS_PER_FRAME];
    fi.rec_buffer.frames[0] = Some(Arc::new(ReferenceFrame {
      order_hint: 0,
      width: W as u32,
      height: H as u32,
      render_width: W as u32,
      render_height: H as u32,
      frame: Arc::new(rf.clone()),
      input_hres: Arc::new(rf.planes[0].clone()),
      input_qres: Arc::new(rf.planes[0].clone()),
      cdfs: CDFContext::new(0),
      frame_me_stats: FrameMEStats::new_arc_array(W / 4, H / 4),
      saved_field: None,
      temporal_counts: [0; 3],
      output_frameno: 0,
      segmentation: Default::default(),
      global_motion: Default::default(),
      intra_coded_area: None,
      film_grain: None,
      pyramid_level: 0,
    }));
    fi
  }

  // A deep-structure frame at order hint 8 whose references sit in slots
  // 1..=6 at the given order hints, named by `names` (slot per name, in
  // LAST..ALTREF order).
  fn refs_frame(
    hints: [u32; 6], names: [u8; INTER_REFS_PER_FRAME],
  ) -> (FrameInvariants<u8>, InterConfig) {
    let rf = frame(ref_px);
    let mut fi = invariants(&rf);
    let base = fi.rec_buffer.frames[0].clone().expect("a reference");
    for (i, &order_hint) in hints.iter().enumerate() {
      let mut r = (*base).clone();
      r.order_hint = order_hint;
      fi.rec_buffer.frames[i + 1] = Some(Arc::new(r));
    }
    fi.ref_frames = names;
    fi.order_hint = 8;
    let config = EncoderConfig {
      width: W,
      height: H,
      deep_pyramids: true,
      ..Default::default()
    };
    (fi, InterConfig::new(&config))
  }

  // libaom: get_ref_frame_flags names a shared buffer by its priority order,
  // and GM_REDUCED_REF_SEARCH_SKIP_L2_L3_ARF2 skips by that name.
  #[test]
  fn boosted_search_skips_by_the_libaom_name() {
    // LAST 6, LAST2 = GOLDEN 0, LAST3 2, BWDREF 12, ALTREF2 = ALTREF 16.
    let (fi, cfg) = refs_frame([6, 0, 2, 12, 16, 0], [1, 2, 3, 2, 4, 5, 5]);
    let dirs = search_refs(&fi, &cfg, true);
    assert_eq!(dirs[0].as_slice(), &[LAST_FRAME, LAST2_FRAME]);
    assert_eq!(dirs[1].as_slice(), &[BWDREF_FRAME, ALTREF2_FRAME]);
  }

  // libaom: prune_ref_by_selective_ref_frame at selective_ref_frame 3 drops
  // LAST2 and LAST3 before GOLDEN, and ALTREF2 and BWDREF before LAST.
  #[test]
  fn other_frames_prune_by_selective_ref_frame() {
    // LAST = LAST3 = ALTREF 2, LAST2 4, GOLDEN 6, BWDREF 3, ALTREF2 1.
    let (fi, cfg) = refs_frame([2, 4, 6, 3, 1, 0], [1, 2, 1, 3, 4, 5, 1]);
    let dirs = search_refs(&fi, &cfg, false);
    assert_eq!(dirs[0].as_slice(), &[GOLDEN_FRAME, BWDREF_FRAME]);
    assert!(dirs[1].is_empty());
  }

  const EXPECTED_SUBEXP: [u32; 9] = [4, 13, 15, 23, 22, 4, 16, 4, 4];
  const EXPECTED_GMV: [(i16, i16); 16] = [
    (88, 6),
    (86, -4),
    (82, 2),
    (86, -12),
    (88, 8),
    (88, 0),
    (80, 0),
    (88, -8),
    (87, 7),
    (86, -4),
    (82, 2),
    (86, -12),
    (88, 8),
    (88, 0),
    (80, 0),
    (88, -8),
  ];

  const EXPECTED_PYRAMID: [(usize, usize, u32); 4] = [
    (248, 184, 3_964_932_384),
    (124, 92, 3_228_101_179),
    (62, 46, 327_264_411),
    (31, 23, 178_513_630),
  ];
  const EXPECTED_CORNERS: (usize, u32) = (217, 1_754_263_887);
  const EXPECTED_INLIERS: (usize, u32) = (184, 684_953_422);
  const EXPECTED_CONVERTED: (GlobalMVMode, [i32; 6]) =
    (GlobalMVMode::ROTZOOM, [396_288, -180_224, 67_482, 678, -678, 67_482]);
  const EXPECTED_REFINED: (usize, i64, i64, GlobalMVMode, [i32; 6]) = (
    48,
    2_985_416,
    410_668,
    GlobalMVMode::ROTZOOM,
    [396_288, -178_176, 67_480, 682, -682, 67_480],
  );
  // The same model with no parameter refinement, and with the two steps of
  // speed 2.
  const EXPECTED_UNREFINED_ERROR: i64 = 411_675;
  const EXPECTED_SPEED2_REFINED: (i64, GlobalMVMode, [i32; 6]) = (
    410_668,
    GlobalMVMode::ROTZOOM,
    [396_288, -178_176, 67_480, 682, -682, 67_480],
  );

  fn checksum(it: impl Iterator<Item = u32>) -> u32 {
    it.fold(0u32, |s, v| s.wrapping_mul(31).wrapping_add(v))
  }

  // libaom: aom_count_signed_primitive_refsubexpfin for the same inputs.
  #[test]
  fn parameter_cost_matches_libaom() {
    let cases: [(u16, i16, i16); 9] = [
      (4097, 0, 0),
      (4097, 0, -70),
      (4097, -35, 120),
      (4097, 4096, -4096),
      (4097, 100, 4000),
      (513, 0, 3),
      (513, -200, 256),
      (4097, 0, 1),
      (4097, 0, -1),
    ];
    let counts =
      cases.map(|(n, r, v)| count_signed_refsubexpfin(n, SUBEXPFIN_K, r, v));
    assert_eq!(counts, EXPECTED_SUBEXP);
  }

  // libaom: gm_get_motion_vector for the same model and blocks.
  #[test]
  fn global_mv_matches_libaom() {
    let gm = GlobalMotion {
      wmtype: GlobalMVMode::ROTZOOM,
      mat: [58368, 713728, 65396, -64, 64, 65396],
    };
    let blocks = [
      (BlockSize::BLOCK_16X16, 0, 0),
      (BlockSize::BLOCK_64X64, 120, 64),
      (BlockSize::BLOCK_8X32, 37, 91),
      (BlockSize::BLOCK_128X128, 208, 96),
    ];
    let mut got = Vec::new();
    for hp in [false, true] {
      for integer in [false, true] {
        for &(bsize, col, row) in &blocks {
          let mv =
            global_mv(&gm, hp, integer, bsize, BlockOffset { x: col, y: row });
          got.push((mv.row, mv.col));
        }
      }
    }
    assert_eq!(got, EXPECTED_GMV);
  }

  // libaom: aom_compute_pyramid, av1_compute_corner_list,
  // av1_compute_global_motion (DISFLOW, ROTZOOM), av1_convert_model_to_params,
  // av1_compute_feature_segmentation_map, av1_segmented_frame_error and
  // av1_refine_integerized_param on the same frames.
  #[test]
  fn estimation_matches_libaom() {
    let src = frame(src_px);
    let rf = frame(ref_px);
    let fi = invariants(&rf);
    let level0 = Layer::from_plane(&src.planes[0], W, H, 8);
    let corners = corner_list(&level0);
    let src_pyr = pyramid(level0, pyramid_levels(W, H));
    let ref_pyr =
      pyramid(Layer::from_plane(&rf.planes[0], W, H, 8), src_pyr.len());

    let sums: Vec<_> = src_pyr
      .iter()
      .map(|l| {
        let s = checksum((-16..l.height as isize + 16).flat_map(|y| {
          (-16..l.width as isize + 16).map(move |x| l.at(x, y) as u32)
        }));
        (l.width, l.height, s)
      })
      .collect();
    assert_eq!(sums, EXPECTED_PYRAMID);

    let corner_sum =
      checksum(corners.iter().map(|&(x, y)| (x * 1000 + y) as u32));
    assert_eq!((corners.len(), corner_sum), EXPECTED_CORNERS);

    let model = disflow(&src_pyr, &ref_pyr, &corners)
      .and_then(|c| ransac(&c))
      .expect("a model");
    let inlier_sum =
      checksum(model.inliers.iter().map(|&(x, y)| (x * 1000 + y) as u32));
    assert_eq!((model.inliers.len(), inlier_sum), EXPECTED_INLIERS);

    let mut gm = convert_model_to_params(&model.params);
    assert_eq!((gm.wmtype, gm.mat), EXPECTED_CONVERTED);

    let seg = SegmentMap::new(W, H, &model.inliers);
    let mut ctx = ErrorContext {
      width: W,
      height: H,
      source: &src.planes[0],
      seg: &seg,
      tmp: Plane::new(WARP_ERROR_BLOCK, WARP_ERROR_BLOCK, 0, 0, 0, 0),
    };
    let set = seg.map.iter().filter(|&&v| v != 0).count();
    let ref_error = ctx.segmented_frame_error(&rf.planes[0]);
    let mut unrefined = gm;
    let error = ctx.refine(&fi, LAST_FRAME, &mut unrefined, ref_error, 0);
    assert_eq!(error, EXPECTED_UNREFINED_ERROR);
    assert_eq!((unrefined.wmtype, unrefined.mat), EXPECTED_CONVERTED);
    let mut speed2 = gm;
    let error = ctx.refine(
      &fi,
      LAST_FRAME,
      &mut speed2,
      ref_error,
      NUM_REFINEMENT_STEPS,
    );
    assert_eq!((error, speed2.wmtype, speed2.mat), EXPECTED_SPEED2_REFINED);
    let warp_error = ctx.refine(&fi, LAST_FRAME, &mut gm, ref_error, 5);
    assert_eq!(
      (set, ref_error, warp_error, gm.wmtype, gm.mat),
      EXPECTED_REFINED
    );
  }
}
