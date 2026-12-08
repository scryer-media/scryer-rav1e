// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Distance-weighted, wedge and difference-weighted compound prediction, and
//! smooth and wedge inter-intra prediction.

use std::sync::OnceLock;

use crate::encoder::{FrameInvariants, Sequence};
use crate::partition::{BlockSize, RefType};
use crate::predict::{InterIntraMode, PredictionMode};
use crate::tiling::PlaneRegionMut;
use crate::util::{CastFromPrimitive, Pixel};

/// How the prediction of an inter block is formed.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum InterBlend {
  /// Plain average of two references (or a single reference).
  #[default]
  Average,
  /// Two references weighted by their temporal distances.
  Distance,
  /// Two references split by a wedge mask.
  Wedge { index: u8, sign: bool },
  /// Two references weighted by their per-pixel difference.
  DiffWtd { inverse: bool },
  /// One reference blended with an intra prediction.
  InterIntra { mode: InterIntraMode, wedge: Option<u8> },
}

impl InterBlend {
  /// AV1 `comp_group_idx`: masked compound.
  pub const fn comp_group_idx(self) -> bool {
    matches!(self, InterBlend::Wedge { .. } | InterBlend::DiffWtd { .. })
  }

  /// AV1 `compound_idx`: zero only for distance weighting.
  pub const fn compound_idx(self) -> bool {
    !matches!(self, InterBlend::Distance)
  }

  pub const fn is_interintra(self) -> bool {
    matches!(self, InterBlend::InterIntra { .. })
  }
}

/// The compound tools the sequence header enables.
#[derive(Copy, Clone, Debug, Default)]
pub struct CompoundTools {
  pub jnt: bool,
  pub masked: bool,
  pub interintra: bool,
}

impl CompoundTools {
  pub const fn of(seq: &Sequence) -> Self {
    Self {
      jnt: seq.enable_jnt_comp,
      masked: seq.enable_masked_compound,
      interintra: seq.enable_interintra_compound,
    }
  }
}

/// Block sizes with wedge codebooks (spec `Wedge_Bits` nonzero).
pub const fn wedge_allowed(bsize: BlockSize) -> bool {
  use BlockSize::*;
  matches!(
    bsize,
    BLOCK_8X8
      | BLOCK_8X16
      | BLOCK_16X8
      | BLOCK_16X16
      | BLOCK_16X32
      | BLOCK_32X16
      | BLOCK_32X32
      | BLOCK_8X32
      | BLOCK_32X8
  )
}

/// The block sizes with wedge codebooks, in enum order.
pub const WEDGE_SIZES: [BlockSize; 9] = {
  use BlockSize::*;
  [
    BLOCK_8X8,
    BLOCK_8X16,
    BLOCK_16X8,
    BLOCK_16X16,
    BLOCK_16X32,
    BLOCK_32X16,
    BLOCK_32X32,
    BLOCK_8X32,
    BLOCK_32X8,
  ]
};

/// Block sizes that may signal `interintra` (spec `is_interintra_allowed`).
pub const fn interintra_allowed(bsize: BlockSize) -> bool {
  use BlockSize::*;
  matches!(
    bsize,
    BLOCK_8X8
      | BLOCK_8X16
      | BLOCK_16X8
      | BLOCK_16X16
      | BLOCK_16X32
      | BLOCK_32X16
      | BLOCK_32X32
  )
}

const MAX_FRAME_DISTANCE: u32 = 31;

/// Weight out of 16 applied to the first reference's prediction.
/// `bck` is the distance from the first reference to the current frame and
/// `fwd` the distance from the second.
// libaom: av1_dist_wtd_comp_weight_assign
pub fn dist_wtd_weight(bck: u32, fwd: u32) -> u8 {
  const QUANT_DIST_WEIGHT: [[u32; 2]; 3] = [[2, 3], [2, 5], [2, 7]];
  const QUANT_DIST_LOOKUP: [[u8; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
  let d0 = fwd.min(MAX_FRAME_DISTANCE);
  let d1 = bck.min(MAX_FRAME_DISTANCE);
  let order = usize::from(d0 <= d1);
  if d0 == 0 || d1 == 0 {
    return QUANT_DIST_LOOKUP[3][order];
  }
  let mut i = 0;
  while i < 3 {
    let c0 = QUANT_DIST_WEIGHT[i][order];
    let c1 = QUANT_DIST_WEIGHT[i][1 - order];
    let d0_c0 = d0 * c0;
    let d1_c1 = d1 * c1;
    if (d0 > d1 && d0_c0 < d1_c1) || (d0 <= d1 && d0_c0 > d1_c1) {
      break;
    }
    i += 1;
  }
  QUANT_DIST_LOOKUP[i][order]
}

/// The intra mode an inter-intra mode predicts with.
pub const fn interintra_pred_mode(mode: InterIntraMode) -> PredictionMode {
  match mode {
    InterIntraMode::II_V_PRED => PredictionMode::V_PRED,
    InterIntraMode::II_H_PRED => PredictionMode::H_PRED,
    InterIntraMode::II_SMOOTH_PRED => PredictionMode::SMOOTH_PRED,
    _ => PredictionMode::DC_PRED,
  }
}

/// Absolute order-hint distance from a reference to the current frame.
pub fn ref_distance<T: Pixel>(fi: &FrameInvariants<T>, rf: RefType) -> u32 {
  fi.rec_buffer.frames[fi.ref_frames[rf.to_index()] as usize].as_ref().map_or(
    0,
    |rec| {
      fi.sequence
        .get_relative_dist(rec.order_hint, fi.order_hint)
        .unsigned_abs()
    },
  )
}

/// Weight out of 16 of the first reference of a distance-weighted block.
// AV1 spec: distance weights process
pub fn distance_weight<T: Pixel>(
  fi: &FrameInvariants<T>, refs: [RefType; 2],
) -> u8 {
  dist_wtd_weight(ref_distance(fi, refs[0]), ref_distance(fi, refs[1]))
}

const MASK_MASTER_SIZE: usize = 64;
const WEDGE_WEIGHT_MAX: u8 = 64;

const WEDGE_HORIZONTAL: usize = 0;
const WEDGE_VERTICAL: usize = 1;
const WEDGE_OBLIQUE27: usize = 2;
const WEDGE_OBLIQUE63: usize = 3;
const WEDGE_OBLIQUE117: usize = 4;
const WEDGE_OBLIQUE153: usize = 5;
const WEDGE_DIRECTIONS: usize = 6;

const fn master(ramp: [u8; 8], zeros: usize) -> [u8; MASK_MASTER_SIZE] {
  let mut out = [WEDGE_WEIGHT_MAX; MASK_MASTER_SIZE];
  let mut i = 0;
  while i < zeros {
    out[i] = 0;
    i += 1;
  }
  let mut k = 0;
  while k < ramp.len() && ramp[k] != WEDGE_WEIGHT_MAX {
    out[zeros + k] = ramp[k];
    k += 1;
  }
  out
}

// libaom: wedge_master_oblique_odd, wedge_master_oblique_even,
// wedge_master_vertical
const WEDGE_MASTER_OBLIQUE_ODD: [u8; MASK_MASTER_SIZE] =
  master([1, 2, 6, 18, 37, 53, 60, 63], 28);
const WEDGE_MASTER_OBLIQUE_EVEN: [u8; MASK_MASTER_SIZE] =
  master([1, 4, 11, 27, 46, 58, 62, 63], 28);
const WEDGE_MASTER_VERTICAL: [u8; MASK_MASTER_SIZE] =
  master([2, 7, 21, 43, 57, 62, 64, 64], 29);

type Codebook = [(usize, usize, usize); 16];

// libaom: wedge_codebook_16_heqw
const CODEBOOK_HEQW: Codebook = [
  (WEDGE_OBLIQUE27, 4, 4),
  (WEDGE_OBLIQUE63, 4, 4),
  (WEDGE_OBLIQUE117, 4, 4),
  (WEDGE_OBLIQUE153, 4, 4),
  (WEDGE_HORIZONTAL, 4, 2),
  (WEDGE_HORIZONTAL, 4, 6),
  (WEDGE_VERTICAL, 2, 4),
  (WEDGE_VERTICAL, 6, 4),
  (WEDGE_OBLIQUE27, 4, 2),
  (WEDGE_OBLIQUE27, 4, 6),
  (WEDGE_OBLIQUE153, 4, 2),
  (WEDGE_OBLIQUE153, 4, 6),
  (WEDGE_OBLIQUE63, 2, 4),
  (WEDGE_OBLIQUE63, 6, 4),
  (WEDGE_OBLIQUE117, 2, 4),
  (WEDGE_OBLIQUE117, 6, 4),
];

// libaom: wedge_codebook_16_hgtw
const CODEBOOK_HGTW: Codebook = [
  (WEDGE_OBLIQUE27, 4, 4),
  (WEDGE_OBLIQUE63, 4, 4),
  (WEDGE_OBLIQUE117, 4, 4),
  (WEDGE_OBLIQUE153, 4, 4),
  (WEDGE_HORIZONTAL, 4, 2),
  (WEDGE_HORIZONTAL, 4, 4),
  (WEDGE_HORIZONTAL, 4, 6),
  (WEDGE_VERTICAL, 4, 4),
  (WEDGE_OBLIQUE27, 4, 2),
  (WEDGE_OBLIQUE27, 4, 6),
  (WEDGE_OBLIQUE153, 4, 2),
  (WEDGE_OBLIQUE153, 4, 6),
  (WEDGE_OBLIQUE63, 2, 4),
  (WEDGE_OBLIQUE63, 6, 4),
  (WEDGE_OBLIQUE117, 2, 4),
  (WEDGE_OBLIQUE117, 6, 4),
];

// libaom: wedge_codebook_16_hltw
const CODEBOOK_HLTW: Codebook = [
  (WEDGE_OBLIQUE27, 4, 4),
  (WEDGE_OBLIQUE63, 4, 4),
  (WEDGE_OBLIQUE117, 4, 4),
  (WEDGE_OBLIQUE153, 4, 4),
  (WEDGE_VERTICAL, 2, 4),
  (WEDGE_VERTICAL, 4, 4),
  (WEDGE_VERTICAL, 6, 4),
  (WEDGE_HORIZONTAL, 4, 4),
  (WEDGE_OBLIQUE27, 4, 2),
  (WEDGE_OBLIQUE27, 4, 6),
  (WEDGE_OBLIQUE153, 4, 2),
  (WEDGE_OBLIQUE153, 4, 6),
  (WEDGE_OBLIQUE63, 2, 4),
  (WEDGE_OBLIQUE63, 6, 4),
  (WEDGE_OBLIQUE117, 2, 4),
  (WEDGE_OBLIQUE117, 6, 4),
];

// libaom: wedge_signflip_lookup
fn wedge_signflip(bsize: BlockSize) -> [u8; 16] {
  use BlockSize::*;
  match bsize {
    BLOCK_8X8 | BLOCK_16X16 | BLOCK_32X32 => {
      [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1]
    }
    BLOCK_8X16 | BLOCK_16X8 | BLOCK_16X32 | BLOCK_32X16 => {
      [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1]
    }
    BLOCK_8X32 => [1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1],
    BLOCK_32X8 => [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1],
    _ => unreachable!(),
  }
}

fn wedge_codebook(bsize: BlockSize) -> &'static Codebook {
  use std::cmp::Ordering::*;
  match bsize.height().cmp(&bsize.width()) {
    Equal => &CODEBOOK_HEQW,
    Greater => &CODEBOOK_HGTW,
    Less => &CODEBOOK_HLTW,
  }
}

type MasterMasks =
  [[u8; MASK_MASTER_SIZE * MASK_MASTER_SIZE]; WEDGE_DIRECTIONS];

// libaom: init_wedge_master_masks (index [0] only; [1] is its complement)
fn build_master_masks() -> Box<MasterMasks> {
  const N: usize = MASK_MASTER_SIZE;
  let mut obl = Box::new([[0u8; N * N]; WEDGE_DIRECTIONS]);
  // libaom: shift_copy
  let shift_copy = |src: &[u8; N], dst: &mut [u8], shift: isize| {
    for (j, d) in dst.iter_mut().enumerate() {
      *d = src[(j as isize - shift).clamp(0, N as isize - 1) as usize];
    }
  };
  let mut shift = (N / 4) as isize;
  for i in (0..N).step_by(2) {
    let o63 = &mut obl[WEDGE_OBLIQUE63];
    shift_copy(&WEDGE_MASTER_OBLIQUE_EVEN, &mut o63[i * N..][..N], shift);
    shift -= 1;
    shift_copy(&WEDGE_MASTER_OBLIQUE_ODD, &mut o63[(i + 1) * N..][..N], shift);
    let vert = &mut obl[WEDGE_VERTICAL];
    vert[i * N..][..N].copy_from_slice(&WEDGE_MASTER_VERTICAL);
    vert[(i + 1) * N..][..N].copy_from_slice(&WEDGE_MASTER_VERTICAL);
  }
  for i in 0..N {
    for j in 0..N {
      let msk = obl[WEDGE_OBLIQUE63][i * N + j];
      obl[WEDGE_OBLIQUE27][j * N + i] = msk;
      obl[WEDGE_OBLIQUE117][i * N + N - 1 - j] = WEDGE_WEIGHT_MAX - msk;
      obl[WEDGE_OBLIQUE153][(N - 1 - j) * N + i] = WEDGE_WEIGHT_MAX - msk;
      let mskx = obl[WEDGE_VERTICAL][i * N + j];
      obl[WEDGE_HORIZONTAL][j * N + i] = mskx;
    }
  }
  obl
}

struct WedgeMasks {
  // Start of each block size's masks in `data`, by sign then index.
  offsets: [usize; BlockSize::BLOCK_SIZES_ALL],
  data: Vec<u8>,
}

// libaom: init_wedge_masks, get_wedge_mask_inplace
fn build_wedge_masks() -> WedgeMasks {
  let obl = build_master_masks();
  let mut offsets = [usize::MAX; BlockSize::BLOCK_SIZES_ALL];
  let mut data = Vec::new();
  for bsize in WEDGE_SIZES {
    offsets[bsize as usize] = data.len();
    let (bw, bh) = (bsize.width(), bsize.height());
    let flips = wedge_signflip(bsize);
    for neg in 0..2u8 {
      for (index, &(dir, x, y)) in wedge_codebook(bsize).iter().enumerate() {
        let woff = (x * bw) >> 3;
        let hoff = (y * bh) >> 3;
        let which = neg ^ flips[index];
        let row0 = MASK_MASTER_SIZE / 2 - hoff;
        let col0 = MASK_MASTER_SIZE / 2 - woff;
        for r in 0..bh {
          for c in 0..bw {
            let m = obl[dir][(row0 + r) * MASK_MASTER_SIZE + col0 + c];
            data.push(if which == 1 { WEDGE_WEIGHT_MAX - m } else { m });
          }
        }
      }
    }
  }
  WedgeMasks { offsets, data }
}

static WEDGE_MASKS: OnceLock<WedgeMasks> = OnceLock::new();

/// The luma wedge mask, `bsize` wide and high, weighting the first
/// prediction.
// libaom: av1_get_contiguous_soft_mask
pub fn wedge_mask(
  bsize: BlockSize, sign: bool, index: usize,
) -> &'static [u8] {
  debug_assert!(wedge_allowed(bsize) && index < 16);
  let masks = WEDGE_MASKS.get_or_init(build_wedge_masks);
  let n = bsize.area();
  let start =
    masks.offsets[bsize as usize] + (usize::from(sign) * 16 + index) * n;
  &masks.data[start..start + n]
}

// libaom: ii_weights1d
const II_WEIGHTS_1D: [u8; 128] = [
  60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32,
  31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 22, 21, 20, 19, 19, 18, 18, 17, 16,
  16, 15, 15, 14, 14, 13, 13, 12, 12, 12, 11, 11, 10, 10, 10, 9, 9, 9, 8, 8,
  8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 3,
  3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1,
  1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// Smooth inter-intra weight of the intra prediction at row `i`, column `j`
/// of a `w` by `h` plane block.
// libaom: build_smooth_interintra_mask
pub fn smooth_interintra_weight(
  mode: InterIntraMode, i: usize, j: usize, w: usize, h: usize,
) -> u8 {
  let scale = 128 / w.max(h);
  match mode {
    InterIntraMode::II_V_PRED => II_WEIGHTS_1D[i * scale],
    InterIntraMode::II_H_PRED => II_WEIGHTS_1D[j * scale],
    InterIntraMode::II_SMOOTH_PRED => II_WEIGHTS_1D[i.min(j) * scale],
    _ => 32,
  }
}

/// The mask value at a plane position: the luma mask itself, or its
/// subsampled average for chroma (AV1 spec mask blend process).
#[inline]
pub fn subsampled_mask(
  mask: &[u8], stride: usize, r: usize, c: usize, xdec: usize, ydec: usize,
) -> u8 {
  let at = |y: usize, x: usize| u32::from(mask[y * stride + x]);
  match (xdec, ydec) {
    (0, 0) => mask[r * stride + c],
    (1, 0) => ((at(r, 2 * c) + at(r, 2 * c + 1) + 1) >> 1) as u8,
    (0, 1) => ((at(2 * r, c) + at(2 * r + 1, c) + 1) >> 1) as u8,
    _ => {
      ((at(2 * r, 2 * c)
        + at(2 * r, 2 * c + 1)
        + at(2 * r + 1, 2 * c)
        + at(2 * r + 1, 2 * c + 1)
        + 2)
        >> 2) as u8
    }
  }
}

const fn intermediate_bits(bit_depth: usize) -> u32 {
  if bit_depth == 12 {
    2
  } else {
    4
  }
}

const fn prep_bias(bit_depth: usize) -> i32 {
  if bit_depth == 8 {
    0
  } else {
    8192
  }
}

/// The pixel a compound intermediate rounds to, as the search's
/// single-reference prediction.
pub fn intermediate_to_pixel(t: i16, bit_depth: usize) -> i32 {
  let ib = intermediate_bits(bit_depth);
  ((i32::from(t) + prep_bias(bit_depth) + (1 << ib >> 1)) >> ib)
    .clamp(0, (1 << bit_depth) - 1)
}

/// Distance-weighted average of two compound intermediates; `weight` of 16
/// applies to `tmp1`.
// dav1d: w_avg_c
pub fn w_avg<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, tmp1: &[i16], tmp2: &[i16], width: usize,
  height: usize, weight: u8, bit_depth: usize,
) {
  let ib = intermediate_bits(bit_depth);
  let sh = ib + 4;
  let rnd = (8 << ib) + prep_bias(bit_depth) * 16;
  let max = (1 << bit_depth) - 1;
  let (w1, w2) = (i32::from(weight), 16 - i32::from(weight));
  for r in 0..height {
    let row = &mut dst[r][..width];
    let (t1, t2) = (&tmp1[r * width..][..width], &tmp2[r * width..][..width]);
    for ((d, &a), &b) in row.iter_mut().zip(t1).zip(t2) {
      let v = (i32::from(a) * w1 + i32::from(b) * w2 + rnd) >> sh;
      *d = T::cast_from(v.clamp(0, max));
    }
  }
}

/// Masked blend of two compound intermediates; `mask(r, c)` out of 64
/// applies to `tmp1`.
// dav1d: mask_c
pub fn mask_blend<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, tmp1: &[i16], tmp2: &[i16], width: usize,
  height: usize, bit_depth: usize, mask: impl Fn(usize, usize) -> u8,
) {
  let ib = intermediate_bits(bit_depth);
  let sh = ib + 6;
  let rnd = (32 << ib) + prep_bias(bit_depth) * 64;
  let max = (1 << bit_depth) - 1;
  for r in 0..height {
    let row = &mut dst[r][..width];
    for (c, d) in row.iter_mut().enumerate() {
      let m = i32::from(mask(r, c));
      let a = i32::from(tmp1[r * width + c]);
      let b = i32::from(tmp2[r * width + c]);
      let v = (a * m + b * (64 - m) + rnd) >> sh;
      *d = T::cast_from(v.clamp(0, max));
    }
  }
}

/// Difference-weighted mask from the two luma compound intermediates.
// AV1 spec: difference weight mask process; libaom:
// av1_build_compound_diffwtd_mask_d16
pub fn diffwtd_mask(
  mask: &mut [u8], tmp1: &[i16], tmp2: &[i16], width: usize, height: usize,
  inverse: bool, bit_depth: usize,
) {
  let round = (bit_depth as u32 - 8) + intermediate_bits(bit_depth);
  for ((m, &a), &b) in mask[..width * height].iter_mut().zip(tmp1).zip(tmp2) {
    let diff = (i32::from(a) - i32::from(b)).unsigned_abs();
    let diff = (diff + (1 << round >> 1)) >> round;
    let v = (38 + diff / 16).min(64) as u8;
    *m = if inverse { 64 - v } else { v };
  }
}

/// Difference-weighted mask from two pixel predictions, used by the search.
// libaom: av1_build_compound_diffwtd_mask, av1_build_compound_diffwtd_mask_highbd
pub fn diffwtd_mask_pixels(
  mask: &mut [u8], p0: &[i32], p1: &[i32], inverse: bool, bit_depth: usize,
) {
  for ((m, &a), &b) in mask.iter_mut().zip(p0).zip(p1) {
    let diff = (a - b).unsigned_abs() >> (bit_depth - 8);
    let v = (38 + diff / 16).min(64) as u8;
    *m = if inverse { 64 - v } else { v };
  }
}

/// Inter-intra blend in place: `mask(r, c)` out of 64 weights `intra`.
// dav1d: blend_c; libaom: av1_combine_interintra
pub fn interintra_blend<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, intra: &[T], width: usize, height: usize,
  mask: impl Fn(usize, usize) -> u8,
) {
  for r in 0..height {
    let row = &mut dst[r][..width];
    for (c, d) in row.iter_mut().enumerate() {
      let m = u32::from(mask(r, c));
      let inter = u32::cast_from(*d);
      let intra = u32::cast_from(intra[r * width + c]);
      *d = T::cast_from((inter * (64 - m) + intra * m + 32) >> 6);
    }
  }
}

/// SSE of the masked prediction from the residual of the second prediction
/// and the prediction difference, both at eight-bit scale.
// libaom: av1_wedge_sse_from_residuals_c
pub fn wedge_sse_from_residuals(r1: &[i16], d: &[i16], m: &[u8]) -> u64 {
  let sum: u64 = r1
    .iter()
    .zip(d)
    .zip(m)
    .map(|((&r, &d), &m)| {
      let t = 64 * i32::from(r) + i32::from(m) * i32::from(d);
      let t = i64::from(t.clamp(i16::MIN.into(), i16::MAX.into()));
      (t * t) as u64
    })
    .sum();
  (sum + (1 << 11)) >> 12
}

#[cfg(test)]
mod test {
  use super::*;
  use BlockSize::*;

  fn fnv1a(bytes: impl IntoIterator<Item = u8>) -> u32 {
    bytes
      .into_iter()
      .fold(0x811c_9dc5, |h, v| (h ^ u32::from(v)).wrapping_mul(0x0100_0193))
  }

  // Expected values: FNV-1a over libaom's generated wedge mask buffers
  // (tools/gen_wedge_masks_data.py), sign 0 then 1, index 0..16, row-major.
  #[test]
  fn wedge_masks_match_libaom() {
    let expected = [
      1078902837u32,
      585391877,
      1922945981,
      3757809757,
      1852236309,
      3329955757,
      3202689629,
      2099134861,
      2057207781,
    ];
    for (&bsize, &hash) in WEDGE_SIZES.iter().zip(&expected) {
      let bytes = (0..2).flat_map(|sign| {
        (0..16).flat_map(move |i| wedge_mask(bsize, sign == 1, i).to_vec())
      });
      assert_eq!(fnv1a(bytes), hash, "{bsize:?}");
    }
  }

  #[test]
  fn wedge_mask_literals_match_libaom() {
    assert_eq!(
      wedge_mask(BLOCK_8X8, false, 0),
      [
        64, 64, 64, 63, 63, 62, 60, 58, 64, 63, 63, 62, 60, 58, 53, 46, 63,
        62, 60, 58, 53, 46, 37, 27, 60, 58, 53, 46, 37, 27, 18, 11, 53, 46,
        37, 27, 18, 11, 6, 4, 37, 27, 18, 11, 6, 4, 2, 1, 18, 11, 6, 4, 2, 1,
        1, 0, 6, 4, 2, 1, 1, 0, 0, 0,
      ]
    );
    let row = [0, 0, 0, 0, 0, 2, 7, 21, 43, 57, 62, 64, 64, 64, 64, 64];
    for r in wedge_mask(BLOCK_16X8, true, 5).chunks(16) {
      assert_eq!(r, row);
    }
  }

  // AV1 spec: the sign flip of each wedge is whether the mean of the
  // master mask over the block's first row and column is below 32.
  #[test]
  fn wedge_signflip_matches_spec_derivation() {
    let obl = build_master_masks();
    for &bsize in &WEDGE_SIZES {
      let (w, h) = (bsize.width(), bsize.height());
      for (index, &(dir, x, y)) in wedge_codebook(bsize).iter().enumerate() {
        let row0 = 32 - ((y * h) >> 3);
        let col0 = 32 - ((x * w) >> 3);
        let at = |r: usize, c: usize| u32::from(obl[dir][r * 64 + c]);
        let sum = (0..w).map(|i| at(row0, col0 + i)).sum::<u32>()
          + (1..h).map(|i| at(row0 + i, col0)).sum::<u32>();
        let n = (w + h - 1) as u32;
        let avg = (sum + (n - 1) / 2) / n;
        assert_eq!(
          u8::from(avg < 32),
          wedge_signflip(bsize)[index],
          "{bsize:?} {index}"
        );
      }
    }
  }

  // Expected values: FNV-1a over libaom's smooth_interintra_mask_buf for
  // each mode, block sizes up to 32x32 in enum order, row-major.
  #[test]
  fn smooth_interintra_masks_match_libaom() {
    let sizes = [
      BLOCK_4X4,
      BLOCK_4X8,
      BLOCK_8X4,
      BLOCK_8X8,
      BLOCK_8X16,
      BLOCK_16X8,
      BLOCK_16X16,
      BLOCK_16X32,
      BLOCK_32X16,
      BLOCK_32X32,
      BLOCK_4X16,
      BLOCK_16X4,
      BLOCK_8X32,
      BLOCK_32X8,
    ];
    let expected = [3257715973u32, 2548092853, 735992029, 2768365489];
    let modes = [
      InterIntraMode::II_DC_PRED,
      InterIntraMode::II_V_PRED,
      InterIntraMode::II_H_PRED,
      InterIntraMode::II_SMOOTH_PRED,
    ];
    for (&mode, &hash) in modes.iter().zip(&expected) {
      let bytes = sizes.iter().flat_map(|b| {
        let (w, h) = (b.width(), b.height());
        (0..h).flat_map(move |i| {
          (0..w).map(move |j| smooth_interintra_weight(mode, i, j, w, h))
        })
      });
      assert_eq!(fnv1a(bytes), hash, "{mode:?}");
    }
  }

  // Expected values: libaom quant_dist_lookup_table entries selected by
  // av1_dist_wtd_comp_weight_assign for these distances.
  #[test]
  fn distance_weights_match_libaom() {
    for (bck, fwd, weight) in [
      (1, 1, 7),
      (1, 2, 11),
      (2, 1, 5),
      (1, 3, 12),
      (1, 4, 13),
      (1, 7, 13),
      (4, 1, 3),
      (8, 1, 3),
      (0, 5, 13),
      (5, 0, 3),
      (40, 1, 3),
      (16, 16, 7),
    ] {
      assert_eq!(dist_wtd_weight(bck, fwd), weight, "{bck} {fwd}");
    }
  }

  #[test]
  fn diffwtd_mask_follows_spec() {
    // 8-bit: Round2(diff, 4) / 16 added to 38, at most 64.
    let mut mask = [0u8; 4];
    let a = [0i16, 16 * 160, 16 * 255, 100];
    let b = [0i16, 0, 0, 100];
    diffwtd_mask(&mut mask, &a, &b, 2, 2, false, 8);
    assert_eq!(mask, [38, 48, 53, 38]);
    diffwtd_mask(&mut mask, &a, &b, 2, 2, true, 8);
    assert_eq!(mask, [26, 16, 11, 26]);
    // 10-bit: Round2(diff, 2 + 4), then /16.
    let a = [0i16, 1023 << 4, 64 << 4, 0];
    diffwtd_mask(&mut mask, &a, &[0; 4], 2, 2, false, 10);
    // Round2(16368, 6) = 256 -> 38 + 16; Round2(1024, 6) = 16 -> 38 + 1.
    assert_eq!(mask, [38, 54, 39, 38]);
  }

  #[test]
  fn subsampled_mask_rounds_like_spec() {
    let mask = [0u8, 1, 2, 3, 64, 63, 1, 0];
    assert_eq!(subsampled_mask(&mask, 4, 0, 0, 1, 0), 1);
    assert_eq!(subsampled_mask(&mask, 4, 0, 1, 1, 0), 3);
    assert_eq!(subsampled_mask(&mask, 4, 0, 0, 1, 1), 32);
    assert_eq!(subsampled_mask(&mask, 4, 0, 1, 1, 1), 2);
  }
}
