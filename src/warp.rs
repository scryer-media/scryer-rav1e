// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Local warped motion: the neighbour samples, the least-squares affine
//! model, its shear parameters, the warp filter and the warped motion vector
//! refinement.

use arrayvec::ArrayVec;

use crate::context::{Block, BlockOffset, TileBlockOffset, MI_SIZE};
use crate::cpu_features::CpuFeatureLevel;
use crate::encoder::FrameInvariants;
use crate::frame::*;
use crate::mc::MotionVector;
use crate::partition::{has_tr, BlockSize, RefType, RefType::NONE_FRAME};
use crate::tiling::*;
use crate::util::*;

/// libaom: LEAST_SQUARES_SAMPLES_MAX
pub const LEAST_SQUARES_SAMPLES_MAX: usize = 8;
const WARPEDMODEL_PREC_BITS: u32 = 16;
const WARPEDMODEL_TRANS_CLAMP: i64 = 128 << WARPEDMODEL_PREC_BITS;
const WARPEDMODEL_NONDIAGAFFINE_CLAMP: i64 = 1 << (WARPEDMODEL_PREC_BITS - 3);
const WARP_PARAM_REDUCE_BITS: u32 = 6;
const DIV_LUT_BITS: u32 = 8;
const DIV_LUT_PREC_BITS: i32 = 14;
const LS_MV_MAX: i32 = 256;

/// Stride of the source window the 8x8 warp kernels read.
pub const WARP_WINDOW_STRIDE: usize = 32;
/// The 15x15 source window of one 8x8 warp, at a stride of 32 samples. The
/// kernels may load one column past the window.
pub type WarpWindow<T> = [T; WARP_WINDOW_STRIDE * 16];

/// A neighbour's centre and where its motion vector moves it, in 1/8 pel
/// relative to the block's top-left sample, as `[x, y]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sample {
  pub src: [i32; 2],
  pub dst: [i32; 2],
}

pub type Samples = ArrayVec<Sample, LEAST_SQUARES_SAMPLES_MAX>;

/// An affine model and its shear parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarpModel {
  /// libaom: wmmat[0..6]
  pub mat: [i32; 6],
  /// alpha, beta, gamma, delta
  pub abcd: [i16; 4],
}

// libaom: record_samples
fn record_sample(
  nb: &Block, row_off: isize, sign_r: isize, col_off: isize, sign_c: isize,
) -> Sample {
  let bw = nb.bsize.width() as isize;
  let bh = nb.bsize.height() as isize;
  let x = col_off * MI_SIZE as isize + sign_c * bw / 2 - 1;
  let y = row_off * MI_SIZE as isize + sign_r * bh / 2 - 1;
  let src = [(x * 8) as i32, (y * 8) as i32];
  let mv = nb.mv[0];
  Sample { src, dst: [src[0] + i32::from(mv.col), src[1] + i32::from(mv.row)] }
}

/// The neighbours that predict from `ref_frame` alone, above, left, above
/// left and above right, at most eight.
///
/// libaom: av1_findSamples; dav1d: find_matching_ref
pub fn find_samples(
  blocks: &TileBlocks<'_>, bo: TileBlockOffset, bsize: BlockSize,
  ref_frame: RefType,
) -> Samples {
  let mut out = Samples::new();
  let (x, y) = (bo.0.x, bo.0.y);
  let (bw, bh) = (bsize.width_mi(), bsize.height_mi());
  let matches = |b: &Block| b.ref_frames == [ref_frame, NONE_FRAME];
  let mut do_tl = true;
  let mut do_tr = true;

  macro_rules! record {
    ($nb:expr, $($arg:expr),*) => {
      out.push(record_sample($nb, $($arg),*));
      if out.is_full() {
        return out;
      }
    };
  }

  if y > 0 {
    let nb = &blocks[y - 1][x];
    let nw = nb.bsize.width_mi();
    if bw <= nw {
      // Tiles start on superblock boundaries, so the tile column has the
      // frame column's alignment.
      let col_off = -((x % nw) as isize);
      if col_off < 0 {
        do_tl = false;
      }
      if col_off + nw as isize > bw as isize {
        do_tr = false;
      }
      if matches(nb) {
        record!(nb, 0, -1, col_off, 1);
      }
    } else {
      let end = bw.min(blocks.cols() - x);
      let mut i = 0;
      while i < end {
        let nb = &blocks[y - 1][x + i];
        if matches(nb) {
          record!(nb, 0, -1, i as isize, 1);
        }
        i += nb.bsize.width_mi();
      }
    }
  }

  if x > 0 {
    let nb = &blocks[y][x - 1];
    let nh = nb.bsize.height_mi();
    if bh <= nh {
      let row_off = -((y % nh) as isize);
      if row_off < 0 {
        do_tl = false;
      }
      if matches(nb) {
        record!(nb, row_off, 1, 0, -1);
      }
    } else {
      let end = bh.min(blocks.rows() - y);
      let mut i = 0;
      while i < end {
        let nb = &blocks[y + i][x - 1];
        if matches(nb) {
          record!(nb, i as isize, 1, 0, -1);
        }
        i += nb.bsize.height_mi();
      }
    }
  }

  if do_tl && x > 0 && y > 0 {
    let nb = &blocks[y - 1][x - 1];
    if matches(nb) {
      record!(nb, 0, -1, 0, -1);
    }
  }

  if do_tr
    && y > 0
    && x + bw < blocks.cols()
    && has_tr(bo, bsize, blocks[bo].partition)
  {
    let nb = &blocks[y - 1][x + bw];
    if matches(nb) {
      record!(nb, 0, -1, bw as isize, 1);
    }
  }
  out
}

/// Keep the samples whose motion is close to the block's, or the first one
/// when none is.
///
/// libaom: av1_selectSamples; dav1d: derive_warpmv
pub fn select_samples(
  samples: &mut Samples, mv: MotionVector, bsize: BlockSize,
) {
  let thresh = bsize.width().max(bsize.height()).clamp(16, 112) as i32;
  let mut kept = 0;
  for i in 0..samples.len() {
    let s = samples[i];
    let diff = (s.dst[0] - s.src[0] - i32::from(mv.col)).abs()
      + (s.dst[1] - s.src[1] - i32::from(mv.row)).abs();
    if diff <= thresh {
      samples[kept] = s;
      kept += 1;
    }
  }
  samples.truncate(kept.max(1));
}

const fn round_power_of_two_signed_64(v: i64, n: u32) -> i64 {
  let half = (1i64 << n) >> 1;
  if v < 0 {
    -((-v + half) >> n)
  } else {
    (v + half) >> n
  }
}

// libaom: resolve_divisor_64, resolve_divisor_32. Returns the multiplier and
// shift approximating 1 / d.
fn resolve_divisor(d: u64) -> (i32, i32) {
  let shift = 63 - d.leading_zeros();
  let e = d - (1u64 << shift);
  let f = if shift > DIV_LUT_BITS {
    let n = shift - DIV_LUT_BITS;
    (e + ((1u64 << n) >> 1)) >> n
  } else {
    e << (DIV_LUT_BITS - shift)
  };
  (i32::from(DIV_LUT[f as usize]), shift as i32 + DIV_LUT_PREC_BITS)
}

// libaom: LS_SQUARE, LS_PRODUCT1, LS_PRODUCT2 with LS_STEP 8 and
// LS_MAT_DOWN_BITS 2.
const fn ls_square(a: i32) -> i32 {
  (a * a * 4 + a * 4 * 8 + 8 * 8 * 2) >> 4
}
const fn ls_product1(a: i32, b: i32) -> i32 {
  (a * b * 4 + (a + b) * 2 * 8 + 8 * 8) >> 4
}
const fn ls_product2(a: i32, b: i32) -> i32 {
  (a * b * 4 + (a + b) * 2 * 8 + 8 * 8 * 2) >> 4
}

// libaom: get_mult_shift_diag, get_mult_shift_ndiag (USE_LIMITED_PREC_MULT 0)
fn mult_shift(px: i64, idet: i32, shift: u32, centre: i64) -> i32 {
  let v =
    round_power_of_two_signed_64(px.wrapping_mul(i64::from(idet)), shift);
  v.clamp(
    centre - WARPEDMODEL_NONDIAGAFFINE_CLAMP + 1,
    centre + WARPEDMODEL_NONDIAGAFFINE_CLAMP - 1,
  ) as i32
}

/// Fit an affine model to the samples by least squares. `frame_bo` is the
/// block's position in the frame.
///
/// libaom: find_affine_int; dav1d: dav1d_find_affine_int. The inverse
/// determinant is kept in 32 bits as in the AV1 specification and dav1d.
fn find_affine(
  samples: &[Sample], bsize: BlockSize, mv: MotionVector,
  frame_bo: BlockOffset,
) -> Option<[i32; 6]> {
  let (mvx, mvy) = (i32::from(mv.col), i32::from(mv.row));
  let rsuy = bsize.height() as i32 / 2 - 1;
  let rsux = bsize.width() as i32 / 2 - 1;
  let (suy, sux) = (rsuy * 8, rsux * 8);
  let (duy, dux) = (suy + mvy, sux + mvx);

  let mut a = [[0i32; 2]; 2];
  let mut bx = [0i32; 2];
  let mut by = [0i32; 2];
  for s in samples {
    let dx = s.dst[0] - dux;
    let dy = s.dst[1] - duy;
    let sx = s.src[0] - sux;
    let sy = s.src[1] - suy;
    if (sx - dx).abs() < LS_MV_MAX && (sy - dy).abs() < LS_MV_MAX {
      a[0][0] += ls_square(sx);
      a[0][1] += ls_product1(sx, sy);
      a[1][1] += ls_square(sy);
      bx[0] += ls_product2(sx, dx);
      bx[1] += ls_product1(sy, dx);
      by[0] += ls_product1(sx, dy);
      by[1] += ls_product2(sy, dy);
    }
  }

  let det = i64::from(a[0][0]) * i64::from(a[1][1])
    - i64::from(a[0][1]) * i64::from(a[0][1]);
  if det == 0 {
    return None;
  }
  let (div, shift) = resolve_divisor(det.unsigned_abs());
  let mut idet = if det < 0 { -div } else { div };
  let mut shift = shift - WARPEDMODEL_PREC_BITS as i32;
  if shift < 0 {
    idet <<= -shift;
    shift = 0;
  }
  let shift = shift as u32;

  let (a00, a01, a11) =
    (i64::from(a[0][0]), i64::from(a[0][1]), i64::from(a[1][1]));
  let px = [
    a11 * i64::from(bx[0]) - a01 * i64::from(bx[1]),
    -a01 * i64::from(bx[0]) + a00 * i64::from(bx[1]),
  ];
  let py = [
    a11 * i64::from(by[0]) - a01 * i64::from(by[1]),
    -a01 * i64::from(by[0]) + a00 * i64::from(by[1]),
  ];
  let one = 1i64 << WARPEDMODEL_PREC_BITS;
  let mut mat = [0i32; 6];
  mat[2] = mult_shift(px[0], idet, shift, one);
  mat[3] = mult_shift(px[1], idet, shift, 0);
  mat[4] = mult_shift(py[0], idet, shift, 0);
  mat[5] = mult_shift(py[1], idet, shift, one);

  let isuy = i64::from(frame_bo.y as i32 * MI_SIZE as i32 + rsuy);
  let isux = i64::from(frame_bo.x as i32 * MI_SIZE as i32 + rsux);
  let vx = i64::from(mvx) * (1 << (WARPEDMODEL_PREC_BITS - 3))
    - (isux * (i64::from(mat[2]) - one) + isuy * i64::from(mat[3]));
  let vy = i64::from(mvy) * (1 << (WARPEDMODEL_PREC_BITS - 3))
    - (isux * i64::from(mat[4]) + isuy * (i64::from(mat[5]) - one));
  mat[0] =
    vx.clamp(-WARPEDMODEL_TRANS_CLAMP, WARPEDMODEL_TRANS_CLAMP - 1) as i32;
  mat[1] =
    vy.clamp(-WARPEDMODEL_TRANS_CLAMP, WARPEDMODEL_TRANS_CLAMP - 1) as i32;
  Some(mat)
}

/// The shear parameters of an affine model, if the warp filter can apply it.
///
/// libaom: av1_get_shear_params, is_affine_valid, is_affine_shear_allowed;
/// dav1d: dav1d_get_shear_params
pub fn shear_params(mat: &[i32; 6]) -> Option<[i16; 4]> {
  if mat[2] <= 0 {
    return None;
  }
  let one = 1i64 << WARPEDMODEL_PREC_BITS;
  let clamp16 = |v: i64| v.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
  let alpha = clamp16(i64::from(mat[2]) - one);
  let beta = clamp16(i64::from(mat[3]));
  let (div, shift) = resolve_divisor(u64::from(mat[2].unsigned_abs()));
  let y = i64::from(div);
  let shift = shift as u32;
  let v = (i64::from(mat[4]) << WARPEDMODEL_PREC_BITS) * y;
  let gamma =
    clamp16(i64::from(round_power_of_two_signed_64(v, shift) as i32));
  let v = i64::from(mat[3]) * i64::from(mat[4]) * y;
  let delta = clamp16(
    i64::from(mat[5])
      - i64::from(round_power_of_two_signed_64(v, shift) as i32)
      - one,
  );
  let reduce = |v: i64| {
    round_power_of_two_signed_64(v, WARP_PARAM_REDUCE_BITS)
      << WARP_PARAM_REDUCE_BITS
  };
  let [alpha, beta, gamma, delta] = [alpha, beta, gamma, delta].map(reduce);
  if 4 * alpha.abs() + 7 * beta.abs() >= one
    || 4 * gamma.abs() + 4 * delta.abs() >= one
  {
    return None;
  }
  Some([alpha as i16, beta as i16, gamma as i16, delta as i16])
}

/// Fit and validate the model of a block predicted from `samples` with `mv`.
///
/// libaom: av1_find_projection
pub fn find_projection(
  samples: &[Sample], bsize: BlockSize, mv: MotionVector,
  frame_bo: BlockOffset,
) -> Option<WarpModel> {
  let mat = find_affine(samples, bsize, mv, frame_bo)?;
  let abcd = shear_params(&mat)?;
  Some(WarpModel { mat, abcd })
}

/// The model a decoder derives for a warped block, or `None` when it falls
/// back to translation.
///
/// libaom: av1_selectSamples then av1_find_projection; dav1d: derive_warpmv
pub fn local_warp_model(
  samples: &Samples, bsize: BlockSize, mv: MotionVector, frame_bo: BlockOffset,
) -> Option<WarpModel> {
  if samples.is_empty() {
    return None;
  }
  let mut selected = samples.clone();
  select_samples(&mut selected, mv, bsize);
  find_projection(&selected, bsize, mv, frame_bo)
}

/// Whether the chroma of a warped block is warped; smaller chroma uses the
/// translation.
///
/// dav1d: recon_tmpl.c mc for MM_WARP (imin(cbw4, cbh4) > 1)
pub const fn warps_chroma(bsize: BlockSize, xdec: usize, ydec: usize) -> bool {
  let cbw4 = (bsize.width_mi() + xdec) >> xdec;
  let cbh4 = (bsize.height_mi() + ydec) >> ydec;
  cbw4 > 1 && cbh4 > 1
}

/// Warp one 8x8 block from its source window, whose sample (3, 3) is the
/// kernel's origin.
///
/// dav1d: warp_affine_8x8_c; libaom: av1_warp_affine_c
pub fn warp_8x8<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, win: &WarpWindow<T>, abcd: &[i16; 4],
  mx: i32, my: i32, bit_depth: usize, cpu: CpuFeatureLevel,
) {
  #[cfg(asm_neon)]
  if crate::asm::aarch64::warp::warp_8x8(
    dst, win, abcd, mx, my, bit_depth, cpu,
  ) {
    return;
  }
  let _ = cpu;
  let [alpha, beta, gamma, delta] = abcd.map(i32::from);
  let ib = if bit_depth == 12 { 2 } else { 4 };
  let max = (1i32 << bit_depth) - 1;
  let mut mid = [0i32; 15 * 8];
  for y in 0..15 {
    let row = &win[y * WARP_WINDOW_STRIDE..];
    let mx = mx + y as i32 * beta;
    for x in 0..8 {
      let tmx = mx + x as i32 * alpha;
      let f = &WARPED_FILTER[(64 + ((tmx + 512) >> 10)) as usize];
      let sum: i32 =
        (0..8).map(|k| i32::from(f[k]) * i32::cast_from(row[x + k])).sum();
      mid[y * 8 + x] = (sum + ((1 << (7 - ib)) >> 1)) >> (7 - ib);
    }
  }
  for y in 0..8 {
    let my = my + y as i32 * delta;
    let out = &mut dst[y][..8];
    for (x, d) in out.iter_mut().enumerate() {
      let tmy = my + x as i32 * gamma;
      let f = &WARPED_FILTER[(64 + ((tmy + 512) >> 10)) as usize];
      let sum: i32 =
        (0..8).map(|k| i32::from(f[k]) * mid[(y + k) * 8 + x]).sum();
      let v = (sum + ((1 << (7 + ib)) >> 1)) >> (7 + ib);
      *d = T::cast_from(v.clamp(0, max));
    }
  }
}

/// Warp a block of plane `p` with `model`. `frame_px` is the block's luma
/// position in the frame; `width` and `height` are the plane block size.
///
/// dav1d: warp_affine; libaom: av1_warp_plane
pub fn warp_plane<T: Pixel>(
  fi: &FrameInvariants<T>, p: usize, ref_frame: RefType, model: &WarpModel,
  frame_px: (usize, usize), dst: &mut PlaneRegionMut<'_, T>, width: usize,
  height: usize,
) {
  let Some(ref rec) =
    fi.rec_buffer.frames[fi.ref_frames[ref_frame.to_index()] as usize]
  else {
    return;
  };
  let plane = &rec.frame.planes[p];
  let PlaneConfig { xdec, ydec, .. } = plane.cfg;
  let pw = ((fi.width + xdec) >> xdec) as i32;
  let ph = ((fi.height + ydec) >> ydec) as i32;
  let mat = model.mat.map(i64::from);
  let [alpha, beta, gamma, delta] = model.abcd.map(i32::from);
  let mut win: WarpWindow<T> = [T::cast_from(0u8); WARP_WINDOW_STRIDE * 16];
  for y in (0..height).step_by(8) {
    let src_y = (frame_px.1 + ((y + 4) << ydec)) as i64;
    for x in (0..width).step_by(8) {
      let src_x = (frame_px.0 + ((x + 4) << xdec)) as i64;
      let mvx = (mat[2] * src_x + mat[3] * src_y + mat[0]) >> xdec;
      let mvy = (mat[4] * src_x + mat[5] * src_y + mat[1]) >> ydec;
      let dx = (mvx >> 16) as i32 - 4;
      let mx = ((mvx as i32 & 0xffff) - alpha * 4 - beta * 7) & !0x3f;
      let dy = (mvy >> 16) as i32 - 4;
      let my = ((mvy as i32 & 0xffff) - gamma * 4 - delta * 4) & !0x3f;

      // dav1d: emu_edge. The window repeats the frame's edge samples.
      for r in 0..15 {
        let sy = (dy - 3 + r as i32).clamp(0, ph - 1) as usize;
        let row = &mut win[r * WARP_WINDOW_STRIDE..][..15];
        for (c, v) in row.iter_mut().enumerate() {
          let sx = (dx - 3 + c as i32).clamp(0, pw - 1) as usize;
          *v = plane.p(sx, sy);
        }
      }
      let mut out = dst.subregion_mut(Area::Rect {
        x: x as isize,
        y: y as isize,
        width: 8,
        height: 8,
      });
      warp_8x8(
        &mut out,
        &win,
        &model.abcd,
        mx,
        my,
        fi.sequence.bit_depth,
        fi.cpu_feature_level,
      );
    }
  }
}

/// Refine a NEWMV motion vector for warped motion: a square search of
/// single steps at the motion vector precision, scoring each vector by the
/// variance of its warped luma prediction plus its rate.
///
/// libaom (speed 1 profile): av1_refine_warped_mv with WARP_SEARCH_SQUARE
/// and eight iterations, compute_motion_cost. The motion vector rate uses
/// this encoder's motion search rate model in place of libaom's mv cost
/// tables, as the OBMC search does.
pub fn refine_warped_mv<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bo: TileBlockOffset,
  bsize: BlockSize, ref_frame: RefType, samples: &Samples, mv: MotionVector,
  model: WarpModel, ref_mv: MotionVector,
) -> MotionVector {
  // libaom: warp_search_info[WARP_SEARCH_SQUARE]
  const NEIGHBORS: [(i16, i16); 8] =
    [(0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, -1), (-1, 1)];
  // libaom: NEIGHBOR_MASK_SQR(left, down, right, up, down_left, down_right,
  // up_left, up_right), indexed by the last step.
  const fn mask(b: [u8; 8]) -> u8 {
    b[0]
      | b[1] << 1
      | b[2] << 2
      | b[3] << 3
      | b[4] << 4
      | b[5] << 5
      | b[6] << 6
      | b[7] << 7
  }
  const NEIGHBOR_MASK: [u8; 8] = [
    mask([1, 0, 0, 0, 1, 0, 1, 0]),
    mask([0, 1, 0, 0, 1, 1, 0, 0]),
    mask([0, 0, 1, 0, 0, 1, 0, 1]),
    mask([0, 0, 0, 1, 0, 0, 1, 1]),
    mask([1, 1, 0, 0, 1, 1, 1, 0]),
    mask([0, 1, 1, 0, 1, 1, 0, 1]),
    mask([1, 0, 0, 1, 1, 0, 1, 1]),
    mask([0, 0, 1, 1, 0, 1, 1, 1]),
  ];
  const ITERATIONS: usize = 8;

  let (bw, bh) = (bsize.width(), bsize.height());
  let frame_bo = ts.to_frame_block_offset(bo);
  let frame_px = (frame_bo.0.x * MI_SIZE, frame_bo.0.y * MI_SIZE);
  let (x_min, x_max, y_min, y_max) =
    crate::me::get_mv_range(fi.w_in_b, fi.h_in_b, frame_bo, bw, bh);
  let in_range = |m: MotionVector| {
    (x_min..=x_max).contains(&(m.col as isize))
      && (y_min..=y_max).contains(&(m.row as isize))
  };
  let sse_lambda =
    fi.lambda / f64::from(1 << (2 * (fi.sequence.bit_depth - 8)));
  let rate = |m: MotionVector| {
    sse_lambda
      * f64::from(crate::me::get_mv_rate(
        m,
        ref_mv,
        fi.allow_high_precision_mv,
      ))
  };
  let src =
    ts.input_tile.planes[0].subregion(Area::BlockStartingAt { bo: bo.0 });
  let mut tmp = Plane::new(bw, bh, 0, 0, 0, 0);
  let mut variance = |model: &WarpModel| -> f64 {
    warp_plane(
      fi,
      0,
      ref_frame,
      model,
      frame_px,
      &mut tmp.as_region_mut(),
      bw,
      bh,
    );
    let pred = tmp.as_region();
    let (mut sum, mut sse) = (0i64, 0i64);
    for r in 0..bh {
      for (&s, &p) in src[r][..bw].iter().zip(&pred[r][..bw]) {
        let d = i64::from(i32::cast_from(s) - i32::cast_from(p));
        sum += d;
        sse += d * d;
      }
    }
    (sse - sum * sum / (bw * bh) as i64) as f64
  };

  let step = 1 << i16::from(!fi.allow_high_precision_mv);
  let mut best = mv;
  let mut best_model = model;
  let mut best_var = variance(&model);
  let mut best_cost = best_var + rate(mv);
  let mut valid = u8::MAX;
  for _ in 0..ITERATIONS {
    let mut best_idx = None;
    for (idx, &(dr, dc)) in NEIGHBORS.iter().enumerate() {
      if valid & (1 << idx) == 0 {
        continue;
      }
      let m =
        MotionVector { row: best.row + dr * step, col: best.col + dc * step };
      if !in_range(m) {
        continue;
      }
      let Some(this) = local_warp_model(samples, bsize, m, frame_bo.0) else {
        continue;
      };
      // libaom: the same model gives the same prediction.
      if this == best_model {
        let cost = best_var + rate(m);
        if cost < best_cost {
          best_idx = Some(idx);
          best_cost = cost;
        }
      } else {
        let var = variance(&this);
        let cost = var + rate(m);
        if cost < best_cost {
          best_idx = Some(idx);
          best_model = this;
          best_cost = cost;
          best_var = var;
        }
      }
    }
    let Some(idx) = best_idx else {
      break;
    };
    let (dr, dc) = NEIGHBORS[idx];
    best =
      MotionVector { row: best.row + dr * step, col: best.col + dc * step };
    valid = NEIGHBOR_MASK[idx];
  }
  best
}

/// Whether a model passes the band check of a warp level: models that barely
/// shear, or shear almost to the limit, are rejected.
///
/// SAH: svt_aom_warped_motion_parameters
pub fn warp_in_band(model: &WarpModel, lower: u32, upper: u32) -> bool {
  let [alpha, beta, gamma, delta] = model.abcd.map(|v| u32::from(v.unsigned_abs()));
  !((alpha + beta < lower && gamma + delta < lower)
    || (4 * alpha + 7 * beta > upper && 4 * gamma + 4 * delta > upper))
}

/// The model of a block predicted from `samples` with `mv`, if the decoder
/// accepts it and, with `bands`, it passes the band check.
///
/// SAH: svt_aom_warped_motion_parameters
pub fn banded_warp_model(
  samples: &Samples, bsize: BlockSize, mv: MotionVector, frame_bo: BlockOffset,
  bands: Option<(u32, u32)>,
) -> Option<WarpModel> {
  local_warp_model(samples, bsize, mv, frame_bo).filter(|model| {
    bands.map_or(true, |(lower, upper)| warp_in_band(model, lower, upper))
  })
}

/// Refine a NEWMV motion vector for warped motion: a search of single steps
/// at the motion vector precision around a moving centre, testing each
/// position once and scoring it by the variance of its warped luma
/// prediction plus its rate. Positions without a valid model are skipped.
///
/// SAH: svt_aom_wm_motion_refinement. The motion vector rate uses this
/// encoder's motion search rate model in place of SAH's mv cost tables, and
/// positions outside the motion vector range are skipped.
pub fn sah_refine_warped_mv<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bo: TileBlockOffset,
  bsize: BlockSize, ref_frame: RefType, samples: &Samples, mv: MotionVector,
  ref_mv: MotionVector, iterations: usize, diag: bool,
  bands: Option<(u32, u32)>,
) -> MotionVector {
  // SAH: neighbors, as (row, col).
  const NEIGHBORS: [(i16, i16); 9] = [
    (0, 0),
    (0, -1),
    (1, 0),
    (0, 1),
    (-1, 0),
    (-1, 1),
    (1, 1),
    (1, -1),
    (-1, -1),
  ];
  let (bw, bh) = (bsize.width(), bsize.height());
  let frame_bo = ts.to_frame_block_offset(bo);
  let frame_px = (frame_bo.0.x * MI_SIZE, frame_bo.0.y * MI_SIZE);
  let (x_min, x_max, y_min, y_max) =
    crate::me::get_mv_range(fi.w_in_b, fi.h_in_b, frame_bo, bw, bh);
  let in_range = |m: MotionVector| {
    (x_min..=x_max).contains(&(m.col as isize))
      && (y_min..=y_max).contains(&(m.row as isize))
  };
  let sse_lambda =
    fi.lambda / f64::from(1 << (2 * (fi.sequence.bit_depth - 8)));
  let src =
    ts.input_tile.planes[0].subregion(Area::BlockStartingAt { bo: bo.0 });
  let mut tmp = Plane::new(bw, bh, 0, 0, 0, 0);
  let mut cost = |model: &WarpModel, m: MotionVector| -> f64 {
    warp_plane(
      fi,
      0,
      ref_frame,
      model,
      frame_px,
      &mut tmp.as_region_mut(),
      bw,
      bh,
    );
    let pred = tmp.as_region();
    let (mut sum, mut sse) = (0i64, 0i64);
    for r in 0..bh {
      for (&s, &p) in src[r][..bw].iter().zip(&pred[r][..bw]) {
        let d = i64::from(i32::cast_from(s) - i32::cast_from(p));
        sum += d;
        sse += d * d;
      }
    }
    (sse - sum * sum / (bw * bh) as i64) as f64
      + sse_lambda
        * f64::from(crate::me::get_mv_rate(
          m,
          ref_mv,
          fi.allow_high_precision_mv,
        ))
  };

  let step = 1 << i16::from(!fi.allow_high_precision_mv);
  let positions = if diag { 9 } else { 5 };
  let mut tested = ArrayVec::<MotionVector, { 9 + 15 * 8 }>::new();
  let mut centre = mv;
  let mut prev = mv;
  let mut best = mv;
  let mut best_cost = f64::MAX;
  for iter in 0..iterations {
    for &(dr, dc) in &NEIGHBORS[usize::from(iter > 0)..positions] {
      let m =
        MotionVector { row: centre.row + dr * step, col: centre.col + dc * step };
      if iter > 0 && (m == prev || tested.contains(&m)) {
        continue;
      }
      if tested.try_push(m).is_err() {
        continue;
      }
      if !in_range(m) {
        continue;
      }
      let Some(model) = banded_warp_model(samples, bsize, m, frame_bo.0, bands)
      else {
        continue;
      };
      let c = cost(&model, m);
      if c < best_cost {
        best = m;
        best_cost = c;
      }
    }
    prev = centre;
    centre = best;
    if prev == best {
      break;
    }
  }
  best
}

// libaom: av1_warped_filter; dav1d: dav1d_mc_warp_filter
const WARPED_FILTER: [[i8; 8]; 193] = [
  [0, 0, 127, 1, 0, 0, 0, 0],
  [0, -1, 127, 2, 0, 0, 0, 0],
  [1, -3, 127, 4, -1, 0, 0, 0],
  [1, -4, 126, 6, -2, 1, 0, 0],
  [1, -5, 126, 8, -3, 1, 0, 0],
  [1, -6, 125, 11, -4, 1, 0, 0],
  [1, -7, 124, 13, -4, 1, 0, 0],
  [2, -8, 123, 15, -5, 1, 0, 0],
  [2, -9, 122, 18, -6, 1, 0, 0],
  [2, -10, 121, 20, -6, 1, 0, 0],
  [2, -11, 120, 22, -7, 2, 0, 0],
  [2, -12, 119, 25, -8, 2, 0, 0],
  [3, -13, 117, 27, -8, 2, 0, 0],
  [3, -13, 116, 29, -9, 2, 0, 0],
  [3, -14, 114, 32, -10, 3, 0, 0],
  [3, -15, 113, 35, -10, 2, 0, 0],
  [3, -15, 111, 37, -11, 3, 0, 0],
  [3, -16, 109, 40, -11, 3, 0, 0],
  [3, -16, 108, 42, -12, 3, 0, 0],
  [4, -17, 106, 45, -13, 3, 0, 0],
  [4, -17, 104, 47, -13, 3, 0, 0],
  [4, -17, 102, 50, -14, 3, 0, 0],
  [4, -17, 100, 52, -14, 3, 0, 0],
  [4, -18, 98, 55, -15, 4, 0, 0],
  [4, -18, 96, 58, -15, 3, 0, 0],
  [4, -18, 94, 60, -16, 4, 0, 0],
  [4, -18, 91, 63, -16, 4, 0, 0],
  [4, -18, 89, 65, -16, 4, 0, 0],
  [4, -18, 87, 68, -17, 4, 0, 0],
  [4, -18, 85, 70, -17, 4, 0, 0],
  [4, -18, 82, 73, -17, 4, 0, 0],
  [4, -18, 80, 75, -17, 4, 0, 0],
  [4, -18, 78, 78, -18, 4, 0, 0],
  [4, -17, 75, 80, -18, 4, 0, 0],
  [4, -17, 73, 82, -18, 4, 0, 0],
  [4, -17, 70, 85, -18, 4, 0, 0],
  [4, -17, 68, 87, -18, 4, 0, 0],
  [4, -16, 65, 89, -18, 4, 0, 0],
  [4, -16, 63, 91, -18, 4, 0, 0],
  [4, -16, 60, 94, -18, 4, 0, 0],
  [3, -15, 58, 96, -18, 4, 0, 0],
  [4, -15, 55, 98, -18, 4, 0, 0],
  [3, -14, 52, 100, -17, 4, 0, 0],
  [3, -14, 50, 102, -17, 4, 0, 0],
  [3, -13, 47, 104, -17, 4, 0, 0],
  [3, -13, 45, 106, -17, 4, 0, 0],
  [3, -12, 42, 108, -16, 3, 0, 0],
  [3, -11, 40, 109, -16, 3, 0, 0],
  [3, -11, 37, 111, -15, 3, 0, 0],
  [2, -10, 35, 113, -15, 3, 0, 0],
  [3, -10, 32, 114, -14, 3, 0, 0],
  [2, -9, 29, 116, -13, 3, 0, 0],
  [2, -8, 27, 117, -13, 3, 0, 0],
  [2, -8, 25, 119, -12, 2, 0, 0],
  [2, -7, 22, 120, -11, 2, 0, 0],
  [1, -6, 20, 121, -10, 2, 0, 0],
  [1, -6, 18, 122, -9, 2, 0, 0],
  [1, -5, 15, 123, -8, 2, 0, 0],
  [1, -4, 13, 124, -7, 1, 0, 0],
  [1, -4, 11, 125, -6, 1, 0, 0],
  [1, -3, 8, 126, -5, 1, 0, 0],
  [1, -2, 6, 126, -4, 1, 0, 0],
  [0, -1, 4, 127, -3, 1, 0, 0],
  [0, 0, 2, 127, -1, 0, 0, 0],
  [0, 0, 0, 127, 1, 0, 0, 0],
  [0, 0, -1, 127, 2, 0, 0, 0],
  [0, 1, -3, 127, 4, -2, 1, 0],
  [0, 1, -5, 127, 6, -2, 1, 0],
  [0, 2, -6, 126, 8, -3, 1, 0],
  [-1, 2, -7, 126, 11, -4, 2, -1],
  [-1, 3, -8, 125, 13, -5, 2, -1],
  [-1, 3, -10, 124, 16, -6, 3, -1],
  [-1, 4, -11, 123, 18, -7, 3, -1],
  [-1, 4, -12, 122, 20, -7, 3, -1],
  [-1, 4, -13, 121, 23, -8, 3, -1],
  [-2, 5, -14, 120, 25, -9, 4, -1],
  [-1, 5, -15, 119, 27, -10, 4, -1],
  [-1, 5, -16, 118, 30, -11, 4, -1],
  [-2, 6, -17, 116, 33, -12, 5, -1],
  [-2, 6, -17, 114, 35, -12, 5, -1],
  [-2, 6, -18, 113, 38, -13, 5, -1],
  [-2, 7, -19, 111, 41, -14, 6, -2],
  [-2, 7, -19, 110, 43, -15, 6, -2],
  [-2, 7, -20, 108, 46, -15, 6, -2],
  [-2, 7, -20, 106, 49, -16, 6, -2],
  [-2, 7, -21, 104, 51, -16, 7, -2],
  [-2, 7, -21, 102, 54, -17, 7, -2],
  [-2, 8, -21, 100, 56, -18, 7, -2],
  [-2, 8, -22, 98, 59, -18, 7, -2],
  [-2, 8, -22, 96, 62, -19, 7, -2],
  [-2, 8, -22, 94, 64, -19, 7, -2],
  [-2, 8, -22, 91, 67, -20, 8, -2],
  [-2, 8, -22, 89, 69, -20, 8, -2],
  [-2, 8, -22, 87, 72, -21, 8, -2],
  [-2, 8, -21, 84, 74, -21, 8, -2],
  [-2, 8, -22, 82, 77, -21, 8, -2],
  [-2, 8, -21, 79, 79, -21, 8, -2],
  [-2, 8, -21, 77, 82, -22, 8, -2],
  [-2, 8, -21, 74, 84, -21, 8, -2],
  [-2, 8, -21, 72, 87, -22, 8, -2],
  [-2, 8, -20, 69, 89, -22, 8, -2],
  [-2, 8, -20, 67, 91, -22, 8, -2],
  [-2, 7, -19, 64, 94, -22, 8, -2],
  [-2, 7, -19, 62, 96, -22, 8, -2],
  [-2, 7, -18, 59, 98, -22, 8, -2],
  [-2, 7, -18, 56, 100, -21, 8, -2],
  [-2, 7, -17, 54, 102, -21, 7, -2],
  [-2, 7, -16, 51, 104, -21, 7, -2],
  [-2, 6, -16, 49, 106, -20, 7, -2],
  [-2, 6, -15, 46, 108, -20, 7, -2],
  [-2, 6, -15, 43, 110, -19, 7, -2],
  [-2, 6, -14, 41, 111, -19, 7, -2],
  [-1, 5, -13, 38, 113, -18, 6, -2],
  [-1, 5, -12, 35, 114, -17, 6, -2],
  [-1, 5, -12, 33, 116, -17, 6, -2],
  [-1, 4, -11, 30, 118, -16, 5, -1],
  [-1, 4, -10, 27, 119, -15, 5, -1],
  [-1, 4, -9, 25, 120, -14, 5, -2],
  [-1, 3, -8, 23, 121, -13, 4, -1],
  [-1, 3, -7, 20, 122, -12, 4, -1],
  [-1, 3, -7, 18, 123, -11, 4, -1],
  [-1, 3, -6, 16, 124, -10, 3, -1],
  [-1, 2, -5, 13, 125, -8, 3, -1],
  [-1, 2, -4, 11, 126, -7, 2, -1],
  [0, 1, -3, 8, 126, -6, 2, 0],
  [0, 1, -2, 6, 127, -5, 1, 0],
  [0, 1, -2, 4, 127, -3, 1, 0],
  [0, 0, 0, 2, 127, -1, 0, 0],
  [0, 0, 0, 1, 127, 0, 0, 0],
  [0, 0, 0, -1, 127, 2, 0, 0],
  [0, 0, 1, -3, 127, 4, -1, 0],
  [0, 0, 1, -4, 126, 6, -2, 1],
  [0, 0, 1, -5, 126, 8, -3, 1],
  [0, 0, 1, -6, 125, 11, -4, 1],
  [0, 0, 1, -7, 124, 13, -4, 1],
  [0, 0, 2, -8, 123, 15, -5, 1],
  [0, 0, 2, -9, 122, 18, -6, 1],
  [0, 0, 2, -10, 121, 20, -6, 1],
  [0, 0, 2, -11, 120, 22, -7, 2],
  [0, 0, 2, -12, 119, 25, -8, 2],
  [0, 0, 3, -13, 117, 27, -8, 2],
  [0, 0, 3, -13, 116, 29, -9, 2],
  [0, 0, 3, -14, 114, 32, -10, 3],
  [0, 0, 3, -15, 113, 35, -10, 2],
  [0, 0, 3, -15, 111, 37, -11, 3],
  [0, 0, 3, -16, 109, 40, -11, 3],
  [0, 0, 3, -16, 108, 42, -12, 3],
  [0, 0, 4, -17, 106, 45, -13, 3],
  [0, 0, 4, -17, 104, 47, -13, 3],
  [0, 0, 4, -17, 102, 50, -14, 3],
  [0, 0, 4, -17, 100, 52, -14, 3],
  [0, 0, 4, -18, 98, 55, -15, 4],
  [0, 0, 4, -18, 96, 58, -15, 3],
  [0, 0, 4, -18, 94, 60, -16, 4],
  [0, 0, 4, -18, 91, 63, -16, 4],
  [0, 0, 4, -18, 89, 65, -16, 4],
  [0, 0, 4, -18, 87, 68, -17, 4],
  [0, 0, 4, -18, 85, 70, -17, 4],
  [0, 0, 4, -18, 82, 73, -17, 4],
  [0, 0, 4, -18, 80, 75, -17, 4],
  [0, 0, 4, -18, 78, 78, -18, 4],
  [0, 0, 4, -17, 75, 80, -18, 4],
  [0, 0, 4, -17, 73, 82, -18, 4],
  [0, 0, 4, -17, 70, 85, -18, 4],
  [0, 0, 4, -17, 68, 87, -18, 4],
  [0, 0, 4, -16, 65, 89, -18, 4],
  [0, 0, 4, -16, 63, 91, -18, 4],
  [0, 0, 4, -16, 60, 94, -18, 4],
  [0, 0, 3, -15, 58, 96, -18, 4],
  [0, 0, 4, -15, 55, 98, -18, 4],
  [0, 0, 3, -14, 52, 100, -17, 4],
  [0, 0, 3, -14, 50, 102, -17, 4],
  [0, 0, 3, -13, 47, 104, -17, 4],
  [0, 0, 3, -13, 45, 106, -17, 4],
  [0, 0, 3, -12, 42, 108, -16, 3],
  [0, 0, 3, -11, 40, 109, -16, 3],
  [0, 0, 3, -11, 37, 111, -15, 3],
  [0, 0, 2, -10, 35, 113, -15, 3],
  [0, 0, 3, -10, 32, 114, -14, 3],
  [0, 0, 2, -9, 29, 116, -13, 3],
  [0, 0, 2, -8, 27, 117, -13, 3],
  [0, 0, 2, -8, 25, 119, -12, 2],
  [0, 0, 2, -7, 22, 120, -11, 2],
  [0, 0, 1, -6, 20, 121, -10, 2],
  [0, 0, 1, -6, 18, 122, -9, 2],
  [0, 0, 1, -5, 15, 123, -8, 2],
  [0, 0, 1, -4, 13, 124, -7, 1],
  [0, 0, 1, -4, 11, 125, -6, 1],
  [0, 0, 1, -3, 8, 126, -5, 1],
  [0, 0, 1, -2, 6, 126, -4, 1],
  [0, 0, 0, -1, 4, 127, -3, 1],
  [0, 0, 0, 0, 2, 127, -1, 0],
  [0, 0, 0, 0, 2, 127, -1, 0],
];

// libaom: div_lut
const DIV_LUT: [u16; 257] = [
  16384, 16320, 16257, 16194, 16132, 16070, 16009, 15948, 15888, 15828, 15768,
  15709, 15650, 15592, 15534, 15477, 15420, 15364, 15308, 15252, 15197, 15142,
  15087, 15033, 14980, 14926, 14873, 14821, 14769, 14717, 14665, 14614, 14564,
  14513, 14463, 14413, 14364, 14315, 14266, 14218, 14170, 14122, 14075, 14028,
  13981, 13935, 13888, 13843, 13797, 13752, 13707, 13662, 13618, 13574, 13530,
  13487, 13443, 13400, 13358, 13315, 13273, 13231, 13190, 13148, 13107, 13066,
  13026, 12985, 12945, 12906, 12866, 12827, 12788, 12749, 12710, 12672, 12633,
  12596, 12558, 12520, 12483, 12446, 12409, 12373, 12336, 12300, 12264, 12228,
  12193, 12157, 12122, 12087, 12053, 12018, 11984, 11950, 11916, 11882, 11848,
  11815, 11782, 11749, 11716, 11683, 11651, 11619, 11586, 11555, 11523, 11491,
  11460, 11429, 11398, 11367, 11336, 11305, 11275, 11245, 11215, 11185, 11155,
  11125, 11096, 11067, 11038, 11009, 10980, 10951, 10923, 10894, 10866, 10838,
  10810, 10782, 10755, 10727, 10700, 10673, 10645, 10618, 10592, 10565, 10538,
  10512, 10486, 10460, 10434, 10408, 10382, 10356, 10331, 10305, 10280, 10255,
  10230, 10205, 10180, 10156, 10131, 10107, 10082, 10058, 10034, 10010, 9986,
  9963, 9939, 9916, 9892, 9869, 9846, 9823, 9800, 9777, 9754, 9732, 9709,
  9687, 9664, 9642, 9620, 9598, 9576, 9554, 9533, 9511, 9489, 9468, 9447,
  9425, 9404, 9383, 9362, 9341, 9321, 9300, 9279, 9259, 9239, 9218, 9198,
  9178, 9158, 9138, 9118, 9098, 9079, 9059, 9039, 9020, 9001, 8981, 8962,
  8943, 8924, 8905, 8886, 8867, 8849, 8830, 8812, 8793, 8775, 8756, 8738,
  8720, 8702, 8684, 8666, 8648, 8630, 8613, 8595, 8577, 8560, 8542, 8525,
  8508, 8490, 8473, 8456, 8439, 8422, 8405, 8389, 8372, 8355, 8339, 8322,
  8306, 8289, 8273, 8257, 8240, 8224, 8208, 8192,
];

#[cfg(test)]
mod tests {
  use super::*;

  fn samples(pts: &[i32], inref: &[i32]) -> Samples {
    pts
      .chunks(2)
      .zip(inref.chunks(2))
      .map(|(s, d)| Sample { src: [s[0], s[1]], dst: [d[0], d[1]] })
      .collect()
  }

  // Expected models are libaom av1_find_projection outputs for the same
  // samples, block, motion vector and position.
  #[test]
  fn projection_matches_libaom() {
    let mv = |row, col| MotionVector { row, col };
    let at = |x, y| BlockOffset { x, y };

    let rotate =
      samples(&[56, -72, -72, 56, -72, -72], &[50, -64, -71, 53, -73, -63]);
    assert_eq!(
      find_projection(&rotate, BlockSize::BLOCK_16X16, mv(6, 4), at(30, 10)),
      Some(WarpModel {
        mat: [-181095, -189017, 65807, 3818, 2879, 62824],
        abcd: [256, 3840, 2880, -2880],
      })
    );

    let single = samples(&[24, -24], &[32, -16]);
    assert_eq!(
      find_projection(&single, BlockSize::BLOCK_8X8, mv(8, 8), at(0, 0)),
      Some(WarpModel {
        mat: [65536, 65536, 65536, 0, 0, 65536],
        abcd: [0; 4]
      })
    );

    let mixed = samples(
      &[56, -40, -40, 56, -40, -40, 152, -40, -40, 184],
      &[59, -39, -35, 54, -36, -40, 154, -37, -33, 180],
    );
    assert_eq!(
      find_projection(&mixed, BlockSize::BLOCK_16X32, mv(1, 3), at(9, 17)),
      Some(WarpModel {
        mat: [75467, -59417, 64200, 79, 1885, 65374],
        abcd: [-1344, 64, 1920, -192],
      })
    );

    // A zoom and a shear the warp filter cannot apply: the fit succeeds and
    // the shear check rejects it.
    let zoom = samples(
      &[56, -72, -72, 56, -72, -72, 184, -72],
      &[68, -94, -98, 62, -98, -96, 202, -92],
    );
    let (bsize, m, bo) = (BlockSize::BLOCK_16X16, mv(-20, -14), at(4, 6));
    assert_eq!(
      find_affine(&zoom, bsize, m, bo),
      Some([-62645, -114400, 73727, -7756, -3678, 66670])
    );
    assert_eq!(find_projection(&zoom, bsize, m, bo), None);

    let shear = samples(&[120, -40, -24, 120], &[210, -100, -94, 200]);
    let (bsize, m, bo) = (BlockSize::BLOCK_32X32, mv(0, 0), at(2, 2));
    assert_eq!(
      find_affine(&shear, bsize, m, bo),
      Some([0, 0, 73727, -8191, -8191, 73727])
    );
    assert_eq!(find_projection(&shear, bsize, m, bo), None);
  }

  // libaom av1_selectSamples keeps the samples within max(bw, bh) clamped
  // to 16..112 of the block's motion, in order.
  #[test]
  fn selection_matches_libaom() {
    let mut s = samples(
      &[56, -72, -72, 56, -72, -72, 184, -72],
      &[68, -94, 128, 62, -98, -96, 202, -92],
    );
    select_samples(
      &mut s,
      MotionVector { row: -20, col: -14 },
      BlockSize::BLOCK_16X16,
    );
    assert_eq!(&s[..], &samples(&[-72, -72], &[-98, -96])[..]);

    // None within the threshold keeps the first.
    let mut s = samples(&[56, -72, -72, 56], &[400, -72, -72, 400]);
    select_samples(&mut s, MotionVector::default(), BlockSize::BLOCK_8X8);
    assert_eq!(&s[..], &samples(&[56, -72], &[400, -72])[..]);
  }

  // AV1 setupShear: the shear limits and parameter rounding.
  #[test]
  fn shear_validity() {
    let one = 1 << 16;
    assert_eq!(shear_params(&[0, 0, one, 0, 0, one]), Some([0; 4]));
    // The diagonal must be positive.
    assert_eq!(shear_params(&[0, 0, 0, 0, 0, one]), None);
    // alpha rounds to 8192; 4 * 8192 + 7 * 4736 reaches 65536.
    assert_eq!(shear_params(&[0, 0, one + 8191, 4736, 0, one]), None);
    assert_eq!(
      shear_params(&[0, 0, one + 31, 4600, 0, one]),
      Some([0, 4608, 0, 0])
    );
  }

  // Every warp filter phase sums to 128, so a flat source stays flat at
  // any shear the filter accepts.
  #[test]
  fn flat_source_stays_flat() {
    for (depth, value) in [(8usize, 200u16), (10, 700), (12, 4000)] {
      let win: WarpWindow<u16> = [value; WARP_WINDOW_STRIDE * 16];
      for abcd in
        [[0, 0, 0, 0], [8128, -4608, 3200, -64], [-1344, 64, 1920, -192]]
      {
        let mut out = Plane::<u16>::new(8, 8, 0, 0, 0, 0);
        let mx =
          (40000 - 4 * i32::from(abcd[0]) - 7 * i32::from(abcd[1])) & !0x3f;
        let my =
          (9000 - 4 * i32::from(abcd[2]) - 4 * i32::from(abcd[3])) & !0x3f;
        warp_8x8(
          &mut out.as_region_mut(),
          &win,
          &abcd,
          mx,
          my,
          depth,
          CpuFeatureLevel::RUST,
        );
        for r in 0..8 {
          assert!(
            out.as_region()[r][..8].iter().all(|&v| v == value),
            "{depth} {abcd:?}"
          );
        }
      }
    }
  }
}
