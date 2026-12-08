// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Frame-level loop restoration search: Wiener and self-guided filters per
//! restoration unit, the restoration type per plane and the unit size.

use std::collections::HashMap;

use rayon::prelude::*;

use crate::api::internal::InterConfig;
use crate::api::FrameType;
use crate::color::ChromaSampling;
use crate::context::{CDFContext, PlaneSuperBlockOffset, SuperBlockOffset};
use crate::ec::{Writer, WriterCounter};
use crate::encoder::{FrameInvariants, RestorationSearch};
use crate::frame::{AsRegion, Frame, Plane, PlaneConfig, PlaneOffset};
use crate::lrf::*;
use crate::quantize::dc_q;
use crate::tiling::{Area, TileRestorationState};
use crate::util::{clamp, CastFromPrimitive, Pixel};

const WIENER_WIN: usize = 7;
const WIENER_WIN2: usize = WIENER_WIN * WIENER_WIN;
const WIENER_HALFWIN: usize = 3;
const WIENER_WIN_CHROMA: usize = 5;
const WIENER_TAP_SCALE_FACTOR: i64 = 1 << 16;
const WIENER_FILT_STEP: i64 = 128;
const WIENER_FILT_BITS: u32 = 30;
const NUM_WIENER_ITERS: usize = 5;
const WIENER_INIT_FILT: [i32; WIENER_WIN] = [3, -7, 15, 106, 15, -7, 3];
const RESTORATION_BORDER: usize = 3;

// Restoration types in libaom order.
const RT_NONE: usize = 0;
const RT_WIENER: usize = 1;
const RT_SGRPROJ: usize = 2;
const RT_SWITCHABLE: usize = 3;
const RESTORE_SWITCHABLE_TYPES: usize = 3;
const RESTORE_TYPES: usize = 4;

/// Wiener statistics of one window size: the cross-correlation `m`
/// (`win * win` entries) and the autocorrelation `h` (`win^4` entries).
pub(crate) struct WienerStats {
  pub m: [i64; WIENER_WIN2],
  pub h: [i64; WIENER_WIN2 * WIENER_WIN2],
}

impl WienerStats {
  const fn zeroed() -> Self {
    Self { m: [0; WIENER_WIN2], h: [0; WIENER_WIN2 * WIENER_WIN2] }
  }
}

/// A plane widened by `RESTORATION_BORDER` replicated pixels on each side.
pub(crate) struct ExtPlane {
  pub data: Vec<u16>,
  pub stride: usize,
}

impl ExtPlane {
  // libaom: av1_extend_frame
  pub fn new<T: Pixel>(p: &Plane<T>, w: usize, h: usize) -> Self {
    let b = RESTORATION_BORDER;
    let stride = w + 2 * b;
    let mut data = vec![0u16; stride * (h + 2 * b)];
    for y in 0..h + 2 * b {
      let sy = (y as isize - b as isize).clamp(0, h as isize - 1);
      let row = &p.row(sy)[..w];
      let out = &mut data[y * stride..(y + 1) * stride];
      for x in 0..stride {
        let sx = (x as isize - b as isize).clamp(0, w as isize - 1) as usize;
        out[x] = i32::cast_from(row[sx]) as u16;
      }
    }
    Self { data, stride }
  }

  #[inline(always)]
  fn at(&self, x: isize, y: isize) -> i64 {
    let b = RESTORATION_BORDER as isize;
    self.data[((y + b) * self.stride as isize + x + b) as usize] as i64
  }
}

/// Computes the Wiener statistics over the area `[h_start, h_end)` x
/// `[v_start, v_end)` of `dgd` against `src` (row-major, `src_stride`).
// libaom: av1_compute_stats_c, av1_compute_stats_highbd_c
#[cfg(test)]
pub(crate) fn compute_stats(
  win: usize, dgd: &ExtPlane, src: &[u16], src_stride: usize, h_start: usize,
  h_end: usize, v_start: usize, v_end: usize, bit_depth: usize,
  st: &mut WienerStats,
) {
  let win2 = win * win;
  let half = (win >> 1) as isize;
  // libaom: find_average
  let mut sum = 0u64;
  for i in v_start..v_end {
    for j in h_start..h_end {
      sum += dgd.at(j as isize, i as isize) as u64;
    }
  }
  let avg = (sum / ((v_end - v_start) * (h_end - h_start)) as u64) as i64;

  st.m[..win2].fill(0);
  st.h[..win2 * win2].fill(0);
  let mut y = [0i64; WIENER_WIN2];
  for i in v_start..v_end {
    for j in h_start..h_end {
      let x = src[i * src_stride + j] as i64 - avg;
      let mut idx = 0;
      for k in -half..=half {
        for l in -half..=half {
          y[idx] = dgd.at(j as isize + k, i as isize + l) - avg;
          idx += 1;
        }
      }
      for k in 0..win2 {
        st.m[k] += y[k] * x;
        let yk = y[k];
        let row = &mut st.h[k * win2..(k + 1) * win2];
        for l in k..win2 {
          row[l] += yk * y[l];
        }
      }
    }
  }
  let divider = match bit_depth {
    12 => 16,
    10 => 4,
    _ => 1,
  };
  for k in 0..win2 {
    st.m[k] /= divider;
    st.h[k * win2 + k] /= divider;
    for l in k + 1..win2 {
      st.h[k * win2 + l] /= divider;
      st.h[l * win2 + k] = st.h[k * win2 + l];
    }
  }
}

// libaom: wrap_index
#[inline(always)]
const fn wrap_index(i: usize, win: usize) -> usize {
  let halfwin1 = (win >> 1) + 1;
  if i >= halfwin1 {
    win - 1 - i
  } else {
    i
  }
}

// libaom: split_wiener_filter_coefficients
fn split_wiener_filter_coefficients(
  win: usize, w: &[i32; WIENER_WIN],
) -> ([i32; WIENER_WIN], [i32; WIENER_WIN]) {
  let mut w1 = [0; WIENER_WIN];
  let mut w2 = [0; WIENER_WIN];
  for i in 0..win {
    w1[i] = w[i] / WIENER_TAP_SCALE_FACTOR as i32;
    w2[i] = w[i] - w1[i] * WIENER_TAP_SCALE_FACTOR as i32;
  }
  (w1, w2)
}

// libaom: multiply_and_scale
#[inline(always)]
const fn multiply_and_scale(x: i64, w1: i32, w2: i32) -> i64 {
  x.wrapping_mul(w1 as i64)
    .wrapping_add(x.wrapping_mul(w2 as i64) / WIENER_TAP_SCALE_FACTOR)
}

/// Solves `A x = b` for the Wiener taps, scaled by
/// `WIENER_TAP_SCALE_FACTOR`. Returns false when a pivot is zero.
// libaom: linsolve_wiener
pub(crate) fn linsolve_wiener(
  n: usize, a: &mut [i64], stride: usize, b: &mut [i64], x: &mut [i64],
) -> bool {
  for k in 0..n.saturating_sub(1) {
    // Partial pivoting: bring the row with the largest pivot to the top
    for i in (k + 1..n).rev() {
      if a[(i - 1) * stride + k].unsigned_abs()
        < a[i * stride + k].unsigned_abs()
      {
        for j in 0..n {
          a.swap(i * stride + j, (i - 1) * stride + j);
        }
        b.swap(i, i - 1);
      }
    }

    let max_abs_akj =
      (0..n).map(|j| a[k * stride + j].unsigned_abs()).max().unwrap_or(0);
    const SCALE_THRESHOLD: u64 = 1 << 22;

    // Forward elimination (convert A to row-echelon form)
    if max_abs_akj < SCALE_THRESHOLD {
      for i in k..n - 1 {
        if a[k * stride + k] == 0 {
          return false;
        }
        let c = a[(i + 1) * stride + k];
        let cd = a[k * stride + k];
        for j in 0..n {
          let d = a[k * stride + j].wrapping_mul(c) / cd;
          a[(i + 1) * stride + j] = a[(i + 1) * stride + j].wrapping_sub(d);
        }
        b[i + 1] = b[i + 1].wrapping_sub(c.wrapping_mul(b[k]) / cd);
      }
    } else {
      // Use floating-point arithmetic.
      for i in k..n - 1 {
        if a[k * stride + k] == 0 {
          return false;
        }
        let c = a[(i + 1) * stride + k] as f64;
        let cd = a[k * stride + k] as f64;
        for j in 0..n {
          let d = (a[k * stride + j] as f64 * c / cd) as i64;
          a[(i + 1) * stride + j] = a[(i + 1) * stride + j].wrapping_sub(d);
        }
        b[i + 1] = b[i + 1].wrapping_sub((c * b[k] as f64 / cd) as i64);
      }
    }
  }
  // Back-substitution
  for i in (0..n).rev() {
    if a[i * stride + i] == 0 {
      return false;
    }
    let mut c = 0i64;
    for j in i + 1..n {
      c = c.wrapping_add(
        a[i * stride + j].wrapping_mul(x[j]) / WIENER_TAP_SCALE_FACTOR,
      );
    }
    // Store filter taps x in scaled form.
    x[i] = WIENER_TAP_SCALE_FACTOR.wrapping_mul(b[i].wrapping_sub(c))
      / a[i * stride + i];
  }
  true
}

// The normalization enforcement and solve shared by update_a_sep_sym and
// update_b_sep_sym.
fn solve_sep_sym(
  win: usize, mut a_vec: [i64; WIENER_HALFWIN + 1],
  mut b_mat: [i64; (WIENER_HALFWIN + 1) * (WIENER_HALFWIN + 1)],
  out: &mut [i32; WIENER_WIN],
) {
  let halfwin1 = (win >> 1) + 1;
  let last = halfwin1 - 1;
  // Normalization enforcement in the system of equations itself
  for i in 0..last {
    a_vec[i] = a_vec[i].wrapping_sub(
      a_vec[last]
        .wrapping_mul(2)
        .wrapping_add(b_mat[i * halfwin1 + last])
        .wrapping_sub(b_mat[last * halfwin1 + last].wrapping_mul(2)),
    );
  }
  for i in 0..last {
    for j in 0..last {
      let d = b_mat[i * halfwin1 + last]
        .wrapping_add(b_mat[last * halfwin1 + j])
        .wrapping_sub(b_mat[last * halfwin1 + last].wrapping_mul(2));
      b_mat[i * halfwin1 + j] =
        b_mat[i * halfwin1 + j].wrapping_sub(d.wrapping_mul(2));
    }
  }
  let mut s = [0i64; WIENER_WIN];
  if linsolve_wiener(last, &mut b_mat, halfwin1, &mut a_vec, &mut s) {
    s[last] = WIENER_TAP_SCALE_FACTOR;
    for i in halfwin1..win {
      s[i] = s[win - 1 - i];
      s[last] = s[last].wrapping_sub(s[i].wrapping_mul(2));
    }
    for i in 0..win {
      out[i] = s[i].clamp(
        -(1 << (WIENER_FILT_BITS - 1)),
        (1 << (WIENER_FILT_BITS - 1)) - 1,
      ) as i32;
    }
  }
}

#[inline(always)]
const fn h_index(win: usize, r0: usize, r1: usize, c: usize) -> usize {
  // Hc[r0 * win + r1][c] in libaom terms
  r0 * win * win * win + r1 * win + c
}

// libaom: update_a_sep_sym
fn update_a_sep_sym(
  win: usize, st: &WienerStats, a: &mut [i32; WIENER_WIN],
  b: &[i32; WIENER_WIN],
) {
  let win2 = win * win;
  let halfwin1 = (win >> 1) + 1;
  let mut a_vec = [0i64; WIENER_HALFWIN + 1];
  let mut b_mat = [0i64; (WIENER_HALFWIN + 1) * (WIENER_HALFWIN + 1)];
  for i in 0..win {
    for j in 0..win {
      let jj = wrap_index(j, win);
      a_vec[jj] = a_vec[jj].wrapping_add(
        st.m[i * win + j].wrapping_mul(b[i] as i64) / WIENER_TAP_SCALE_FACTOR,
      );
    }
  }
  let (b1, b2) = split_wiener_filter_coefficients(win, b);
  for i in 0..win {
    for j in 0..win {
      for k in 0..win {
        let kk = wrap_index(k, win);
        for l in 0..win {
          let ll = wrap_index(l, win);
          let x = st.h[h_index(win, j, i, k * win2 + l)]
            .wrapping_mul(b[i] as i64)
            / WIENER_TAP_SCALE_FACTOR;
          b_mat[ll * halfwin1 + kk] = b_mat[ll * halfwin1 + kk]
            .wrapping_add(multiply_and_scale(x, b1[j], b2[j]));
        }
      }
    }
  }
  solve_sep_sym(win, a_vec, b_mat, a);
}

// libaom: update_b_sep_sym
fn update_b_sep_sym(
  win: usize, st: &WienerStats, a: &[i32; WIENER_WIN],
  b: &mut [i32; WIENER_WIN],
) {
  let win2 = win * win;
  let halfwin1 = (win >> 1) + 1;
  let mut a_vec = [0i64; WIENER_HALFWIN + 1];
  let mut b_mat = [0i64; (WIENER_HALFWIN + 1) * (WIENER_HALFWIN + 1)];
  for i in 0..win {
    let ii = wrap_index(i, win);
    for j in 0..win {
      a_vec[ii] = a_vec[ii].wrapping_add(
        st.m[i * win + j].wrapping_mul(a[j] as i64) / WIENER_TAP_SCALE_FACTOR,
      );
    }
  }
  let (a1, a2) = split_wiener_filter_coefficients(win, a);
  for i in 0..win {
    let ii = wrap_index(i, win);
    for j in 0..win {
      let jj = wrap_index(j, win);
      for k in 0..win {
        for l in 0..win {
          let x = st.h[h_index(win, i, j, k * win2 + l)]
            .wrapping_mul(a[k] as i64)
            / WIENER_TAP_SCALE_FACTOR;
          b_mat[jj * halfwin1 + ii] = b_mat[jj * halfwin1 + ii]
            .wrapping_add(multiply_and_scale(x, a1[l], a2[l]));
        }
      }
    }
  }
  solve_sep_sym(win, a_vec, b_mat, b);
}

/// Returns the separable vertical and horizontal filters, scaled by
/// `WIENER_TAP_SCALE_FACTOR`.
// libaom: wiener_decompose_sep_sym
pub(crate) fn wiener_decompose_sep_sym(
  win: usize, st: &WienerStats,
) -> ([i32; WIENER_WIN], [i32; WIENER_WIN]) {
  let plane_off = (WIENER_WIN - win) >> 1;
  let mut a = [0i32; WIENER_WIN];
  let mut b = [0i32; WIENER_WIN];
  for i in 0..win {
    let v = (WIENER_TAP_SCALE_FACTOR / WIENER_FILT_STEP) as i32
      * WIENER_INIT_FILT[i + plane_off];
    a[i] = v;
    b[i] = v;
  }
  for _ in 1..NUM_WIENER_ITERS {
    update_a_sep_sym(win, st, &mut a, &b);
    update_b_sep_sym(win, st, &a, &mut b);
  }
  (a, b)
}

/// Solves `A x = b` for the Wiener taps, scaled by
/// `WIENER_TAP_SCALE_FACTOR`, with SAH's integer elimination. Returns false
/// when a pivot is zero.
// SAH: linsolve_wiener
pub(crate) fn sah_linsolve_wiener(
  n: usize, a: &mut [i64], stride: usize, b: &mut [i64], x: &mut [i32],
) -> bool {
  for k in 0..n.saturating_sub(1) {
    // Partial pivoting: bring the row with the largest pivot to the top
    for i in (k + 1..n).rev() {
      if a[(i - 1) * stride + k].unsigned_abs()
        < a[i * stride + k].unsigned_abs()
      {
        for j in 0..n {
          a.swap(i * stride + j, (i - 1) * stride + j);
        }
        b.swap(i, i - 1);
      }
    }
    // Forward elimination (convert A to row-echelon form)
    for i in k..n - 1 {
      if a[k * stride + k] == 0 {
        return false;
      }
      let c = a[(i + 1) * stride + k];
      let cd = a[k * stride + k];
      for j in 0..n {
        let d = (c / 256).wrapping_mul(a[k * stride + j]) / cd * 256;
        a[(i + 1) * stride + j] = a[(i + 1) * stride + j].wrapping_sub(d);
      }
      b[i + 1] = b[i + 1].wrapping_sub(c.wrapping_mul(b[k]) / cd);
    }
  }
  // Back-substitution
  for i in (0..n).rev() {
    if a[i * stride + i] == 0 {
      return false;
    }
    let mut c = 0i64;
    for j in i + 1..n {
      c = c.wrapping_add(
        a[i * stride + j].wrapping_mul(x[j] as i64) / WIENER_TAP_SCALE_FACTOR,
      );
    }
    // Store filter taps x in scaled form.
    x[i] = (WIENER_TAP_SCALE_FACTOR.wrapping_mul(b[i].wrapping_sub(c))
      / a[i * stride + i]) as i32;
  }
  true
}

// The normalization enforcement and solve shared by SAH's update_a_sep_sym
// and update_b_sep_sym.
fn sah_solve_sep_sym(
  win: usize, mut a_vec: [i64; WIENER_HALFWIN + 1],
  mut b_mat: [i64; (WIENER_HALFWIN + 1) * (WIENER_HALFWIN + 1)],
  out: &mut [i32; WIENER_WIN],
) {
  let halfwin1 = (win >> 1) + 1;
  let last = halfwin1 - 1;
  // Normalization enforcement in the system of equations itself
  let a_halfwin_1 = a_vec[last];
  for i in 0..last {
    a_vec[i] = a_vec[i].wrapping_sub(
      a_halfwin_1
        .wrapping_mul(2)
        .wrapping_add(b_mat[i * halfwin1 + last])
        .wrapping_sub(b_mat[last * halfwin1 + last].wrapping_mul(2)),
    );
  }
  for i in 0..last {
    for j in 0..last {
      let d = b_mat[i * halfwin1 + last]
        .wrapping_add(b_mat[last * halfwin1 + j])
        .wrapping_sub(b_mat[last * halfwin1 + last].wrapping_mul(2));
      b_mat[i * halfwin1 + j] =
        b_mat[i * halfwin1 + j].wrapping_sub(d.wrapping_mul(2));
    }
  }
  let mut s = [0i32; WIENER_WIN];
  if sah_linsolve_wiener(last, &mut b_mat, halfwin1, &mut a_vec, &mut s) {
    s[last] = WIENER_TAP_SCALE_FACTOR as i32;
    for i in halfwin1..win {
      s[i] = s[win - 1 - i];
      s[last] = s[last].wrapping_sub(s[i].wrapping_mul(2));
    }
    out[..win].copy_from_slice(&s[..win]);
  }
}

// SAH: update_a_sep_sym
fn sah_update_a_sep_sym(
  win: usize, st: &WienerStats, a: &mut [i32; WIENER_WIN],
  b: &[i32; WIENER_WIN],
) {
  let win2 = win * win;
  let halfwin1 = (win >> 1) + 1;
  let mut a_vec = [0i64; WIENER_HALFWIN + 1];
  let mut b_mat = [0i64; (WIENER_HALFWIN + 1) * (WIENER_HALFWIN + 1)];
  for i in 0..win {
    for j in 0..win {
      let jj = wrap_index(j, win);
      a_vec[jj] = a_vec[jj].wrapping_add(
        st.m[i * win + j].wrapping_mul(b[i] as i64) / WIENER_TAP_SCALE_FACTOR,
      );
    }
  }
  for i in 0..win {
    for j in 0..win {
      for k in 0..win {
        let kk = wrap_index(k, win);
        for l in 0..win {
          let ll = wrap_index(l, win);
          let x = st.h[h_index(win, j, i, k * win2 + l)]
            .wrapping_mul(b[i] as i64)
            / WIENER_TAP_SCALE_FACTOR;
          let x = x.wrapping_mul(b[j] as i64) / WIENER_TAP_SCALE_FACTOR;
          b_mat[ll * halfwin1 + kk] =
            b_mat[ll * halfwin1 + kk].wrapping_add(x);
        }
      }
    }
  }
  sah_solve_sep_sym(win, a_vec, b_mat, a);
}

// SAH: update_b_sep_sym
fn sah_update_b_sep_sym(
  win: usize, st: &WienerStats, a: &[i32; WIENER_WIN],
  b: &mut [i32; WIENER_WIN],
) {
  let win2 = win * win;
  let halfwin1 = (win >> 1) + 1;
  let mut a_vec = [0i64; WIENER_HALFWIN + 1];
  let mut b_mat = [0i64; (WIENER_HALFWIN + 1) * (WIENER_HALFWIN + 1)];
  for i in 0..win {
    let ii = wrap_index(i, win);
    for j in 0..win {
      a_vec[ii] = a_vec[ii].wrapping_add(
        st.m[i * win + j].wrapping_mul(a[j] as i64) / WIENER_TAP_SCALE_FACTOR,
      );
    }
  }
  for i in 0..win {
    let ii = wrap_index(i, win);
    for j in 0..win {
      let jj = wrap_index(j, win);
      for k in 0..win {
        for l in 0..win {
          let x = st.h[h_index(win, i, j, k * win2 + l)]
            .wrapping_mul(a[k] as i64)
            / WIENER_TAP_SCALE_FACTOR;
          let x = x.wrapping_mul(a[l] as i64) / WIENER_TAP_SCALE_FACTOR;
          b_mat[jj * halfwin1 + ii] =
            b_mat[jj * halfwin1 + ii].wrapping_add(x);
        }
      }
    }
  }
  sah_solve_sep_sym(win, a_vec, b_mat, b);
}

/// Returns the separable vertical and horizontal filters, scaled by
/// `WIENER_TAP_SCALE_FACTOR`, with SAH's solver.
// SAH: wiener_decompose_sep_sym
pub(crate) fn sah_wiener_decompose_sep_sym(
  win: usize, st: &WienerStats,
) -> ([i32; WIENER_WIN], [i32; WIENER_WIN]) {
  let plane_off = (WIENER_WIN - win) >> 1;
  let mut a = [0i32; WIENER_WIN];
  let mut b = [0i32; WIENER_WIN];
  for i in 0..win {
    let v = (WIENER_TAP_SCALE_FACTOR / WIENER_FILT_STEP) as i32
      * WIENER_INIT_FILT[i + plane_off];
    a[i] = v;
    b[i] = v;
  }
  for _ in 1..NUM_WIENER_ITERS {
    sah_update_a_sep_sym(win, st, &mut a, &b);
    sah_update_b_sep_sym(win, st, &a, &mut b);
  }
  (a, b)
}

/// Returns the first three taps of the symmetric filter.
// libaom: finalize_sym_filter
pub(crate) fn finalize_sym_filter(
  win: usize, f: &[i32; WIENER_WIN],
) -> [i8; 3] {
  let mut fi = [0i64; WIENER_HALFWIN];
  for i in 0..(win >> 1) {
    let dividend = f[i] as i64 * WIENER_FILT_STEP;
    let divisor = WIENER_TAP_SCALE_FACTOR;
    // Perform this division with proper rounding rather than truncation
    fi[i] = if dividend < 0 {
      (dividend - divisor / 2) / divisor
    } else {
      (dividend + divisor / 2) / divisor
    } as i16 as i64;
  }
  let clip = |v: i64, i: usize| {
    v.clamp(WIENER_TAPS_MIN[i] as i64, WIENER_TAPS_MAX[i] as i64) as i8
  };
  if win == WIENER_WIN {
    [clip(fi[0], 0), clip(fi[1], 1), clip(fi[2], 2)]
  } else {
    [0, clip(fi[0], 1), clip(fi[1], 2)]
  }
}

/// Returns the reduction of `x'Hx - 2x'M` the filter achieves against the
/// identity filter; positive means the filter is worse.
// libaom: compute_score
pub(crate) fn compute_score(
  win: usize, st: &WienerStats, coeffs: [[i8; 3]; 2],
) -> i64 {
  let plane_off = (WIENER_WIN - win) >> 1;
  let win2 = win * win;
  let mut a = [0i32; WIENER_WIN];
  let mut b = [0i32; WIENER_WIN];
  a[WIENER_HALFWIN] = WIENER_FILT_STEP as i32;
  b[WIENER_HALFWIN] = WIENER_FILT_STEP as i32;
  for i in 0..WIENER_HALFWIN {
    a[i] = coeffs[0][i] as i32;
    a[WIENER_WIN - i - 1] = a[i];
    b[i] = coeffs[1][i] as i32;
    b[WIENER_WIN - i - 1] = b[i];
    a[WIENER_HALFWIN] -= 2 * a[i];
    b[WIENER_HALFWIN] -= 2 * b[i];
  }
  let mut ab = [0i64; WIENER_WIN2];
  for k in 0..win {
    for l in 0..win {
      ab[k * win + l] = (a[l + plane_off] * b[k + plane_off]) as i64;
    }
  }
  let mut p = 0i64;
  let mut q = 0i64;
  for k in 0..win2 {
    p = p.wrapping_add(
      ab[k].wrapping_mul(st.m[k]) / WIENER_FILT_STEP / WIENER_FILT_STEP,
    );
    for l in 0..win2 {
      q = q.wrapping_add(
        ab[k].wrapping_mul(st.h[k * win2 + l]).wrapping_mul(ab[l])
          / WIENER_FILT_STEP
          / WIENER_FILT_STEP
          / WIENER_FILT_STEP
          / WIENER_FILT_STEP,
      );
    }
  }
  let score = q.wrapping_sub(p.wrapping_mul(2));
  let ip = st.m[win2 >> 1];
  let iq = st.h[(win2 >> 1) * win2 + (win2 >> 1)];
  let iscore = iq.wrapping_sub(ip.wrapping_mul(2));
  score.wrapping_sub(iscore)
}

/// Coefficient bits of a Wiener unit in 1/8 bit, coded against `r`.
// libaom: count_wiener_bits
pub(crate) fn count_wiener_bits(
  win: usize, coeffs: [[i8; 3]; 2], r: [[i8; 3]; 2],
) -> u32 {
  let w = WriterCounter::new();
  let first = if win == WIENER_WIN { 0 } else { 1 };
  let mut bits = 0;
  for pass in 0..2 {
    for i in first..3 {
      bits += w.count_signed_subexp_with_ref(
        coeffs[pass][i] as i32,
        WIENER_TAPS_MIN[i] as i32,
        WIENER_TAPS_MAX[i] as i32 + 1,
        WIENER_TAPS_K[i] as u8,
        r[pass][i] as i32,
      );
    }
  }
  bits
}

/// Parameter bits of a self-guided unit in 1/8 bit, coded against `r`.
// libaom: count_sgrproj_bits
pub(crate) fn count_sgrproj_bits(set: u8, xqd: [i8; 2], r: [i8; 2]) -> u32 {
  let w = WriterCounter::new();
  let mut bits = (SGRPROJ_PARAMS_BITS as u32) << 3;
  for i in 0..2 {
    if SGRPROJ_PARAMS_S[set as usize][i] > 0 {
      bits += w.count_signed_subexp_with_ref(
        xqd[i] as i32,
        SGRPROJ_XQD_MIN[i] as i32,
        SGRPROJ_XQD_MAX[i] as i32 + 1,
        SGRPROJ_PRJ_SUBEXP_K,
        r[i] as i32,
      );
    }
  }
  bits
}

// The reference a coded self-guided unit leaves behind, as the bitstream
// defines it.
const fn sgrproj_ref_after(set: u8, xqd: [i8; 2]) -> [i8; 2] {
  let s = SGRPROJ_PARAMS_S[set as usize];
  [
    if s[0] > 0 { xqd[0] } else { 0 },
    if s[1] > 0 { xqd[1] } else { SGRPROJ_XQD_MAX[1] },
  ]
}

// SAH: av1_prob_cost
const AV1_PROB_COST: [u16; 128] = [
  512, 506, 501, 495, 489, 484, 478, 473, 467, 462, 456, 451, 446, 441, 435,
  430, 425, 420, 415, 410, 405, 400, 395, 390, 385, 380, 375, 371, 366, 361,
  356, 352, 347, 343, 338, 333, 329, 324, 320, 316, 311, 307, 302, 298, 294,
  289, 285, 281, 277, 273, 268, 264, 260, 256, 252, 248, 244, 240, 236, 232,
  228, 224, 220, 216, 212, 209, 205, 201, 197, 194, 190, 186, 182, 179, 175,
  171, 168, 164, 161, 157, 153, 150, 146, 143, 139, 136, 132, 129, 125, 122,
  119, 115, 112, 109, 105, 102, 99, 95, 92, 89, 86, 82, 79, 76, 73, 70, 66,
  63, 60, 57, 54, 51, 48, 45, 42, 38, 35, 32, 29, 26, 23, 20, 18, 15, 12, 9,
  6, 3,
];
const AV1_PROB_COST_SHIFT: u32 = 9;
const EC_MIN_PROB: u32 = 4;

/// The cost of a symbol of probability `p15 / 32768` in 1/512 bit.
// SAH: av1_cost_symbol
fn av1_cost_symbol(p15: u32) -> u64 {
  let p15 = p15.clamp(1, 32767);
  let shift = 15 - 1 - (31 - p15.leading_zeros());
  // SAH: get_prob
  let num = (p15 << shift) as u64;
  let prob = ((num * 256 + (32768 >> 1)) / 32768).clamp(1, 255) as usize;
  AV1_PROB_COST[prob - 128] as u64 + ((shift as u64) << AV1_PROB_COST_SHIFT)
}

/// The symbol costs of a CDF in 1/512 bit.
// SAH: svt_aom_get_syntax_rate_from_cdf
fn syntax_rates<const N: usize>(cdf: &[u16; N]) -> [u64; N] {
  let mut costs = [0; N];
  let mut prev = 0u32;
  for (i, cost) in costs.iter_mut().enumerate() {
    // rav1e keeps 32768 minus the cumulative probability; the last entry is
    // the adaptation counter
    let cum = if i + 1 < N { 32768 - cdf[i] as u32 } else { 32768 };
    let p15 = (cum - prev).max(EC_MIN_PROB);
    prev = cum;
    *cost = av1_cost_symbol(p15);
    // Stop once we reach the end of the CDF
    if cum == 32768 {
      break;
    }
  }
  costs
}

/// The full-search lambda SAH gives the frame.
// SAH: svt_aom_compute_rd_mult, svt_aom_lambda_assign
fn sah_rdmult<T: Pixel>(fi: &FrameInvariants<T>) -> u64 {
  use crate::motion_stats::{ARF_UPDATE as ARF, KF_UPDATE as KF};
  let bd = fi.sequence.bit_depth;
  // SAH: set_frame_update_type (SvtAv1FrameUpdateType shares libaom's
  // order); the classification picture_rd_mult uses.
  let update_type = crate::motion_stats::update_type(fi);
  // SAH: svt_aom_compute_rd_mult_based_on_qindex
  let q = dc_q(fi.base_q_idx, 0, bd).get() as i64;
  let mult = match update_type {
    KF => 3.3 + 0.0015 * q as f64,
    ARF => 3.25 + 0.0015 * q as f64,
    _ => 3.2 + 0.0015 * q as f64,
  };
  let mut rdmult = (mult * q as f64 * q as f64) as i64;
  rdmult = match bd {
    10 => (rdmult + 8) >> 4,
    12 => (rdmult + 128) >> 8,
    _ => rdmult,
  };
  rdmult = rdmult.clamp(1, i32::MAX as i64);
  // SAH: update_lambda (rd_frame_type_factor)
  const RD_FRAME_TYPE_FACTOR: [[i64; 7]; 2] =
    [[150, 180, 150, 150, 180, 180, 150], [128, 144, 128, 128, 144, 144, 128]];
  rdmult =
    (rdmult * RD_FRAME_TYPE_FACTOR[usize::from(bd != 8)][update_type]) >> 7;
  // SAH: svt_aom_lambda_assign (multiply_lambda)
  if bd == 10 {
    rdmult *= 16;
  }
  rdmult as u64
}

/// Restoration symbol costs and the rate-distortion cost of one plane, in
/// the rate units of the shape: 1/8 bit for `aom`, 1/512 bit for `sah`.
struct Rd {
  sah: bool,
  lambda: f64,
  dist_scale: f64,
  rdmult: f64,
  wiener: [u64; 2],
  sgrproj: [u64; 2],
  switchable: [u64; 3],
}

impl Rd {
  // libaom: av1_fill_lr_rates
  // SAH: svt_aom_estimate_syntax_rate
  fn new<T: Pixel>(
    fi: &FrameInvariants<T>, pli: usize, cdf: &CDFContext, shape: &Shape,
  ) -> Self {
    if shape.sah {
      return Self {
        sah: true,
        lambda: 0.,
        dist_scale: 0.,
        rdmult: sah_rdmult(fi) as f64,
        wiener: syntax_rates(&cdf.lrf_wiener_cdf),
        sgrproj: syntax_rates(&cdf.lrf_sgrproj_cdf),
        switchable: syntax_rates(&cdf.lrf_switchable_cdf),
      };
    }
    let w = WriterCounter::new();
    let r = |s: u32, c: &[u16]| w.symbol_bits(s, c) as u64;
    Self {
      sah: false,
      lambda: fi.lambda,
      dist_scale: f64::from(fi.dist_scale[pli]),
      rdmult: 0.,
      wiener: [r(0, &cdf.lrf_wiener_cdf), r(1, &cdf.lrf_wiener_cdf)],
      sgrproj: [r(0, &cdf.lrf_sgrproj_cdf), r(1, &cdf.lrf_sgrproj_cdf)],
      switchable: [
        r(0, &cdf.lrf_switchable_cdf),
        r(1, &cdf.lrf_switchable_cdf),
        r(2, &cdf.lrf_switchable_cdf),
      ],
    }
  }

  /// Coefficient bits counted in 1/8 bit, in the rate units.
  const fn coeff(&self, bits_q3: u32) -> u64 {
    if self.sah {
      ((bits_q3 >> 3) as u64) << AV1_PROB_COST_SHIFT
    } else {
      bits_q3 as u64
    }
  }

  // SAH: RDCOST_DBL
  fn cost(&self, bits: u64, sse: u64) -> f64 {
    if self.sah {
      (bits >> 4) as f64 * self.rdmult / f64::from(1 << AV1_PROB_COST_SHIFT)
        + sse as f64 * f64::from(1 << 7)
    } else {
      self.lambda.mul_add(bits as f64 / 8.0, sse as f64 * self.dist_scale)
    }
  }
}

/// The pixels a restoration unit covers and the stripes that filter it.
struct UnitGeom {
  x: usize,
  w: usize,
  v_start: usize,
  v_end: usize,
  // (stripe start row, stripe height) as `RestorationState::lrf_filter_frame`
  // filters them
  stripes: Vec<(isize, usize)>,
}

/// The stripes of a plane as `RestorationState::lrf_filter_frame` filters
/// them: (start row, height).
fn plane_stripes<T: Pixel>(
  fi: &FrameInvariants<T>, ydec: usize, crop_h: usize,
) -> Vec<(isize, usize)> {
  let stripe_n = (fi.height + 7) / 64 + 1;
  (0..stripe_n)
    .map(|si| {
      if si == 0 {
        (0, (64 - 8) >> ydec)
      } else {
        let start = (si * 64 - 8) >> ydec;
        (start as isize, (64 >> ydec).min(crop_h - start))
      }
    })
    .collect()
}

fn unit_geometry<T: Pixel>(
  fi: &FrameInvariants<T>, cfg: &RestorationPlaneConfig, ydec: usize,
  crop_w: usize, crop_h: usize,
) -> Vec<UnitGeom> {
  let mut row_stripes: Vec<Vec<(isize, usize)>> = vec![Vec::new(); cfg.rows];
  for (si, &stripe) in plane_stripes(fi, ydec, crop_h).iter().enumerate() {
    let ruy = (si * cfg.stripe_height / cfg.unit_size).min(cfg.rows - 1);
    row_stripes[ruy].push(stripe);
  }
  let mut units = Vec::with_capacity(cfg.rows * cfg.cols);
  for stripes in &row_stripes {
    let v_start = stripes[0].0 as usize;
    let &(last_start, last_size) = stripes.last().unwrap();
    let v_end = (last_start as usize + last_size).min(crop_h);
    for rux in 0..cfg.cols {
      let x = rux * cfg.unit_size;
      let w = if rux == cfg.cols - 1 { crop_w - x } else { cfg.unit_size };
      units.push(UnitGeom { x, w, v_start, v_end, stripes: stripes.clone() });
    }
  }
  units
}

const MOMENT_WIN2: usize = WIENER_WIN_CHROMA * WIENER_WIN_CHROMA;
// The width of a moment block; every unit edge falls on one.
const MOMENT_CHUNK: usize = 32;

/// The raw window moments of one block of a plane for the 5-tap Wiener
/// window: the sums of `y_k * y_l` (`l >= k`), `y_k * x`, `y_k` and `x`,
/// with `y` the degraded window and `x` the source pixel.
#[derive(Clone)]
struct BlockMoments {
  yy: [i64; MOMENT_WIN2 * MOMENT_WIN2],
  yx: [i64; MOMENT_WIN2],
  y: [i64; MOMENT_WIN2],
  x: i64,
  n: i64,
}

impl BlockMoments {
  fn compute(
    dgd: &ExtPlane, src: &[u16], src_stride: usize, h_start: usize,
    h_end: usize, v_start: usize, v_end: usize,
  ) -> Self {
    let half = (WIENER_WIN_CHROMA >> 1) as isize;
    let mut bm = Self {
      yy: [0; MOMENT_WIN2 * MOMENT_WIN2],
      yx: [0; MOMENT_WIN2],
      y: [0; MOMENT_WIN2],
      x: 0,
      n: ((h_end - h_start) * (v_end - v_start)) as i64,
    };
    let mut y = [0i64; MOMENT_WIN2];
    for i in v_start..v_end {
      for j in h_start..h_end {
        let x = src[i * src_stride + j] as i64;
        bm.x += x;
        let mut idx = 0;
        for k in -half..=half {
          for l in -half..=half {
            y[idx] = dgd.at(j as isize + k, i as isize + l);
            idx += 1;
          }
        }
        for k in 0..MOMENT_WIN2 {
          let yk = y[k];
          bm.yx[k] += yk * x;
          bm.y[k] += yk;
          let row = &mut bm.yy[k * MOMENT_WIN2..(k + 1) * MOMENT_WIN2];
          for l in k..MOMENT_WIN2 {
            row[l] += yk * y[l];
          }
        }
      }
    }
    bm
  }

  fn add(&mut self, o: &Self) {
    for k in 0..MOMENT_WIN2 {
      self.yx[k] += o.yx[k];
      self.y[k] += o.y[k];
      let row = &mut self.yy[k * MOMENT_WIN2..(k + 1) * MOMENT_WIN2];
      let orow = &o.yy[k * MOMENT_WIN2..(k + 1) * MOMENT_WIN2];
      for l in k..MOMENT_WIN2 {
        row[l] += orow[l];
      }
    }
    self.x += o.x;
    self.n += o.n;
  }

  /// The Wiener statistics `compute_stats` gives for the area these
  /// moments cover.
  // libaom: av1_compute_stats_c, av1_compute_stats_highbd_c
  fn stats(&self, bit_depth: usize, st: &mut WienerStats) {
    const W2: usize = MOMENT_WIN2;
    // libaom: find_average (the window centre is the degraded pixel)
    let a = (self.y[W2 >> 1] as u64 / self.n as u64) as i64;
    let n = self.n;
    let naa = n * a * a;
    let divider = match bit_depth {
      12 => 16,
      10 => 4,
      _ => 1,
    };
    let ax = a * self.x;
    for k in 0..W2 {
      st.m[k] = (self.yx[k] - a * self.y[k] - ax + naa) / divider;
      for l in k..W2 {
        let h = self.yy[k * W2 + l] - a * self.y[k] - a * self.y[l] + naa;
        st.h[k * W2 + l] = h / divider;
        st.h[l * W2 + k] = st.h[k * W2 + l];
      }
    }
  }
}

/// The window moments of a plane in blocks of one stripe by
/// `MOMENT_CHUNK` columns.
struct PlaneMoments {
  // the first row of each block row, and the end of the last
  row_starts: Vec<usize>,
  cols: usize,
  blocks: Vec<BlockMoments>,
}

impl PlaneMoments {
  fn new<T: Pixel>(
    fi: &FrameInvariants<T>, dgd: &ExtPlane, src: &[u16], ydec: usize,
    crop_w: usize, crop_h: usize,
  ) -> Self {
    let mut row_starts: Vec<usize> = plane_stripes(fi, ydec, crop_h)
      .iter()
      .map(|&(start, _)| start as usize)
      .filter(|&start| start < crop_h)
      .collect();
    row_starts.push(crop_h);
    let cols = (crop_w + MOMENT_CHUNK - 1) / MOMENT_CHUNK;
    let blocks = (0..(row_starts.len() - 1) * cols)
      .into_par_iter()
      .map(|b| {
        let (r, c) = (b / cols, b % cols);
        let x = c * MOMENT_CHUNK;
        BlockMoments::compute(
          dgd,
          src,
          crop_w,
          x,
          (x + MOMENT_CHUNK).min(crop_w),
          row_starts[r],
          row_starts[r + 1],
        )
      })
      .collect();
    Self { row_starts, cols, blocks }
  }

  /// The Wiener statistics of a unit, from the blocks it covers.
  fn unit_stats(&self, g: &UnitGeom, bit_depth: usize, st: &mut WienerStats) {
    let r0 = self.row_starts.binary_search(&g.v_start).unwrap();
    let r1 = self.row_starts.binary_search(&g.v_end).unwrap();
    let c0 = g.x / MOMENT_CHUNK;
    let c1 = (g.x + g.w + MOMENT_CHUNK - 1) / MOMENT_CHUNK;
    debug_assert_eq!(g.x % MOMENT_CHUNK, 0);
    let mut sum = self.blocks[r0 * self.cols + c0].clone();
    for r in r0..r1 {
      for c in c0..c1 {
        if r != r0 || c != c0 {
          sum.add(&self.blocks[r * self.cols + c]);
        }
      }
    }
    sum.stats(bit_depth, st);
  }
}

/// The per-unit filter candidates of one plane.
#[derive(Clone, Copy, Debug)]
struct UnitCand {
  // squared error of no filter, the Wiener and the self-guided candidate;
  // u64::MAX marks a Wiener filter the search rejected
  sse: [u64; RESTORE_SWITCHABLE_TYPES],
  wiener: [[i8; 3]; 2],
  sgr_set: u8,
  sgr_xqd: [i8; 2],
}

/// Read-only inputs shared by every unit of a plane.
struct PlaneInputs<'a, T: Pixel> {
  fi: &'a FrameInvariants<T>,
  pli: usize,
  crop_w: usize,
  crop_h: usize,
  src: &'a Plane<T>,
  cdef: &'a Plane<T>,
  deblocked: &'a Plane<T>,
  moments: &'a PlaneMoments,
}

/// Per-thread scratch buffers.
struct Scratch<T: Pixel> {
  out: Plane<T>,
  integral: Vec<IntegralImageBuffer>,
  f_r1: Vec<u32>,
  f_r2: Vec<u32>,
  best_r1: Vec<u32>,
  best_r2: Vec<u32>,
  px_u: Vec<i32>,
  px_src: Vec<i32>,
  stats: Box<WienerStats>,
  lr: LrScratch<T>,
}

const UNIT_ROWS_MAX: usize = 448;

impl<T: Pixel> Scratch<T> {
  fn new(crop_w: usize) -> Self {
    Self {
      out: Plane::new(crop_w, UNIT_ROWS_MAX, 0, 0, 0, 0),
      integral: Vec::new(),
      f_r1: Vec::new(),
      f_r2: Vec::new(),
      best_r1: Vec::new(),
      best_r2: Vec::new(),
      px_u: Vec::new(),
      px_src: Vec::new(),
      stats: Box::new(WienerStats::zeroed()),
      lr: LrScratch::default(),
    }
  }
}

fn sse_plane_rect<T: Pixel>(
  a: &Plane<T>, a_y0: usize, b: &Plane<T>, g: &UnitGeom,
) -> u64 {
  let mut sse = 0u64;
  for y in g.v_start..g.v_end {
    let ra = &a.row((y - a_y0) as isize)[g.x..g.x + g.w];
    let rb = &b.row(y as isize)[g.x..g.x + g.w];
    for (&pa, &pb) in ra.iter().zip(rb) {
      let d = i32::cast_from(pa) - i32::cast_from(pb);
      sse += (d * d) as u64;
    }
  }
  sse
}

// libaom: try_restoration_unit (Wiener)
fn try_wiener<T: Pixel>(
  pi: &PlaneInputs<'_, T>, g: &UnitGeom, coeffs: [[i8; 3]; 2],
  out: &mut Plane<T>, lr: &mut LrScratch<T>,
) -> u64 {
  for &(start, size) in &g.stripes {
    // The stripe as `RestorationState::lrf_filter_frame` filters it.
    let rows = size.min(pi.crop_h - start as usize);
    let unit = LrUnit {
      x: g.x,
      y: start as usize,
      w: g.w,
      h: rows,
      crop_w: pi.crop_w,
      crop_h: pi.crop_h,
    };
    if wiener_unit_kernels(pi.fi, &unit) {
      wiener_unit_filter(
        coeffs,
        pi.fi,
        pi.cdef,
        pi.deblocked,
        &unit,
        lr,
        &mut out.region_mut(Area::Rect {
          x: g.x as isize,
          y: start - g.v_start as isize,
          width: g.w,
          height: rows,
        }),
      );
      continue;
    }
    wiener_stripe_filter(
      coeffs,
      pi.fi,
      pi.crop_w,
      pi.crop_h,
      g.w,
      size,
      g.x,
      start,
      pi.cdef,
      pi.deblocked,
      out,
      g.v_start as isize,
    );
  }
  sse_plane_rect(out, g.v_start, pi.src, g)
}

// libaom: finer_search_wiener
fn finer_search_wiener<T: Pixel>(
  pi: &PlaneInputs<'_, T>, g: &UnitGeom, coeffs: &mut [[i8; 3]; 2],
  win: usize, out: &mut Plane<T>, lr: &mut LrScratch<T>,
) -> u64 {
  let plane_off = (WIENER_WIN - win) >> 1;
  let mut err = try_wiener(pi, g, *coeffs, out, lr);
  let start_step = 4;
  let mut s = start_step;
  while s >= 1 {
    // hfilter, then vfilter
    for pass in [1, 0] {
      for p in plane_off..WIENER_HALFWIN {
        let mut skip = false;
        loop {
          if coeffs[pass][p] as i32 - s >= WIENER_TAPS_MIN[p] as i32 {
            coeffs[pass][p] -= s as i8;
            let err2 = try_wiener(pi, g, *coeffs, out, lr);
            if err2 > err {
              coeffs[pass][p] += s as i8;
            } else {
              err = err2;
              skip = true;
              // At the highest step size continue moving in the same direction
              if s == start_step {
                continue;
              }
            }
          }
          break;
        }
        if skip {
          break;
        }
        loop {
          if coeffs[pass][p] as i32 + s <= WIENER_TAPS_MAX[p] as i32 {
            coeffs[pass][p] += s as i8;
            let err2 = try_wiener(pi, g, *coeffs, out, lr);
            if err2 > err {
              coeffs[pass][p] -= s as i8;
            } else {
              err = err2;
              // At the highest step size continue moving in the same direction
              if s == start_step {
                continue;
              }
            }
          }
          break;
        }
      }
    }
    s >>= 1;
  }
  err
}

// libaom: search_wiener (the filter estimate; the decision is in
// `restoration_search`)
// SAH: search_wiener_seg, finer_tile_search_wiener_seg
fn wiener_candidate<T: Pixel>(
  pi: &PlaneInputs<'_, T>, g: &UnitGeom, sc: &mut Scratch<T>, shape: &Shape,
) -> Option<([[i8; 3]; 2], u64)> {
  // libaom good quality: reduce_wiener_window_size
  // SAH: filter_tap_lvl 2
  let win = WIENER_WIN_CHROMA;
  pi.moments.unit_stats(g, pi.fi.sequence.bit_depth, &mut sc.stats);
  let (vf, hf) = if shape.sah {
    sah_wiener_decompose_sep_sym(win, &sc.stats)
  } else {
    wiener_decompose_sep_sym(win, &sc.stats)
  };
  let mut coeffs =
    [finalize_sym_filter(win, &vf), finalize_sym_filter(win, &hf)];
  if compute_score(win, &sc.stats, coeffs) > 0 {
    return None;
  }
  let sse = if shape.sah {
    // SAH: use_refinement 0
    try_wiener(pi, g, coeffs, &mut sc.out, &mut sc.lr)
  } else {
    finer_search_wiener(pi, g, &mut coeffs, win, &mut sc.out, &mut sc.lr)
  };
  Some((coeffs, sse))
}

/// The search controls of a restoration search shape.
#[derive(Clone, Copy, Debug)]
struct Shape {
  sah: bool,
  // SAH: wn_filter_ctrls.enabled
  wiener: bool,
  // self-guided sets searched, per luma and chroma
  sgr_sets: [&'static [u8]; 2],
  // whether the projection is refined, per luma and chroma
  sgr_refine: [bool; 2],
}

const ALL_SGR_SETS: [u8; 16] =
  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
// SAH: svt_aom_set_sg_filter_ctrls (level 3: start_ep 0, end_ep 16, ep_inc 8
// for luma; start_ep 4, end_ep 5 for chroma)
const SAH_SGR_SETS_LUMA: [u8; 2] = [0, 8];
const SAH_SGR_SETS_CHROMA: [u8; 1] = [4];

/// Whether the frame sits on the top level of the reordering pyramid.
// SAH: is_highest_layer
fn is_last_layer<T: Pixel>(fi: &FrameInvariants<T>) -> bool {
  let depth = InterConfig::new(&fi.config).pyramid_depth;
  fi.frame_type != FrameType::KEY && depth > 0 && fi.pyramid_level == depth
}

impl Shape {
  fn new<T: Pixel>(fi: &FrameInvariants<T>) -> Self {
    match fi.config.restoration_search {
      Some(RestorationSearch::Sah) => Self {
        sah: true,
        // SAH: svt_aom_get_wn_filter_level_default, svt_aom_set_wn_filter_ctrls
        // (level 4 below the top layer, 0 on it)
        wiener: !is_last_layer(fi),
        sgr_sets: [&SAH_SGR_SETS_LUMA, &SAH_SGR_SETS_CHROMA],
        sgr_refine: [true, false],
      },
      _ => Self {
        sah: false,
        wiener: true,
        sgr_sets: [&ALL_SGR_SETS, &ALL_SGR_SETS],
        sgr_refine: [true, true],
      },
    }
  }
}

// libaom: av1_decode_xq
const fn decode_xq(set: u8, xqd: [i32; 2]) -> [i32; 2] {
  let s = SGRPROJ_PARAMS_S[set as usize];
  let one = 1 << SGRPROJ_PRJ_BITS;
  if s[0] == 0 {
    [0, one - xqd[1]]
  } else if s[1] == 0 {
    [xqd[0], 0]
  } else {
    [xqd[0], one - xqd[0] - xqd[1]]
  }
}

// libaom: encode_xq
fn encode_xq(set: u8, xq: [i32; 2]) -> [i32; 2] {
  let s = SGRPROJ_PARAMS_S[set as usize];
  let one = 1 << SGRPROJ_PRJ_BITS;
  let (min0, max0) = (SGRPROJ_XQD_MIN[0] as i32, SGRPROJ_XQD_MAX[0] as i32);
  let (min1, max1) = (SGRPROJ_XQD_MIN[1] as i32, SGRPROJ_XQD_MAX[1] as i32);
  if s[0] == 0 {
    [0, (one - xq[1]).clamp(min1, max1)]
  } else if s[1] == 0 {
    let x0 = xq[0].clamp(min0, max0);
    [x0, (one - x0).clamp(min1, max1)]
  } else {
    let x0 = xq[0].clamp(min0, max0);
    [x0, (one - x0 - xq[1]).clamp(min1, max1)]
  }
}

// libaom: signed_rounded_divide
const fn signed_rounded_divide(dividend: i64, divisor: i64) -> i64 {
  if dividend < 0 {
    (dividend - divisor / 2) / divisor
  } else {
    (dividend + divisor / 2) / divisor
  }
}

/// The unit's degraded pixels scaled to the filter precision and its source
/// pixels, row-major.
struct UnitPixels<'a> {
  u: &'a [i32],
  src: &'a [i32],
}

/// Solves the projection of the self-guided outputs `flt0` (radius 2) and
/// `flt1` (radius 1) onto the source.
// libaom: get_proj_subspace, av1_calc_proj_params_c
fn proj_subspace_aom(
  set: u8, px: &UnitPixels<'_>, flt0: &[u32], flt1: &[u32],
) -> [i32; 2] {
  let r = SGRPROJ_PARAMS_S[set as usize];
  let size = px.u.len() as i64;
  let mut h = [[0i64; 2]; 2];
  let mut c = [0i64; 2];
  for i in 0..px.u.len() {
    let u = px.u[i];
    let s = (px.src[i] << SGRPROJ_RST_BITS) - u;
    let f1 = if r[0] > 0 { flt0[i] as i32 - u } else { 0 } as i64;
    let f2 = if r[1] > 0 { flt1[i] as i32 - u } else { 0 } as i64;
    h[0][0] += f1 * f1;
    h[1][1] += f2 * f2;
    h[0][1] += f1 * f2;
    c[0] += f1 * s as i64;
    c[1] += f2 * s as i64;
  }
  h[0][0] /= size;
  h[0][1] /= size;
  h[1][1] /= size;
  h[1][0] = h[0][1];
  c[0] /= size;
  c[1] /= size;

  let scale = 1i64 << SGRPROJ_PRJ_BITS;
  let mut xq = [0i32; 2];
  if r[0] == 0 {
    let det = h[1][1];
    if det == 0 {
      return xq;
    }
    xq[1] = signed_rounded_divide(c[1] * scale, det) as i32;
  } else if r[1] == 0 {
    let det = h[0][0];
    if det == 0 {
      return xq;
    }
    xq[0] = signed_rounded_divide(c[0] * scale, det) as i32;
  } else {
    let det = h[0][0]
      .wrapping_mul(h[1][1])
      .wrapping_sub(h[0][1].wrapping_mul(h[1][0]));
    if det == 0 {
      return xq;
    }
    // If scaling up dividend would overflow, instead scale down the divisor
    let solve = |div: i64| {
      if (div > 0 && i64::MAX / scale < div)
        || (div < 0 && i64::MIN / scale > div)
      {
        signed_rounded_divide(div, det / scale)
      } else {
        signed_rounded_divide(div * scale, det)
      }
    };
    let div1 =
      h[1][1].wrapping_mul(c[0]).wrapping_sub(h[0][1].wrapping_mul(c[1]));
    let div2 =
      h[0][0].wrapping_mul(c[1]).wrapping_sub(h[1][0].wrapping_mul(c[0]));
    xq[0] = solve(div1) as i32;
    xq[1] = solve(div2) as i32;
  }
  xq
}

/// Solves the projection of the self-guided outputs `flt0` (radius 2) and
/// `flt1` (radius 1) onto the source in floating point.
// SAH: svt_get_proj_subspace_c
fn proj_subspace_sah(
  set: u8, px: &UnitPixels<'_>, flt0: &[u32], flt1: &[u32],
) -> [i32; 2] {
  let r = SGRPROJ_PARAMS_S[set as usize];
  let size = px.u.len() as f64;
  let mut h = [[0f64; 2]; 2];
  let mut c = [0f64; 2];
  for i in 0..px.u.len() {
    let u = px.u[i] as f64;
    let s = (px.src[i] << SGRPROJ_RST_BITS) as f64 - u;
    let f1 = if r[0] > 0 { flt0[i] as f64 - u } else { 0. };
    let f2 = if r[1] > 0 { flt1[i] as f64 - u } else { 0. };
    h[0][0] += f1 * f1;
    h[1][1] += f2 * f2;
    h[0][1] += f1 * f2;
    c[0] += f1 * s;
    c[1] += f2 * s;
  }
  h[0][0] /= size;
  h[0][1] /= size;
  h[1][1] /= size;
  h[1][0] = h[0][1];
  c[0] /= size;
  c[1] /= size;

  let scale = f64::from(1 << SGRPROJ_PRJ_BITS);
  let mut xq = [0i32; 2];
  if r[0] == 0 {
    let det = h[1][1];
    if det < 1e-8 {
      return xq; // ill-posed, return default values
    }
    xq[1] = (c[1] / det * scale).round_ties_even() as i32;
  } else if r[1] == 0 {
    let det = h[0][0];
    if det < 1e-8 {
      return xq; // ill-posed, return default values
    }
    xq[0] = (c[0] / det * scale).round_ties_even() as i32;
  } else {
    let det = h[0][0] * h[1][1] - h[0][1] * h[1][0];
    if det < 1e-8 {
      return xq; // ill-posed, return default values
    }
    let x0 = (h[1][1] * c[0] - h[0][1] * c[1]) / det;
    let x1 = (h[0][0] * c[1] - h[1][0] * c[0]) / det;
    xq[0] = (x0 * scale).round_ties_even() as i32;
    xq[1] = (x1 * scale).round_ties_even() as i32;
  }
  xq
}

/// The squared error of the projected self-guided output, without clamping.
// libaom: get_pixel_proj_error, av1_highbd_pixel_proj_error_c
fn pixel_proj_error(
  set: u8, px: &UnitPixels<'_>, flt0: &[u32], flt1: &[u32], xqd: [i32; 2],
) -> i64 {
  let [xq0, xq1] = decode_xq(set, xqd);
  let shift = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
  let half = 1i32 << (shift - 1);
  let mut err = 0i64;
  for i in 0..px.u.len() {
    let u = px.u[i];
    let d = u >> SGRPROJ_RST_BITS;
    let v0 = flt0[i] as i32 - u;
    let v1 = flt1[i] as i32 - u;
    let v = half + xq0 * v0 + xq1 * v1;
    let e = ((v >> shift) + d - px.src[i]) as i64;
    err += e * e;
  }
  err
}

// libaom: finer_search_pixel_proj_error
fn finer_search_pixel_proj_error(
  set: u8, px: &UnitPixels<'_>, flt0: &[u32], flt1: &[u32],
  xqd: &mut [i32; 2], refine: bool,
) -> i64 {
  let mut err = pixel_proj_error(set, px, flt0, flt1, *xqd);
  if !refine {
    return err;
  }
  let r = SGRPROJ_PARAMS_S[set as usize];
  let tap_min = [SGRPROJ_XQD_MIN[0] as i32, SGRPROJ_XQD_MIN[1] as i32];
  let tap_max = [SGRPROJ_XQD_MAX[0] as i32, SGRPROJ_XQD_MAX[1] as i32];
  let start_step = 2;
  let mut s = start_step;
  while s >= 1 {
    for p in 0..2 {
      if r[p] == 0 {
        continue;
      }
      let mut skip = false;
      loop {
        if xqd[p] - s >= tap_min[p] {
          xqd[p] -= s;
          let err2 = pixel_proj_error(set, px, flt0, flt1, *xqd);
          if err2 > err {
            xqd[p] += s;
          } else {
            err = err2;
            skip = true;
            // At the highest step size continue moving in the same direction
            if s == start_step {
              continue;
            }
          }
        }
        break;
      }
      if skip {
        break;
      }
      loop {
        if xqd[p] + s <= tap_max[p] {
          xqd[p] += s;
          let err2 = pixel_proj_error(set, px, flt0, flt1, *xqd);
          if err2 > err {
            xqd[p] -= s;
          } else {
            err = err2;
            // At the highest step size continue moving in the same direction
            if s == start_step {
              continue;
            }
          }
        }
        break;
      }
    }
    s >>= 1;
  }
  err
}

/// The squared error of the unit filtered by `set` and `xqd`, with the
/// self-guided outputs of that set.
fn sgr_filtered_sse<T: Pixel>(
  pi: &PlaneInputs<'_, T>, g: &UnitGeom, f_r1: &[u32], f_r2: &[u32],
  xqd: [i8; 2],
) -> u64 {
  let max = (1i32 << pi.fi.sequence.bit_depth) - 1;
  let w0 = xqd[0] as i32;
  let w1 = xqd[1] as i32;
  let w2 = (1 << SGRPROJ_PRJ_BITS) - w0 - w1;
  let mut sse = 0u64;
  for y in g.v_start..g.v_end {
    let line = &pi.cdef.row(y as isize)[g.x..g.x + g.w];
    let src = &pi.src.row(y as isize)[g.x..g.x + g.w];
    let off = (y - g.v_start) * g.w;
    for i in 0..g.w {
      let u = i32::cast_from(line[i]) << SGRPROJ_RST_BITS;
      let v = w0 * f_r2[off + i] as i32 + w1 * u + w2 * f_r1[off + i] as i32;
      let s = (v + (1 << (SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS) >> 1))
        >> (SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS);
      let d = clamp(s, 0, max) - i32::cast_from(src[i]);
      sse += (d * d) as u64;
    }
  }
  sse
}

/// Chooses the self-guided parameter set of a unit and returns it with the
/// squared error of the stripe-filtered unit. The self-guided outputs of
/// each set are those of the stripes that filter the unit.
// libaom: search_selfguided_restoration
// SAH: search_selfguided_restoration
fn sgrproj_candidate<T: Pixel>(
  pi: &PlaneInputs<'_, T>, g: &UnitGeom, sc: &mut Scratch<T>, shape: &Shape,
) -> (u8, [i8; 2], u64) {
  let fi = pi.fi;
  while sc.integral.len() < g.stripes.len() {
    sc.integral.push(IntegralImageBuffer::zeroed(STRIPE_IMAGE_SIZE));
  }
  for (buf, &(start, size)) in sc.integral.iter_mut().zip(&g.stripes) {
    let po = PlaneOffset { x: g.x as isize, y: start };
    setup_integral_image(
      buf,
      STRIPE_IMAGE_STRIDE,
      pi.crop_w - g.x,
      (pi.crop_h as isize - start) as usize,
      g.w,
      size,
      &pi.cdef.slice(po),
      &pi.deblocked.slice(po),
    );
  }
  let rows = g.v_end - g.v_start;
  let n = g.w * rows;
  sc.f_r1.resize(n, 0);
  sc.f_r2.resize(n, 0);
  sc.best_r1.resize(n, 0);
  sc.best_r2.resize(n, 0);
  sc.px_u.clear();
  sc.px_src.clear();
  for y in g.v_start..g.v_end {
    let line = &pi.cdef.row(y as isize)[g.x..g.x + g.w];
    let src = &pi.src.row(y as isize)[g.x..g.x + g.w];
    sc.px_u
      .extend(line.iter().map(|&p| i32::cast_from(p) << SGRPROJ_RST_BITS));
    sc.px_src.extend(src.iter().map(|&p| i32::cast_from(p)));
  }
  let chroma = usize::from(pi.pli > 0);

  // (set, xqd, projection error)
  let mut best: Option<(u8, [i32; 2], i64)> = None;
  for &set in shape.sgr_sets[chroma] {
    for (buf, &(start, size)) in sc.integral.iter().zip(&g.stripes) {
      let po = PlaneOffset { x: g.x as isize, y: start };
      let f_r1 = &mut sc.f_r1;
      let f_r2 = &mut sc.f_r2;
      sgrproj_stripe_rows(
        set,
        fi,
        buf,
        STRIPE_IMAGE_STRIDE,
        &pi.cdef.slice(po),
        g.w,
        size,
        |y, r1, r2| {
          let fy = start as usize + y;
          if fy >= g.v_end {
            return;
          }
          let off = (fy - g.v_start) * g.w;
          f_r1[off..off + g.w].copy_from_slice(&r1[..g.w]);
          f_r2[off..off + g.w].copy_from_slice(&r2[..g.w]);
        },
      );
    }
    let px = UnitPixels { u: &sc.px_u, src: &sc.px_src };
    // flt0 is the radius 2 output, flt1 the radius 1 output
    let xq = if shape.sah {
      proj_subspace_sah(set, &px, &sc.f_r2, &sc.f_r1)
    } else {
      proj_subspace_aom(set, &px, &sc.f_r2, &sc.f_r1)
    };
    let mut xqd = encode_xq(set, xq);
    let err = finer_search_pixel_proj_error(
      set,
      &px,
      &sc.f_r2,
      &sc.f_r1,
      &mut xqd,
      shape.sgr_refine[chroma],
    );
    // libaom: get_best_error
    if best.map_or(true, |(_, _, e)| err < e) {
      best = Some((set, xqd, err));
      std::mem::swap(&mut sc.f_r1, &mut sc.best_r1);
      std::mem::swap(&mut sc.f_r2, &mut sc.best_r2);
    }
  }
  let (set, xqd, _) = best.unwrap();
  let xqd = [xqd[0] as i8, xqd[1] as i8];
  let sse = sgr_filtered_sse(pi, g, &sc.best_r1, &sc.best_r2, xqd);
  (set, xqd, sse)
}

fn unit_candidate<T: Pixel>(
  pi: &PlaneInputs<'_, T>, g: &UnitGeom, sc: &mut Scratch<T>, shape: &Shape,
) -> UnitCand {
  // libaom: search_norestore
  let sse_none = sse_plane_rect(pi.cdef, 0, pi.src, g);
  let (wiener, sse_wiener) = if shape.wiener {
    wiener_candidate(pi, g, sc, shape).unwrap_or(([[0; 3]; 2], u64::MAX))
  } else {
    ([[0; 3]; 2], u64::MAX)
  };
  let (sgr_set, sgr_xqd, sse_sgr) = sgrproj_candidate(pi, g, sc, shape);
  UnitCand { sse: [sse_none, sse_wiener, sse_sgr], wiener, sgr_set, sgr_xqd }
}

/// The outcome of searching one plane at one unit size.
struct PlaneSearch {
  total_sse: [u64; RESTORE_TYPES],
  total_bits: [u64; RESTORE_TYPES],
  // best unit type for each frame type other than none, per unit
  best_rtype: Vec<[usize; RESTORE_TYPES - 1]>,
}

/// The units of each tile of a plane in coding order, as frame unit
/// indices.
fn units_in_coding_order<T: Pixel>(
  fi: &FrameInvariants<T>, rs: &RestorationState, pli: usize,
) -> Vec<usize> {
  let ti = fi.sequence.tiling;
  let cols = rs.planes[pli].units.cols;
  let mut order = Vec::new();
  for tr in 0..ti.rows {
    for tc in 0..ti.cols {
      let sbo = PlaneSuperBlockOffset(SuperBlockOffset {
        x: tc * ti.tile_width_sb,
        y: tr * ti.tile_height_sb,
      });
      let x = sbo.0.x << ti.sb_size_log2;
      let y = sbo.0.y << ti.sb_size_log2;
      let w = (ti.tile_width_sb << ti.sb_size_log2).min(ti.frame_width - x);
      let h = (ti.tile_height_sb << ti.sb_size_log2).min(ti.frame_height - y);
      let sb = 1 << ti.sb_size_log2;
      let trs = TileRestorationState::new(
        rs,
        sbo,
        (w + sb - 1) >> ti.sb_size_log2,
        (h + sb - 1) >> ti.sb_size_log2,
      );
      let units = &trs.planes[pli].units;
      // a tile boundary marks the reset of the coding references
      order.push(usize::MAX);
      for uy in units.y()..units.y() + units.rows() {
        for ux in units.x()..units.x() + units.cols() {
          order.push(uy * cols + ux);
        }
      }
    }
  }
  order
}

// libaom: restoration_search with search_norestore, search_wiener,
// search_sgrproj and search_switchable
// SAH: search_rest_type_finish with search_norestore_finish,
// search_wiener_finish, search_sgrproj_finish and search_switchable
fn restoration_search(
  pli: usize, order: &[usize], cands: &[UnitCand], rd: &Rd,
) -> PlaneSearch {
  let win = if pli == 0 { WIENER_WIN } else { WIENER_WIN_CHROMA };
  let num_rtypes =
    if cands.len() > 1 { RESTORE_TYPES } else { RESTORE_SWITCHABLE_TYPES };
  let mut ps = PlaneSearch {
    total_sse: [0; RESTORE_TYPES],
    total_bits: [0; RESTORE_TYPES],
    best_rtype: vec![[RT_NONE; RESTORE_TYPES - 1]; cands.len()],
  };
  let mut ref_wiener = [WIENER_TAPS_MID; 2];
  let mut ref_sgrproj = SGRPROJ_XQD_MID;
  let mut sw_ref_wiener = [WIENER_TAPS_MID; 2];
  let mut sw_ref_sgrproj = SGRPROJ_XQD_MID;
  let cost = |bits: u64, sse: u64| rd.cost(bits, sse);

  for &u in order {
    if u == usize::MAX {
      // libaom: rsc_on_tile
      ref_wiener = [WIENER_TAPS_MID; 2];
      ref_sgrproj = SGRPROJ_XQD_MID;
      sw_ref_wiener = [WIENER_TAPS_MID; 2];
      sw_ref_sgrproj = SGRPROJ_XQD_MID;
      continue;
    }
    let cand = &cands[u];
    let sse = cand.sse;

    // libaom: search_norestore
    ps.total_sse[RT_NONE] += sse[RT_NONE];

    // libaom: search_wiener
    let bits_none = rd.wiener[0];
    if sse[RT_WIENER] == u64::MAX {
      ps.total_bits[RT_WIENER] += bits_none;
      ps.total_sse[RT_WIENER] += sse[RT_NONE];
      ps.best_rtype[u][RT_WIENER - 1] = RT_NONE;
    } else {
      let bits_wiener = rd.wiener[1]
        + rd.coeff(count_wiener_bits(win, cand.wiener, ref_wiener));
      let cost_none = cost(bits_none, sse[RT_NONE]);
      let cost_wiener = cost(bits_wiener, sse[RT_WIENER]);
      let wiener = cost_wiener < cost_none;
      ps.best_rtype[u][RT_WIENER - 1] =
        if wiener { RT_WIENER } else { RT_NONE };
      ps.total_sse[RT_WIENER] +=
        if wiener { sse[RT_WIENER] } else { sse[RT_NONE] };
      ps.total_bits[RT_WIENER] += if wiener { bits_wiener } else { bits_none };
      if wiener {
        ref_wiener = cand.wiener;
      }
    }

    // libaom: search_sgrproj
    let bits_none = rd.sgrproj[0];
    let bits_sgr = rd.sgrproj[1]
      + rd.coeff(count_sgrproj_bits(cand.sgr_set, cand.sgr_xqd, ref_sgrproj));
    let cost_none = cost(bits_none, sse[RT_NONE]);
    let cost_sgr = cost(bits_sgr, sse[RT_SGRPROJ]);
    let sgr = cost_sgr < cost_none;
    ps.best_rtype[u][RT_SGRPROJ - 1] = if sgr { RT_SGRPROJ } else { RT_NONE };
    ps.total_sse[RT_SGRPROJ] +=
      if sgr { sse[RT_SGRPROJ] } else { sse[RT_NONE] };
    ps.total_bits[RT_SGRPROJ] += if sgr { bits_sgr } else { bits_none };
    if sgr {
      ref_sgrproj = sgrproj_ref_after(cand.sgr_set, cand.sgr_xqd);
    }

    // libaom: search_switchable
    if num_rtypes > RT_SWITCHABLE {
      let mut best_cost = 0.;
      let mut best_bits = 0;
      let mut best_rtype = RT_NONE;
      for r in 0..RESTORE_SWITCHABLE_TYPES {
        if r > RT_NONE {
          // SAH: skips a type whose own search chose no filter
          let skip = if rd.sah {
            ps.best_rtype[u][r - 1] == RT_NONE
          } else {
            sse[r] > sse[RT_NONE]
          };
          if skip {
            continue;
          }
        }
        let coeff_bits = match r {
          RT_WIENER => count_wiener_bits(win, cand.wiener, sw_ref_wiener),
          RT_SGRPROJ => {
            count_sgrproj_bits(cand.sgr_set, cand.sgr_xqd, sw_ref_sgrproj)
          }
          _ => 0,
        };
        let bits = rd.switchable[r] + rd.coeff(coeff_bits);
        let c = cost(bits, sse[r]);
        if r == RT_NONE || c < best_cost {
          best_cost = c;
          best_bits = bits;
          best_rtype = r;
        }
      }
      ps.best_rtype[u][RT_SWITCHABLE - 1] = best_rtype;
      ps.total_sse[RT_SWITCHABLE] += sse[best_rtype];
      ps.total_bits[RT_SWITCHABLE] += best_bits;
      if best_rtype == RT_WIENER {
        sw_ref_wiener = cand.wiener;
      }
      if best_rtype == RT_SGRPROJ {
        sw_ref_sgrproj = sgrproj_ref_after(cand.sgr_set, cand.sgr_xqd);
      }
    }
  }
  ps
}

/// The luma and chroma unit sizes to search, largest first.
fn candidate_unit_sizes<T: Pixel>(
  fi: &FrameInvariants<T>, xdec: usize, ydec: usize,
) -> Vec<(usize, usize)> {
  let y_sb_log2 = if fi.sequence.use_128x128_superblock { 7 } else { 6 };
  let sb_size = 1 << y_sb_log2;
  let uv_sb_h_log2 = y_sb_log2 - xdec;
  let uv_sb_v_log2 = y_sb_log2 - ydec;
  let max_size = if fi.sequence.enable_large_lru {
    1 << RESTORATION_TILESIZE_MAX_LOG2
  } else {
    sb_size
  };
  let tiling = fi.sequence.tiling;
  let (y_limit, uv_limit) = if tiling.cols > 1 || tiling.rows > 1 {
    let tz_h = tiling.tile_width_sb.trailing_zeros() as usize;
    let tz_v = tiling.tile_height_sb.trailing_zeros() as usize;
    (
      1usize << (y_sb_log2 + tz_h.min(tz_v)),
      (1usize << (uv_sb_h_log2 + tz_h)).min(1 << (uv_sb_v_log2 + tz_v)),
    )
  } else {
    (usize::MAX, usize::MAX)
  };
  let cs420 = xdec > 0 && ydec > 0;
  let mut sizes = Vec::new();
  // libaom: min_lr_unit_size is at least one superblock
  let mut l = max_size;
  while l >= sb_size.max(64) {
    if l <= y_limit {
      // libaom: set_restoration_unit_size keeps the chroma unit at the luma
      // size; 4:2:0 may halve it to stay within a tile.
      let uv = if l <= uv_limit {
        Some(l)
      } else if cs420 && l / 2 <= uv_limit {
        Some(l / 2)
      } else {
        None
      };
      if let Some(uv) = uv {
        sizes.push((l, uv));
      }
    }
    l >>= 1;
  }
  sizes
}

/// Searches the loop restoration of a frame and returns the state to
/// filter and code it with.
// libaom: av1_pick_filter_restoration
pub(crate) fn pick_filter_restoration<T: Pixel>(
  fi: &FrameInvariants<T>, src: &Frame<T>, cdeffed: &Frame<T>,
  deblocked: &Frame<T>, cdf: &CDFContext,
) -> RestorationState {
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
  let PlaneConfig { xdec, ydec, .. } = src.planes[1].cfg;
  let shape = Shape::new(fi);
  let rds: Vec<Rd> =
    (0..planes).map(|pli| Rd::new(fi, pli, cdf, &shape)).collect();

  let crops: Vec<(usize, usize, usize)> = (0..planes)
    .map(|pli| {
      let ydec = src.planes[pli].cfg.ydec;
      let xdec = src.planes[pli].cfg.xdec;
      (
        (fi.width + (1 << xdec >> 1)) >> xdec,
        (fi.height + (1 << ydec >> 1)) >> ydec,
        ydec,
      )
    })
    .collect();
  let dgds: Vec<ExtPlane> = (0..planes)
    .map(|pli| ExtPlane::new(&cdeffed.planes[pli], crops[pli].0, crops[pli].1))
    .collect();
  let srcs: Vec<Vec<u16>> = (0..planes)
    .map(|pli| {
      let (w, h, _) = crops[pli];
      let mut v = Vec::with_capacity(w * h);
      for y in 0..h {
        v.extend(
          src.planes[pli].row(y as isize)[..w]
            .iter()
            .map(|&p| i32::cast_from(p) as u16),
        );
      }
      v
    })
    .collect();
  let moments: Vec<PlaneMoments> = (0..planes)
    .map(|pli| {
      let (w, h, pydec) = crops[pli];
      PlaneMoments::new(fi, &dgds[pli], &srcs[pli], pydec, w, h)
    })
    .collect();
  // Units of the same geometry at different unit sizes share candidates.
  let mut cache: Vec<HashMap<(usize, usize, usize, usize), UnitCand>> =
    (0..planes).map(|_| HashMap::new()).collect();

  let mut sizes = candidate_unit_sizes(fi, xdec, ydec);
  if shape.sah {
    // SAH: svt_aom_set_restoration_unit_size (the largest size allowed)
    sizes.truncate(1);
  }
  let mut best: Option<(f64, RestorationState)> = None;
  for (y_size, uv_size) in sizes {
    let mut rs =
      RestorationState::with_unit_sizes(fi, xdec, ydec, y_size, uv_size);
    let mut cost_this_size = 0.;
    let mut all_none = true;
    for pli in 0..planes {
      let (crop_w, crop_h, pydec) = crops[pli];
      let geoms =
        unit_geometry(fi, &rs.planes[pli].cfg, pydec, crop_w, crop_h);
      let pi = PlaneInputs {
        fi,
        pli,
        crop_w,
        crop_h,
        src: &src.planes[pli],
        cdef: &cdeffed.planes[pli],
        deblocked: &deblocked.planes[pli],
        moments: &moments[pli],
      };
      let key = |g: &UnitGeom| (g.x, g.w, g.v_start, g.v_end);
      let missing: Vec<&UnitGeom> =
        geoms.iter().filter(|g| !cache[pli].contains_key(&key(g))).collect();
      let found: Vec<UnitCand> = missing
        .par_iter()
        .map_init(
          || Scratch::<T>::new(crop_w),
          |sc, g| unit_candidate(&pi, g, sc, &shape),
        )
        .collect();
      for (g, cand) in missing.iter().zip(found) {
        cache[pli].insert(key(g), cand);
      }
      let cands: Vec<UnitCand> =
        geoms.iter().map(|g| cache[pli][&key(g)]).collect();
      let order = units_in_coding_order(fi, &rs, pli);
      let rd = &rds[pli];
      let ps = restoration_search(pli, &order, &cands, rd);

      let num_rtypes =
        if cands.len() > 1 { RESTORE_TYPES } else { RESTORE_SWITCHABLE_TYPES };
      let mut best_cost_this_plane = f64::MAX;
      let mut best_rtype = RT_NONE;
      for r in 0..num_rtypes {
        // SAH: rest_finish_search (force_restore_type_d is RESTORE_SGRPROJ
        // without the Wiener filter)
        if !shape.wiener && r != RT_NONE && r != RT_SGRPROJ {
          continue;
        }
        let cost = rd.cost(ps.total_bits[r], ps.total_sse[r]);
        if cost < best_cost_this_plane {
          best_cost_this_plane = cost;
          best_rtype = r;
        }
      }
      cost_this_size += best_cost_this_plane;

      let rp = &mut rs.planes[pli];
      rp.cfg.lrf_type =
        [RESTORE_NONE, RESTORE_WIENER, RESTORE_SGRPROJ, RESTORE_SWITCHABLE]
          [best_rtype];
      if best_rtype != RT_NONE {
        all_none = false;
      }
      let cols = rp.units.cols;
      for (u, cand) in cands.iter().enumerate() {
        let filter = if best_rtype == RT_NONE {
          RestorationFilter::None
        } else {
          match ps.best_rtype[u][best_rtype - 1] {
            RT_WIENER => RestorationFilter::Wiener { coeffs: cand.wiener },
            RT_SGRPROJ => RestorationFilter::Sgrproj {
              set: cand.sgr_set,
              xqd: cand.sgr_xqd,
            },
            _ => RestorationFilter::None,
          }
        };
        rp.units[u / cols][u % cols].filter = filter;
      }
    }

    if best.as_ref().map_or(true, |(c, _)| cost_this_size < *c) {
      best = Some((cost_this_size, rs));
      // libaom: no filter at this size means none at a smaller one
      if all_none {
        break;
      }
    } else {
      // libaom: a worse size means the next smaller one is worse still
      break;
    }
  }

  best.map(|(_, rs)| rs).unwrap_or_else(|| {
    let mut rs = RestorationState::new(fi, src);
    for rp in rs.planes.iter_mut() {
      rp.cfg.lrf_type = RESTORE_NONE;
    }
    rs
  })
}

#[cfg(test)]
pub(crate) mod test {
  use super::*;

  // SAH: svt_aom_compute_rd_mult and the picture lambda share the frame
  // update type, so at 8 bits they agree on every frame of a shallow deep
  // group, the leaves taking the leaf factor.
  #[test]
  fn sah_rdmult_matches_the_picture_rdmult() {
    use crate::encoder::picture_rd_mult;
    let mut group = crate::motion_stats::tests::deep_group(4);
    for fi in &mut group {
      fi.base_q_idx = 120;
      assert_eq!(fi.sequence.bit_depth, 8);
      assert_eq!(sah_rdmult(fi), picture_rd_mult(fi));
    }
    // The internal altref (level 1) and a leaf (level 2) differ only in the
    // frame type factor, 150 against 180.
    let (intnl, leaf) = (sah_rdmult(&group[1]), sah_rdmult(&group[2]));
    assert!(leaf > intnl && leaf * 150 / 180 <= intnl + 1);
  }

  const W: usize = 48;
  const HH: usize = 40;

  struct Lcg(u32);
  impl Lcg {
    fn next(&mut self) -> u32 {
      self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
      self.0 >> 16
    }
  }

  fn base(x: usize, y: usize) -> i32 {
    ((x * 7 + y * 5 + ((x * y) >> 4)) & 255) as i32
  }

  // The synthetic planes of the libaom oracle: (src, dgd).
  fn planes(hbd: bool) -> (Vec<u16>, Vec<u16>) {
    let mut src = vec![0u16; W * HH];
    let mut dgd = vec![0u16; W * HH];
    if hbd {
      let mut r = Lcg(777);
      for y in 0..HH {
        for x in 0..W {
          let s = base(x, y) * 4 + (r.next() & 3) as i32;
          let n = (r.next() % 97) as i32 - 48;
          src[y * W + x] = s as u16;
          dgd[y * W + x] = (s + n).clamp(0, 1023) as u16;
        }
      }
    } else {
      let mut r = Lcg(12345);
      for y in 0..HH {
        for x in 0..W {
          let s = base(x, y);
          let n = (r.next() % 25) as i32 - 12;
          src[y * W + x] = s as u16;
          dgd[y * W + x] = (s + n).clamp(0, 255) as u16;
        }
      }
    }
    (src, dgd)
  }

  // The oracle's buffer holds the whole 48x40 area; the stats read it
  // from 3..45 x 3..37 so the window stays inside. An `ExtPlane` of the
  // inner 42x34 area with a 3 pixel border is the same buffer.
  fn inputs(hbd: bool) -> (ExtPlane, Vec<u16>) {
    let (src, dgd) = planes(hbd);
    let b = RESTORATION_BORDER;
    let src_inner: Vec<u16> = (b..HH - b)
      .flat_map(|y| src[y * W + b..y * W + W - b].iter().copied())
      .collect();
    (ExtPlane { data: dgd, stride: W }, src_inner)
  }

  fn stats(hbd: bool, win: usize) -> Box<WienerStats> {
    let (ext, src_inner) = inputs(hbd);
    let b = RESTORATION_BORDER;
    let inner_w = W - 2 * b;
    let inner_h = HH - 2 * b;
    let mut st = Box::new(WienerStats::zeroed());
    compute_stats(
      win,
      &ext,
      &src_inner,
      inner_w,
      0,
      inner_w,
      0,
      inner_h,
      if hbd { 10 } else { 8 },
      &mut st,
    );
    st
  }

  struct Expect {
    hbd: bool,
    win: usize,
    msum: i64,
    hsum: i64,
    m0: i64,
    mlast: i64,
    h1: i64,
    hmid: i64,
    a: &'static [i32],
    b: &'static [i32],
    v: [i8; 3],
    h: [i8; 3],
    score: i64,
    bits7: u32,
    bits5: u32,
  }

  // Values printed by libaom's pickrst.c for the same inputs.
  const EXPECT: [Expect; 4] = [
    Expect {
      hbd: false,
      win: 7,
      msum: 239226073,
      hsum: 9611454927,
      m0: 1341026,
      mlast: 1019263,
      h1: 6375131,
      hmid: 7666146,
      a: &[-722, -1041, 572, 67918, 572, -1041, -722],
      b: &[230, 619, 1527, 60784, 1527, 619, 230],
      v: [-1, -2, 1],
      h: [0, 1, 3],
      score: -1792,
      bits7: 37,
      bits5: 27,
    },
    Expect {
      hbd: false,
      win: 5,
      msum: 140632000,
      hsum: 3090892663,
      m0: 3062424,
      mlast: 3009049,
      h1: 6378291,
      hmid: 7666146,
      a: &[-1540, 433, 67750, 433, -1540],
      b: &[503, 1754, 61022, 1754, 503],
      v: [0, -3, 1],
      h: [0, 1, 3],
      score: -1665,
      bits7: 37,
      bits5: 27,
    },
    Expect {
      hbd: true,
      win: 7,
      msum: 955641704,
      hsum: 38273699436,
      m0: 5302838,
      mlast: 4027584,
      h1: 25501474,
      hmid: 30686607,
      a: &[-748, -1264, 788, 67984, 788, -1264, -748],
      b: &[285, 929, 1364, 60380, 1364, 929, 285],
      v: [-1, -2, 2],
      h: [1, 2, 3],
      score: -3125,
      bits7: 35,
      bits5: 27,
    },
    Expect {
      hbd: true,
      win: 5,
      msum: 561834970,
      hsum: 12319154570,
      m0: 12223824,
      mlast: 11906257,
      h1: 25455452,
      hmid: 30686607,
      a: &[-1816, 614, 67940, 614, -1816],
      b: &[864, 1648, 60512, 1648, 864],
      v: [0, -4, 1],
      h: [0, 2, 3],
      score: -9289,
      bits7: 35,
      bits5: 25,
    },
  ];

  #[test]
  fn lrf_search_wiener_matches_libaom() {
    for e in &EXPECT {
      let st = stats(e.hbd, e.win);
      let w2 = e.win * e.win;
      assert_eq!(st.m[..w2].iter().sum::<i64>(), e.msum, "msum {}", e.win);
      assert_eq!(st.h[..w2 * w2].iter().sum::<i64>(), e.hsum);
      assert_eq!(st.m[0], e.m0);
      assert_eq!(st.m[w2 - 1], e.mlast);
      assert_eq!(st.h[1], e.h1);
      assert_eq!(st.h[(w2 >> 1) * w2 + (w2 >> 1)], e.hmid);

      let (a, b) = wiener_decompose_sep_sym(e.win, &st);
      assert_eq!(&a[..e.win], e.a, "a hbd={} win={}", e.hbd, e.win);
      assert_eq!(&b[..e.win], e.b, "b hbd={} win={}", e.hbd, e.win);

      let v = finalize_sym_filter(e.win, &a);
      let h = finalize_sym_filter(e.win, &b);
      assert_eq!((v, h), (e.v, e.h));
      assert_eq!(compute_score(e.win, &st, [v, h]), e.score);

      let r = [WIENER_TAPS_MID; 2];
      assert_eq!(count_wiener_bits(WIENER_WIN, [v, h], r), e.bits7 * 8);
      assert_eq!(count_wiener_bits(WIENER_WIN_CHROMA, [v, h], r), e.bits5 * 8);
    }
  }

  #[test]
  fn lrf_search_linsolve_matches_libaom() {
    let mut a = [
      5000000, 1200000, -300000, 0, 1200000, 4100000, 800000, 0, -300000,
      800000, 2900000, 0, 0, 0, 0, 0,
    ];
    let mut b = [7000000, -2500000, 1100000, 0];
    let mut x = [0; 4];
    assert!(linsolve_wiener(3, &mut a, 4, &mut b, &mut x));
    assert_eq!(x[..3], [115948, -85700, 60494]);

    let mut a = [40, 3, 1, 3, 30, 2, 1, 2, 20];
    let mut b = [100, -50, 25];
    let mut x = [0; 3];
    assert!(linsolve_wiener(3, &mut a, 3, &mut b, &mut x));
    assert_eq!(x, [170393, -128887, 85196]);
  }

  // Values printed by SAH's restoration_pick.c for the same inputs.
  #[test]
  fn lrf_search_wiener_matches_sah() {
    let expect: [(bool, usize, &[i32], &[i32]); 4] = [
      (
        false,
        7,
        &[-722, -1041, 573, 67916, 573, -1041, -722],
        &[230, 619, 1526, 60786, 1526, 619, 230],
      ),
      (
        false,
        5,
        &[-1540, 433, 67750, 433, -1540],
        &[503, 1754, 61022, 1754, 503],
      ),
      (
        true,
        7,
        &[-748, -1264, 788, 67984, 788, -1264, -748],
        &[285, 929, 1364, 60380, 1364, 929, 285],
      ),
      (
        true,
        5,
        &[-1816, 614, 67940, 614, -1816],
        &[864, 1648, 60512, 1648, 864],
      ),
    ];
    for (hbd, win, ea, eb) in expect {
      let st = stats(hbd, win);
      let (a, b) = sah_wiener_decompose_sep_sym(win, &st);
      assert_eq!(&a[..win], ea, "a hbd={hbd} win={win}");
      assert_eq!(&b[..win], eb, "b hbd={hbd} win={win}");
    }

    let mut a = [
      5000000, 1200000, -300000, 0, 1200000, 4100000, 800000, 0, -300000,
      800000, 2900000, 0, 0, 0, 0, 0,
    ];
    let mut b = [7000000, -2500000, 1100000, 0];
    let mut x = [0; 4];
    assert!(sah_linsolve_wiener(3, &mut a, 4, &mut b, &mut x));
    assert_eq!(x[..3], [115945, -85692, 60488]);

    let mut a = [40, 3, 1, 3, 30, 2, 1, 2, 20];
    let mut b = [100, -50, 25];
    let mut x = [0; 3];
    assert!(sah_linsolve_wiener(3, &mut a, 3, &mut b, &mut x));
    assert_eq!(x, [170393, -128887, 85196]);
  }

  // The summed block moments give the statistics of every block union.
  #[test]
  fn lrf_search_moments_match_compute_stats() {
    let b = RESTORATION_BORDER;
    let (inner_w, inner_h) = (W - 2 * b, HH - 2 * b);
    let rows = [0, 10, 24, inner_h];
    let cols = [0, MOMENT_CHUNK, inner_w];
    for hbd in [false, true] {
      let bd = if hbd { 10 } else { 8 };
      let (ext, src) = inputs(hbd);
      let block = |r: usize, c: usize| {
        BlockMoments::compute(
          &ext,
          &src,
          inner_w,
          cols[c],
          cols[c + 1],
          rows[r],
          rows[r + 1],
        )
      };
      for (r0, r1, c0, c1) in
        [(0, 3, 0, 2), (1, 3, 0, 1), (0, 1, 0, 2), (2, 3, 1, 2), (0, 2, 1, 2)]
      {
        let mut sum = block(r0, c0);
        for r in r0..r1 {
          for c in c0..c1 {
            if (r, c) != (r0, c0) {
              sum.add(&block(r, c));
            }
          }
        }
        let mut got = Box::new(WienerStats::zeroed());
        sum.stats(bd, &mut got);
        let mut want = Box::new(WienerStats::zeroed());
        compute_stats(
          WIENER_WIN_CHROMA,
          &ext,
          &src,
          inner_w,
          cols[c0],
          cols[c1],
          rows[r0],
          rows[r1],
          bd,
          &mut want,
        );
        let w2 = MOMENT_WIN2;
        assert_eq!(got.m[..w2], want.m[..w2], "m {hbd} {r0}{r1}{c0}{c1}");
        assert_eq!(got.h[..w2 * w2], want.h[..w2 * w2], "h {hbd}");
      }
    }
  }

  const PW: usize = 21;
  const PH: usize = 13;

  // The synthetic unit of the projection oracles: (u, src, flt0, flt1).
  fn proj_inputs() -> (Vec<i32>, Vec<i32>, Vec<u32>, Vec<u32>) {
    let mut r = Lcg(4242);
    let (mut u, mut src, mut f0, mut f1) = (vec![], vec![], vec![], vec![]);
    for _ in 0..PW * PH {
      let d = (r.next() % 256) as i32;
      let s = (d + (r.next() % 41) as i32 - 20).clamp(0, 255);
      let uu = d << 4;
      let a = uu + (r.next() % 601) as i32 - 300 - ((s - d) << 4);
      let b = uu + (r.next() % 401) as i32 - 200 + ((s - d) << 5);
      u.push(uu);
      src.push(s);
      f0.push(a.max(0) as u32);
      f1.push(b.max(0) as u32);
    }
    (u, src, f0, f1)
  }

  // Values printed by libaom's pickrst.c and SAH's restoration_pick.c.
  #[test]
  fn lrf_search_xq_matches_references() {
    let (u, src, f0, f1) = proj_inputs();
    let px = UnitPixels { u: &u, src: &src };
    // set, xq, xqd and err without and with refinement
    let expect: [(u8, [i32; 2], [i32; 2], i64, [i32; 2], i64); 3] = [
      (0, [-12, 54], [-12, 86], 3685, [-12, 86], 3685),
      (10, [0, 60], [0, 68], 4038, [0, 68], 4038),
      (14, [-70, 0], [-70, 95], 17702, [-67, 95], 17673),
    ];
    for (set, xq, xqd, err, xqd_r, err_r) in expect {
      for solve in [proj_subspace_sah, proj_subspace_aom] {
        assert_eq!(solve(set, &px, &f0, &f1), xq, "set {set}");
      }
      let mut d = encode_xq(set, xq);
      assert_eq!(d, xqd);
      let e = finer_search_pixel_proj_error(set, &px, &f0, &f1, &mut d, false);
      assert_eq!((d, e), (xqd, err));
      let e = finer_search_pixel_proj_error(set, &px, &f0, &f1, &mut d, true);
      assert_eq!((d, e), (xqd_r, err_r), "set {set}");
    }
  }

  // Values printed by SAH's md_rate_estimation.c.
  #[test]
  fn lrf_search_rates_match_sah() {
    let p = [1, 4, 100, 4096, 11570, 16384, 16855, 21198, 32767, 32768];
    let c = [7680, 6656, 4278, 1536, 768, 512, 489, 320, 3, 3];
    for (p, c) in p.into_iter().zip(c) {
      assert_eq!(av1_cost_symbol(p), c, "p15 {p}");
    }
    use crate::entropymode::*;
    assert_eq!(syntax_rates(&default_switchable_restore_cdf), [922, 673, 864]);
    assert_eq!(syntax_rates(&default_wiener_restore_cdf), [768, 320]);
    assert_eq!(syntax_rates(&default_sgrproj_restore_cdf), [489, 532]);
  }
  // try_wiener filters each stripe of a unit as
  // `RestorationState::lrf_filter_frame` does, through the kernels where
  // they take the stripe: the same pixels and SSE as wiener_stripe_filter.
  fn try_wiener_matches_stripe_filter<T: Pixel>(bit_depth: usize) {
    use crate::api::EncoderConfig;
    use crate::encoder::Sequence;
    use std::sync::Arc;
    let (crop_w, crop_h) = (200, 150);
    let config = Arc::new(EncoderConfig {
      width: crop_w,
      height: crop_h,
      bit_depth,
      ..Default::default()
    });
    let fi = FrameInvariants::<T>::new(
      config.clone(),
      Arc::new(Sequence::new(&config)),
    );
    let mut rng = Lcg(bit_depth as u32);
    let max = (1u32 << bit_depth) - 1;
    let mut plane = || {
      let mut p = Plane::<T>::new(crop_w, crop_h, 0, 0, 32, 32);
      for v in p.data.iter_mut() {
        *v = T::cast_from(rng.next() & max);
      }
      p
    };
    let (src, cdef, deblocked) = (plane(), plane(), plane());
    let moments =
      PlaneMoments { row_starts: Vec::new(), cols: 0, blocks: Vec::new() };
    let pi = PlaneInputs {
      fi: &fi,
      pli: 0,
      crop_w,
      crop_h,
      src: &src,
      cdef: &cdef,
      deblocked: &deblocked,
      moments: &moments,
    };
    let stripes = plane_stripes(&fi, 0, crop_h);
    // A unit from the top, and one from the second stripe to the bottom.
    for (x, w, range) in [(0, 64, 0..2), (24, 176, 1..stripes.len())] {
      let stripes = stripes[range].to_vec();
      let v_start = stripes[0].0 as usize;
      let &(last, size) = stripes.last().unwrap();
      let v_end = (last as usize + size).min(crop_h);
      let g = UnitGeom { x, w, v_start, v_end, stripes };
      // Every stripe here takes the kernels where the target has them.
      for &(start, size) in &g.stripes {
        let h = size.min(crop_h - start as usize);
        let unit = LrUnit { x, y: start as usize, w, h, crop_w, crop_h };
        assert_eq!(wiener_unit_kernels(&fi, &unit), cfg!(asm_neon));
      }
      let coeffs = [[3, -7, 15], [-1, 4, 10]];
      let mut want = Plane::new(crop_w, UNIT_ROWS_MAX, 0, 0, 0, 0);
      for &(start, size) in &g.stripes {
        wiener_stripe_filter(
          coeffs,
          &fi,
          crop_w,
          crop_h,
          w,
          size,
          x,
          start,
          &cdef,
          &deblocked,
          &mut want,
          v_start as isize,
        );
      }
      let mut got = Plane::new(crop_w, UNIT_ROWS_MAX, 0, 0, 0, 0);
      let sse =
        try_wiener(&pi, &g, coeffs, &mut got, &mut LrScratch::default());
      assert_eq!(sse, sse_plane_rect(&want, v_start, &src, &g));
      for r in 0..v_end - v_start {
        assert_eq!(
          &want.row(r as isize)[x..x + w],
          &got.row(r as isize)[x..x + w],
          "{bit_depth}-bit unit {x} row {r}"
        );
      }
    }
  }

  #[test]
  fn lrf_search_try_wiener_matches_stripe_filter() {
    try_wiener_matches_stripe_filter::<u8>(8);
    try_wiener_matches_stripe_filter::<u16>(10);
    try_wiener_matches_stripe_filter::<u16>(12);
  }
}
