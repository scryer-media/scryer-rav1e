// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Loop restoration through the dav1d AArch64 kernels.
//!
//! The kernels take dav1d's call contract: the unit's own pixels, filtered in
//! place, four columns of pixels to its left, two loop-filtered rows above and
//! below the stripe, and edge flags. `Contract` builds exactly that from
//! rav1e's planes, and the drivers below are dav1d's `src/arm/looprestoration.h`
//! (AArch64 branch) ported line by line.

use crate::cpu_features::CpuFeatureLevel;
use crate::frame::Plane;
use crate::lrf::{
  LrUnit, SGRPROJ_PARAMS_S, SGRPROJ_PRJ_BITS, SGRPROJ_RST_BITS,
};
use crate::tiling::PlaneRegionMut;
use crate::util::{CastFromPrimitive, Pixel};
use std::mem::size_of;

const LR_HAVE_LEFT: i32 = 1 << 0;
const LR_HAVE_RIGHT: i32 = 1 << 1;
const LR_HAVE_TOP: i32 = 1 << 2;
const LR_HAVE_BOTTOM: i32 = 1 << 3;

/// Widest unit the kernels' row buffers hold: a 256 unit stretched by less
/// than half a unit.
const MAX_UNIT_W: usize = 384;
// dav1d: ARM_BUF_STRIDE
const BUF_STRIDE: usize = 384 + 16;
// dav1d: FILTER_OUT_STRIDE
const FILTER_OUT_STRIDE: usize = 384;

type WienerFn = unsafe extern fn(
  p: *mut u8,
  stride: isize,
  left: *const u8,
  lpf: *const u8,
  w: i32,
  h: i32,
  filter: *const [[i16; 8]; 2],
  edges: i32,
  bitdepth_max: i32,
);

type BoxRowFn = unsafe extern fn(
  sumsq: *mut i32,
  sum: *mut i16,
  left: *const u8,
  src: *const u8,
  w: i32,
  edges: i32,
);

type Box35RowFn = unsafe extern fn(
  sumsq3: *mut i32,
  sum3: *mut i16,
  sumsq5: *mut i32,
  sum5: *mut i16,
  left: *const u8,
  src: *const u8,
  w: i32,
  edges: i32,
);

type BoxVertFn = unsafe extern fn(
  sumsq: *mut *mut i32,
  sum: *mut *mut i16,
  aa: *mut i32,
  bb: *mut i16,
  w: i32,
  s: i32,
  bitdepth_max: i32,
);

type FinishWeighted1Fn = unsafe extern fn(
  dst: *mut u8,
  a: *mut *mut i32,
  b: *mut *mut i16,
  w: i32,
  w1: i32,
  bitdepth_max: i32,
);

type FinishWeighted2Fn = unsafe extern fn(
  dst: *mut u8,
  stride: isize,
  a: *mut *mut i32,
  b: *mut *mut i16,
  w: i32,
  h: i32,
  w1: i32,
  bitdepth_max: i32,
);

type FinishFilterFn = unsafe extern fn(
  tmp: *mut i16,
  src: *const u8,
  stride: isize,
  a: *mut *mut i32,
  b: *mut *mut i16,
  w: i32,
  h: i32,
);

type Weighted2Fn = unsafe extern fn(
  dst: *mut u8,
  stride: isize,
  t1: *const i16,
  t2: *const i16,
  w: i32,
  h: i32,
  wt: *const i16,
  bitdepth_max: i32,
);

extern {
  fn rav1e_wiener_filter7_8bpc_neon(
    p: *mut u8, stride: isize, left: *const u8, lpf: *const u8, w: i32,
    h: i32, filter: *const [[i16; 8]; 2], edges: i32, bitdepth_max: i32,
  );
  fn rav1e_wiener_filter5_8bpc_neon(
    p: *mut u8, stride: isize, left: *const u8, lpf: *const u8, w: i32,
    h: i32, filter: *const [[i16; 8]; 2], edges: i32, bitdepth_max: i32,
  );
  fn rav1e_wiener_filter7_16bpc_neon(
    p: *mut u8, stride: isize, left: *const u8, lpf: *const u8, w: i32,
    h: i32, filter: *const [[i16; 8]; 2], edges: i32, bitdepth_max: i32,
  );
  fn rav1e_wiener_filter5_16bpc_neon(
    p: *mut u8, stride: isize, left: *const u8, lpf: *const u8, w: i32,
    h: i32, filter: *const [[i16; 8]; 2], edges: i32, bitdepth_max: i32,
  );

  fn rav1e_sgr_box3_row_h_8bpc_neon(
    sumsq: *mut i32, sum: *mut i16, left: *const u8, src: *const u8, w: i32,
    edges: i32,
  );
  fn rav1e_sgr_box5_row_h_8bpc_neon(
    sumsq: *mut i32, sum: *mut i16, left: *const u8, src: *const u8, w: i32,
    edges: i32,
  );
  fn rav1e_sgr_box35_row_h_8bpc_neon(
    sumsq3: *mut i32, sum3: *mut i16, sumsq5: *mut i32, sum5: *mut i16,
    left: *const u8, src: *const u8, w: i32, edges: i32,
  );
  fn rav1e_sgr_box3_row_h_16bpc_neon(
    sumsq: *mut i32, sum: *mut i16, left: *const u8, src: *const u8, w: i32,
    edges: i32,
  );
  fn rav1e_sgr_box5_row_h_16bpc_neon(
    sumsq: *mut i32, sum: *mut i16, left: *const u8, src: *const u8, w: i32,
    edges: i32,
  );
  fn rav1e_sgr_box35_row_h_16bpc_neon(
    sumsq3: *mut i32, sum3: *mut i16, sumsq5: *mut i32, sum5: *mut i16,
    left: *const u8, src: *const u8, w: i32, edges: i32,
  );

  fn rav1e_sgr_box3_vert_neon(
    sumsq: *mut *mut i32, sum: *mut *mut i16, aa: *mut i32, bb: *mut i16,
    w: i32, s: i32, bitdepth_max: i32,
  );
  fn rav1e_sgr_box5_vert_neon(
    sumsq: *mut *mut i32, sum: *mut *mut i16, aa: *mut i32, bb: *mut i16,
    w: i32, s: i32, bitdepth_max: i32,
  );

  fn rav1e_sgr_finish_weighted1_8bpc_neon(
    dst: *mut u8, a: *mut *mut i32, b: *mut *mut i16, w: i32, w1: i32,
    bitdepth_max: i32,
  );
  fn rav1e_sgr_finish_weighted1_16bpc_neon(
    dst: *mut u8, a: *mut *mut i32, b: *mut *mut i16, w: i32, w1: i32,
    bitdepth_max: i32,
  );
  fn rav1e_sgr_finish_weighted2_8bpc_neon(
    dst: *mut u8, stride: isize, a: *mut *mut i32, b: *mut *mut i16, w: i32,
    h: i32, w1: i32, bitdepth_max: i32,
  );
  fn rav1e_sgr_finish_weighted2_16bpc_neon(
    dst: *mut u8, stride: isize, a: *mut *mut i32, b: *mut *mut i16, w: i32,
    h: i32, w1: i32, bitdepth_max: i32,
  );
  fn rav1e_sgr_finish_filter1_2rows_8bpc_neon(
    tmp: *mut i16, src: *const u8, stride: isize, a: *mut *mut i32,
    b: *mut *mut i16, w: i32, h: i32,
  );
  fn rav1e_sgr_finish_filter1_2rows_16bpc_neon(
    tmp: *mut i16, src: *const u8, stride: isize, a: *mut *mut i32,
    b: *mut *mut i16, w: i32, h: i32,
  );
  fn rav1e_sgr_finish_filter2_2rows_8bpc_neon(
    tmp: *mut i16, src: *const u8, stride: isize, a: *mut *mut i32,
    b: *mut *mut i16, w: i32, h: i32,
  );
  fn rav1e_sgr_finish_filter2_2rows_16bpc_neon(
    tmp: *mut i16, src: *const u8, stride: isize, a: *mut *mut i32,
    b: *mut *mut i16, w: i32, h: i32,
  );
  fn rav1e_sgr_weighted2_8bpc_neon(
    dst: *mut u8, stride: isize, t1: *const i16, t2: *const i16, w: i32,
    h: i32, wt: *const i16, bitdepth_max: i32,
  );
  fn rav1e_sgr_weighted2_16bpc_neon(
    dst: *mut u8, stride: isize, t1: *const i16, t2: *const i16, w: i32,
    h: i32, wt: *const i16, bitdepth_max: i32,
  );
}

struct SgrFns {
  box3_row_h: BoxRowFn,
  box5_row_h: BoxRowFn,
  box35_row_h: Box35RowFn,
  box3_vert: BoxVertFn,
  box5_vert: BoxVertFn,
  finish_weighted1: FinishWeighted1Fn,
  finish_weighted2: FinishWeighted2Fn,
  finish_filter1_2rows: FinishFilterFn,
  finish_filter2_2rows: FinishFilterFn,
  weighted2: Weighted2Fn,
}

static SGR_8BPC: SgrFns = SgrFns {
  box3_row_h: rav1e_sgr_box3_row_h_8bpc_neon,
  box5_row_h: rav1e_sgr_box5_row_h_8bpc_neon,
  box35_row_h: rav1e_sgr_box35_row_h_8bpc_neon,
  box3_vert: rav1e_sgr_box3_vert_neon,
  box5_vert: rav1e_sgr_box5_vert_neon,
  finish_weighted1: rav1e_sgr_finish_weighted1_8bpc_neon,
  finish_weighted2: rav1e_sgr_finish_weighted2_8bpc_neon,
  finish_filter1_2rows: rav1e_sgr_finish_filter1_2rows_8bpc_neon,
  finish_filter2_2rows: rav1e_sgr_finish_filter2_2rows_8bpc_neon,
  weighted2: rav1e_sgr_weighted2_8bpc_neon,
};

static SGR_16BPC: SgrFns = SgrFns {
  box3_row_h: rav1e_sgr_box3_row_h_16bpc_neon,
  box5_row_h: rav1e_sgr_box5_row_h_16bpc_neon,
  box35_row_h: rav1e_sgr_box35_row_h_16bpc_neon,
  box3_vert: rav1e_sgr_box3_vert_neon,
  box5_vert: rav1e_sgr_box5_vert_neon,
  finish_weighted1: rav1e_sgr_finish_weighted1_16bpc_neon,
  finish_weighted2: rav1e_sgr_finish_weighted2_16bpc_neon,
  finish_filter1_2rows: rav1e_sgr_finish_filter1_2rows_16bpc_neon,
  finish_filter2_2rows: rav1e_sgr_finish_filter2_2rows_16bpc_neon,
  weighted2: rav1e_sgr_weighted2_16bpc_neon,
};

/// The four columns left of each row of a unit, as dav1d's `left[][4]`.
type Left<T> = [T; 4];

#[repr(C, align(16))]
struct Aligned<T, const N: usize>([T; N]);

impl<T: Copy + Default, const N: usize> Aligned<T, N> {
  fn new() -> Self {
    Aligned([T::default(); N])
  }
}

// Scratch geometry: one row stride for the loop-filtered rows and the unit,
// as the kernels take a single stride for both.
const SCRATCH_STRIDE: usize = 512;
// Room left of the unit for the four left columns of the loop-filtered rows.
const SCRATCH_X: usize = 32;
// Loop-filtered rows: two above at rows 0 and 1, two below at rows 6 and 7,
// the layout of dav1d's `lpf` (`lpf_bottom = lpf + 6 * stride`).
const LPF_ROWS: usize = 8;
/// Tallest unit the kernels take: a whole 256 restoration unit in the
/// encoder search. Stripes are 64 rows at most.
const MAX_UNIT_H: usize = 256;
const SCRATCH_ROWS: usize = LPF_ROWS + MAX_UNIT_H + 2;

/// Memory for the kernels: the call contract of one unit and the search's
/// saved filter outputs. Each part is allocated on first use at the largest
/// unit the kernels take and reused for every later unit, so its contents
/// outside the current unit are whatever an earlier unit left there; the
/// kernels read only what `Contract::load` copies in, as they read dav1d's
/// frame buffers.
pub(crate) struct LrScratch<T: Pixel> {
  c: Contract<T>,
  t5: Vec<i16>,
  t3: Vec<i16>,
}

impl<T: Pixel> Default for LrScratch<T> {
  fn default() -> Self {
    LrScratch {
      c: Contract {
        buf: Vec::new(),
        left: Vec::new(),
        edges: 0,
        w: 0,
        h: 0,
        loaded: false,
      },
      t5: Vec::new(),
      t3: Vec::new(),
    }
  }
}

impl<T: Pixel> std::fmt::Debug for LrScratch<T> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("LrScratch")
      .field("contract", &!self.c.buf.is_empty())
      .field("saved", &!self.t5.is_empty())
      .finish()
  }
}

impl<T: Pixel> LrScratch<T> {
  /// The search's saved filter outputs for the unit `sgr_search_rows` last
  /// ran, row-major at stride `w`: the radius 2 output, then the radius 1
  /// output, each zero when its strength is zero.
  pub(crate) fn saved(&self) -> (&[i16], &[i16]) {
    let n = self.c.w * self.c.h;
    (&self.t5[..n], &self.t3[..n])
  }
}

/// One unit of one stripe in dav1d's call contract.
struct Contract<T: Pixel> {
  buf: Vec<T>,
  left: Vec<Left<T>>,
  edges: i32,
  w: usize,
  h: usize,
  /// Whether `buf` holds the unit as loaded, not yet filtered in place.
  loaded: bool,
}

impl<T: Pixel> Contract<T> {
  /// Edge flags for `unit`; rav1e reads real pixels on a side exactly when
  /// the unit does not touch the crop on that side.
  fn edges(unit: &LrUnit) -> i32 {
    let mut edges = 0;
    if unit.x > 0 {
      edges |= LR_HAVE_LEFT;
    }
    if unit.x + unit.w < unit.crop_w {
      edges |= LR_HAVE_RIGHT;
    }
    if unit.y > 0 {
      edges |= LR_HAVE_TOP;
    }
    if unit.y + unit.h < unit.crop_h {
      edges |= LR_HAVE_BOTTOM;
    }
    edges
  }

  /// `src` holds the unit's pixels (CDEF output), `lpf` the rows outside the
  /// stripe (deblocked). For the encoder search both are the same plane.
  fn load(&mut self, src: &Plane<T>, lpf: &Plane<T>, unit: &LrUnit) {
    if self.buf.is_empty() {
      self.buf = vec![T::cast_from(0); SCRATCH_ROWS * SCRATCH_STRIDE];
      self.left = vec![[T::cast_from(0); 4]; MAX_UNIT_H];
    }
    let edges = Self::edges(unit);
    let (x, y, w, h) = (unit.x, unit.y, unit.w, unit.h);
    let l = if edges & LR_HAVE_LEFT != 0 { 4 } else { 0 };
    let r = if edges & LR_HAVE_RIGHT != 0 { 3 } else { 0 };
    let buf = &mut self.buf;
    let mut copy_row = |row: usize, plane: &Plane<T>, py: usize| {
      let from = plane.row_range(x as isize - l as isize, py as isize).start;
      let to = row * SCRATCH_STRIDE + SCRATCH_X - l;
      buf[to..to + l + w + r]
        .copy_from_slice(&plane.data[from..from + l + w + r]);
    };
    if edges & LR_HAVE_TOP != 0 {
      copy_row(0, lpf, y - 2);
      copy_row(1, lpf, y - 1);
    }
    if edges & LR_HAVE_BOTTOM != 0 {
      let last = unit.crop_h - 1;
      copy_row(6, lpf, (y + h).min(last));
      copy_row(7, lpf, (y + h + 1).min(last));
    }
    for r in 0..h {
      copy_row(LPF_ROWS + r, src, y + r);
    }
    if edges & LR_HAVE_LEFT != 0 {
      for (r, cols) in self.left[..h].iter_mut().enumerate() {
        let from = src.row_range(x as isize - 4, (y + r) as isize).start;
        cols.copy_from_slice(&src.data[from..from + 4]);
      }
    }
    self.edges = edges;
    self.w = w;
    self.h = h;
    self.loaded = true;
  }

  fn p(&mut self) -> *mut T {
    // SAFETY: The unit's first row lies inside `buf`.
    unsafe { self.buf.as_mut_ptr().add(LPF_ROWS * SCRATCH_STRIDE + SCRATCH_X) }
  }

  fn lpf(&self) -> *const T {
    // SAFETY: Row 0 at column `SCRATCH_X` lies inside `buf`.
    unsafe { self.buf.as_ptr().add(SCRATCH_X) }
  }

  fn row(&self, r: usize) -> &[T] {
    let from = (LPF_ROWS + r) * SCRATCH_STRIDE + SCRATCH_X;
    &self.buf[from..from + self.w]
  }

  fn copy_out(&self, out: &mut PlaneRegionMut<'_, T>) {
    for r in 0..self.h {
      out[r][..self.w].copy_from_slice(self.row(r));
    }
  }
}

/// Least height of a unit with rows below it that the kernels take. The
/// kernels reach the rows below a unit only from their main loop, which a
/// unit of a few rows never enters; dav1d's and rav1e's stripes with rows
/// below them are 28 rows or more.
const MIN_H_WITH_BOTTOM: usize = 16;

/// Whether the kernels take a unit at this geometry. Units that fail are
/// ones rav1e never forms in a stripe: a single row above the stripe, a
/// right edge with only one or two pixels beyond the unit, or a short unit
/// with rows below it.
fn unit_fits(unit: &LrUnit) -> bool {
  let Some(right) = unit.crop_w.checked_sub(unit.x + unit.w) else {
    return false;
  };
  let bottom = unit.y + unit.h < unit.crop_h;
  unit.w > 0
    && unit.w <= MAX_UNIT_W
    && unit.h > 0
    && unit.h <= MAX_UNIT_H
    && unit.y + unit.h <= unit.crop_h
    && (unit.y == 0 || unit.y >= 2)
    && (right == 0 || right >= 3)
    && (!bottom || unit.h >= MIN_H_WITH_BOTTOM)
}

pub(crate) fn wiener_supported(cpu: CpuFeatureLevel, unit: &LrUnit) -> bool {
  cpu >= CpuFeatureLevel::NEON && unit_fits(unit)
}

/// dav1d builds the SGR kernels for 8-bit and 10-bit only
/// (`loop_restoration_dsp_init_arm`).
pub(crate) fn sgr_supported(
  cpu: CpuFeatureLevel, bit_depth: usize, unit: &LrUnit,
) -> bool {
  // rav1e's integral image pads an odd stripe height by a row of the stripe;
  // a stripe with rows below it always has even height.
  let odd_with_bottom = unit.h & 1 == 1 && unit.y + unit.h < unit.crop_h;
  cpu >= CpuFeatureLevel::NEON
    && (bit_depth == 8 || bit_depth == 10)
    && unit_fits(unit)
    && !odd_with_bottom
}

/// Wiener filter of one unit of one stripe into `out` (`w` by `h`).
/// `coeffs` is rav1e's order: vertical taps, then horizontal taps.
pub(crate) fn wiener_filter<T: Pixel>(
  coeffs: [[i8; 3]; 2], bit_depth: usize, src: &Plane<T>,
  deblocked: &Plane<T>, unit: &LrUnit, scratch: &mut LrScratch<T>,
  out: &mut PlaneRegionMut<'_, T>,
) {
  assert!(unit_fits(unit));
  let c = &mut scratch.c;
  c.load(src, deblocked, unit);
  c.loaded = false;
  // dav1d lr_stripe: filter[0] horizontal, filter[1] vertical.
  let mut filter = Aligned::<[i16; 8], 2>::new();
  let fh = coeffs[1].map(i16::from);
  let fv = coeffs[0].map(i16::from);
  filter.0[0] = [fh[0], fh[1], fh[2], 0, fh[2], fh[1], fh[0], 0];
  filter.0[0][3] = -(fh[0] + fh[1] + fh[2]) * 2;
  if bit_depth != 8 {
    // dav1d handles the +128 separately in the 8-bit kernels.
    filter.0[0][3] += 128;
  }
  filter.0[1] = [fv[0], fv[1], fv[2], 0, fv[2], fv[1], fv[0], 0];
  filter.0[1][3] = 128 - (fv[0] + fv[1] + fv[2]) * 2;
  let five = filter.0[0][0] | filter.0[1][0] == 0;
  let kernel: WienerFn = match (size_of::<T>(), five) {
    (1, false) => rav1e_wiener_filter7_8bpc_neon,
    (1, true) => rav1e_wiener_filter5_8bpc_neon,
    (_, false) => rav1e_wiener_filter7_16bpc_neon,
    (_, true) => rav1e_wiener_filter5_16bpc_neon,
  };
  let stride = (SCRATCH_STRIDE * size_of::<T>()) as isize;
  let p = c.p();
  // SAFETY: `Contract` holds the unit, two rows above and below at dav1d's
  // `lpf` layout, and `h` left columns. The scratch rows leave room for the
  // kernels' reads and aligned writes past the right edge.
  unsafe {
    kernel(
      p as *mut u8,
      stride,
      c.left.as_ptr() as *const u8,
      c.lpf() as *const u8,
      c.w as i32,
      c.h as i32,
      &filter.0,
      c.edges,
      (1 << bit_depth) - 1,
    );
  }
  c.copy_out(out);
}

/// Self-guided filter of one unit of one stripe into `out` (`w` by `h`),
/// with rav1e's `xqd`.
pub(crate) fn sgr_filter<T: Pixel>(
  set: u8, xqd: [i8; 2], bit_depth: usize, src: &Plane<T>,
  deblocked: &Plane<T>, unit: &LrUnit, scratch: &mut LrScratch<T>,
  out: &mut PlaneRegionMut<'_, T>,
) {
  assert!(unit_fits(unit) && (bit_depth == 8 || bit_depth == 10));
  let c = &mut scratch.c;
  c.load(src, deblocked, unit);
  c.loaded = false;
  // dav1d lr_stripe: w0 = xqd[0], w1 = 128 - xqd[0] - xqd[1].
  let w0 = i32::from(xqd[0]);
  let w1 = (1 << SGRPROJ_PRJ_BITS) - i32::from(xqd[0]) - i32::from(xqd[1]);
  let mut sink = Apply { w0, w1 };
  run_sgr(c, set, bit_depth, &mut sink);
  c.copy_out(out);
}

/// Loads one unit of the encoder search into `scratch` for
/// `sgr_search_rows`, which runs every set on it without reloading.
pub(crate) fn sgr_search_load<T: Pixel>(
  bit_depth: usize, src: &Plane<T>, unit: &LrUnit, scratch: &mut LrScratch<T>,
) {
  assert!(unit_fits(unit) && (bit_depth == 8 || bit_depth == 10));
  scratch.c.load(src, src, unit);
}

/// Runs the self-guided filter of the unit `sgr_search_load` loaded without
/// applying it, and saves dav1d's filter outputs in `scratch` (see
/// `LrScratch::saved`). Those outputs are rav1e's `f - (u << SGRPROJ_RST_BITS)`.
/// `rows` sees each row in order with its pixels and its saved outputs: the
/// radius 2 output, then the radius 1 output, each zero when its strength is
/// zero.
pub(crate) fn sgr_search_rows<T: Pixel, F>(
  set: u8, bit_depth: usize, scratch: &mut LrScratch<T>, rows: F,
) where
  F: FnMut(usize, &[T], &[i16], &[i16]),
{
  let LrScratch { c, t5, t3 } = scratch;
  assert!(c.loaded, "sgr_search_rows needs a unit from sgr_search_load");
  if t5.is_empty() {
    *t5 = vec![0; MAX_UNIT_W * MAX_UNIT_H];
    *t3 = vec![0; MAX_UNIT_W * MAX_UNIT_H];
  }
  let mut sink = Collect {
    y: 0,
    tmp5: Aligned::new(),
    tmp3: Aligned::new(),
    t5: &mut t5[..],
    t3: &mut t3[..],
    rows,
    _p: std::marker::PhantomData,
  };
  run_sgr(c, set, bit_depth, &mut sink);
  debug_assert_eq!(sink.y, c.h);
}

/// Applies `xqd` to the unit `sgr_search_rows` last ran, from its saved
/// filter outputs, into `out` (`w` by `h`): rav1e's
/// `(w0 * f2 + w1 * (u << 4) + w2 * f1 + 1024) >> 11` with
/// `w0 + w1 + w2 = 128`, written as `u + ((w0 * t5 + w2 * t3 + 1024) >> 11)`.
pub(crate) fn sgr_search_apply<T: Pixel>(
  xqd: [i8; 2], bit_depth: usize, scratch: &LrScratch<T>,
  out: &mut PlaneRegionMut<'_, T>,
) {
  let c = &scratch.c;
  assert!(c.loaded, "sgr_search_apply needs a unit from sgr_search_load");
  let (t5, t3) = scratch.saved();
  let w0 = i32::from(xqd[0]);
  let w2 = (1 << SGRPROJ_PRJ_BITS) - i32::from(xqd[0]) - i32::from(xqd[1]);
  let shift = SGRPROJ_RST_BITS + SGRPROJ_PRJ_BITS;
  let round = 1 << (shift - 1);
  let max = (1 << bit_depth) - 1;
  let w = c.w;
  for r in 0..c.h {
    let t = r * w..(r + 1) * w;
    for (((d, &u), &f5), &f3) in
      out[r][..w].iter_mut().zip(c.row(r)).zip(&t5[t.clone()]).zip(&t3[t])
    {
      let v = (w0 * i32::from(f5) + w2 * i32::from(f3) + round) >> shift;
      *d = T::cast_from((i32::cast_from(u) + v).clamp(0, max));
    }
  }
}

fn run_sgr<T: Pixel, S: Sink<T>>(
  c: &mut Contract<T>, set: u8, bit_depth: usize, sink: &mut S,
) {
  let [s0, s1] = SGRPROJ_PARAMS_S[set as usize];
  let sgr = Sgr::<T> {
    fns: if size_of::<T>() == 1 { &SGR_8BPC } else { &SGR_16BPC },
    stride: SCRATCH_STRIDE as isize,
    w: c.w as i32,
    edges: c.edges,
    bitdepth_max: (1 << bit_depth) - 1,
    _p: std::marker::PhantomData,
  };
  let dst = c.p();
  let left = c.left.as_ptr();
  let lpf = c.lpf();
  let h = c.h as i32;
  // SAFETY: `Contract` provides dav1d's call contract for this unit; the
  // drivers keep every access inside it as dav1d's drivers do.
  unsafe {
    // dav1d lr_stripe: sgr[!!s0 + !!s1 * 2 - 1]
    match (s0 != 0, s1 != 0) {
      (true, false) => sgr_filter_5x5(&sgr, sink, dst, left, lpf, h, s0),
      (false, true) => sgr_filter_3x3(&sgr, sink, dst, left, lpf, h, s1),
      (true, true) => sgr_filter_mix(&sgr, sink, dst, left, lpf, h, s0, s1),
      (false, false) => unreachable!(),
    }
  }
}

struct Sgr<T: Pixel> {
  fns: &'static SgrFns,
  /// Row stride in pixels.
  stride: isize,
  w: i32,
  edges: i32,
  bitdepth_max: i32,
  _p: std::marker::PhantomData<T>,
}

impl<T: Pixel> Sgr<T> {
  fn byte_stride(&self) -> isize {
    self.stride * size_of::<T>() as isize
  }

  unsafe fn box3_row_h(
    &self, sumsq: *mut i32, sum: *mut i16, left: *const Left<T>, src: *const T,
  ) {
    (self.fns.box3_row_h)(
      sumsq,
      sum,
      left as *const u8,
      src as *const u8,
      self.w,
      self.edges,
    );
  }

  unsafe fn box5_row_h(
    &self, sumsq: *mut i32, sum: *mut i16, left: *const Left<T>, src: *const T,
  ) {
    (self.fns.box5_row_h)(
      sumsq,
      sum,
      left as *const u8,
      src as *const u8,
      self.w,
      self.edges,
    );
  }

  unsafe fn box35_row_h(
    &self, sumsq3: *mut i32, sum3: *mut i16, sumsq5: *mut i32, sum5: *mut i16,
    left: *const Left<T>, src: *const T,
  ) {
    (self.fns.box35_row_h)(
      sumsq3,
      sum3,
      sumsq5,
      sum5,
      left as *const u8,
      src as *const u8,
      self.w,
      self.edges,
    );
  }

  // dav1d: sgr_box3_vert_neon
  unsafe fn box3_vert(
    &self, sumsq: &mut [*mut i32; 3], sum: &mut [*mut i16; 3], aa: *mut i32,
    bb: *mut i16, s: u32,
  ) {
    (self.fns.box3_vert)(
      sumsq.as_mut_ptr(),
      sum.as_mut_ptr(),
      aa,
      bb,
      self.w,
      s as i32,
      self.bitdepth_max,
    );
    rotate(sumsq, sum, 3);
  }

  // dav1d: sgr_box5_vert_neon
  unsafe fn box5_vert(
    &self, sumsq: &mut [*mut i32; 5], sum: &mut [*mut i16; 5], aa: *mut i32,
    bb: *mut i16, s: u32,
  ) {
    (self.fns.box5_vert)(
      sumsq.as_mut_ptr(),
      sum.as_mut_ptr(),
      aa,
      bb,
      self.w,
      s as i32,
      self.bitdepth_max,
    );
    // dav1d: rotate5_x2
    sumsq.rotate_left(2);
    sum.rotate_left(2);
  }

  // dav1d: sgr_box3_hv_neon
  #[allow(clippy::too_many_arguments)]
  unsafe fn box3_hv(
    &self, sumsq: &mut [*mut i32; 3], sum: &mut [*mut i16; 3], aa: *mut i32,
    bb: *mut i16, left: *const Left<T>, src: *const T, s: u32,
  ) {
    self.box3_row_h(sumsq[2], sum[2], left, src);
    self.box3_vert(sumsq, sum, aa, bb, s);
  }
}

// dav1d: rotate_neon
fn rotate<A, B>(a: &mut [A], b: &mut [B], n: usize) {
  a[..n].rotate_left(1);
  b[..n].rotate_left(1);
}

/// What a driver does with the box filter outputs at each output row.
trait Sink<T: Pixel> {
  unsafe fn finish1(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a: &mut [*mut i32; 3],
    b: &mut [*mut i16; 3],
  );
  unsafe fn finish2(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a: &mut [*mut i32; 2],
    b: &mut [*mut i16; 2], h: i32,
  );
  #[allow(clippy::too_many_arguments)]
  unsafe fn finish_mix(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a5: &mut [*mut i32; 2],
    b5: &mut [*mut i16; 2], a3: &mut [*mut i32; 4], b3: &mut [*mut i16; 4],
    h: i32,
  );
}

/// The filter: dav1d's in-place weighting.
struct Apply {
  w0: i32,
  w1: i32,
}

impl<T: Pixel> Sink<T> for Apply {
  unsafe fn finish1(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a: &mut [*mut i32; 3],
    b: &mut [*mut i16; 3],
  ) {
    (sgr.fns.finish_weighted1)(
      dst as *mut u8,
      a.as_mut_ptr(),
      b.as_mut_ptr(),
      sgr.w,
      self.w1,
      sgr.bitdepth_max,
    );
  }

  unsafe fn finish2(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a: &mut [*mut i32; 2],
    b: &mut [*mut i16; 2], h: i32,
  ) {
    (sgr.fns.finish_weighted2)(
      dst as *mut u8,
      sgr.byte_stride(),
      a.as_mut_ptr(),
      b.as_mut_ptr(),
      sgr.w,
      h,
      self.w0,
      sgr.bitdepth_max,
    );
  }

  unsafe fn finish_mix(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a5: &mut [*mut i32; 2],
    b5: &mut [*mut i16; 2], a3: &mut [*mut i32; 4], b3: &mut [*mut i16; 4],
    h: i32,
  ) {
    let mut tmp5 = Aligned::<i16, { 2 * FILTER_OUT_STRIDE }>::new();
    let mut tmp3 = Aligned::<i16, { 2 * FILTER_OUT_STRIDE }>::new();
    (sgr.fns.finish_filter2_2rows)(
      tmp5.0.as_mut_ptr(),
      dst as *const u8,
      sgr.byte_stride(),
      a5.as_mut_ptr(),
      b5.as_mut_ptr(),
      sgr.w,
      h,
    );
    (sgr.fns.finish_filter1_2rows)(
      tmp3.0.as_mut_ptr(),
      dst as *const u8,
      sgr.byte_stride(),
      a3.as_mut_ptr(),
      b3.as_mut_ptr(),
      sgr.w,
      h,
    );
    let wt = Aligned::<i16, 2>([self.w0 as i16, self.w1 as i16]);
    (sgr.fns.weighted2)(
      dst as *mut u8,
      sgr.byte_stride(),
      tmp5.0.as_ptr(),
      tmp3.0.as_ptr(),
      sgr.w,
      h,
      wt.0.as_ptr(),
      sgr.bitdepth_max,
    );
  }
}

/// The encoder search: dav1d's filter outputs per row, the unit unchanged.
struct Collect<'a, T: Pixel, F> {
  y: usize,
  tmp5: Aligned<i16, { 2 * FILTER_OUT_STRIDE }>,
  tmp3: Aligned<i16, { 2 * FILTER_OUT_STRIDE }>,
  /// Saved outputs of the whole unit at stride `w`.
  t5: &'a mut [i16],
  t3: &'a mut [i16],
  rows: F,
  _p: std::marker::PhantomData<T>,
}

impl<T: Pixel, F> Collect<'_, T, F>
where
  F: FnMut(usize, &[T], &[i16], &[i16]),
{
  unsafe fn emit(
    &mut self, sgr: &Sgr<T>, dst: *mut T, h: i32, r5: bool, r3: bool,
  ) {
    let w = sgr.w as usize;
    for r in 0..h as usize {
      let u =
        std::slice::from_raw_parts(dst.offset(r as isize * sgr.stride), w);
      let t = r * FILTER_OUT_STRIDE..r * FILTER_OUT_STRIDE + w;
      let to = self.y * w..(self.y + 1) * w;
      let t5 = &mut self.t5[to.clone()];
      if r5 {
        t5.copy_from_slice(&self.tmp5.0[t.clone()]);
      } else {
        t5.fill(0);
      }
      let t3 = &mut self.t3[to];
      if r3 {
        t3.copy_from_slice(&self.tmp3.0[t]);
      } else {
        t3.fill(0);
      }
      (self.rows)(self.y, u, t5, t3);
      self.y += 1;
    }
  }
}

impl<T: Pixel, F> Sink<T> for Collect<'_, T, F>
where
  F: FnMut(usize, &[T], &[i16], &[i16]),
{
  unsafe fn finish1(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a: &mut [*mut i32; 3],
    b: &mut [*mut i16; 3],
  ) {
    // The two-row kernel always reads a fourth row of A and B; with h = 1
    // it only feeds the second output row, which is discarded.
    let mut a4 = [a[0], a[1], a[2], a[2]];
    let mut b4 = [b[0], b[1], b[2], b[2]];
    (sgr.fns.finish_filter1_2rows)(
      self.tmp3.0.as_mut_ptr(),
      dst as *const u8,
      sgr.byte_stride(),
      a4.as_mut_ptr(),
      b4.as_mut_ptr(),
      sgr.w,
      1,
    );
    self.emit(sgr, dst, 1, false, true);
  }

  unsafe fn finish2(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a: &mut [*mut i32; 2],
    b: &mut [*mut i16; 2], h: i32,
  ) {
    (sgr.fns.finish_filter2_2rows)(
      self.tmp5.0.as_mut_ptr(),
      dst as *const u8,
      sgr.byte_stride(),
      a.as_mut_ptr(),
      b.as_mut_ptr(),
      sgr.w,
      h,
    );
    self.emit(sgr, dst, h, true, false);
  }

  unsafe fn finish_mix(
    &mut self, sgr: &Sgr<T>, dst: *mut T, a5: &mut [*mut i32; 2],
    b5: &mut [*mut i16; 2], a3: &mut [*mut i32; 4], b3: &mut [*mut i16; 4],
    h: i32,
  ) {
    (sgr.fns.finish_filter2_2rows)(
      self.tmp5.0.as_mut_ptr(),
      dst as *const u8,
      sgr.byte_stride(),
      a5.as_mut_ptr(),
      b5.as_mut_ptr(),
      sgr.w,
      h,
    );
    (sgr.fns.finish_filter1_2rows)(
      self.tmp3.0.as_mut_ptr(),
      dst as *const u8,
      sgr.byte_stride(),
      a3.as_mut_ptr(),
      b3.as_mut_ptr(),
      sgr.w,
      h,
    );
    self.emit(sgr, dst, h, true, true);
  }
}

// dav1d: sgr_finish1_neon
unsafe fn sgr_finish1<T: Pixel, S: Sink<T>>(
  sgr: &Sgr<T>, sink: &mut S, dst: &mut *mut T, a: &mut [*mut i32; 3],
  b: &mut [*mut i16; 3],
) {
  sink.finish1(sgr, *dst, a, b);
  *dst = dst.offset(sgr.stride);
  rotate(a, b, 3);
}

// dav1d: sgr_finish2_neon
unsafe fn sgr_finish2<T: Pixel, S: Sink<T>>(
  sgr: &Sgr<T>, sink: &mut S, dst: &mut *mut T, a: &mut [*mut i32; 2],
  b: &mut [*mut i16; 2], h: i32,
) {
  sink.finish2(sgr, *dst, a, b, h);
  *dst = dst.offset(2 * sgr.stride);
  rotate(a, b, 2);
}

// dav1d: sgr_finish_mix_neon
#[allow(clippy::too_many_arguments)]
unsafe fn sgr_finish_mix<T: Pixel, S: Sink<T>>(
  sgr: &Sgr<T>, sink: &mut S, dst: &mut *mut T, a5: &mut [*mut i32; 2],
  b5: &mut [*mut i16; 2], a3: &mut [*mut i32; 4], b3: &mut [*mut i16; 4],
  h: i32,
) {
  sink.finish_mix(sgr, *dst, a5, b5, a3, b3, h);
  *dst = dst.offset(h as isize * sgr.stride);
  rotate(a5, b5, 2);
  rotate(a3, b3, 4);
}

/// Row buffers of `n` rows at dav1d's `ARM_BUF_STRIDE`.
struct Rows<const N: usize> {
  sumsq: Aligned<i32, N>,
  sum: Aligned<i16, N>,
}

impl<const N: usize> Rows<N> {
  fn new() -> Self {
    Rows { sumsq: Aligned::new(), sum: Aligned::new() }
  }

  fn ptrs<const R: usize>(&mut self) -> ([*mut i32; R], [*mut i16; R]) {
    let sq = self.sumsq.0.as_mut_ptr();
    let s = self.sum.0.as_mut_ptr();
    // SAFETY: N is BUF_STRIDE * R + 16.
    unsafe {
      (
        std::array::from_fn(|i| sq.add(i * BUF_STRIDE)),
        std::array::from_fn(|i| s.add(i * BUF_STRIDE)),
      )
    }
  }
}

const BUF2: usize = BUF_STRIDE * 2 + 16;
const BUF3: usize = BUF_STRIDE * 3 + 16;
const BUF4: usize = BUF_STRIDE * 4 + 16;
const BUF5: usize = BUF_STRIDE * 5 + 16;

enum Tail {
  Bottom,
  Vert1,
  Vert2,
  Odd,
}

// dav1d: sgr_filter_3x3_neon
unsafe fn sgr_filter_3x3<T: Pixel, S: Sink<T>>(
  sgr: &Sgr<T>, sink: &mut S, mut dst: *mut T, mut left: *const Left<T>,
  mut lpf: *const T, mut h: i32, s1: u32,
) {
  let stride = sgr.stride;
  let edges = sgr.edges;
  let mut sums = Rows::<BUF3>::new();
  let (sumsq_rows, sum_rows) = sums.ptrs::<3>();
  let mut sumsq_ptrs: [*mut i32; 3];
  let mut sum_ptrs: [*mut i16; 3];

  let mut ab = Rows::<BUF3>::new();
  let (mut a_ptrs, mut b_ptrs) = ab.ptrs::<3>();
  let mut src = dst as *const T;
  let mut lpf_bottom = lpf.offset(6 * stride);

  let tail = 'body: {
    if edges & LR_HAVE_TOP != 0 {
      sumsq_ptrs = sumsq_rows;
      sum_ptrs = sum_rows;

      sgr.box3_row_h(sumsq_rows[0], sum_rows[0], std::ptr::null(), lpf);
      lpf = lpf.offset(stride);
      sgr.box3_row_h(sumsq_rows[1], sum_rows[1], std::ptr::null(), lpf);

      sgr.box3_hv(
        &mut sumsq_ptrs,
        &mut sum_ptrs,
        a_ptrs[2],
        b_ptrs[2],
        left,
        src,
        s1,
      );
      left = left.add(1);
      src = src.offset(stride);
      rotate(&mut a_ptrs, &mut b_ptrs, 3);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert1;
      }

      sgr.box3_hv(
        &mut sumsq_ptrs,
        &mut sum_ptrs,
        a_ptrs[2],
        b_ptrs[2],
        left,
        src,
        s1,
      );
      left = left.add(1);
      src = src.offset(stride);
      rotate(&mut a_ptrs, &mut b_ptrs, 3);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert2;
      }
    } else {
      sumsq_ptrs = [sumsq_rows[0]; 3];
      sum_ptrs = [sum_rows[0]; 3];

      sgr.box3_row_h(sumsq_rows[0], sum_rows[0], left, src);
      left = left.add(1);
      src = src.offset(stride);

      sgr.box3_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[2], b_ptrs[2], s1);
      rotate(&mut a_ptrs, &mut b_ptrs, 3);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert1;
      }

      sumsq_ptrs[2] = sumsq_rows[1];
      sum_ptrs[2] = sum_rows[1];

      sgr.box3_hv(
        &mut sumsq_ptrs,
        &mut sum_ptrs,
        a_ptrs[2],
        b_ptrs[2],
        left,
        src,
        s1,
      );
      left = left.add(1);
      src = src.offset(stride);
      rotate(&mut a_ptrs, &mut b_ptrs, 3);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert2;
      }

      sumsq_ptrs[2] = sumsq_rows[2];
      sum_ptrs[2] = sum_rows[2];
    }

    loop {
      sgr.box3_hv(
        &mut sumsq_ptrs,
        &mut sum_ptrs,
        a_ptrs[2],
        b_ptrs[2],
        left,
        src,
        s1,
      );
      left = left.add(1);
      src = src.offset(stride);

      sgr_finish1(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs);
      h -= 1;
      if h <= 0 {
        break;
      }
    }

    if edges & LR_HAVE_BOTTOM == 0 {
      break 'body Tail::Vert2;
    }
    Tail::Bottom
  };

  match tail {
    Tail::Bottom => {
      sgr.box3_hv(
        &mut sumsq_ptrs,
        &mut sum_ptrs,
        a_ptrs[2],
        b_ptrs[2],
        std::ptr::null(),
        lpf_bottom,
        s1,
      );
      lpf_bottom = lpf_bottom.offset(stride);

      sgr_finish1(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs);

      sgr.box3_hv(
        &mut sumsq_ptrs,
        &mut sum_ptrs,
        a_ptrs[2],
        b_ptrs[2],
        std::ptr::null(),
        lpf_bottom,
        s1,
      );

      sgr_finish1(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs);
      return;
    }
    Tail::Vert2 => {
      sumsq_ptrs[2] = sumsq_ptrs[1];
      sum_ptrs[2] = sum_ptrs[1];
      sgr.box3_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[2], b_ptrs[2], s1);

      sgr_finish1(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs);
    }
    Tail::Vert1 => {
      sumsq_ptrs[2] = sumsq_ptrs[1];
      sum_ptrs[2] = sum_ptrs[1];
      sgr.box3_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[2], b_ptrs[2], s1);
      rotate(&mut a_ptrs, &mut b_ptrs, 3);
    }
    Tail::Odd => unreachable!(),
  }

  // output_1:
  sumsq_ptrs[2] = sumsq_ptrs[1];
  sum_ptrs[2] = sum_ptrs[1];
  sgr.box3_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[2], b_ptrs[2], s1);

  sgr_finish1(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs);
}

// dav1d: sgr_filter_5x5_neon
unsafe fn sgr_filter_5x5<T: Pixel, S: Sink<T>>(
  sgr: &Sgr<T>, sink: &mut S, mut dst: *mut T, mut left: *const Left<T>,
  mut lpf: *const T, mut h: i32, s0: u32,
) {
  let stride = sgr.stride;
  let edges = sgr.edges;
  let mut sums = Rows::<BUF5>::new();
  let (sumsq_rows, sum_rows) = sums.ptrs::<5>();
  let mut sumsq_ptrs: [*mut i32; 5];
  let mut sum_ptrs: [*mut i16; 5];

  let mut ab = Rows::<BUF2>::new();
  let (mut a_ptrs, mut b_ptrs) = ab.ptrs::<2>();
  let mut src = dst as *const T;
  let mut lpf_bottom = lpf.offset(6 * stride);

  let tail = 'body: {
    if edges & LR_HAVE_TOP != 0 {
      sumsq_ptrs = [
        sumsq_rows[0],
        sumsq_rows[0],
        sumsq_rows[1],
        sumsq_rows[2],
        sumsq_rows[3],
      ];
      sum_ptrs =
        [sum_rows[0], sum_rows[0], sum_rows[1], sum_rows[2], sum_rows[3]];

      sgr.box5_row_h(sumsq_rows[0], sum_rows[0], std::ptr::null(), lpf);
      lpf = lpf.offset(stride);
      sgr.box5_row_h(sumsq_rows[1], sum_rows[1], std::ptr::null(), lpf);

      sgr.box5_row_h(sumsq_rows[2], sum_rows[2], left, src);
      left = left.add(1);
      src = src.offset(stride);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert1;
      }

      sgr.box5_row_h(sumsq_rows[3], sum_rows[3], left, src);
      left = left.add(1);
      src = src.offset(stride);
      sgr.box5_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[1], b_ptrs[1], s0);
      rotate(&mut a_ptrs, &mut b_ptrs, 2);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert2;
      }

      // ptrs are rotated by 2; both [3] and [4] now point at rows[0]; set
      // one of them to point at the previously unused rows[4].
      sumsq_ptrs[3] = sumsq_rows[4];
      sum_ptrs[3] = sum_rows[4];
    } else {
      sumsq_ptrs = [sumsq_rows[0]; 5];
      sum_ptrs = [sum_rows[0]; 5];

      sgr.box5_row_h(sumsq_rows[0], sum_rows[0], left, src);
      left = left.add(1);
      src = src.offset(stride);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert1;
      }

      sumsq_ptrs[4] = sumsq_rows[1];
      sum_ptrs[4] = sum_rows[1];

      sgr.box5_row_h(sumsq_rows[1], sum_rows[1], left, src);
      left = left.add(1);
      src = src.offset(stride);

      sgr.box5_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[1], b_ptrs[1], s0);
      rotate(&mut a_ptrs, &mut b_ptrs, 2);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert2;
      }

      sumsq_ptrs[3] = sumsq_rows[2];
      sumsq_ptrs[4] = sumsq_rows[3];
      sum_ptrs[3] = sum_rows[2];
      sum_ptrs[4] = sum_rows[3];

      sgr.box5_row_h(sumsq_rows[2], sum_rows[2], left, src);
      left = left.add(1);
      src = src.offset(stride);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Odd;
      }

      sgr.box5_row_h(sumsq_rows[3], sum_rows[3], left, src);
      left = left.add(1);
      src = src.offset(stride);

      sgr.box5_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[1], b_ptrs[1], s0);
      sgr_finish2(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs, 2);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert2;
      }

      // ptrs are rotated by 2; both [3] and [4] now point at rows[0]; set
      // one of them to point at the previously unused rows[4].
      sumsq_ptrs[3] = sumsq_rows[4];
      sum_ptrs[3] = sum_rows[4];
    }

    loop {
      sgr.box5_row_h(sumsq_ptrs[3], sum_ptrs[3], left, src);
      left = left.add(1);
      src = src.offset(stride);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Odd;
      }

      sgr.box5_row_h(sumsq_ptrs[4], sum_ptrs[4], left, src);
      left = left.add(1);
      src = src.offset(stride);

      sgr.box5_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[1], b_ptrs[1], s0);
      sgr_finish2(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs, 2);
      h -= 1;
      if h <= 0 {
        break;
      }
    }

    if edges & LR_HAVE_BOTTOM == 0 {
      break 'body Tail::Vert2;
    }
    Tail::Bottom
  };

  // Each arm ends at output_2 (true) or output_1 (false).
  let output_2 = match tail {
    Tail::Bottom => {
      sgr.box5_row_h(sumsq_ptrs[3], sum_ptrs[3], std::ptr::null(), lpf_bottom);
      lpf_bottom = lpf_bottom.offset(stride);
      sgr.box5_row_h(sumsq_ptrs[4], sum_ptrs[4], std::ptr::null(), lpf_bottom);
      true
    }
    Tail::Vert2 => {
      // Duplicate the last row twice more
      sumsq_ptrs[3] = sumsq_ptrs[2];
      sumsq_ptrs[4] = sumsq_ptrs[2];
      sum_ptrs[3] = sum_ptrs[2];
      sum_ptrs[4] = sum_ptrs[2];
      true
    }
    Tail::Odd => {
      // Copy the last row as padding once
      sumsq_ptrs[4] = sumsq_ptrs[3];
      sum_ptrs[4] = sum_ptrs[3];

      sgr.box5_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[1], b_ptrs[1], s0);
      sgr_finish2(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs, 2);
      false
    }
    Tail::Vert1 => {
      // Copy the last row as padding once
      sumsq_ptrs[4] = sumsq_ptrs[3];
      sum_ptrs[4] = sum_ptrs[3];

      sgr.box5_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[1], b_ptrs[1], s0);
      rotate(&mut a_ptrs, &mut b_ptrs, 2);
      false
    }
  };

  if output_2 {
    sgr.box5_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[1], b_ptrs[1], s0);
    sgr_finish2(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs, 2);
    return;
  }

  // output_1:
  // Duplicate the last row twice more
  sumsq_ptrs[3] = sumsq_ptrs[2];
  sumsq_ptrs[4] = sumsq_ptrs[2];
  sum_ptrs[3] = sum_ptrs[2];
  sum_ptrs[4] = sum_ptrs[2];

  sgr.box5_vert(&mut sumsq_ptrs, &mut sum_ptrs, a_ptrs[1], b_ptrs[1], s0);
  // Output only one row
  sgr_finish2(sgr, sink, &mut dst, &mut a_ptrs, &mut b_ptrs, 1);
}

// dav1d: sgr_filter_mix_neon
#[allow(clippy::too_many_arguments)]
unsafe fn sgr_filter_mix<T: Pixel, S: Sink<T>>(
  sgr: &Sgr<T>, sink: &mut S, mut dst: *mut T, mut left: *const Left<T>,
  mut lpf: *const T, mut h: i32, s0: u32, s1: u32,
) {
  let stride = sgr.stride;
  let edges = sgr.edges;
  let mut sums5 = Rows::<BUF5>::new();
  let (sumsq5_rows, sum5_rows) = sums5.ptrs::<5>();
  let mut sumsq5_ptrs: [*mut i32; 5];
  let mut sum5_ptrs: [*mut i16; 5];
  let mut sums3 = Rows::<BUF3>::new();
  let (sumsq3_rows, sum3_rows) = sums3.ptrs::<3>();
  let mut sumsq3_ptrs: [*mut i32; 3];
  let mut sum3_ptrs: [*mut i16; 3];

  let mut ab5 = Rows::<BUF2>::new();
  let (mut a5_ptrs, mut b5_ptrs) = ab5.ptrs::<2>();
  let mut ab3 = Rows::<BUF4>::new();
  let (mut a3_ptrs, mut b3_ptrs) = ab3.ptrs::<4>();
  let mut src = dst as *const T;
  let mut lpf_bottom = lpf.offset(6 * stride);

  let tail = 'body: {
    if edges & LR_HAVE_TOP != 0 {
      sumsq5_ptrs = [
        sumsq5_rows[0],
        sumsq5_rows[0],
        sumsq5_rows[1],
        sumsq5_rows[2],
        sumsq5_rows[3],
      ];
      sum5_ptrs =
        [sum5_rows[0], sum5_rows[0], sum5_rows[1], sum5_rows[2], sum5_rows[3]];

      sumsq3_ptrs = sumsq3_rows;
      sum3_ptrs = sum3_rows;

      sgr.box35_row_h(
        sumsq3_rows[0],
        sum3_rows[0],
        sumsq5_rows[0],
        sum5_rows[0],
        std::ptr::null(),
        lpf,
      );
      lpf = lpf.offset(stride);
      sgr.box35_row_h(
        sumsq3_rows[1],
        sum3_rows[1],
        sumsq5_rows[1],
        sum5_rows[1],
        std::ptr::null(),
        lpf,
      );

      sgr.box35_row_h(
        sumsq3_rows[2],
        sum3_rows[2],
        sumsq5_rows[2],
        sum5_rows[2],
        left,
        src,
      );
      left = left.add(1);
      src = src.offset(stride);

      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert1;
      }

      sgr.box35_row_h(
        sumsq3_ptrs[2],
        sum3_ptrs[2],
        sumsq5_rows[3],
        sum5_rows[3],
        left,
        src,
      );
      left = left.add(1);
      src = src.offset(stride);
      sgr.box5_vert(
        &mut sumsq5_ptrs,
        &mut sum5_ptrs,
        a5_ptrs[1],
        b5_ptrs[1],
        s0,
      );
      rotate(&mut a5_ptrs, &mut b5_ptrs, 2);
      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert2;
      }

      // ptrs are rotated by 2; both [3] and [4] now point at rows[0]; set
      // one of them to point at the previously unused rows[4].
      sumsq5_ptrs[3] = sumsq5_rows[4];
      sum5_ptrs[3] = sum5_rows[4];
    } else {
      sumsq5_ptrs = [sumsq5_rows[0]; 5];
      sum5_ptrs = [sum5_rows[0]; 5];

      sumsq3_ptrs = [sumsq3_rows[0]; 3];
      sum3_ptrs = [sum3_rows[0]; 3];

      sgr.box35_row_h(
        sumsq3_rows[0],
        sum3_rows[0],
        sumsq5_rows[0],
        sum5_rows[0],
        left,
        src,
      );
      left = left.add(1);
      src = src.offset(stride);

      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert1;
      }

      sumsq5_ptrs[4] = sumsq5_rows[1];
      sum5_ptrs[4] = sum5_rows[1];

      sumsq3_ptrs[2] = sumsq3_rows[1];
      sum3_ptrs[2] = sum3_rows[1];

      sgr.box35_row_h(
        sumsq3_rows[1],
        sum3_rows[1],
        sumsq5_rows[1],
        sum5_rows[1],
        left,
        src,
      );
      left = left.add(1);
      src = src.offset(stride);

      sgr.box5_vert(
        &mut sumsq5_ptrs,
        &mut sum5_ptrs,
        a5_ptrs[1],
        b5_ptrs[1],
        s0,
      );
      rotate(&mut a5_ptrs, &mut b5_ptrs, 2);
      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert2;
      }

      sumsq5_ptrs[3] = sumsq5_rows[2];
      sumsq5_ptrs[4] = sumsq5_rows[3];
      sum5_ptrs[3] = sum5_rows[2];
      sum5_ptrs[4] = sum5_rows[3];

      sumsq3_ptrs[2] = sumsq3_rows[2];
      sum3_ptrs[2] = sum3_rows[2];

      sgr.box35_row_h(
        sumsq3_rows[2],
        sum3_rows[2],
        sumsq5_rows[2],
        sum5_rows[2],
        left,
        src,
      );
      left = left.add(1);
      src = src.offset(stride);

      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Odd;
      }

      sgr.box35_row_h(
        sumsq3_ptrs[2],
        sum3_ptrs[2],
        sumsq5_rows[3],
        sum5_rows[3],
        left,
        src,
      );
      left = left.add(1);
      src = src.offset(stride);

      sgr.box5_vert(
        &mut sumsq5_ptrs,
        &mut sum5_ptrs,
        a5_ptrs[1],
        b5_ptrs[1],
        s0,
      );
      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      sgr_finish_mix(
        sgr,
        sink,
        &mut dst,
        &mut a5_ptrs,
        &mut b5_ptrs,
        &mut a3_ptrs,
        &mut b3_ptrs,
        2,
      );

      h -= 1;
      if h <= 0 {
        break 'body Tail::Vert2;
      }

      // ptrs are rotated by 2; both [3] and [4] now point at rows[0]; set
      // one of them to point at the previously unused rows[4].
      sumsq5_ptrs[3] = sumsq5_rows[4];
      sum5_ptrs[3] = sum5_rows[4];
    }

    loop {
      sgr.box35_row_h(
        sumsq3_ptrs[2],
        sum3_ptrs[2],
        sumsq5_ptrs[3],
        sum5_ptrs[3],
        left,
        src,
      );
      left = left.add(1);
      src = src.offset(stride);

      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);

      h -= 1;
      if h <= 0 {
        break 'body Tail::Odd;
      }

      sgr.box35_row_h(
        sumsq3_ptrs[2],
        sum3_ptrs[2],
        sumsq5_ptrs[4],
        sum5_ptrs[4],
        left,
        src,
      );
      left = left.add(1);
      src = src.offset(stride);

      sgr.box5_vert(
        &mut sumsq5_ptrs,
        &mut sum5_ptrs,
        a5_ptrs[1],
        b5_ptrs[1],
        s0,
      );
      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      sgr_finish_mix(
        sgr,
        sink,
        &mut dst,
        &mut a5_ptrs,
        &mut b5_ptrs,
        &mut a3_ptrs,
        &mut b3_ptrs,
        2,
      );
      h -= 1;
      if h <= 0 {
        break;
      }
    }

    if edges & LR_HAVE_BOTTOM == 0 {
      break 'body Tail::Vert2;
    }
    Tail::Bottom
  };

  // Each arm ends at output_2 (true) or output_1 (false).
  let output_2 = match tail {
    Tail::Bottom => {
      sgr.box35_row_h(
        sumsq3_ptrs[2],
        sum3_ptrs[2],
        sumsq5_ptrs[3],
        sum5_ptrs[3],
        std::ptr::null(),
        lpf_bottom,
      );
      lpf_bottom = lpf_bottom.offset(stride);
      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);

      sgr.box35_row_h(
        sumsq3_ptrs[2],
        sum3_ptrs[2],
        sumsq5_ptrs[4],
        sum5_ptrs[4],
        std::ptr::null(),
        lpf_bottom,
      );
      true
    }
    Tail::Vert2 => {
      // Duplicate the last row twice more
      sumsq5_ptrs[3] = sumsq5_ptrs[2];
      sumsq5_ptrs[4] = sumsq5_ptrs[2];
      sum5_ptrs[3] = sum5_ptrs[2];
      sum5_ptrs[4] = sum5_ptrs[2];

      sumsq3_ptrs[2] = sumsq3_ptrs[1];
      sum3_ptrs[2] = sum3_ptrs[1];
      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);

      sumsq3_ptrs[2] = sumsq3_ptrs[1];
      sum3_ptrs[2] = sum3_ptrs[1];
      true
    }
    Tail::Odd => {
      // Copy the last row as padding once
      sumsq5_ptrs[4] = sumsq5_ptrs[3];
      sum5_ptrs[4] = sum5_ptrs[3];

      sumsq3_ptrs[2] = sumsq3_ptrs[1];
      sum3_ptrs[2] = sum3_ptrs[1];

      sgr.box5_vert(
        &mut sumsq5_ptrs,
        &mut sum5_ptrs,
        a5_ptrs[1],
        b5_ptrs[1],
        s0,
      );
      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      sgr_finish_mix(
        sgr,
        sink,
        &mut dst,
        &mut a5_ptrs,
        &mut b5_ptrs,
        &mut a3_ptrs,
        &mut b3_ptrs,
        2,
      );
      false
    }
    Tail::Vert1 => {
      // Copy the last row as padding once
      sumsq5_ptrs[4] = sumsq5_ptrs[3];
      sum5_ptrs[4] = sum5_ptrs[3];

      sumsq3_ptrs[2] = sumsq3_ptrs[1];
      sum3_ptrs[2] = sum3_ptrs[1];

      sgr.box5_vert(
        &mut sumsq5_ptrs,
        &mut sum5_ptrs,
        a5_ptrs[1],
        b5_ptrs[1],
        s0,
      );
      rotate(&mut a5_ptrs, &mut b5_ptrs, 2);
      sgr.box3_vert(
        &mut sumsq3_ptrs,
        &mut sum3_ptrs,
        a3_ptrs[3],
        b3_ptrs[3],
        s1,
      );
      rotate(&mut a3_ptrs, &mut b3_ptrs, 4);
      false
    }
  };

  if output_2 {
    sgr.box5_vert(
      &mut sumsq5_ptrs,
      &mut sum5_ptrs,
      a5_ptrs[1],
      b5_ptrs[1],
      s0,
    );
    sgr.box3_vert(
      &mut sumsq3_ptrs,
      &mut sum3_ptrs,
      a3_ptrs[3],
      b3_ptrs[3],
      s1,
    );
    sgr_finish_mix(
      sgr,
      sink,
      &mut dst,
      &mut a5_ptrs,
      &mut b5_ptrs,
      &mut a3_ptrs,
      &mut b3_ptrs,
      2,
    );
    return;
  }

  // output_1:
  // Duplicate the last row twice more
  sumsq5_ptrs[3] = sumsq5_ptrs[2];
  sumsq5_ptrs[4] = sumsq5_ptrs[2];
  sum5_ptrs[3] = sum5_ptrs[2];
  sum5_ptrs[4] = sum5_ptrs[2];

  sumsq3_ptrs[2] = sumsq3_ptrs[1];
  sum3_ptrs[2] = sum3_ptrs[1];

  sgr.box5_vert(&mut sumsq5_ptrs, &mut sum5_ptrs, a5_ptrs[1], b5_ptrs[1], s0);
  sgr.box3_vert(&mut sumsq3_ptrs, &mut sum3_ptrs, a3_ptrs[3], b3_ptrs[3], s1);
  rotate(&mut a3_ptrs, &mut b3_ptrs, 4);
  // Output only one row
  sgr_finish_mix(
    sgr,
    sink,
    &mut dst,
    &mut a5_ptrs,
    &mut b5_ptrs,
    &mut a3_ptrs,
    &mut b3_ptrs,
    1,
  );
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::asm::aarch64::dist::abi::check;

  fn abi_depth<T: Pixel>(bit_depth: usize, label: &str) {
    const W: usize = 64;
    const H: usize = 4;
    let mut plane = Plane::<T>::new(W + 32, H + 16, 0, 0, 32, 32);
    for (i, v) in plane.data.iter_mut().enumerate() {
      *v = T::cast_from((i * 37) & 0xff);
    }
    let unit =
      LrUnit { x: 8, y: 4, w: W, h: H, crop_w: W + 24, crop_h: H + 12 };
    assert_eq!(Contract::<T>::edges(&unit), 15);
    let mut scratch = LrScratch::<T>::default();
    scratch.c.load(&plane, &plane, &unit);
    let c = &mut scratch.c;
    let stride = (SCRATCH_STRIDE * size_of::<T>()) as isize;
    let p = c.p() as usize;
    let left = c.left.as_ptr() as usize;
    let lpf = c.lpf() as usize;
    let bdmax = (1usize << bit_depth) - 1;
    let hbd = size_of::<T>() > 1;
    let sgr = if hbd { &SGR_16BPC } else { &SGR_8BPC };

    let filter = Aligned::<[i16; 8], 2>([
      [1, -2, 3, 124, 3, -2, 1, 0],
      [2, -3, 5, 120, 5, -3, 2, 0],
    ]);
    let wieners: [(WienerFn, &str); 2] = if hbd {
      [
        (rav1e_wiener_filter7_16bpc_neon, "wiener7"),
        (rav1e_wiener_filter5_16bpc_neon, "wiener5"),
      ]
    } else {
      [
        (rav1e_wiener_filter7_8bpc_neon, "wiener7"),
        (rav1e_wiener_filter5_8bpc_neon, "wiener5"),
      ]
    };
    for (kernel, name) in wieners {
      let args = [
        p,
        stride as usize,
        left,
        lpf,
        W,
        H,
        filter.0.as_ptr() as usize,
        15,
        bdmax,
      ];
      // SAFETY: The contract covers a W by H unit with all edges.
      unsafe { check(kernel as *const (), args, &format!("{label} {name}")) };
    }

    let mut s5 = Rows::<BUF5>::new();
    let (sq5, sm5) = s5.ptrs::<5>();
    let mut s3 = Rows::<BUF3>::new();
    let (sq3, sm3) = s3.ptrs::<3>();
    let rows_h: [(BoxRowFn, &str, *mut i32, *mut i16); 2] = [
      (sgr.box3_row_h, "box3_row_h", sq3[0], sm3[0]),
      (sgr.box5_row_h, "box5_row_h", sq5[0], sm5[0]),
    ];
    for (kernel, name, sq, sm) in rows_h {
      let args = [sq as usize, sm as usize, left, p, W, 15];
      // SAFETY: The row buffers hold BUF_STRIDE entries.
      unsafe { check(kernel as *const (), args, &format!("{label} {name}")) };
    }
    let args = [
      sq3[1] as usize,
      sm3[1] as usize,
      sq5[1] as usize,
      sm5[1] as usize,
      left,
      p,
      W,
      15,
    ];
    // SAFETY: As above.
    unsafe {
      check(
        sgr.box35_row_h as *const (),
        args,
        &format!("{label} box35_row_h"),
      )
    };

    let mut ab = Rows::<BUF4>::new();
    let (mut a, mut b) = ab.ptrs::<4>();
    let (mut sq3p, mut sm3p) = (sq3, sm3);
    let (mut sq5p, mut sm5p) = (sq5, sm5);
    let verts: [(BoxVertFn, &str, usize, usize, u32); 2] = [
      (
        sgr.box3_vert,
        "box3_vert",
        sq3p.as_mut_ptr() as usize,
        sm3p.as_mut_ptr() as usize,
        SGRPROJ_PARAMS_S[0][1],
      ),
      (
        sgr.box5_vert,
        "box5_vert",
        sq5p.as_mut_ptr() as usize,
        sm5p.as_mut_ptr() as usize,
        SGRPROJ_PARAMS_S[0][0],
      ),
    ];
    for (kernel, name, sq, sm, s) in verts {
      let args = [sq, sm, a[0] as usize, b[0] as usize, W, s as usize, bdmax];
      // SAFETY: The pointer arrays name live row buffers.
      unsafe { check(kernel as *const (), args, &format!("{label} {name}")) };
    }

    let a_ptrs = a.as_mut_ptr() as usize;
    let b_ptrs = b.as_mut_ptr() as usize;
    let args = [p, a_ptrs, b_ptrs, W, 40, bdmax];
    // SAFETY: finish_weighted1 reads three A and B rows.
    unsafe {
      check(
        sgr.finish_weighted1 as *const (),
        args,
        &format!("{label} finish_weighted1"),
      )
    };
    let args = [p, stride as usize, a_ptrs, b_ptrs, W, 2, 40, bdmax];
    // SAFETY: finish_weighted2 reads two A and B rows and writes two rows.
    unsafe {
      check(
        sgr.finish_weighted2 as *const (),
        args,
        &format!("{label} finish_weighted2"),
      )
    };
    let mut t1 = Aligned::<i16, { 2 * FILTER_OUT_STRIDE }>::new();
    let mut t2 = Aligned::<i16, { 2 * FILTER_OUT_STRIDE }>::new();
    let finishes: [(FinishFilterFn, &str, usize); 2] = [
      (
        sgr.finish_filter1_2rows,
        "finish_filter1_2rows",
        t1.0.as_mut_ptr() as usize,
      ),
      (
        sgr.finish_filter2_2rows,
        "finish_filter2_2rows",
        t2.0.as_mut_ptr() as usize,
      ),
    ];
    for (kernel, name, tmp) in finishes {
      let args = [tmp, p, stride as usize, a_ptrs, b_ptrs, W, 2];
      // SAFETY: The filters read up to four A and B rows and write two
      // FILTER_OUT_STRIDE rows.
      unsafe { check(kernel as *const (), args, &format!("{label} {name}")) };
    }
    let wt = Aligned::<i16, 2>([30, 40]);
    let args = [
      p,
      stride as usize,
      t1.0.as_ptr() as usize,
      t2.0.as_ptr() as usize,
      W,
      2,
      wt.0.as_ptr() as usize,
      bdmax,
    ];
    // SAFETY: weighted2 reads two rows of each output and writes two rows.
    unsafe {
      check(sgr.weighted2 as *const (), args, &format!("{label} weighted2"))
    };
    let _ = (&mut sq3p, &mut sm3p, &mut sq5p, &mut sm5p, &mut a, &mut b);
  }

  #[test]
  fn lrf_abi() {
    abi_depth::<u8>(8, "8-bit");
    abi_depth::<u16>(10, "10-bit");
    abi_depth::<u16>(12, "12-bit");
  }
}
