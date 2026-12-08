// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Psychovisual rate-distortion ("AC bias").
//!
//! A candidate's distortion gains a term for the gap between the AC
//! energy of the source and of the reconstruction, so the encoder keeps
//! texture and grain instead of smoothing it away.

use crate::frame::Frame;
use crate::tiling::PlaneRegion;
use crate::util::{CastFromPrimitive, Pixel};

// SAH: default ac_bias.
const AC_BIAS: f64 = 1.0;

/// The AC bias for a frame.
// SAH: get_effective_ac_bias
pub fn effective_ac_bias(is_intra_only: bool, temporal_layer: u64) -> f64 {
  if is_intra_only {
    return AC_BIAS * 0.3;
  }
  match temporal_layer {
    0 => AC_BIAS * 0.6,
    1 => AC_BIAS * 0.8,
    2 => AC_BIAS * 0.9,
    _ => AC_BIAS,
  }
}

// The transforms below keep each row of a block in one fixed-size array and
// apply every butterfly to whole rows, so the compiler can map the passes onto
// vector registers. The arithmetic per coefficient is the reference's.

/// One 4-point pass of the 4x4 Hadamard transform over rows `r`, with the
/// reference's halving after the first stage.
// SAH: hadamard_col4 (svt_aom_hadamard_4x4_c)
#[inline(always)]
fn hadamard4_rows(r: &[[i32; 4]; 4]) -> [[i32; 4]; 4] {
  let mut out = [[0i32; 4]; 4];
  for x in 0..4 {
    let b0 = (r[0][x] + r[1][x]) >> 1;
    let b1 = (r[0][x] - r[1][x]) >> 1;
    let b2 = (r[2][x] + r[3][x]) >> 1;
    let b3 = (r[2][x] - r[3][x]) >> 1;
    out[0][x] = b0 + b2;
    out[1][x] = b1 + b3;
    out[2][x] = b0 - b2;
    out[3][x] = b1 - b3;
  }
  out
}

#[inline(always)]
fn transpose<const N: usize>(m: &[[i32; N]; N]) -> [[i32; N]; N] {
  std::array::from_fn(|y| std::array::from_fn(|x| m[x][y]))
}

/// AC energy of a 4x4 block given as rows.
// SAH: psy_energy_4x4_c, highbd_psy_energy_4x4_c
#[inline(always)]
fn energy_4x4_rows(rows: &[[i32; 4]; 4]) -> i32 {
  // The reference transforms columns first, then the first-pass outputs.
  let out = hadamard4_rows(&transpose(&hadamard4_rows(rows)));
  let satd: i32 = out.iter().flatten().map(|c| c.abs()).sum();
  (satd << 1) - out[0][0]
}

/// One 8-point pass of the 8x8 Hadamard transform over rows `r`. The output
/// order differs from the reference's; only the sum of magnitudes and the
/// DC term are used, and neither depends on it.
// SAH: hadamard_col8 (svt_aom_hadamard_8x8_c, svt_aom_highbd_hadamard_8x8_c)
#[inline(always)]
fn hadamard8_rows(r: &[[i32; 8]; 8]) -> [[i32; 8]; 8] {
  let mut out = [[0i32; 8]; 8];
  for x in 0..8 {
    let b0 = r[0][x] + r[1][x];
    let b1 = r[0][x] - r[1][x];
    let b2 = r[2][x] + r[3][x];
    let b3 = r[2][x] - r[3][x];
    let b4 = r[4][x] + r[5][x];
    let b5 = r[4][x] - r[5][x];
    let b6 = r[6][x] + r[7][x];
    let b7 = r[6][x] - r[7][x];
    let c0 = b0 + b2;
    let c1 = b1 + b3;
    let c2 = b0 - b2;
    let c3 = b1 - b3;
    let c4 = b4 + b6;
    let c5 = b5 + b7;
    let c6 = b4 - b6;
    let c7 = b5 - b7;
    out[0][x] = c0 + c4;
    out[1][x] = c0 - c4;
    out[2][x] = c1 + c5;
    out[3][x] = c1 - c5;
    out[4][x] = c2 + c6;
    out[5][x] = c2 - c6;
    out[6][x] = c3 + c7;
    out[7][x] = c3 - c7;
  }
  out
}

/// AC energy of an 8x8 block given as rows.
// SAH: psy_energy_8x8_c, highbd_psy_energy_8x8_c
#[inline(always)]
fn energy_8x8_rows(rows: &[[i32; 8]; 8]) -> i32 {
  // Without intermediate rounding the 2-D transform is separable in either
  // order, and its DC term is the plain sum of the block.
  let out = hadamard8_rows(&transpose(&hadamard8_rows(rows)));
  let satd: i32 = out.iter().flatten().map(|c| c.abs()).sum();
  ((satd + 2) >> 2) - ((out[0][0] + 2) >> 2)
}

#[inline(always)]
fn load<T: Pixel, const N: usize>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize,
) -> [[i32; N]; N] {
  std::array::from_fn(|j| {
    let row = &r[y + j][x..x + N];
    std::array::from_fn(|i| i32::cast_from(row[i]))
  })
}

fn energy_4x4<T: Pixel>(r: &PlaneRegion<'_, T>, x: usize, y: usize) -> i32 {
  energy_4x4_rows(&load(r, x, y))
}

fn energy_8x8<T: Pixel>(r: &PlaneRegion<'_, T>, x: usize, y: usize) -> i32 {
  energy_8x8_rows(&load(r, x, y))
}

/// The AC energies of one source plane on the 4x4 and 8x8 grids, so that
/// the source side of the energy gap is computed once per frame instead of
/// once per candidate.
#[derive(Debug)]
pub struct PlaneEnergy {
  cols4: usize,
  rows4: usize,
  e4: Box<[i32]>,
  cols8: usize,
  rows8: usize,
  e8: Box<[i32]>,
}

impl PlaneEnergy {
  /// Energies of every whole 4x4 and 8x8 block of the `w`x`h` plane.
  pub fn new<T: Pixel>(
    plane: &PlaneRegion<'_, T>, w: usize, h: usize,
  ) -> Self {
    let (cols4, rows4, cols8, rows8) = (w / 4, h / 4, w / 8, h / 8);
    let mut e4 = Vec::with_capacity(cols4 * rows4);
    for y in 0..rows4 {
      for x in 0..cols4 {
        e4.push(energy_4x4(plane, x * 4, y * 4));
      }
    }
    let mut e8 = Vec::with_capacity(cols8 * rows8);
    for y in 0..rows8 {
      for x in 0..cols8 {
        e8.push(energy_8x8(plane, x * 8, y * 8));
      }
    }
    Self {
      cols4,
      rows4,
      e4: e4.into_boxed_slice(),
      cols8,
      rows8,
      e8: e8.into_boxed_slice(),
    }
  }

  #[inline(always)]
  fn get4(&self, x: usize, y: usize) -> Option<i32> {
    (x % 4 == 0 && y % 4 == 0 && x / 4 < self.cols4 && y / 4 < self.rows4)
      .then(|| self.e4[(y / 4) * self.cols4 + x / 4])
  }

  #[inline(always)]
  fn get8(&self, x: usize, y: usize) -> Option<i32> {
    (x % 8 == 0 && y % 8 == 0 && x / 8 < self.cols8 && y / 8 < self.rows8)
      .then(|| self.e8[(y / 8) * self.cols8 + x / 8])
  }
}

/// The source energies of every plane of a frame.
#[derive(Debug)]
pub struct SourceEnergy {
  pub planes: Vec<PlaneEnergy>,
}

impl SourceEnergy {
  pub fn new<T: Pixel>(frame: &Frame<T>, planes: usize) -> Self {
    Self {
      planes: frame.planes[..planes]
        .iter()
        .map(|p| {
          PlaneEnergy::new(
            &PlaneRegion::new_from_plane(p),
            p.cfg.width,
            p.cfg.height,
          )
        })
        .collect(),
    }
  }
}

/// Sum of the AC energy gaps between source and reconstruction over a
/// `w`x`h` area, in the units of a squared error at this bit depth.
///
/// Areas of at least 8x8 use 8x8 energies; a right or bottom strip of 4 to
/// 7 samples left at a frame edge uses 4x4 energies. Smaller areas use 4x4
/// energies. Samples beyond the last whole 4x4 are not counted.
///
/// `src_energy`, when given, holds the energies of the whole source plane
/// that `src` is a region of.
// SAH: svt_psy_distortion_c, svt_psy_distortion_hbd_c
pub fn psy_energy_gap<T: Pixel>(
  src: &PlaneRegion<'_, T>, rec: &PlaneRegion<'_, T>, x0: usize, y0: usize,
  w: usize, h: usize, bit_depth: usize, src_energy: Option<&PlaneEnergy>,
) -> u64 {
  let ox = src.rect().x as usize + x0;
  let oy = src.rect().y as usize + y0;
  let src4 = |x: usize, y: usize| {
    src_energy
      .and_then(|e| e.get4(ox + x, oy + y))
      .unwrap_or_else(|| energy_4x4(src, x0 + x, y0 + y))
  };
  let src8 = |x: usize, y: usize| {
    src_energy
      .and_then(|e| e.get8(ox + x, oy + y))
      .unwrap_or_else(|| energy_8x8(src, x0 + x, y0 + y))
  };
  let gap_4x4 = |x: usize, y: usize| -> u64 {
    src4(x, y).abs_diff(energy_4x4(rec, x0 + x, y0 + y)) as u64
  };

  let mut gap = 0u64;
  if w >= 8 && h >= 8 {
    let w8 = w & !7;
    let h8 = h & !7;
    for y in (0..h8).step_by(8) {
      for x in (0..w8).step_by(8) {
        gap += src8(x, y).abs_diff(energy_8x8(rec, x0 + x, y0 + y)) as u64;
      }
    }
    // Strips left over at a frame edge.
    if w - w8 >= 4 {
      for y in (0..(h & !3)).step_by(4) {
        gap += gap_4x4(w8, y);
      }
    }
    if h - h8 >= 4 {
      for x in (0..w8).step_by(4) {
        gap += gap_4x4(x, h8);
      }
    }
  } else {
    for y in (0..(h & !3)).step_by(4) {
      for x in (0..(w & !3)).step_by(4) {
        gap += gap_4x4(x, y);
      }
    }
  }

  // Scale to approximately match the 8-bit strength.
  gap << (bit_depth - 8)
}

/// The psychovisual distortion term for an energy gap.
// SAH: get_svt_psy_full_dist
#[inline]
pub fn psy_distortion(gap: u64, ac_bias: f64) -> u64 {
  // llrint under the default rounding mode rounds half to even.
  (gap as f64 * ac_bias).round_ties_even() as u64
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::Plane;
  use crate::tiling::Rect;

  fn plane<T: Pixel>(
    w: usize, h: usize, f: impl Fn(usize, usize) -> u16,
  ) -> Plane<T> {
    let mut p = Plane::new(w, h, 0, 0, 0, 0);
    let stride = p.cfg.stride;
    for y in 0..h {
      for x in 0..w {
        p.data_origin_mut()[y * stride + x] = T::cast_from(f(x, y));
      }
    }
    p
  }

  fn src_px(x: usize, y: usize) -> u16 {
    ((x * 29 + y * 47 + x * y * 3) % 251) as u16
  }
  fn rec_px(x: usize, y: usize) -> u16 {
    ((x * 31 + y * 43) % 240) as u16 + 5
  }

  fn gap<T: Pixel>(w: usize, h: usize, bd: usize, scale: u16) -> u64 {
    let s: Plane<T> = plane(16, 16, |x, y| src_px(x, y) * scale);
    let r: Plane<T> = plane(16, 16, |x, y| rec_px(x, y) * scale);
    let rect = Rect { x: 0, y: 0, width: 16, height: 16 };
    let src = PlaneRegion::new(&s, rect);
    let rec = PlaneRegion::new(&r, rect);
    let direct = psy_energy_gap(&src, &rec, 0, 0, w, h, bd, None);
    let energy = PlaneEnergy::new(&src, 16, 16);
    let cached = psy_energy_gap(&src, &rec, 0, 0, w, h, bd, Some(&energy));
    assert_eq!(direct, cached);
    direct
  }

  // The reference's column-at-a-time kernels, kept as a check on the
  // row-vector forms.
  fn ref_col4(a: [i32; 4]) -> [i32; 4] {
    let b0 = (a[0] + a[1]) >> 1;
    let b1 = (a[0] - a[1]) >> 1;
    let b2 = (a[2] + a[3]) >> 1;
    let b3 = (a[2] - a[3]) >> 1;
    [b0 + b2, b1 + b3, b0 - b2, b1 - b3]
  }

  fn ref_energy_4x4(px: &[[i32; 4]; 4]) -> i32 {
    let mut tmp = [[0i32; 4]; 4];
    for (x, col) in tmp.iter_mut().enumerate() {
      *col = ref_col4([px[0][x], px[1][x], px[2][x], px[3][x]]);
    }
    let mut satd = 0;
    let mut dc = 0;
    for k in 0..4 {
      let out = ref_col4([tmp[0][k], tmp[1][k], tmp[2][k], tmp[3][k]]);
      if k == 0 {
        dc = out[0];
      }
      satd += out.iter().map(|c| c.abs()).sum::<i32>();
    }
    (satd << 1) - dc
  }

  fn ref_col8(a: [i32; 8]) -> [i32; 8] {
    let b = [
      a[0] + a[1],
      a[0] - a[1],
      a[2] + a[3],
      a[2] - a[3],
      a[4] + a[5],
      a[4] - a[5],
      a[6] + a[7],
      a[6] - a[7],
    ];
    let c = [
      b[0] + b[2],
      b[1] + b[3],
      b[0] - b[2],
      b[1] - b[3],
      b[4] + b[6],
      b[5] + b[7],
      b[4] - b[6],
      b[5] - b[7],
    ];
    [
      c[0] + c[4],
      c[2] - c[6],
      c[0] - c[4],
      c[2] + c[6],
      c[3] + c[7],
      c[3] - c[7],
      c[1] - c[5],
      c[1] + c[5],
    ]
  }

  fn ref_energy_8x8(px: &[[i32; 8]; 8]) -> i32 {
    let mut tmp = [[0i32; 8]; 8];
    for (x, col) in tmp.iter_mut().enumerate() {
      *col = ref_col8(std::array::from_fn(|y| px[y][x]));
    }
    let mut satd = 0;
    let mut dc = 0;
    for k in 0..8 {
      let out = ref_col8(std::array::from_fn(|x| tmp[x][k]));
      if k == 0 {
        dc = out[0];
      }
      satd += out.iter().map(|c| c.abs()).sum::<i32>();
    }
    ((satd + 2) >> 2) - ((dc + 2) >> 2)
  }

  #[test]
  fn row_kernels_match_reference_on_random_blocks() {
    // A fixed linear congruential sequence keeps the test deterministic.
    let mut state = 0x2545_f491_u32;
    let mut next = |max: u32| {
      state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
      ((state >> 8) % (max + 1)) as i32
    };
    for bit_depth in [8u32, 10, 12] {
      let max = (1 << bit_depth) - 1;
      for case in 0..2000 {
        // Mix full-range noise with blocks that sit at the extremes.
        let pick = |n: &mut dyn FnMut(u32) -> i32| match case % 4 {
          0 => n(max),
          1 => max as i32 - n(3),
          2 => n(3),
          _ => {
            if n(1) == 0 {
              0
            } else {
              max as i32
            }
          }
        };
        let b4: [[i32; 4]; 4] =
          std::array::from_fn(|_| std::array::from_fn(|_| pick(&mut next)));
        assert_eq!(energy_4x4_rows(&b4), ref_energy_4x4(&b4));
        let b8: [[i32; 8]; 8] =
          std::array::from_fn(|_| std::array::from_fn(|_| pick(&mut next)));
        assert_eq!(energy_8x8_rows(&b8), ref_energy_8x8(&b8));
      }
    }
  }

  #[test]
  fn cached_source_energy_matches_direct() {
    let s: Plane<u16> = plane(40, 28, |x, y| src_px(x, y) * 4);
    let r: Plane<u16> = plane(40, 28, |x, y| rec_px(x, y) * 4);
    let full = Rect { x: 0, y: 0, width: 40, height: 28 };
    let energy = PlaneEnergy::new(&PlaneRegion::new(&s, full), 40, 28);
    // Aligned and unaligned areas, including edge strips.
    for &(x, y, w, h) in &[
      (0, 0, 16, 16),
      (8, 8, 32, 20),
      (16, 0, 24, 28),
      (4, 4, 8, 8),
      (12, 8, 4, 16),
      (0, 20, 40, 8),
    ] {
      let rect = Rect { x, y, width: w, height: h };
      let src = PlaneRegion::new(&s, rect);
      let rec = PlaneRegion::new(&r, rect);
      assert_eq!(
        psy_energy_gap(&src, &rec, 0, 0, w, h, 10, None),
        psy_energy_gap(&src, &rec, 0, 0, w, h, 10, Some(&energy)),
        "area {x},{y} {w}x{h}"
      );
    }
  }

  #[test]
  fn gap_of_8x8_areas_adds_up_to_the_transform_block() {
    // The rate-distortion search weighs each 8x8 area of a transform block
    // by its own bias, which needs the areas' gaps to sum to the block's,
    // including blocks narrower than 8 and visible sizes cut by an edge.
    let s: Plane<u8> = plane(40, 40, src_px);
    let r: Plane<u8> = plane(40, 40, rec_px);
    let full = Rect { x: 0, y: 0, width: 40, height: 40 };
    let (src, rec) = (PlaneRegion::new(&s, full), PlaneRegion::new(&r, full));
    for &(w, h) in &[
      (32, 32),
      (16, 8),
      (4, 16),
      (16, 4),
      (4, 4),
      (13, 21),
      (5, 30),
      (30, 6),
      (7, 7),
    ] {
      let whole = psy_energy_gap(&src, &rec, 4, 4, w, h, 8, None);
      let mut parts = 0;
      for y in (0..h).step_by(8) {
        for x in (0..w).step_by(8) {
          let (bw, bh) = ((w - x).min(8), (h - y).min(8));
          parts += psy_energy_gap(&src, &rec, 4 + x, 4 + y, bw, bh, 8, None);
        }
      }
      assert_eq!(whole, parts, "{w}x{h}");
    }
  }

  // Expected values from the reference kernels on the same blocks.
  #[test]
  fn energy_gap_8bit() {
    assert_eq!(gap::<u8>(16, 16, 8, 1), 1145);
    assert_eq!(gap::<u8>(8, 8, 8, 1), 30);
    assert_eq!(gap::<u8>(4, 4, 8, 1), 915);
    assert_eq!(gap::<u8>(8, 4, 8, 1), 957);
    assert_eq!(gap::<u8>(4, 16, 8, 1), 1712);
  }

  #[test]
  fn energy_gap_high_bit_depth() {
    assert_eq!(gap::<u16>(16, 16, 10, 4), 18344);
    assert_eq!(gap::<u16>(8, 8, 10, 4), 488);
    assert_eq!(gap::<u16>(4, 4, 10, 4), 14604);
  }

  #[test]
  fn identical_blocks_have_no_gap() {
    let s: Plane<u8> = plane(16, 16, src_px);
    let rect = Rect { x: 0, y: 0, width: 16, height: 16 };
    let region = PlaneRegion::new(&s, rect);
    assert_eq!(psy_energy_gap(&region, &region, 0, 0, 16, 16, 8, None), 0);
  }

  #[test]
  fn distortion_rounds_half_to_even() {
    assert_eq!(psy_distortion(5, 0.5), 2);
    assert_eq!(psy_distortion(7, 0.5), 4);
    assert_eq!(psy_distortion(10, 0.3), 3);
    assert_eq!(psy_distortion(1000, 0.6), 600);
    // The reference full distortion of the 16x16 test blocks.
    assert_eq!(psy_distortion(1145, 0.6), 687);
    assert_eq!(psy_distortion(18344, 0.3), 5503);
  }

  #[test]
  fn effective_bias() {
    assert_eq!(effective_ac_bias(true, 0), 0.3);
    assert_eq!(effective_ac_bias(false, 0), 0.6);
    assert_eq!(effective_ac_bias(false, 1), 0.8);
    assert_eq!(effective_ac_bias(false, 2), 0.9);
    assert_eq!(effective_ac_bias(false, 3), 1.0);
  }
}
