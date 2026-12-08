// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! NEON AC energies for psychovisual rate-distortion.
//!
//! Each kernel returns `None` when it does not cover the bit depth, and the
//! caller then uses the scalar energy.

use crate::cpu_features::CpuFeatureLevel;
use crate::tiling::PlaneRegion;
use crate::util::{Pixel, PixelType};
use core::arch::aarch64::*;

/// A pointer to sample (`x`, `y`) of `r` and the row stride, after checking
/// that a `w`x`h` block there lies inside the region.
#[inline(always)]
pub(crate) fn block<T: Pixel>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize, w: usize, h: usize,
) -> (*const T, isize) {
  // Indexing the first and last rows bounds-checks every row between.
  let first = r[y][x..x + w].as_ptr();
  let _ = &r[y + h - 1][x..x + w];
  (first, r.plane_cfg.stride as isize)
}

/// AC energy of the 4x4 block at (`x`, `y`).
#[inline(always)]
pub fn energy_4x4<T: Pixel>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> Option<i32> {
  if cpu < CpuFeatureLevel::NEON {
    return None;
  }
  let (p, stride) = block(r, x, y, 4, 4);
  // SAFETY: `block` checked the four rows of four samples.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => Some(psy_energy_4x4(p as *const u8, stride)),
      // Every intermediate of the 4x4 transform fits 16 bits up to 12-bit.
      PixelType::U16 if bit_depth <= 12 => {
        Some(highbd_psy_energy_4x4(p as *const u16, stride))
      }
      PixelType::U16 => None,
    }
  }
}

/// AC energy of the 8x8 block at (`x`, `y`).
#[inline(always)]
pub fn energy_8x8<T: Pixel>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> Option<i32> {
  if cpu < CpuFeatureLevel::NEON {
    return None;
  }
  let (p, stride) = block(r, x, y, 8, 8);
  // SAFETY: `block` checked the eight rows of eight samples.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => Some(psy_energy_8x8(p as *const u8, stride)),
      // The 16-bit horizontal stages hold 10-bit sums only.
      PixelType::U16 if bit_depth <= 10 => {
        Some(highbd_psy_energy_8x8(p as *const u16, stride))
      }
      PixelType::U16 => None,
    }
  }
}

/// AC energies of the 8x8 blocks at (`x`, `y`) and (`x + 8`, `y`).
#[inline(always)]
pub fn energy_8x8_x2<T: Pixel>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> Option<[i32; 2]> {
  if cpu < CpuFeatureLevel::NEON {
    return None;
  }
  let (p, stride) = block(r, x, y, 16, 8);
  // SAFETY: `block` checked the eight rows of sixteen samples.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => Some(psy_energy_8x8_x2(p as *const u8, stride)),
      PixelType::U16 if bit_depth <= 10 => {
        Some(highbd_psy_energy_8x8_x2(p as *const u16, stride))
      }
      PixelType::U16 => None,
    }
  }
}

#[inline(always)]
unsafe fn load_u8x4_strided_x2(p: *const u8, stride: isize) -> uint8x8_t {
  let lo = (p as *const u32).read_unaligned();
  let hi = (p.offset(stride) as *const u32).read_unaligned();
  vreinterpret_u8_u32(vset_lane_u32::<1>(hi, vdup_n_u32(lo)))
}

// SAH: psy_energy_4x4_neon
#[inline(always)]
unsafe fn psy_energy_4x4(src: *const u8, stride: isize) -> i32 {
  let s02_u8 = load_u8x4_strided_x2(src, 2 * stride);
  let s13_u8 = load_u8x4_strided_x2(src.offset(stride), 2 * stride);

  let s02 = vreinterpretq_s16_u16(vmovl_u8(s02_u8));
  let s13 = vreinterpretq_s16_u16(vmovl_u8(s13_u8));

  let mut a0 = vhaddq_s16(s02, s13);
  let mut a1 = vhsubq_s16(s02, s13);

  let mut b0 = vreinterpretq_s16_s64(vtrn1q_s64(
    vreinterpretq_s64_s16(a0),
    vreinterpretq_s64_s16(a1),
  ));
  let mut b1 = vreinterpretq_s16_s64(vtrn2q_s64(
    vreinterpretq_s64_s16(a0),
    vreinterpretq_s64_s16(a1),
  ));

  a0 = vaddq_s16(b0, b1);
  a1 = vsubq_s16(b0, b1);

  b0 = vtrn1q_s16(a0, a1);
  b1 = vtrn2q_s16(a0, a1);

  a0 = vhaddq_s16(b0, b1);
  a1 = vhsubq_s16(b0, b1);

  b0 = vreinterpretq_s16_s32(vtrn1q_s32(
    vreinterpretq_s32_s16(a0),
    vreinterpretq_s32_s16(a1),
  ));
  b1 = vreinterpretq_s16_s32(vtrn2q_s32(
    vreinterpretq_s32_s16(a0),
    vreinterpretq_s32_s16(a1),
  ));

  let dc = i32::from(vgetq_lane_s16::<0>(vaddq_s16(b0, b1)));

  let satd = vaddlvq_s16(vmaxq_s16(vabsq_s16(b0), vabsq_s16(b1))) << 1;
  (satd << 1) - dc
}

// SAH: highbd_psy_energy_4x4_neon
#[inline(always)]
unsafe fn highbd_psy_energy_4x4(src: *const u16, stride: isize) -> i32 {
  let src = src as *const i16;
  let s0 = vld1_s16(src);
  let s1 = vld1_s16(src.offset(stride));
  let s2 = vld1_s16(src.offset(2 * stride));
  let s3 = vld1_s16(src.offset(3 * stride));

  let mut a0 = vcombine_s16(vhadd_s16(s0, s1), vhsub_s16(s0, s1));
  let mut a1 = vcombine_s16(vhadd_s16(s2, s3), vhsub_s16(s2, s3));

  let mut b0 = vaddq_s16(a0, a1);
  let mut b1 = vsubq_s16(a0, a1);

  a0 = vtrn1q_s16(b0, b1);
  a1 = vtrn2q_s16(b0, b1);

  b0 = vhaddq_s16(a0, a1);
  b1 = vhsubq_s16(a0, a1);

  a0 = vreinterpretq_s16_s32(vtrn1q_s32(
    vreinterpretq_s32_s16(b0),
    vreinterpretq_s32_s16(b1),
  ));
  a1 = vreinterpretq_s16_s32(vtrn2q_s32(
    vreinterpretq_s32_s16(b0),
    vreinterpretq_s32_s16(b1),
  ));

  let dc = i32::from(vgetq_lane_s16::<0>(vaddq_s16(a0, a1)));

  let max = vmaxq_s16(vabsq_s16(a0), vabsq_s16(a1));
  let sum = vaddlvq_s16(max);

  (sum << 2) - dc
}

// SAH: hadamard_8x8_v_pass_neon
#[inline(always)]
unsafe fn hadamard_8x8_v_pass(a: &mut [int16x8_t; 8]) {
  let b0 = vaddq_s16(a[0], a[1]);
  let b1 = vsubq_s16(a[0], a[1]);
  let b2 = vaddq_s16(a[2], a[3]);
  let b3 = vsubq_s16(a[2], a[3]);
  let b4 = vaddq_s16(a[4], a[5]);
  let b5 = vsubq_s16(a[4], a[5]);
  let b6 = vaddq_s16(a[6], a[7]);
  let b7 = vsubq_s16(a[6], a[7]);

  let c0 = vaddq_s16(b0, b2);
  let c1 = vaddq_s16(b1, b3);
  let c2 = vsubq_s16(b0, b2);
  let c3 = vsubq_s16(b1, b3);
  let c4 = vaddq_s16(b4, b6);
  let c5 = vaddq_s16(b5, b7);
  let c6 = vsubq_s16(b4, b6);
  let c7 = vsubq_s16(b5, b7);

  a[0] = vaddq_s16(c0, c4);
  a[1] = vsubq_s16(c2, c6);
  a[2] = vsubq_s16(c0, c4);
  a[3] = vaddq_s16(c2, c6);
  a[4] = vaddq_s16(c3, c7);
  a[5] = vsubq_s16(c3, c7);
  a[6] = vsubq_s16(c1, c5);
  a[7] = vaddq_s16(c1, c5);
}

#[inline(always)]
unsafe fn trn32(a: int16x8_t, b: int16x8_t) -> (int16x8_t, int16x8_t) {
  let (a, b) = (vreinterpretq_s32_s16(a), vreinterpretq_s32_s16(b));
  (
    vreinterpretq_s16_s32(vtrn1q_s32(a, b)),
    vreinterpretq_s16_s32(vtrn2q_s32(a, b)),
  )
}

#[inline(always)]
unsafe fn trn64(a: int16x8_t, b: int16x8_t) -> (int16x8_t, int16x8_t) {
  let (a, b) = (vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b));
  (
    vreinterpretq_s16_s64(vtrn1q_s64(a, b)),
    vreinterpretq_s16_s64(vtrn2q_s64(a, b)),
  )
}

/// Half the SATD of an 8x8 block in four lanes, and the vertical-pass DC row.
// SAH: hadamard_8x8_neon (no prediction, no coefficients)
#[inline(always)]
unsafe fn hadamard_8x8(
  src: *const u8, stride: isize,
) -> (int32x4_t, int16x8_t) {
  let mut a = [vdupq_n_s16(0); 8];
  for (i, a) in a.iter_mut().enumerate() {
    *a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(
      src.offset(i as isize * stride),
    )));
  }

  hadamard_8x8_v_pass(&mut a);

  let dc = a[0];

  let mut b = [vdupq_n_s16(0); 8];
  for i in (0..8).step_by(2) {
    b[i] = vtrn1q_s16(a[i], a[i + 1]);
    b[i + 1] = vtrn2q_s16(a[i], a[i + 1]);
  }
  for i in (0..8).step_by(2) {
    a[i] = vaddq_s16(b[i], b[i + 1]);
    a[i + 1] = vsubq_s16(b[i], b[i + 1]);
  }
  for i in (0..8).step_by(2) {
    (b[i], b[i + 1]) = trn32(a[i], a[i + 1]);
  }
  for i in (0..8).step_by(2) {
    a[i] = vabsq_s16(vaddq_s16(b[i], b[i + 1]));
    a[i + 1] = vabdq_s16(b[i], b[i + 1]);
  }
  for i in (0..8).step_by(2) {
    (b[i], b[i + 1]) = trn64(a[i], a[i + 1]);
  }

  // |a + b| + |a - b| = 2 * max(|a|, |b|) completes the last stage.
  let max = [
    vmaxq_s16(b[0], b[1]),
    vmaxq_s16(b[2], b[3]),
    vmaxq_s16(b[4], b[5]),
    vmaxq_s16(b[6], b[7]),
  ];

  // SAH: horizontal_add_4d_s16x8
  let a0 = vpaddq_s16(max[0], max[1]);
  let a1 = vpaddq_s16(max[2], max[3]);
  (vpaddlq_s16(vpaddq_s16(a0, a1)), dc)
}

// SAH: psy_energy_8x8_neon
#[inline(always)]
unsafe fn psy_energy_8x8(src: *const u8, stride: isize) -> i32 {
  let (sum, dc) = hadamard_8x8(src, stride);
  let satd = vaddvq_s32(sum) << 1;
  let dc_sum = i32::from(vaddvq_s16(dc));
  ((satd + 2) >> 2) - ((dc_sum + 2) >> 2)
}

/// Lanes 0 and 1 of the result hold the two energies.
// SAH: psy_energy_16x16_neon, for one row of two blocks
#[inline(always)]
unsafe fn energy_lanes(sum: [int32x4_t; 2], dc: [int32x4_t; 2]) -> [i32; 2] {
  let dc = vpaddq_s32(dc[0], dc[1]);
  let dc = vpaddq_s32(dc, dc);
  let sum = vpaddq_s32(sum[0], sum[1]);
  let sum = vpaddq_s32(sum, sum);
  let e = vsubq_s32(vrshrq_n_s32::<1>(sum), vrshrq_n_s32::<2>(dc));
  [vgetq_lane_s32::<0>(e), vgetq_lane_s32::<1>(e)]
}

#[inline(always)]
unsafe fn psy_energy_8x8_x2(src: *const u8, stride: isize) -> [i32; 2] {
  let (sum0, dc0) = hadamard_8x8(src, stride);
  let (sum1, dc1) = hadamard_8x8(src.add(8), stride);
  energy_lanes([sum0, sum1], [vpaddlq_s16(dc0), vpaddlq_s16(dc1)])
}

/// Half the SATD of an 8x8 block of nonnegative 10-bit samples, in four
/// lanes. The horizontal stages run at distances 4, 2, 1 so that pairwise
/// maxima replace the last transposes.
// SAH: highbd_psy_hadamard_h_pass_neon
#[inline(always)]
unsafe fn highbd_psy_hadamard_h_pass(s: &[int16x8_t; 8]) -> uint32x4_t {
  let mut a = [vdupq_n_s16(0); 8];
  for i in (0..8).step_by(2) {
    (a[i], a[i + 1]) = trn64(s[i], s[i + 1]);
  }
  let mut b = [vdupq_n_s16(0); 8];
  for i in (0..8).step_by(2) {
    b[i] = vaddq_s16(a[i], a[i + 1]);
    b[i + 1] = vsubq_s16(a[i], a[i + 1]);
  }
  for i in (0..8).step_by(2) {
    (a[i], a[i + 1]) = trn32(b[i], b[i + 1]);
  }
  for i in (0..8).step_by(2) {
    b[i] = vabsq_s16(vaddq_s16(a[i], a[i + 1]));
    b[i + 1] = vabdq_s16(a[i], a[i + 1]);
  }
  // Partial butterflies are bounded by 32 * 1023, so each magnitude fits an
  // unsigned word. The reduction widens at its first addition.
  let mut sum = vdupq_n_u32(0);
  for i in (0..8).step_by(2) {
    let max =
      vpmaxq_u16(vreinterpretq_u16_s16(b[i]), vreinterpretq_u16_s16(b[i + 1]));
    sum = vpadalq_u16(sum, max);
  }
  sum
}

// SAH: highbd_psy_hadamard_8x8_neon
#[inline(always)]
unsafe fn highbd_psy_hadamard_8x8(
  src: *const u16, stride: isize,
) -> (uint32x4_t, int32x4_t) {
  let src = src as *const i16;
  let mut a = [vdupq_n_s16(0); 8];
  for (i, a) in a.iter_mut().enumerate() {
    *a = vld1q_s16(src.offset(i as isize * stride));
  }
  hadamard_8x8_v_pass(&mut a);
  let dc = vpaddlq_s16(a[0]);
  (highbd_psy_hadamard_h_pass(&a), dc)
}

// SAH: highbd_psy_energy_8x8_neon
#[inline(always)]
unsafe fn highbd_psy_energy_8x8(src: *const u16, stride: isize) -> i32 {
  let (sum, dc) = highbd_psy_hadamard_8x8(src, stride);
  let satd = (vaddvq_u32(sum) << 1) as i32;
  let dc_sum = vaddvq_s32(dc);
  ((satd + 2) >> 2) - ((dc_sum + 2) >> 2)
}

// SAH: highbd_psy_energy_16x16_neon, for one row of two blocks
#[inline(always)]
unsafe fn highbd_psy_energy_8x8_x2(
  src: *const u16, stride: isize,
) -> [i32; 2] {
  let (sum0, dc0) = highbd_psy_hadamard_8x8(src, stride);
  let (sum1, dc1) = highbd_psy_hadamard_8x8(src.add(8), stride);
  energy_lanes(
    [vreinterpretq_s32_u32(sum0), vreinterpretq_s32_u32(sum1)],
    [dc0, dc1],
  )
}
