// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! AVX2 AC energies for psychovisual rate-distortion.
//!
//! Each kernel returns `None` when it does not cover the CPU or the bit
//! depth, and the caller then uses the scalar energy. High bit depth is
//! covered up to 10-bit, the range whose sums fit the 16-bit stages.

use crate::cpu_features::CpuFeatureLevel;
use crate::tiling::PlaneRegion;
use crate::util::{Pixel, PixelType};
use std::arch::x86_64::*;

/// A pointer to sample (`x`, `y`) of `r` and the row stride in bytes, after
/// checking that a `w`x`h` block there lies inside the region.
#[inline(always)]
fn block<T: Pixel>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize, w: usize, h: usize,
) -> (*const u8, isize) {
  // Indexing the first and last rows bounds-checks every row between.
  let first = r[y][x..x + w].as_ptr();
  let _ = &r[y + h - 1][x..x + w];
  (first as *const u8, (r.plane_cfg.stride * size_of::<T>()) as isize)
}

/// Whether the kernels cover this CPU and sample format.
#[inline(always)]
fn covered<T: Pixel>(bit_depth: usize, cpu: CpuFeatureLevel) -> Option<i32> {
  if cpu < CpuFeatureLevel::AVX2 {
    return None;
  }
  match T::type_enum() {
    PixelType::U8 => Some(0),
    PixelType::U16 if bit_depth <= 10 => Some(1),
    PixelType::U16 => None,
  }
}

/// AC energy of the 4x4 block at (`x`, `y`).
#[inline(always)]
pub fn energy_4x4<T: Pixel>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> Option<i32> {
  let hbd = covered::<T>(bit_depth, cpu)?;
  let (p, stride) = block(r, x, y, 4, 4);
  // SAFETY: `block` checked the four rows of four samples, and `covered`
  // checked for AVX2.
  Some(unsafe { tile4_energy(p, stride, hbd) })
}

/// AC energy of the 8x8 block at (`x`, `y`).
#[inline(always)]
pub fn energy_8x8<T: Pixel>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> Option<i32> {
  let hbd = covered::<T>(bit_depth, cpu)?;
  let (p, stride) = block(r, x, y, 8, 8);
  // SAFETY: `block` checked the eight rows of eight samples, and `covered`
  // checked for AVX2.
  Some(unsafe { energy8x8(p, stride, hbd) })
}

/// AC energies of the 8x8 blocks at (`x`, `y`) and (`x + 8`, `y`).
#[inline(always)]
pub fn energy_8x8_x2<T: Pixel>(
  r: &PlaneRegion<'_, T>, x: usize, y: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> Option<[i32; 2]> {
  let hbd = covered::<T>(bit_depth, cpu)?;
  let (p, stride) = block(r, x, y, 16, 8);
  // SAFETY: `block` checked the eight rows of sixteen samples, and
  // `covered` checked for AVX2.
  Some(unsafe { strip_energy(p, stride, hbd) })
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn xx_loadl_32(p: *const u8) -> __m128i {
  _mm_cvtsi32_si128((p as *const i32).read_unaligned())
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn xx_loadl_64(p: *const u8) -> __m128i {
  _mm_loadl_epi64(p as *const __m128i)
}

// SAH: load4x2
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load4x2(p: *const u8, stride: isize, hbd: i32) -> __m128i {
  if hbd != 0 {
    return _mm_unpacklo_epi64(xx_loadl_64(p), xx_loadl_64(p.offset(stride)));
  }
  _mm_cvtepu8_epi16(_mm_unpacklo_epi32(
    xx_loadl_32(p),
    xx_loadl_32(p.offset(stride)),
  ))
}

// SAH: load8
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load8(p: *const u8, hbd: i32) -> __m128i {
  if hbd != 0 {
    _mm_loadu_si128(p as *const __m128i)
  } else {
    _mm_cvtepu8_epi16(xx_loadl_64(p))
  }
}

// SAH: load16
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load16(p: *const u8, hbd: i32) -> __m256i {
  if hbd != 0 {
    _mm256_loadu_si256(p as *const __m256i)
  } else {
    _mm256_cvtepu8_epi16(_mm_loadu_si128(p as *const __m128i))
  }
}

// SAH: reduce128
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reduce128(x: __m128i) -> i32 {
  let x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4e));
  _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32(x, 0xb1)))
}

/// Even and odd rows occupy separate registers, one 4x4 tile per 128-bit
/// lane. In each dimension only the adjacent-pair stage rounds down.
// SAH: cost4 (AC energy form)
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn cost4_ac(even: __m256i, odd: __m256i) -> __m256i {
  let p = _mm256_srai_epi16(_mm256_add_epi16(even, odd), 1);
  let q = _mm256_srai_epi16(_mm256_sub_epi16(even, odd), 1);
  let lo = _mm256_unpacklo_epi64(p, q);
  let hi = _mm256_unpackhi_epi64(p, q);
  let order = _mm256_broadcastsi128_si256(_mm_setr_epi8(
    0, 1, 8, 9, 4, 5, 12, 13, 2, 3, 10, 11, 6, 7, 14, 15,
  ));
  let a = _mm256_shuffle_epi8(_mm256_add_epi16(lo, hi), order);
  let b = _mm256_shuffle_epi8(_mm256_sub_epi16(lo, hi), order);
  let x = _mm256_unpacklo_epi64(a, b);
  let y = _mm256_unpackhi_epi64(a, b);
  let u = _mm256_srai_epi16(_mm256_add_epi16(x, y), 1);
  let v = _mm256_srai_epi16(_mm256_sub_epi16(x, y), 1);
  let l = _mm256_castps_si256(_mm256_shuffle_ps(
    _mm256_castsi256_ps(u),
    _mm256_castsi256_ps(v),
    0x88,
  ));
  let r = _mm256_castps_si256(_mm256_shuffle_ps(
    _mm256_castsi256_ps(u),
    _mm256_castsi256_ps(v),
    0xdd,
  ));
  let m = _mm256_max_epi16(_mm256_abs_epi16(l), _mm256_abs_epi16(r));
  let sum = _mm256_madd_epi16(m, _mm256_set1_epi16(4));
  _mm256_sub_epi32(
    sum,
    _mm256_blend_epi16(_mm256_setzero_si256(), _mm256_add_epi16(l, r), 1),
  )
}

/// AC energy of one 4x4 tile, held in the low lane.
// SAH: tile4 (AC energy form)
#[target_feature(enable = "avx2")]
unsafe fn tile4_energy(s: *const u8, ss: isize, hbd: i32) -> i32 {
  let se = load4x2(s, 2 * ss, hbd);
  let so = load4x2(s.offset(ss), 2 * ss, hbd);
  let e = cost4_ac(_mm256_castsi128_si256(se), _mm256_castsi128_si256(so));
  reduce128(_mm256_castsi256_si128(e))
}

/// Signed saturation is exact here. It keeps the first pair differences
/// independent when the compiler reassociates wrapping word arithmetic.
// SAH: butterfly4
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn butterfly4(r: &mut [__m256i; 4]) {
  let a = _mm256_add_epi16(r[0], r[1]);
  let b = _mm256_subs_epi16(r[0], r[1]);
  let c = _mm256_add_epi16(r[2], r[3]);
  let d = _mm256_subs_epi16(r[2], r[3]);
  r[0] = _mm256_add_epi16(a, c);
  r[1] = _mm256_sub_epi16(a, c);
  r[2] = _mm256_add_epi16(b, d);
  r[3] = _mm256_sub_epi16(b, d);
}

/// Place four vertical frequencies in each qword. Each register then holds
/// a pair of adjacent columns per 128-bit lane.
// SAH: transpose4x8
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose4x8(r: &mut [__m256i; 4]) {
  let a = _mm256_unpacklo_epi16(r[0], r[1]);
  let b = _mm256_unpacklo_epi16(r[2], r[3]);
  let c = _mm256_unpackhi_epi16(r[0], r[1]);
  let d = _mm256_unpackhi_epi16(r[2], r[3]);
  r[0] = _mm256_unpacklo_epi32(a, b);
  r[1] = _mm256_unpackhi_epi32(a, b);
  r[2] = _mm256_unpacklo_epi32(c, d);
  r[3] = _mm256_unpackhi_epi32(c, d);
}

// SAH: last_columns
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn last_columns(r: &mut [__m256i; 4]) {
  for i in (0..4).step_by(2) {
    let even = _mm256_unpacklo_epi64(r[i], r[i + 1]);
    let odd = _mm256_unpackhi_epi64(r[i], r[i + 1]);
    r[i] = _mm256_add_epi16(even, odd);
    r[i + 1] = _mm256_sub_epi16(even, odd);
  }
}

/// Five butterfly stages cover a 4x8 half-tile. A 10-bit block fits signed
/// words through this stage (32 * 1023 = 32736).
// SAH: transform4x8
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transform4x8(r: &mut [__m256i; 4]) {
  butterfly4(r);
  transpose4x8(r);
  butterfly4(r);
  last_columns(r);
}

/// The energies of the 8x8 blocks in the two 128-bit lanes, in dwords 0
/// and 4. |a+b| + |a-b| = 2*max(|a|,|b|) completes the vertical merge.
// SAH: energy8
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn energy8(
  top: &mut [__m256i; 4], bottom: &mut [__m256i; 4],
) -> __m256i {
  transform4x8(top);
  transform4x8(bottom);
  let dc = _mm256_add_epi16(top[0], bottom[0]);
  // Each maximum is at most 32 * 1023, so it multiplies as a signed word;
  // the sum of the four widens to dwords.
  let ones = _mm256_set1_epi16(1);
  let mut sum = _mm256_setzero_si256();
  for i in 0..4 {
    let m =
      _mm256_max_epi16(_mm256_abs_epi16(top[i]), _mm256_abs_epi16(bottom[i]));
    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(m, ones));
  }
  sum = _mm256_add_epi32(sum, _mm256_shuffle_epi32(sum, 0x4e));
  sum = _mm256_add_epi32(sum, _mm256_shuffle_epi32(sum, 0xb1));
  // The SATD is twice the sum: (satd + 2) >> 2 is (sum + 1) >> 1.
  let rounded =
    _mm256_srli_epi16(_mm256_add_epi16(dc, _mm256_set1_epi16(2)), 2);
  _mm256_sub_epi32(
    _mm256_srli_epi32(_mm256_add_epi32(sum, _mm256_set1_epi32(1)), 1),
    _mm256_srli_epi32(_mm256_slli_epi32(rounded, 16), 16),
  )
}

// SAH: gap8, for one block
#[target_feature(enable = "avx2")]
unsafe fn energy8x8(s: *const u8, ss: isize, hbd: i32) -> i32 {
  let mut top = [_mm256_setzero_si256(); 4];
  let mut bottom = [_mm256_setzero_si256(); 4];
  for i in 0..4 {
    top[i] = _mm256_castsi128_si256(load8(s.offset(i as isize * ss), hbd));
    bottom[i] =
      _mm256_castsi128_si256(load8(s.offset((i as isize + 4) * ss), hbd));
  }
  _mm256_extract_epi32(energy8(&mut top, &mut bottom), 0)
}

// SAH: strip_energy
#[target_feature(enable = "avx2")]
unsafe fn strip_energy(p: *const u8, stride: isize, hbd: i32) -> [i32; 2] {
  let mut top = [_mm256_setzero_si256(); 4];
  let mut bot = [_mm256_setzero_si256(); 4];
  for i in 0..4 {
    top[i] = load16(p.offset(i as isize * stride), hbd);
    bot[i] = load16(p.offset((i as isize + 4) * stride), hbd);
  }
  let e = energy8(&mut top, &mut bot);
  [_mm256_extract_epi32(e, 0), _mm256_extract_epi32(e, 4)]
}
