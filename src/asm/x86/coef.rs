// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! x86 coefficient level and context kernels, ported from libaom
//! `av1_txb_init_levels_avx2`, `av1_txb_init_levels_sse4_1`
//! (av1/encoder/x86/encodetxb_avx2.c, encodetxb_sse4.c) and
//! `av1_get_nz_map_contexts_sse2` (av1/encoder/x86/encodetxb_sse2.c).
//!
//! Levels are stored one column per `height + TX_PAD_HOR` bytes, as in
//! libaom. Each function returns `false` when it does not run, and the caller
//! then uses the scalar code.
//!
//! Two departures from libaom, both to match the scalar code and the NEON
//! kernels: a level is clamped to 127 before the 16-to-8-bit pack, so a
//! coefficient of -32768 or below gives 127 rather than 128, and the
//! `TX_PAD_END` bytes after the bottom pad are zeroed. 8-bit input holds
//! 16-bit coefficients, which are loaded in the lane order the 32-bit pack
//! produces.

use crate::context::{
  av1_get_coded_tx_size, TxClass, MAX_CODED_TX_SQUARE, TX_CLASS_2D,
  TX_CLASS_HORIZ, TX_PAD_BOTTOM, TX_PAD_HOR,
};
use crate::cpu_features::CpuFeatureLevel;
use crate::transform::TxSize;
use crate::util::{Coefficient, Pixel, PixelType};
use std::arch::x86_64::*;

const TX_PAD_END: usize = 16;
const SIG_COEF_CONTEXTS_2D: i8 = 26;
const S0: i8 = SIG_COEF_CONTEXTS_2D;
const S5: i8 = SIG_COEF_CONTEXTS_2D + 5;
const S10: i8 = SIG_COEF_CONTEXTS_2D + 10;

/// Bytes of `levels` that the kernels read or write for a coded block of
/// `width` columns of `height` levels: the columns, the bottom pad and the
/// end pad.
#[inline(always)]
pub(crate) const fn levels_len(width: usize, height: usize) -> usize {
  (width + TX_PAD_BOTTOM) * (height + TX_PAD_HOR) + TX_PAD_END
}

/// Writes `min(|c|, 127)` for every coefficient of the coded block, the
/// `TX_PAD_HOR` zeros after each column and the zeroed bottom and end pads.
/// `coeffs` holds `width` columns of `height` coefficients.
#[inline(always)]
pub fn txb_init_levels<T: Coefficient>(
  coeffs: &[T], width: usize, height: usize, levels: &mut [u8],
  cpu: CpuFeatureLevel,
) -> bool {
  if cpu < CpuFeatureLevel::SSE4_1 {
    return false;
  }
  assert!(matches!(height, 4 | 8 | 16 | 32));
  assert!(width >= 4 && width <= 32 && width % 2 == 0);
  // The 4- and 8-high AVX2 paths take four columns per step.
  assert!(height > 8 || width % 4 == 0);
  assert!(coeffs.len() >= width * height);
  assert!(levels.len() >= levels_len(width, height));
  let cf = coeffs.as_ptr() as *const u8;
  let ls = levels.as_mut_ptr();
  let w32 = match <T::Pixel as Pixel>::type_enum() {
    PixelType::U8 => false,
    PixelType::U16 => true,
  };
  // SAFETY: the asserts bound every load to `coeffs` and every store to
  // `levels`, and the CPU level was checked for each path.
  unsafe {
    if cpu >= CpuFeatureLevel::AVX2 {
      if w32 {
        init_levels_avx2::<true>(cf, width, height, ls);
      } else {
        init_levels_avx2::<false>(cf, width, height, ls);
      }
    } else if w32 {
      init_levels_sse4::<true>(cf, width, height, ls);
    } else {
      init_levels_sse4::<false>(cf, width, height, ls);
    }
  }
  true
}

#[inline(always)]
const fn coeff_bytes(w32: bool) -> usize {
  if w32 {
    4
  } else {
    2
  }
}

#[inline(always)]
unsafe fn zero4(p: *mut u8) {
  (p as *mut u32).write_unaligned(0);
}

/// Sixteen coefficients in the lane order of libaom's
/// `_mm256_packs_epi32(load(cf), load(cf + 8))`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn pack16_avx2<const W32: bool>(cf: *const u8) -> __m256i {
  if W32 {
    _mm256_packs_epi32(
      _mm256_loadu_si256(cf as *const __m256i),
      _mm256_loadu_si256(cf.add(32) as *const __m256i),
    )
  } else {
    _mm256_permute4x64_epi64(_mm256_loadu_si256(cf as *const __m256i), 0xd8)
  }
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn abs_sat_avx2(x: __m256i) -> __m256i {
  _mm256_min_epu16(_mm256_abs_epi16(x), _mm256_set1_epi16(127))
}

/// libaom `av1_txb_init_levels_avx2`.
#[target_feature(enable = "avx2")]
unsafe fn init_levels_avx2<const W32: bool>(
  mut cf: *const u8, width: usize, height: usize, levels: *mut u8,
) {
  let es = coeff_bytes(W32);
  let y_zeros = _mm256_setzero_si256();
  let zero = _mm_setzero_si128();
  let mut ls = levels;
  if height == 4 {
    let ls_end = levels.add(width * 8);
    loop {
      let abs01 = abs_sat_avx2(pack16_avx2::<W32>(cf));
      let abs01_8 = _mm256_packs_epi16(abs01, y_zeros);
      let res_ = _mm256_shuffle_epi32(abs01_8, 0xd8);
      let res = _mm256_permute4x64_epi64(res_, 0xd8);
      _mm256_storeu_si256(ls as *mut __m256i, res);
      ls = ls.add(32);
      cf = cf.add(16 * es);
      if ls >= ls_end {
        break;
      }
    }
    _mm256_storeu_si256(ls as *mut __m256i, y_zeros);
    _mm_storeu_si128(ls.add(32) as *mut __m128i, zero);
  } else if height == 8 {
    let ls_end = levels.add(width * 12);
    loop {
      let abs_ab = abs_sat_avx2(pack16_avx2::<W32>(cf));
      let abs_cd = abs_sat_avx2(pack16_avx2::<W32>(cf.add(16 * es)));
      let abs_abcd = _mm256_packs_epi16(abs_ab, abs_cd);
      let res_ = _mm256_permute4x64_epi64(abs_abcd, 0xd8);
      let res = _mm256_shuffle_epi32(res_, 0xd8);
      let res0 = _mm256_castsi256_si128(res);
      let res1 = _mm256_extracti128_si256(res, 1);
      _mm_storel_epi64(ls as *mut __m128i, res0);
      zero4(ls.add(8));
      _mm_storel_epi64(ls.add(12) as *mut __m128i, _mm_srli_si128(res0, 8));
      zero4(ls.add(20));
      _mm_storel_epi64(ls.add(24) as *mut __m128i, res1);
      zero4(ls.add(32));
      _mm_storel_epi64(ls.add(36) as *mut __m128i, _mm_srli_si128(res1, 8));
      zero4(ls.add(44));
      cf = cf.add(32 * es);
      ls = ls.add(48);
      if ls >= ls_end {
        break;
      }
    }
    _mm256_storeu_si256(ls as *mut __m256i, y_zeros);
    _mm_storeu_si128(ls.add(32) as *mut __m128i, zero);
    _mm_storeu_si128(ls.add(48) as *mut __m128i, zero);
  } else if height == 16 {
    let ls_end = levels.add(width * 20);
    loop {
      let abs_ab = abs_sat_avx2(pack16_avx2::<W32>(cf));
      let abs_cd = abs_sat_avx2(pack16_avx2::<W32>(cf.add(16 * es)));
      let abs_abcd = _mm256_packs_epi16(abs_ab, abs_cd);
      let res_ = _mm256_permute4x64_epi64(abs_abcd, 0xd8);
      let res = _mm256_shuffle_epi32(res_, 0xd8);
      _mm_storeu_si128(ls as *mut __m128i, _mm256_castsi256_si128(res));
      _mm_storeu_si128(
        ls.add(20) as *mut __m128i,
        _mm256_extracti128_si256(res, 1),
      );
      cf = cf.add(32 * es);
      zero4(ls.add(16));
      zero4(ls.add(36));
      ls = ls.add(40);
      if ls >= ls_end {
        break;
      }
    }
    _mm256_storeu_si256(ls as *mut __m256i, y_zeros);
    _mm256_storeu_si256(ls.add(32) as *mut __m256i, y_zeros);
    _mm_storeu_si128(ls.add(64) as *mut __m128i, zero);
    _mm_storeu_si128(ls.add(80) as *mut __m128i, zero);
  } else {
    let ls_end = levels.add(width * 36);
    loop {
      let abs_ab = abs_sat_avx2(pack16_avx2::<W32>(cf));
      let abs_cd = abs_sat_avx2(pack16_avx2::<W32>(cf.add(16 * es)));
      let abs_abcd = _mm256_packs_epi16(abs_ab, abs_cd);
      let res_ = _mm256_permute4x64_epi64(abs_abcd, 0xd8);
      let res = _mm256_shuffle_epi32(res_, 0xd8);
      _mm256_storeu_si256(ls as *mut __m256i, res);
      cf = cf.add(32 * es);
      zero4(ls.add(32));
      ls = ls.add(36);
      if ls >= ls_end {
        break;
      }
    }
    _mm256_storeu_si256(ls as *mut __m256i, y_zeros);
    _mm256_storeu_si256(ls.add(32) as *mut __m256i, y_zeros);
    _mm256_storeu_si256(ls.add(64) as *mut __m256i, y_zeros);
    _mm256_storeu_si256(ls.add(96) as *mut __m256i, y_zeros);
    _mm_storeu_si128(ls.add(128) as *mut __m128i, zero);
    _mm_storeu_si128(ls.add(144) as *mut __m128i, zero);
  }
}

/// Eight coefficients as signed 16-bit lanes, as libaom's
/// `_mm_packs_epi32(load(cf), load(cf + 4))`.
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn pack8_sse4<const W32: bool>(cf: *const u8) -> __m128i {
  if W32 {
    _mm_packs_epi32(
      _mm_loadu_si128(cf as *const __m128i),
      _mm_loadu_si128(cf.add(16) as *const __m128i),
    )
  } else {
    _mm_loadu_si128(cf as *const __m128i)
  }
}

#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn abs_sat_sse4(x: __m128i) -> __m128i {
  _mm_min_epu16(_mm_abs_epi16(x), _mm_set1_epi16(127))
}

/// libaom `av1_txb_init_levels_sse4_1`.
#[target_feature(enable = "sse4.1")]
unsafe fn init_levels_sse4<const W32: bool>(
  mut cf: *const u8, width: usize, height: usize, levels: *mut u8,
) {
  let es = coeff_bytes(W32);
  let stride = height + TX_PAD_HOR;
  let zeros = _mm_setzero_si128();

  let bottom_len = TX_PAD_BOTTOM * stride + TX_PAD_END;
  let mut bottom_buf = levels.add(stride * width);
  let bottom_buf_end = bottom_buf.add(bottom_len);
  loop {
    _mm_storeu_si128(bottom_buf as *mut __m128i, zeros);
    bottom_buf = bottom_buf.add(16);
    if bottom_buf >= bottom_buf_end {
      break;
    }
  }

  let mut i = 0;
  let mut ls = levels;
  if height == 4 {
    loop {
      let abs_ab = abs_sat_sse4(pack8_sse4::<W32>(cf));
      let abs_ab8 = _mm_packs_epi16(abs_ab, zeros);
      let ls_ab = _mm_unpacklo_epi32(abs_ab8, zeros);
      _mm_storeu_si128(ls as *mut __m128i, ls_ab);
      ls = ls.add(stride << 1);
      cf = cf.add((height << 1) * es);
      i += 2;
      if i >= width {
        break;
      }
    }
  } else if height == 8 {
    loop {
      let abs_ab = abs_sat_sse4(pack8_sse4::<W32>(cf));
      let abs_ab8 = _mm_packs_epi16(abs_ab, zeros);
      _mm_storeu_si128(ls as *mut __m128i, abs_ab8);
      ls = ls.add(stride);
      cf = cf.add(height * es);
      i += 1;
      if i >= width {
        break;
      }
    }
  } else {
    loop {
      let mut j = 0;
      loop {
        let abs_ab = abs_sat_sse4(pack8_sse4::<W32>(cf));
        let abs_cd = abs_sat_sse4(pack8_sse4::<W32>(cf.add(8 * es)));
        let abs_abcd = _mm_packs_epi16(abs_ab, abs_cd);
        _mm_storeu_si128(ls.add(j) as *mut __m128i, abs_abcd);
        j += 16;
        cf = cf.add(16 * es);
        if j >= height {
          break;
        }
      }
      zero4(ls.add(height));
      ls = ls.add(stride);
      i += 1;
      if i >= width {
        break;
      }
    }
  }
}

// Context kernels (SSE2, the x86_64 baseline).

#[inline(always)]
unsafe fn ld(p: *const u8) -> __m128i {
  _mm_loadu_si128(p as *const __m128i)
}

#[inline(always)]
unsafe fn st(p: *mut u8, v: __m128i) {
  _mm_storeu_si128(p as *mut __m128i, v)
}

#[inline(always)]
unsafe fn ld3(p: *const u8) -> __m128i {
  _mm_min_epu8(ld(p), _mm_set1_epi8(3))
}

/// `_mm_shuffle_ps(a, b, 0x88)` on integer vectors: dwords 0 and 2 of each.
#[inline(always)]
unsafe fn shuf88(a: __m128i, b: __m128i) -> __m128i {
  _mm_castps_si128(_mm_shuffle_ps(
    _mm_castsi128_ps(a),
    _mm_castsi128_ps(b),
    0x88,
  ))
}

/// `_mm_shuffle_ps(a, b, 0x4e)` on integer vectors: the high half of `a` and
/// the low half of `b`.
#[inline(always)]
unsafe fn shuf4e(a: __m128i, b: __m128i) -> __m128i {
  _mm_castps_si128(_mm_shuffle_ps(
    _mm_castsi128_ps(a),
    _mm_castsi128_ps(b),
    0x4e,
  ))
}

/// libaom `load_8bit_8x2_to_1_reg_sse2`.
#[inline(always)]
unsafe fn ld_8x2(p: *const u8, stride: usize) -> __m128i {
  _mm_unpacklo_epi64(
    _mm_loadl_epi64(p as *const __m128i),
    _mm_loadl_epi64(p.add(stride) as *const __m128i),
  )
}

/// libaom `loadu_int16` into the low lane.
#[inline(always)]
unsafe fn ld_u16(p: *const u8) -> __m128i {
  _mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)
}

/// libaom `finish_nz_ctx_sse2`.
#[inline(always)]
unsafe fn finish(sum: __m128i, pos_to_offset: __m128i) -> __m128i {
  let count = _mm_avg_epu8(sum, _mm_setzero_si128());
  let count = _mm_min_epu8(count, _mm_set1_epi8(4));
  _mm_add_epi8(count, pos_to_offset)
}

/// Columns 0..4 (or 4..8) of a 4-high block, clamped to 3.
#[inline(always)]
unsafe fn ld_4x4(lv: *const u8) -> __m128i {
  const STRIDE: usize = 4 + TX_PAD_HOR;
  _mm_min_epu8(shuf88(ld(lv), ld(lv.add(2 * STRIDE))), _mm_set1_epi8(3))
}

/// libaom `get_4_nz_map_contexts_2d` (encodetxb_sse2.c).
#[inline(always)]
unsafe fn get_4_nz_map_contexts_2d(
  levels: *const u8, width: usize, last_idx: usize, cc_out: *mut u8,
) {
  const STRIDE: usize = 4 + TX_PAD_HOR;
  let pos_large = _mm_set1_epi8(21);
  let mut pos_to_offset =
    _mm_setr_epi8(0, 16, 16, 16, 16, 16, 16, 16, 6, 6, 21, 21, 6, 21, 21, 21);
  let mut col = width.min((((last_idx + 2) >> 4) + 1) << 2);
  debug_assert!(width > 4 && width % 4 == 0 && col > 0 && col % 4 == 0);

  let mut cur = ld_4x4(levels);
  let mut cur_p = _mm_add_epi8(cur, _mm_srli_epi32(cur, 8));
  let mut cc = cc_out;
  let mut lv = levels.add(4 * STRIDE);
  loop {
    let nxt_c = ld_4x4(lv);
    let nxt_p = _mm_add_epi8(nxt_c, _mm_srli_epi32(nxt_c, 8));
    let nxt1_p =
      _mm_or_si128(_mm_srli_si128(cur_p, 4), _mm_slli_si128(nxt_p, 12));
    let nxt2_c = shuf4e(cur, nxt_c);
    let sum = _mm_add_epi8(_mm_srli_epi32(cur_p, 8), nxt1_p);
    let sum = _mm_add_epi8(sum, nxt2_c);
    st(cc, finish(sum, pos_to_offset));
    pos_to_offset = pos_large;
    cur = nxt_c;
    cur_p = nxt_p;
    lv = lv.add(4 * STRIDE);
    cc = cc.add(16);
    col -= 4;
    if col == 0 {
      break;
    }
  }
  *cc_out = 0;
}

/// libaom `get_4_nz_map_contexts_hv`.
#[inline(always)]
unsafe fn get_4_nz_map_contexts_hv(
  levels: *const u8, width: usize, last_idx: usize, is_hor: bool,
  cc_out: *mut u8,
) {
  const STRIDE: usize = 4 + TX_PAD_HOR;
  debug_assert!(width % 4 == 0);
  let mut cur = ld_4x4(levels);
  let mut lv = levels.add(4 * STRIDE);
  let mut cc = cc_out;
  if is_hor {
    let mut pos_to_offset = _mm_setr_epi8(
      S0, S0, S0, S0, S5, S5, S5, S5, S10, S10, S10, S10, S10, S10, S10, S10,
    );
    let pos_large = _mm_set1_epi8(S10);
    let mut col = width.min(((last_idx + 15) >> 4) << 2);
    debug_assert!(col > 0 && col % 4 == 0);
    loop {
      let nxt = ld_4x4(lv);
      let sh1 = _mm_or_si128(_mm_srli_si128(cur, 4), _mm_slli_si128(nxt, 12));
      let sh2 = shuf4e(cur, nxt);
      let sh3 = _mm_or_si128(_mm_srli_si128(cur, 12), _mm_slli_si128(nxt, 4));
      let sum = _mm_add_epi8(_mm_srli_epi32(cur, 8), sh1);
      let sum = _mm_add_epi8(sum, sh2);
      let sum = _mm_add_epi8(sum, sh3);
      let sum = _mm_add_epi8(sum, nxt);
      st(cc, finish(sum, pos_to_offset));
      pos_to_offset = pos_large;
      cur = nxt;
      lv = lv.add(4 * STRIDE);
      cc = cc.add(16);
      col -= 4;
      if col == 0 {
        break;
      }
    }
  } else {
    let pos_to_offset = _mm_setr_epi8(
      S0, S5, S10, S10, S0, S5, S10, S10, S0, S5, S10, S10, S0, S5, S10, S10,
    );
    let mut col = width.min((last_idx + 3) & !3);
    debug_assert!(col > 0 && col % 4 == 0);
    loop {
      let nxt = ld_4x4(lv);
      let sh1 = _mm_or_si128(_mm_srli_si128(cur, 4), _mm_slli_si128(nxt, 12));
      let p = _mm_add_epi8(cur, _mm_srli_epi32(cur, 8));
      let q = _mm_add_epi8(p, _mm_srli_epi32(p, 16));
      let sum = _mm_add_epi8(_mm_srli_epi32(q, 8), sh1);
      st(cc, finish(sum, pos_to_offset));
      cur = nxt;
      lv = lv.add(4 * STRIDE);
      cc = cc.add(16);
      col -= 4;
      if col == 0 {
        break;
      }
    }
  }
}

/// libaom `get_8_coeff_contexts_2d` (encodetxb_sse2.c).
#[inline(always)]
unsafe fn get_8_coeff_contexts_2d(
  levels: *const u8, width: usize, last_idx: usize, cc_out: *mut u8,
) {
  const STRIDE: usize = 8 + TX_PAD_HOR;
  let const_3 = _mm_set1_epi8(3);
  debug_assert!(width != 8 && width % 2 == 0);
  let mut col;
  let mut pos0;
  let mut pos1;
  let pos2 = _mm_set1_epi8(21);
  if width < 8 {
    col = if last_idx <= 3 { 2 } else { 4 };
    pos0 = _mm_setr_epi8(
      0, 11, 6, 6, 21, 21, 21, 21, 11, 11, 6, 21, 21, 21, 21, 21,
    );
    pos1 = _mm_setr_epi8(
      11, 11, 21, 21, 21, 21, 21, 21, 11, 11, 21, 21, 21, 21, 21, 21,
    );
  } else {
    debug_assert!(width >= 16);
    if last_idx <= 14 {
      col = if last_idx <= 5 { 2 } else { 4 };
    } else if last_idx <= 43 {
      col = if last_idx <= 27 { 6 } else { 8 };
    } else {
      col = width.min(10 + (((last_idx - 44) >> 4) << 1));
    }
    pos0 = _mm_set1_epi8(16);
    pos1 = _mm_setr_epi8(
      6, 6, 21, 21, 21, 21, 21, 21, 6, 21, 21, 21, 21, 21, 21, 21,
    );
  }
  debug_assert!(col > 0 && col % 2 == 0);

  let c01 = _mm_min_epu8(ld_8x2(levels, STRIDE), const_3);
  let mut p01 = _mm_add_epi8(c01, _mm_srli_epi64(c01, 8));
  let mut cc = cc_out;
  let mut lv = levels.add(2 * STRIDE);
  loop {
    let c23 = _mm_min_epu8(ld_8x2(lv, STRIDE), const_3);
    let p23 = _mm_add_epi8(c23, _mm_srli_epi64(c23, 8));
    let p12 = shuf4e(p01, p23);
    let sum = _mm_add_epi8(_mm_srli_epi64(p01, 8), p12);
    let sum = _mm_add_epi8(sum, c23);
    st(cc, finish(sum, pos0));
    pos0 = pos1;
    pos1 = pos2;
    p01 = p23;
    lv = lv.add(2 * STRIDE);
    cc = cc.add(16);
    col -= 2;
    if col == 0 {
      break;
    }
  }
  *cc_out = 0;
}

/// libaom `get_8_coeff_contexts_hv`.
#[inline(always)]
unsafe fn get_8_coeff_contexts_hv(
  levels: *const u8, width: usize, last_idx: usize, is_hor: bool,
  cc_out: *mut u8,
) {
  const STRIDE: usize = 8 + TX_PAD_HOR;
  let const_3 = _mm_set1_epi8(3);
  debug_assert!(width % 2 == 0);
  let mut c01 = _mm_min_epu8(ld_8x2(levels, STRIDE), const_3);
  let mut cc = cc_out;
  if is_hor {
    let mut pos_to_offset = _mm_setr_epi8(
      S0, S0, S0, S0, S0, S0, S0, S0, S5, S5, S5, S5, S5, S5, S5, S5,
    );
    let pos_large = _mm_set1_epi8(S10);
    let mut col = width.min(((last_idx + 15) >> 4) << 1);
    debug_assert!(col > 0 && col % 2 == 0);
    let mut c23 =
      _mm_min_epu8(ld_8x2(levels.add(2 * STRIDE), STRIDE), const_3);
    let mut s01 = _mm_add_epi8(c01, c23);
    let mut lv = levels.add(4 * STRIDE);
    loop {
      let c45 = _mm_min_epu8(ld_8x2(lv, STRIDE), const_3);
      let s23 = _mm_add_epi8(c23, c45);
      let mid = shuf4e(s01, s23);
      let sum = _mm_add_epi8(_mm_srli_epi64(c01, 8), mid);
      let sum = _mm_add_epi8(sum, s23);
      st(cc, finish(sum, pos_to_offset));
      pos_to_offset = pos_large;
      c01 = c23;
      c23 = c45;
      s01 = s23;
      lv = lv.add(2 * STRIDE);
      cc = cc.add(16);
      col -= 2;
      if col == 0 {
        break;
      }
    }
  } else {
    let pos_to_offset = _mm_setr_epi8(
      S0, S5, S10, S10, S10, S10, S10, S10, S0, S5, S10, S10, S10, S10, S10,
      S10,
    );
    let mut col = width.min((last_idx + 1) & !1);
    debug_assert!(col > 0 && col % 2 == 0);
    let mut lv = levels.add(2 * STRIDE);
    loop {
      let c23 = _mm_min_epu8(ld_8x2(lv, STRIDE), const_3);
      let c12 = shuf4e(c01, c23);
      let p = _mm_add_epi8(c01, _mm_srli_epi64(c01, 8));
      let q = _mm_add_epi8(p, _mm_srli_epi64(p, 16));
      let sum = _mm_add_epi8(_mm_srli_epi64(q, 8), c12);
      st(cc, finish(sum, pos_to_offset));
      c01 = c23;
      lv = lv.add(2 * STRIDE);
      cc = cc.add(16);
      col -= 2;
      if col == 0 {
        break;
      }
    }
  }
}

/// libaom `kLastIdxToCols16n`.
const LAST_IDX_TO_COLS_16N: [u8; 37] = [
  1, 1, 2, 2, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7,
  7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8,
];

/// libaom `get_cols_16n_2d`.
#[inline(always)]
fn get_cols_16n_2d(width: usize, last_idx: usize) -> usize {
  let col = if last_idx <= 36 {
    LAST_IDX_TO_COLS_16N[last_idx] as usize
  } else if last_idx <= 120 {
    9 + (((last_idx - 25) * 21) >> 8)
  } else if last_idx <= 275 {
    16 + ((last_idx - 120) >> 4)
  } else {
    width
  };
  width.min(col)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Band {
  All21,
  WideHi,
  Wide,
  Square,
  Tall,
}

/// libaom `run_2d_band16_sse2`.
#[inline(always)]
unsafe fn run_2d_band16(
  lv_band: *const u8, stride: usize, mut col: usize, cc_stride: usize,
  mode: Band, zero_tail: bool, cc_band: *mut u8,
) {
  debug_assert!(col > 0);
  let const_3 = _mm_set1_epi8(3);
  let mut pos0;
  let mut pos1;
  let mut pos2;
  let top_21;
  match mode {
    Band::All21 => {
      pos0 = _mm_set1_epi8(21);
      pos1 = pos0;
      pos2 = pos0;
      top_21 = pos0;
    }
    Band::WideHi => {
      pos0 = _mm_set1_epi8(16);
      pos1 = pos0;
      pos2 = _mm_set1_epi8(21);
      top_21 = pos2;
    }
    Band::Wide => {
      pos0 = _mm_set1_epi8(16);
      pos1 = pos0;
      pos2 = _mm_setr_epi8(
        6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
      );
      top_21 = _mm_slli_si128(_mm_cvtsi32_si128(21), 15);
    }
    Band::Square => {
      pos0 = _mm_setr_epi8(
        0, 1, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
      );
      top_21 = _mm_slli_si128(_mm_cvtsi32_si128(21), 15);
      pos1 = pos0;
      pos2 = pos0;
    }
    Band::Tall => {
      pos0 = _mm_setr_epi8(
        0, 11, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
      );
      pos1 = _mm_setr_epi8(
        11, 11, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
      );
      pos2 = _mm_setr_epi8(
        11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21,
      );
      top_21 = pos2;
    }
  }

  let cl0 = _mm_min_epu8(ld(lv_band), const_3);
  let cl1 = _mm_min_epu8(ld(lv_band.add(stride)), const_3);
  let mut p0_s1;
  let mut p1;
  let mut p1_s1;
  if zero_tail {
    let p0 = _mm_add_epi8(cl0, _mm_srli_si128(cl0, 1));
    p0_s1 = _mm_srli_si128(p0, 1);
    p1 = _mm_add_epi8(cl1, _mm_srli_si128(cl1, 1));
    p1_s1 = _mm_srli_si128(p1, 1);
  } else {
    let t0 = _mm_min_epu8(ld_u16(lv_band.add(16)), const_3);
    let p0 = _mm_add_epi8(
      cl0,
      _mm_or_si128(_mm_srli_si128(cl0, 1), _mm_slli_si128(t0, 15)),
    );
    let pt0 = _mm_add_epi8(t0, _mm_srli_si128(t0, 1));
    p0_s1 = _mm_or_si128(_mm_srli_si128(p0, 1), _mm_slli_si128(pt0, 15));

    let t1 = _mm_min_epu8(ld_u16(lv_band.add(stride + 16)), const_3);
    p1 = _mm_add_epi8(
      cl1,
      _mm_or_si128(_mm_srli_si128(cl1, 1), _mm_slli_si128(t1, 15)),
    );
    let pt1 = _mm_add_epi8(t1, _mm_srli_si128(t1, 1));
    p1_s1 = _mm_or_si128(_mm_srli_si128(p1, 1), _mm_slli_si128(pt1, 15));
  }

  let mut lv = lv_band.add(2 * stride);
  let mut cc = cc_band;
  loop {
    let cl2 = _mm_min_epu8(ld(lv), const_3);
    let sum = _mm_add_epi8(p0_s1, p1);
    let sum = _mm_add_epi8(sum, cl2);
    st(cc, finish(sum, pos0));

    let p2;
    let p2_s1;
    if zero_tail {
      p2 = _mm_add_epi8(cl2, _mm_srli_si128(cl2, 1));
      p2_s1 = _mm_srli_si128(p2, 1);
    } else {
      let t2 = _mm_min_epu8(ld_u16(lv.add(16)), const_3);
      p2 = _mm_add_epi8(
        cl2,
        _mm_or_si128(_mm_srli_si128(cl2, 1), _mm_slli_si128(t2, 15)),
      );
      let pt2 = _mm_add_epi8(t2, _mm_srli_si128(t2, 1));
      p2_s1 = _mm_or_si128(_mm_srli_si128(p2, 1), _mm_slli_si128(pt2, 15));
    }

    match mode {
      Band::Square => {
        pos0 = _mm_or_si128(_mm_srli_si128(pos0, 1), top_21);
      }
      Band::Wide => {
        pos0 = pos1;
        pos1 = pos2;
        pos2 = _mm_or_si128(_mm_srli_si128(pos2, 1), top_21);
      }
      Band::WideHi | Band::Tall => {
        pos0 = pos1;
        pos1 = pos2;
      }
      Band::All21 => {}
    }
    p0_s1 = p1_s1;
    p1 = p2;
    p1_s1 = p2_s1;
    lv = lv.add(stride);
    cc = cc.add(cc_stride);
    col -= 1;
    if col == 0 {
      break;
    }
  }
}

/// libaom `get_16n_all_coeff_contexts_2d`.
#[inline(always)]
unsafe fn get_16n_all_coeff_contexts_2d(
  levels: *const u8, real_width: usize, real_height: usize, width: usize,
  height: usize, last_idx: usize, cc: *mut u8,
) {
  debug_assert!(height == 16 || height == 32);
  let col = get_cols_16n_2d(width, last_idx);
  if height == 16 {
    let stride = 16 + TX_PAD_HOR;
    if real_width < real_height {
      run_2d_band16(levels, stride, col, 16, Band::Tall, true, cc);
    } else {
      debug_assert!(real_width > real_height);
      run_2d_band16(levels, stride, col, 16, Band::Wide, true, cc);
    }
  } else {
    let stride = 32 + TX_PAD_HOR;
    let mode = if real_width == real_height {
      Band::Square
    } else if real_width < real_height {
      Band::Tall
    } else {
      Band::Wide
    };
    run_2d_band16(levels, stride, col, 32, mode, false, cc);
    // Row 16 first appears in the default scan at index 107 (8x32), 136
    // (32x32) and 151 (16x32).
    if last_idx >= 107 {
      let hi =
        if real_width > real_height { Band::WideHi } else { Band::All21 };
      run_2d_band16(levels.add(16), stride, col, 32, hi, true, cc.add(16));
    }
  }
  *cc = 0;
}

/// libaom `get_32h_coeff_contexts_ver`.
#[inline(always)]
unsafe fn get_32h_coeff_contexts_ver(
  levels: *const u8, stride: usize, mut col: usize, h_rows: usize,
  cc_out: *mut u8,
) {
  debug_assert!(col > 0 && (h_rows == 16 || h_rows == 32));
  let const_3 = _mm_set1_epi8(3);
  let pos_lo = _mm_setr_epi8(
    S0, S5, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10,
    S10,
  );
  let mut lv = levels;
  let mut cc = cc_out;
  if h_rows == 16 {
    loop {
      let m1 = ld3(lv.add(1));
      let m2 = ld3(lv.add(2));
      let m3 = ld3(lv.add(3));
      let m4 = ld3(lv.add(4));
      let nxt = _mm_min_epu8(ld(lv.add(stride)), const_3);
      let sum = _mm_add_epi8(
        _mm_add_epi8(_mm_add_epi8(m1, m2), _mm_add_epi8(m3, m4)),
        nxt,
      );
      st(cc, finish(sum, pos_lo));
      lv = lv.add(stride);
      cc = cc.add(32);
      col -= 1;
      if col == 0 {
        break;
      }
    }
  } else {
    let pos_hi = _mm_set1_epi8(S10);
    let mut cur_hi = ld3(lv.add(16));
    loop {
      let m1 = ld3(lv.add(1));
      let m2 = ld3(lv.add(2));
      let m3 = ld3(lv.add(3));
      let m4 = ld3(lv.add(4));
      let nxt_lo = ld3(lv.add(stride));
      let sum_lo = _mm_add_epi8(
        _mm_add_epi8(_mm_add_epi8(m1, m2), _mm_add_epi8(m3, m4)),
        nxt_lo,
      );
      st(cc, finish(sum_lo, pos_lo));

      // The high band is followed by TX_PAD_HOR zeros.
      let nxt_hi = ld3(lv.add(stride + 16));
      let p = _mm_add_epi8(cur_hi, _mm_srli_si128(cur_hi, 1));
      let q = _mm_add_epi8(p, _mm_srli_si128(p, 2));
      let sum_hi = _mm_add_epi8(_mm_srli_si128(q, 1), nxt_hi);
      st(cc.add(16), finish(sum_hi, pos_hi));
      cur_hi = nxt_hi;
      lv = lv.add(stride);
      cc = cc.add(32);
      col -= 1;
      if col == 0 {
        break;
      }
    }
  }
}

/// libaom `get_16n_coeff_contexts_ver`.
#[inline(always)]
unsafe fn get_16n_coeff_contexts_ver(
  levels: *const u8, width: usize, height: usize, last_idx: usize,
  cc_out: *mut u8,
) {
  debug_assert!(height == 16 || height == 32);
  let stride = height + TX_PAD_HOR;
  let mut col = width.min(last_idx);
  debug_assert!(col > 0);
  if height == 32 {
    let h_rows = if last_idx > (width << 4) { 32 } else { 16 };
    get_32h_coeff_contexts_ver(levels, stride, col, h_rows, cc_out);
    return;
  }
  let pos_lo = _mm_setr_epi8(
    S0, S5, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10,
    S10,
  );
  let mut lv = levels;
  let mut cc = cc_out;
  let mut cur = ld3(lv);
  lv = lv.add(stride);
  loop {
    let nxt = ld3(lv);
    let p = _mm_add_epi8(cur, _mm_srli_si128(cur, 1));
    let q = _mm_add_epi8(p, _mm_srli_si128(p, 2));
    let sum = _mm_add_epi8(_mm_srli_si128(q, 1), nxt);
    st(cc, finish(sum, pos_lo));
    cur = nxt;
    lv = lv.add(stride);
    cc = cc.add(16);
    col -= 1;
    if col == 0 {
      break;
    }
  }
}

/// libaom `get_16n_hor_band_sse2`.
#[inline(always)]
unsafe fn get_16n_hor_band(
  lv_b: *const u8, stride: usize, mut col: usize, height: usize, cc_b: *mut u8,
) {
  debug_assert!(col > 0 && (height == 16 || height == 32));
  let pos2 = _mm_set1_epi8(S10);
  let mut pos0 = _mm_set1_epi8(S0);
  let mut pos1 = _mm_set1_epi8(S5);
  let c1 = ld3(lv_b.add(stride));
  let c2 = ld3(lv_b.add(2 * stride));
  let mut c3 = ld3(lv_b.add(3 * stride));
  let mut p12 = _mm_add_epi8(c1, c2);
  let mut p23 = _mm_add_epi8(c2, c3);
  let mut lv0 = lv_b.add(1);
  let mut lv4 = lv_b.add(4 * stride);
  let mut cc = cc_b;
  loop {
    let c4 = ld3(lv4);
    let p34 = _mm_add_epi8(c3, c4);
    let l0 = ld3(lv0);
    let sum = _mm_add_epi8(l0, p12);
    let sum = _mm_add_epi8(sum, p34);
    st(cc, finish(sum, pos0));
    pos0 = pos1;
    pos1 = pos2;
    c3 = c4;
    p12 = p23;
    p23 = p34;
    lv0 = lv0.add(stride);
    lv4 = lv4.add(stride);
    cc = cc.add(height);
    col -= 1;
    if col == 0 {
      break;
    }
  }
}

/// libaom `get_16n_coeff_contexts_hor`.
#[inline(always)]
unsafe fn get_16n_coeff_contexts_hor(
  levels: *const u8, width: usize, height: usize, last_idx: usize, cc: *mut u8,
) {
  debug_assert!(height == 16 || height == 32);
  let stride = height + TX_PAD_HOR;
  let shift = 4 + (height >> 5);
  let col = width.min((last_idx + height - 1) >> shift);
  get_16n_hor_band(levels, stride, col, height, cc);
  if height == 32 && last_idx > 16 {
    // The column scan enters rows 16..31 of column c at index 32 * c + 16.
    let col1 = width.min((last_idx + 15) >> 5);
    get_16n_hor_band(levels.add(16), stride, col1, height, cc.add(16));
  }
}

/// libaom `get_4x4_2d_sse2`.
#[inline(always)]
unsafe fn get_4x4_2d(levels: *const u8, cc: *mut u8) {
  let pos_to_offset =
    _mm_setr_epi8(0, 1, 6, 6, 1, 6, 6, 21, 6, 6, 21, 21, 6, 21, 21, 21);
  let cur = ld_4x4(levels);
  let pair = _mm_add_epi8(cur, _mm_srli_epi32(cur, 8));
  let pair_down1 = _mm_srli_epi32(pair, 8);
  let sum = _mm_add_epi8(pair_down1, _mm_srli_si128(pair, 4));
  let sum = _mm_add_epi8(sum, _mm_srli_si128(cur, 8));
  st(cc, finish(sum, pos_to_offset));
  *cc = 0;
}

/// libaom `get_8x8_2d_sse2`.
#[inline(always)]
unsafe fn get_8x8_2d(levels: *const u8, last_idx: usize, cc: *mut u8) {
  const STRIDE: usize = 8 + TX_PAD_HOR;
  let const_3 = _mm_set1_epi8(3);
  let pos_to_offset_0 =
    _mm_setr_epi8(0, 1, 6, 6, 21, 21, 21, 21, 1, 6, 6, 21, 21, 21, 21, 21);
  let c01 = _mm_min_epu8(ld_8x2(levels, STRIDE), const_3);
  let c23 = _mm_min_epu8(ld_8x2(levels.add(2 * STRIDE), STRIDE), const_3);
  let p01 = _mm_add_epi8(c01, _mm_srli_epi64(c01, 8));
  let p23 = _mm_add_epi8(c23, _mm_srli_epi64(c23, 8));
  let p12 = shuf4e(p01, p23);
  let sum = _mm_add_epi8(_mm_srli_epi64(p01, 8), p12);
  let sum = _mm_add_epi8(sum, c23);
  st(cc, finish(sum, pos_to_offset_0));

  // The default 8x8 scan enters columns 2, 4 and 6 at indices 5, 14 and 27.
  if last_idx > 5 {
    let pos_to_offset_1 = _mm_setr_epi8(
      6, 6, 21, 21, 21, 21, 21, 21, 6, 21, 21, 21, 21, 21, 21, 21,
    );
    let c45 = _mm_min_epu8(ld_8x2(levels.add(4 * STRIDE), STRIDE), const_3);
    let p45 = _mm_add_epi8(c45, _mm_srli_epi64(c45, 8));
    let p34 = shuf4e(p23, p45);
    let sum = _mm_add_epi8(_mm_srli_epi64(p23, 8), p34);
    let sum = _mm_add_epi8(sum, c45);
    st(cc.add(16), finish(sum, pos_to_offset_1));

    if last_idx > 14 {
      let pos_to_offset_2 = _mm_set1_epi8(21);
      let c67 = _mm_min_epu8(ld_8x2(levels.add(6 * STRIDE), STRIDE), const_3);
      let p67 = _mm_add_epi8(c67, _mm_srli_epi64(c67, 8));
      let p56 = shuf4e(p45, p67);
      let sum = _mm_add_epi8(_mm_srli_epi64(p45, 8), p56);
      let sum = _mm_add_epi8(sum, c67);
      st(cc.add(32), finish(sum, pos_to_offset_2));

      if last_idx > 27 {
        let sum = _mm_add_epi8(_mm_srli_epi64(p67, 8), _mm_srli_si128(p67, 8));
        st(cc.add(48), finish(sum, pos_to_offset_2));
      }
    }
  }
  *cc = 0;
}

/// libaom `get_16x16_2d_sse2`.
#[inline(always)]
unsafe fn get_16x16_2d(levels: *const u8, last_idx: usize, cc_out: *mut u8) {
  const STRIDE: usize = 16 + TX_PAD_HOR;
  let mut col = if last_idx <= 36 {
    LAST_IDX_TO_COLS_16N[last_idx] as usize
  } else if last_idx <= 120 {
    // The default 16x16 scan enters columns 9, 11, 13, 14 and 15 at indices
    // 45, 66, 91, 119 and 120.
    if last_idx <= 66 {
      if last_idx <= 45 {
        9
      } else {
        11
      }
    } else if last_idx <= 91 {
      13
    } else if last_idx <= 119 {
      14
    } else {
      15
    }
  } else {
    16
  };
  debug_assert!(col > 0);

  let top_21 = _mm_slli_si128(_mm_cvtsi32_si128(21), 15);
  let mut pos =
    _mm_setr_epi8(0, 1, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21);
  let c0 = ld3(levels);
  let c1 = ld3(levels.add(STRIDE));
  let mut p0 = _mm_add_epi8(c0, _mm_srli_si128(c0, 1));
  let mut p1 = _mm_add_epi8(c1, _mm_srli_si128(c1, 1));
  let mut cc = cc_out;
  let mut lv = levels.add(2 * STRIDE);
  loop {
    let c2 = ld3(lv);
    let p2 = _mm_add_epi8(c2, _mm_srli_si128(c2, 1));
    let sum = _mm_add_epi8(_mm_srli_si128(p0, 1), p1);
    let sum = _mm_add_epi8(sum, c2);
    st(cc, finish(sum, pos));
    pos = _mm_or_si128(_mm_srli_si128(pos, 1), top_21);
    p0 = p1;
    p1 = p2;
    lv = lv.add(STRIDE);
    cc = cc.add(16);
    col -= 1;
    if col == 0 {
      break;
    }
  }
  *cc_out = 0;
}

/// Writes the context of every raster position that the coefficients before
/// `last_idx` in scan order occupy, for any scan with the class's order
/// (libaom `av1_get_nz_map_contexts_sse2` before its end-of-block context).
/// Other positions of `coeff_contexts` may be written with values that are
/// not contexts. `levels` must hold zeroed pads as `txb_init_levels` writes
/// them. A 2D block needs `last_idx >= 2`.
#[inline(always)]
pub fn nz_map_contexts_raster(
  levels: &[u8], last_idx: usize, tx_size: TxSize, tx_class: TxClass,
  coeff_contexts: &mut [u8; MAX_CODED_TX_SQUARE], cpu: CpuFeatureLevel,
) -> bool {
  if cpu < CpuFeatureLevel::SSE2 {
    return false;
  }
  let coded = av1_get_coded_tx_size(tx_size);
  let width = coded.width();
  let height = coded.height();
  assert!(levels.len() >= levels_len(width, height));
  assert!(last_idx >= 1 && last_idx < width * height);
  assert!(tx_class != TX_CLASS_2D || last_idx >= 2);
  let ls = levels.as_ptr();
  let cc = coeff_contexts.as_mut_ptr();
  // SAFETY: the column counts are at most `width`, so the loads stay in the
  // `levels_len` bytes checked above and the stores in the `width * height`
  // bytes of `coeff_contexts`.
  unsafe {
    if tx_class != TX_CLASS_2D {
      let is_hor = tx_class == TX_CLASS_HORIZ;
      if height == 4 {
        get_4_nz_map_contexts_hv(ls, width, last_idx, is_hor, cc);
      } else if height == 8 {
        get_8_coeff_contexts_hv(ls, width, last_idx, is_hor, cc);
      } else if is_hor {
        get_16n_coeff_contexts_hor(ls, width, height, last_idx, cc);
      } else {
        get_16n_coeff_contexts_ver(ls, width, height, last_idx, cc);
      }
    } else if tx_size == TxSize::TX_4X4 {
      get_4x4_2d(ls, cc);
    } else if tx_size == TxSize::TX_8X8 {
      get_8x8_2d(ls, last_idx, cc);
    } else if tx_size == TxSize::TX_16X16 {
      get_16x16_2d(ls, last_idx, cc);
    } else if height == 4 {
      get_4_nz_map_contexts_2d(ls, width, last_idx, cc);
    } else if height == 8 {
      get_8_coeff_contexts_2d(ls, width, last_idx, cc);
    } else {
      get_16n_all_coeff_contexts_2d(
        ls,
        tx_size.width(),
        tx_size.height(),
        width,
        height,
        last_idx,
        cc,
      );
    }
  }
  true
}
