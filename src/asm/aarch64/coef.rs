// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! NEON coefficient level and context kernels, ported from libaom
//! `av1_txb_init_levels_neon` and `av1_get_nz_map_contexts_neon`
//! (av1/encoder/arm/encodetxb_neon.c, AArch64 paths).
//!
//! Levels are stored one column per `height + TX_PAD_HOR` bytes, as in
//! libaom. Each function returns `false` when it does not run, and the caller
//! then uses the scalar code.

use crate::context::{
  av1_get_coded_tx_size, TxClass, MAX_CODED_TX_SQUARE, TX_CLASS_2D,
  TX_CLASS_HORIZ, TX_PAD_BOTTOM, TX_PAD_HOR,
};
use crate::cpu_features::CpuFeatureLevel;
use crate::transform::TxSize;
use crate::util::{Coefficient, Pixel, PixelType};
use core::arch::aarch64::*;

const TX_PAD_END: usize = 16;
const SIG_COEF_CONTEXTS_2D: u8 = 26;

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
  if cpu < CpuFeatureLevel::NEON {
    return false;
  }
  assert!(matches!(height, 4 | 8 | 16 | 32));
  assert!(width >= 4 && width <= 32 && width % 2 == 0);
  assert!(coeffs.len() >= width * height);
  assert!(levels.len() >= levels_len(width, height));
  // SAFETY: the asserts bound every load to `coeffs` and every store to
  // `levels`.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => init_levels(
        coeffs.as_ptr() as *const i16,
        width,
        height,
        levels.as_mut_ptr(),
      ),
      PixelType::U16 => init_levels(
        coeffs.as_ptr() as *const i32,
        width,
        height,
        levels.as_mut_ptr(),
      ),
    }
  }
  true
}

/// Eight coefficients as signed 16-bit lanes, saturated as libaom
/// `load_tran_low_to_s16q_sat` does.
trait Load8 {
  unsafe fn load8(p: *const Self) -> int16x8_t;
}

impl Load8 for i16 {
  #[inline(always)]
  unsafe fn load8(p: *const i16) -> int16x8_t {
    vld1q_s16(p)
  }
}

impl Load8 for i32 {
  #[inline(always)]
  unsafe fn load8(p: *const i32) -> int16x8_t {
    vcombine_s16(vqmovn_s32(vld1q_s32(p)), vqmovn_s32(vld1q_s32(p.add(4))))
  }
}

/// libaom `zero_bottom_pad_neon`: `TX_PAD_BOTTOM` columns and the end pad.
#[inline(always)]
unsafe fn zero_bottom_pad(pad: *mut u8, height: usize) {
  let zeros = vdupq_n_u8(0);
  let n = (TX_PAD_BOTTOM * (height + TX_PAD_HOR) + TX_PAD_END) / 16;
  for i in 0..n {
    vst1q_u8(pad.add(16 * i), zeros);
  }
}

/// libaom `av1_txb_init_levels_neon`.
#[inline(always)]
unsafe fn init_levels<C: Load8>(
  mut cf: *const C, width: usize, height: usize, levels: *mut u8,
) {
  let zeros = vdupq_n_s32(0);
  let zeros8 = vreinterpret_s8_s32(vget_low_s32(zeros));
  let mut ls = levels;
  match height {
    4 => {
      let stride = 4 + TX_PAD_HOR;
      for _ in 0..width / 2 {
        let abs_ab = vqabsq_s16(C::load8(cf));
        let abs_ab8 = vcombine_s8(vqmovn_s16(abs_ab), zeros8);
        let ls_ab = vreinterpretq_u8_s32(vzip1q_s32(
          vreinterpretq_s32_s8(abs_ab8),
          zeros,
        ));
        vst1q_u8(ls, ls_ab);
        ls = ls.add(stride << 1);
        cf = cf.add(8);
      }
      zero_bottom_pad(ls, 4);
    }
    8 => {
      let stride = 8 + TX_PAD_HOR;
      for _ in 0..width / 2 {
        let abs0 = vqabsq_s16(C::load8(cf));
        let abs1 = vqabsq_s16(C::load8(cf.add(8)));
        let abs0_u8 =
          vreinterpretq_u8_s8(vcombine_s8(vqmovn_s16(abs0), zeros8));
        let abs1_u8 =
          vreinterpretq_u8_s8(vcombine_s8(vqmovn_s16(abs1), zeros8));
        vst1q_u8(ls, abs0_u8);
        vst1q_u8(ls.add(stride), abs1_u8);
        ls = ls.add(stride << 1);
        cf = cf.add(16);
      }
      zero_bottom_pad(ls, 8);
    }
    16 => {
      let stride = 16 + TX_PAD_HOR;
      for _ in 0..width {
        let abs_ab = vqabsq_s16(C::load8(cf));
        let abs_cd = vqabsq_s16(C::load8(cf.add(8)));
        let abs_abcd = vreinterpretq_u8_s8(vcombine_s8(
          vqmovn_s16(abs_ab),
          vqmovn_s16(abs_cd),
        ));
        vst1q_u8(ls, abs_abcd);
        (ls.add(16) as *mut u32).write_unaligned(0);
        cf = cf.add(16);
        ls = ls.add(stride);
      }
      zero_bottom_pad(ls, 16);
    }
    _ => {
      debug_assert_eq!(height, 32);
      let stride = 32 + TX_PAD_HOR;
      for _ in 0..width {
        let abs0 = vqabsq_s16(C::load8(cf));
        let abs1 = vqabsq_s16(C::load8(cf.add(8)));
        let abs2 = vqabsq_s16(C::load8(cf.add(16)));
        let abs3 = vqabsq_s16(C::load8(cf.add(24)));
        let abs01 =
          vreinterpretq_u8_s8(vcombine_s8(vqmovn_s16(abs0), vqmovn_s16(abs1)));
        let abs23 =
          vreinterpretq_u8_s8(vcombine_s8(vqmovn_s16(abs2), vqmovn_s16(abs3)));
        vst1q_u8(ls, abs01);
        vst1q_u8(ls.add(16), abs23);
        (ls.add(32) as *mut u32).write_unaligned(0);
        cf = cf.add(32);
        ls = ls.add(stride);
      }
      zero_bottom_pad(ls, 32);
    }
  }
}

// get_4_nz_map_contexts_2d coefficients.
const C_4_PO_2D: [[u8; 16]; 2] = [
  [0, 1, 6, 6, 1, 6, 6, 21, 6, 6, 21, 21, 6, 21, 21, 21],
  [0, 16, 16, 16, 16, 16, 16, 16, 6, 6, 21, 21, 6, 21, 21, 21],
];

// SIG_COEF_CONTEXTS_2D + {0, 5, 10, 10} in each 32-bit lane.
const SIG_COEF_CONTEXTS_2D_X4_051010: u32 = SIG_COEF_CONTEXTS_2D as u32
  + ((SIG_COEF_CONTEXTS_2D as u32 + 5) << 8)
  + ((SIG_COEF_CONTEXTS_2D as u32 + 10) << 16)
  + ((SIG_COEF_CONTEXTS_2D as u32 + 10) << 24);

const S0: u8 = SIG_COEF_CONTEXTS_2D;
const S5: u8 = SIG_COEF_CONTEXTS_2D + 5;
const S10: u8 = SIG_COEF_CONTEXTS_2D + 10;

const C_4_PO_HOR: [u8; 16] =
  [S0, S0, S0, S0, S5, S5, S5, S5, S10, S10, S10, S10, S10, S10, S10, S10];

// get_8_coeff_contexts_2d coefficients, indexed by
// (width >= 8) + (width > 8).
const C_8_PO_2D_ALL: [[[u8; 16]; 2]; 3] = [
  [
    [0, 11, 6, 6, 21, 21, 21, 21, 11, 11, 6, 21, 21, 21, 21, 21],
    [11, 11, 21, 21, 21, 21, 21, 21, 11, 11, 21, 21, 21, 21, 21, 21],
  ],
  [
    [0, 1, 6, 6, 21, 21, 21, 21, 1, 6, 6, 21, 21, 21, 21, 21],
    [6, 6, 21, 21, 21, 21, 21, 21, 6, 21, 21, 21, 21, 21, 21, 21],
  ],
  [
    [0, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [6, 6, 21, 21, 21, 21, 21, 21, 6, 21, 21, 21, 21, 21, 21, 21],
  ],
];

const C_8_PO_VER: [u8; 16] =
  [S0, S5, S10, S10, S10, S10, S10, S10, S0, S5, S10, S10, S10, S10, S10, S10];

// get_16n_coeff_contexts_2d coefficients, indexed by
// (real_width >= real_height) + (real_width > real_height).
const C_16_PO_2D_ALL: [[[u8; 16]; 5]; 3] = [
  [
    [0, 11, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [11, 11, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [11, 11, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  ],
  [
    [0, 1, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [1, 6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  ],
  [
    [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16],
    [6, 6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [6, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
    [21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21],
  ],
];

const C_16_PO_VER: [u8; 16] = [
  S0, S5, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10, S10,
];

#[inline(always)]
unsafe fn ld(p: *const u8) -> uint8x16_t {
  vld1q_u8(p)
}

#[inline(always)]
unsafe fn u32x(v: uint8x16_t) -> uint32x4_t {
  vreinterpretq_u32_u8(v)
}

#[inline(always)]
unsafe fn u8x(v: uint32x4_t) -> uint8x16_t {
  vreinterpretq_u8_u32(v)
}

/// libaom `neon_vshr1_2d_u8x16`: each 8-byte half shifted down one byte.
#[inline(always)]
unsafe fn vshr1_2d(v: uint8x16_t) -> uint8x16_t {
  vreinterpretq_u8_u64(vshrq_n_u64::<8>(vreinterpretq_u64_u8(v)))
}

/// `min((sum + 1) >> 1, 4)`.
#[inline(always)]
unsafe fn finish(sum: uint8x16_t) -> uint8x16_t {
  vminq_u8(vrshrq_n_u8::<1>(sum), vdupq_n_u8(4))
}

/// libaom `get_4x4_nz_map_contexts_2d`.
#[inline(always)]
unsafe fn get_4x4_nz_map_contexts_2d(levels: *const u8, cc: *mut u8) {
  let pos_to_offset = ld(C_4_PO_2D[0].as_ptr());
  let const_3 = vdupq_n_u8(3);
  let v_0 = ld(levels);
  let v_16 = ld(levels.add(16));
  let lo = u32x(vminq_u8(u8x(vuzp1q_u32(u32x(v_0), u32x(v_16))), const_3));
  let zeros32 = vdupq_n_u32(0);
  let l0 = vshrq_n_u32::<8>(lo);
  let l2 = vshrq_n_u32::<16>(lo);
  let l1 = vextq_u32::<1>(lo, zeros32);
  let l4 = vextq_u32::<2>(lo, zeros32);
  let l3 = vextq_u32::<1>(l0, zeros32);
  let count = finish(vaddq_u8(
    u8x(l0),
    vaddq_u8(vaddq_u8(u8x(l1), u8x(l2)), vaddq_u8(u8x(l3), u8x(l4))),
  ));
  vst1q_u8(cc, vaddq_u8(count, pos_to_offset));
  *cc = 0;
}

/// libaom `get_4_nz_map_contexts_2d`.
#[inline(always)]
unsafe fn get_4_nz_map_contexts_2d(
  mut levels: *const u8, n_cols: usize, coeff_contexts: *mut u8,
) {
  let stride = 4 + TX_PAD_HOR;
  let pos_to_offset_large = vdupq_n_u8(21);
  let mut pos_to_offset = ld(C_4_PO_2D[1].as_ptr());
  let const_3 = vdupq_n_u8(3);
  let mut v_0 = u32x(ld(levels));
  let mut cc = coeff_contexts;
  debug_assert!(n_cols > 0 && n_cols % 4 == 0);
  for _ in 0..n_cols / 4 {
    let v_16 = u32x(ld(levels.add(16)));
    let v_32 = u32x(ld(levels.add(32)));
    let lo = u32x(vminq_u8(u8x(vuzp1q_u32(v_0, v_16)), const_3));
    let lo32 = u32x(vminq_u8(u8x(vuzp1q_u32(v_32, v_32)), const_3));
    let l0 = vshrq_n_u32::<8>(lo);
    let l2 = vshrq_n_u32::<16>(lo);
    let l1 = vextq_u32::<1>(lo, lo32);
    let l4 = vextq_u32::<2>(lo, lo32);
    let l3 = vextq_u32::<1>(l0, vshrq_n_u32::<8>(lo32));
    let count = finish(vaddq_u8(
      u8x(l0),
      vaddq_u8(vaddq_u8(u8x(l1), u8x(l2)), vaddq_u8(u8x(l3), u8x(l4))),
    ));
    v_0 = v_32;
    vst1q_u8(cc, vaddq_u8(count, pos_to_offset));
    pos_to_offset = pos_to_offset_large;
    levels = levels.add(4 * stride);
    cc = cc.add(16);
  }
  *coeff_contexts = 0;
}

/// libaom `get_4_nz_map_contexts_ver`.
#[inline(always)]
unsafe fn get_4_nz_map_contexts_ver(
  mut levels: *const u8, n_cols: usize, mut cc: *mut u8,
) {
  let stride = 4 + TX_PAD_HOR;
  let pos_to_offset = u8x(vdupq_n_u32(SIG_COEF_CONTEXTS_2D_X4_051010));
  let const_3 = vdupq_n_u8(3);
  let mut v_0 = u32x(ld(levels));
  debug_assert!(n_cols > 0 && n_cols % 4 == 0);
  for _ in 0..n_cols / 4 {
    let v_16 = u32x(ld(levels.add(16)));
    let v_32 = u32x(vminq_u8(ld(levels.add(32)), const_3));
    let lo = u32x(vminq_u8(u8x(vuzp1q_u32(v_0, v_16)), const_3));
    let l0 = vshrq_n_u32::<8>(lo);
    let l1 = vextq_u32::<1>(lo, v_32);
    let l2 = vshrq_n_u32::<16>(lo);
    let l3 = vshrq_n_u32::<24>(lo);
    let count =
      finish(vaddq_u8(vaddq_u8(u8x(l0), u8x(l1)), vaddq_u8(u8x(l2), u8x(l3))));
    v_0 = v_32;
    vst1q_u8(cc, vaddq_u8(count, pos_to_offset));
    levels = levels.add(4 * stride);
    cc = cc.add(16);
  }
}

/// libaom `get_4_nz_map_contexts_hor`.
#[inline(always)]
unsafe fn get_4_nz_map_contexts_hor(
  mut levels: *const u8, n_cols: usize, mut cc: *mut u8,
) {
  let stride = 4 + TX_PAD_HOR;
  let pos_to_offset_large = vdupq_n_u8(S10);
  let mut pos_to_offset = ld(C_4_PO_HOR.as_ptr());
  let const_3 = vdupq_n_u8(3);
  let v_0 = u32x(ld(levels));
  let v_16 = u32x(ld(levels.add(16)));
  let mut lo0 = u32x(vminq_u8(u8x(vuzp1q_u32(v_0, v_16)), const_3));
  debug_assert!(n_cols > 0 && n_cols % 4 == 0);
  for _ in 0..n_cols / 4 {
    let v_32 = u32x(ld(levels.add(32)));
    let v_48 = u32x(ld(levels.add(48)));
    let lo1 = u32x(vminq_u8(u8x(vuzp1q_u32(v_32, v_48)), const_3));
    let l0 = vshrq_n_u32::<8>(lo0);
    let l1 = vextq_u32::<1>(lo0, lo1);
    let l2 = vextq_u32::<2>(lo0, lo1);
    let l3 = vextq_u32::<3>(lo0, lo1);
    let count = finish(vaddq_u8(
      u8x(l0),
      vaddq_u8(vaddq_u8(u8x(l1), u8x(l2)), vaddq_u8(u8x(l3), u8x(lo1))),
    ));
    lo0 = lo1;
    vst1q_u8(cc, vaddq_u8(count, pos_to_offset));
    pos_to_offset = pos_to_offset_large;
    levels = levels.add(4 * stride);
    cc = cc.add(16);
  }
}

/// Two 8-level columns, `stride` apart, in one register.
#[inline(always)]
unsafe fn ld_8x2(p: *const u8, stride: usize) -> uint8x16_t {
  vcombine_u8(vld1_u8(p), vld1_u8(p.add(stride)))
}

/// libaom `get_8_coeff_contexts_2d`.
#[inline(always)]
unsafe fn get_8_coeff_contexts_2d(
  mut levels: *const u8, width: usize, n_cols: usize, coeff_contexts: *mut u8,
) {
  let stride = 8 + TX_PAD_HOR;
  let mut cc = coeff_contexts;
  debug_assert!(n_cols > 0 && n_cols % 2 == 0);
  let w_idx = usize::from(width >= 8) + usize::from(width > 8);
  let mut pos_to_offset = [
    ld(C_8_PO_2D_ALL[w_idx][0].as_ptr()),
    ld(C_8_PO_2D_ALL[w_idx][1].as_ptr()),
    vdupq_n_u8(21),
  ];
  let const_3 = vdupq_n_u8(3);
  let v01 = vminq_u8(ld_8x2(levels, stride), const_3);
  let s01_01 = vaddq_u8(v01, vshr1_2d(v01));
  let mut s12_01 = vshr1_2d(s01_01);
  let mut prev_s01 = s01_01;
  for _ in 0..n_cols / 2 {
    let v23 = vminq_u8(ld_8x2(levels.add(2 * stride), stride), const_3);
    let s01_23 = vaddq_u8(v23, vshr1_2d(v23));
    let s01_12 = vextq_u8::<8>(prev_s01, s01_23);
    let count = finish(vaddq_u8(s12_01, vaddq_u8(s01_12, v23)));
    vst1q_u8(cc, vaddq_u8(count, pos_to_offset[0]));
    s12_01 = vshr1_2d(s01_23);
    prev_s01 = s01_23;
    pos_to_offset[0] = pos_to_offset[1];
    pos_to_offset[1] = pos_to_offset[2];
    levels = levels.add(2 * stride);
    cc = cc.add(16);
  }
  *coeff_contexts = 0;
}

/// libaom `get_8_coeff_contexts_ver`.
#[inline(always)]
unsafe fn get_8_coeff_contexts_ver(
  mut levels: *const u8, n_cols: usize, mut cc: *mut u8,
) {
  let stride = 8 + TX_PAD_HOR;
  let pos_to_offset = ld(C_8_PO_VER.as_ptr());
  let const_3 = vdupq_n_u8(3);
  debug_assert!(n_cols > 0 && n_cols % 2 == 0);
  let mut v01 = vminq_u8(ld_8x2(levels, stride), const_3);
  for _ in 0..n_cols / 2 {
    let v23 = vminq_u8(ld_8x2(levels.add(2 * stride), stride), const_3);
    let v12 = vextq_u8::<8>(v01, v23);
    let r1 = vshr1_2d(v01);
    let r2 = vshr1_2d(r1);
    let s12 = vaddq_u8(r1, r2);
    let s34 =
      vreinterpretq_u8_u64(vshrq_n_u64::<16>(vreinterpretq_u64_u8(s12)));
    let count = finish(vaddq_u8(v12, vaddq_u8(s12, s34)));
    vst1q_u8(cc, vaddq_u8(count, pos_to_offset));
    v01 = v23;
    levels = levels.add(2 * stride);
    cc = cc.add(16);
  }
}

/// libaom `get_8_coeff_contexts_hor`.
#[inline(always)]
unsafe fn get_8_coeff_contexts_hor(
  mut levels: *const u8, n_cols: usize, mut cc: *mut u8,
) {
  let stride = 8 + TX_PAD_HOR;
  let pos_to_offset_large = vdupq_n_u8(S10);
  let const_3 = vdupq_n_u8(3);
  let mut pos_to_offset = vcombine_u8(vdup_n_u8(S0), vdup_n_u8(S5));
  debug_assert!(n_cols > 0 && n_cols % 2 == 0);
  let mut v01 = vminq_u8(ld_8x2(levels, stride), const_3);
  let mut v23 = vminq_u8(ld_8x2(levels.add(2 * stride), stride), const_3);
  let mut s12 = vaddq_u8(vextq_u8::<8>(v01, v23), v23);
  for _ in 0..n_cols / 2 {
    let v45 = vminq_u8(ld_8x2(levels.add(4 * stride), stride), const_3);
    let s34 = vaddq_u8(vextq_u8::<8>(v23, v45), v45);
    let r1 = vshr1_2d(v01);
    let count = finish(vaddq_u8(r1, vaddq_u8(s12, s34)));
    vst1q_u8(cc, vaddq_u8(count, pos_to_offset));
    v01 = v23;
    v23 = v45;
    s12 = s34;
    pos_to_offset = pos_to_offset_large;
    levels = levels.add(2 * stride);
    cc = cc.add(16);
  }
}

/// libaom `get_16n_coeff_contexts_2d` (AArch64 path).
#[inline(always)]
unsafe fn get_16n_coeff_contexts_2d(
  mut levels: *const u8, real_width: usize, real_height: usize, n_cols: usize,
  height: usize, coeff_contexts: *mut u8,
) {
  let mut cc = coeff_contexts;
  debug_assert!(n_cols > 0);
  let w_idx = usize::from(real_width >= real_height)
    + usize::from(real_width > real_height);
  let t = &C_16_PO_2D_ALL[w_idx];
  let mut pos_to_offset = [
    ld(t[0].as_ptr()),
    ld(t[1].as_ptr()),
    ld(t[2].as_ptr()),
    ld(t[3].as_ptr()),
    ld(t[4].as_ptr()),
  ];
  let const_3 = vdupq_n_u8(3);
  let zeros = vdupq_n_u8(0);
  if height == 16 {
    let stride = 16 + TX_PAD_HOR;
    let v_c0 = vminq_u8(ld(levels), const_3);
    let v_c1 = vminq_u8(ld(levels.add(stride)), const_3);
    let s01_c0 = vaddq_u8(v_c0, vextq_u8::<1>(v_c0, zeros));
    let mut s12_c0 = vextq_u8::<1>(s01_c0, zeros);
    let mut s01_c1 = vaddq_u8(v_c1, vextq_u8::<1>(v_c1, zeros));
    for _ in 0..n_cols {
      let v_c2 = vminq_u8(ld(levels.add(2 * stride)), const_3);
      let count = finish(vaddq_u8(s12_c0, vaddq_u8(s01_c1, v_c2)));
      vst1q_u8(cc, vaddq_u8(count, pos_to_offset[0]));
      s12_c0 = vextq_u8::<1>(s01_c1, zeros);
      s01_c1 = vaddq_u8(v_c2, vextq_u8::<1>(v_c2, zeros));
      pos_to_offset[0] = pos_to_offset[1];
      pos_to_offset[1] = pos_to_offset[2];
      pos_to_offset[2] = pos_to_offset[3];
      pos_to_offset[3] = pos_to_offset[4];
      levels = levels.add(stride);
      cc = cc.add(16);
    }
  } else {
    debug_assert_eq!(height, 32);
    let stride = 32 + TX_PAD_HOR;
    let pto_hi_2 = vdupq_n_u8(21);
    let mut pto_hi_0 =
      if real_width > real_height { pos_to_offset[0] } else { pto_hi_2 };
    let mut pto_hi_1 = pto_hi_0;
    let v0_c0 = vminq_u8(ld(levels), const_3);
    let v1_c0 = vminq_u8(ld(levels.add(16)), const_3);
    let v0_c1 = vminq_u8(ld(levels.add(stride)), const_3);
    let v1_c1 = vminq_u8(ld(levels.add(stride + 16)), const_3);
    let s01_lo_c0 = vaddq_u8(v0_c0, vextq_u8::<1>(v0_c0, v1_c0));
    let s01_hi_c0 = vaddq_u8(v1_c0, vextq_u8::<1>(v1_c0, zeros));
    let mut s12_lo_c0 = vextq_u8::<1>(s01_lo_c0, s01_hi_c0);
    let mut s12_hi_c0 = vextq_u8::<1>(s01_hi_c0, zeros);
    let mut s01_lo_c1 = vaddq_u8(v0_c1, vextq_u8::<1>(v0_c1, v1_c1));
    let mut s01_hi_c1 = vaddq_u8(v1_c1, vextq_u8::<1>(v1_c1, zeros));
    for _ in 0..n_cols {
      let v0_c2 = vminq_u8(ld(levels.add(2 * stride)), const_3);
      let v1_c2 = vminq_u8(ld(levels.add(2 * stride + 16)), const_3);
      let count_lo = finish(vaddq_u8(s12_lo_c0, vaddq_u8(s01_lo_c1, v0_c2)));
      let count_hi = finish(vaddq_u8(s12_hi_c0, vaddq_u8(s01_hi_c1, v1_c2)));
      vst1q_u8(cc, vaddq_u8(count_lo, pos_to_offset[0]));
      vst1q_u8(cc.add(16), vaddq_u8(count_hi, pto_hi_0));
      s12_lo_c0 = vextq_u8::<1>(s01_lo_c1, s01_hi_c1);
      s12_hi_c0 = vextq_u8::<1>(s01_hi_c1, zeros);
      s01_lo_c1 = vaddq_u8(v0_c2, vextq_u8::<1>(v0_c2, v1_c2));
      s01_hi_c1 = vaddq_u8(v1_c2, vextq_u8::<1>(v1_c2, zeros));
      pos_to_offset[0] = pos_to_offset[1];
      pos_to_offset[1] = pos_to_offset[2];
      pos_to_offset[2] = pos_to_offset[3];
      pos_to_offset[3] = pos_to_offset[4];
      pto_hi_0 = pto_hi_1;
      pto_hi_1 = pto_hi_2;
      levels = levels.add(stride);
      cc = cc.add(32);
    }
  }
  *coeff_contexts = 0;
}

/// libaom `get_16n_coeff_contexts_ver`.
#[inline(always)]
unsafe fn get_16n_coeff_contexts_ver(
  mut levels: *const u8, n_cols: usize, height: usize, mut cc: *mut u8,
) {
  let pos_to_offset = ld(C_16_PO_VER.as_ptr());
  let pos_to_offset_large = vdupq_n_u8(S10);
  let const_3 = vdupq_n_u8(3);
  let zeros = vdupq_n_u8(0);
  debug_assert!(n_cols > 0);
  if height == 16 {
    let stride = 16 + TX_PAD_HOR;
    let mut v_c0 = vminq_u8(ld(levels), const_3);
    for _ in 0..n_cols {
      let v_c1 = vminq_u8(ld(levels.add(stride)), const_3);
      let s12 =
        vaddq_u8(vextq_u8::<1>(v_c0, zeros), vextq_u8::<2>(v_c0, zeros));
      let s34 = vextq_u8::<2>(s12, zeros);
      let count = finish(vaddq_u8(v_c1, vaddq_u8(s12, s34)));
      vst1q_u8(cc, vaddq_u8(count, pos_to_offset));
      v_c0 = v_c1;
      levels = levels.add(stride);
      cc = cc.add(16);
    }
  } else {
    debug_assert_eq!(height, 32);
    let stride = 32 + TX_PAD_HOR;
    let mut v0_c0 = vminq_u8(ld(levels), const_3);
    let mut v1_c0 = vminq_u8(ld(levels.add(16)), const_3);
    for _ in 0..n_cols {
      let v0_c1 = vminq_u8(ld(levels.add(stride)), const_3);
      let v1_c1 = vminq_u8(ld(levels.add(stride + 16)), const_3);
      let s12_lo =
        vaddq_u8(vextq_u8::<1>(v0_c0, v1_c0), vextq_u8::<2>(v0_c0, v1_c0));
      let s12_hi =
        vaddq_u8(vextq_u8::<1>(v1_c0, zeros), vextq_u8::<2>(v1_c0, zeros));
      let s34_lo = vextq_u8::<2>(s12_lo, s12_hi);
      let count_lo = finish(vaddq_u8(v0_c1, vaddq_u8(s12_lo, s34_lo)));
      vst1q_u8(cc, vaddq_u8(count_lo, pos_to_offset));
      let s34_hi = vextq_u8::<2>(s12_hi, zeros);
      let count_hi = finish(vaddq_u8(v1_c1, vaddq_u8(s12_hi, s34_hi)));
      vst1q_u8(cc.add(16), vaddq_u8(count_hi, pos_to_offset_large));
      v0_c0 = v0_c1;
      v1_c0 = v1_c1;
      levels = levels.add(stride);
      cc = cc.add(32);
    }
  }
}

/// libaom `get_16n_coeff_contexts_hor` (AArch64 path).
#[inline(always)]
unsafe fn get_16n_coeff_contexts_hor(
  mut levels: *const u8, n_cols: usize, height: usize, mut cc: *mut u8,
) {
  let const_3 = vdupq_n_u8(3);
  let zeros = vdupq_n_u8(0);
  let mut pos_to_offset = [vdupq_n_u8(S0), vdupq_n_u8(S5), vdupq_n_u8(S10)];
  debug_assert!(n_cols > 0);
  if height == 16 {
    let stride = 16 + TX_PAD_HOR;
    let mut v_c0 = vminq_u8(ld(levels), const_3);
    let mut v_c1 = vminq_u8(ld(levels.add(stride)), const_3);
    let mut v_c2 = vminq_u8(ld(levels.add(2 * stride)), const_3);
    let mut v_c3 = vminq_u8(ld(levels.add(3 * stride)), const_3);
    for _ in 0..n_cols {
      let v_c4 = vminq_u8(ld(levels.add(4 * stride)), const_3);
      let count = finish(vaddq_u8(
        vextq_u8::<1>(v_c0, zeros),
        vaddq_u8(vaddq_u8(v_c1, v_c2), vaddq_u8(v_c3, v_c4)),
      ));
      vst1q_u8(cc, vaddq_u8(count, pos_to_offset[0]));
      v_c0 = v_c1;
      v_c1 = v_c2;
      v_c2 = v_c3;
      v_c3 = v_c4;
      pos_to_offset[0] = pos_to_offset[1];
      pos_to_offset[1] = pos_to_offset[2];
      levels = levels.add(stride);
      cc = cc.add(16);
    }
  } else {
    debug_assert_eq!(height, 32);
    let stride = 32 + TX_PAD_HOR;
    let mut v0_c0 = vminq_u8(ld(levels), const_3);
    let mut v1_c0 = vminq_u8(ld(levels.add(16)), const_3);
    let mut v0_c1 = vminq_u8(ld(levels.add(stride)), const_3);
    let mut v1_c1 = vminq_u8(ld(levels.add(stride + 16)), const_3);
    let mut v0_c2 = vminq_u8(ld(levels.add(2 * stride)), const_3);
    let mut v1_c2 = vminq_u8(ld(levels.add(2 * stride + 16)), const_3);
    let mut v0_c3 = vminq_u8(ld(levels.add(3 * stride)), const_3);
    let mut v1_c3 = vminq_u8(ld(levels.add(3 * stride + 16)), const_3);
    for _ in 0..n_cols {
      let v0_c4 = vminq_u8(ld(levels.add(4 * stride)), const_3);
      let v1_c4 = vminq_u8(ld(levels.add(4 * stride + 16)), const_3);
      let count_lo = finish(vaddq_u8(
        vextq_u8::<1>(v0_c0, v1_c0),
        vaddq_u8(vaddq_u8(v0_c1, v0_c2), vaddq_u8(v0_c3, v0_c4)),
      ));
      let count_hi = finish(vaddq_u8(
        vextq_u8::<1>(v1_c0, zeros),
        vaddq_u8(vaddq_u8(v1_c1, v1_c2), vaddq_u8(v1_c3, v1_c4)),
      ));
      vst1q_u8(cc, vaddq_u8(count_lo, pos_to_offset[0]));
      vst1q_u8(cc.add(16), vaddq_u8(count_hi, pos_to_offset[0]));
      v0_c0 = v0_c1;
      v1_c0 = v1_c1;
      v0_c1 = v0_c2;
      v1_c1 = v1_c2;
      v0_c2 = v0_c3;
      v1_c2 = v1_c3;
      v0_c3 = v0_c4;
      v1_c3 = v1_c4;
      pos_to_offset[0] = pos_to_offset[1];
      pos_to_offset[1] = pos_to_offset[2];
      levels = levels.add(stride);
      cc = cc.add(32);
    }
  }
}

// Upper bound on (scan[c] >> bhl) + 1 for c < active_eob over the default
// 2D scans, indexed by (active_eob - 1) >> 3 (libaom `c_diag_cols_by8`).
const C_DIAG_COLS_BY8: [u8; 62] = [
  4, 6, 7, 8, 9, 10, 11, 11, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18,
  18, 19, 19, 20, 20, 20, 21, 21, 22, 22, 22, 23, 23, 23, 24, 24, 24, 25, 25,
  25, 26, 26, 26, 27, 27, 27, 27, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
  31, 31, 31, 31,
];

/// libaom `nz_diag_n_cols_2d`: the columns that hold every
/// `scan[c]` for `c < active_eob` in a `TX_CLASS_2D` block.
#[inline(always)]
fn nz_diag_n_cols_2d(active_eob: usize, width: usize, height: usize) -> usize {
  debug_assert!(active_eob >= 1);
  let min = |a: usize, b: usize| if a < b { a } else { b };
  if height == 4 {
    return min(width, 4 + (((active_eob + 2) >> 4) << 2));
  }
  if height == 8 {
    if width == 4 {
      return 4;
    }
    if active_eob <= 5 {
      return 2;
    }
    if active_eob <= 14 {
      return 4;
    }
    if active_eob <= 27 {
      return 6;
    }
    if width == 8 || active_eob <= 43 {
      return 8;
    }
    return min(width, 8 + (((active_eob - 28) >> 4) << 1));
  }
  if active_eob <= 6 {
    return if active_eob <= 3 { 2 } else { 3 };
  }
  if width == 4 {
    return 4;
  }
  if width == 8 && active_eob > 28 {
    return 8;
  }
  if height == 16 && active_eob > 151 {
    return min(width, 16 + ((active_eob - 136) >> 4));
  }
  if active_eob > 8 * C_DIAG_COLS_BY8.len() {
    return width;
  }
  min(width, C_DIAG_COLS_BY8[(active_eob - 1) >> 3] as usize)
}

/// Contexts in raster order for every position `scan[c]`, `c < last_idx`,
/// of the scan the transform type uses (libaom
/// `av1_get_nz_map_contexts_neon` before its end-of-block context). Other
/// positions of `coeff_contexts` may be written with values that are not
/// contexts. `levels` must hold zeroed pads as `txb_init_levels` writes
/// them. A 2D block needs `last_idx >= 2`.
#[inline(always)]
pub fn nz_map_contexts_raster(
  levels: &[u8], last_idx: usize, tx_size: TxSize, tx_class: TxClass,
  coeff_contexts: &mut [u8; MAX_CODED_TX_SQUARE], cpu: CpuFeatureLevel,
) -> bool {
  if cpu < CpuFeatureLevel::NEON {
    return false;
  }
  let coded = av1_get_coded_tx_size(tx_size);
  let width = coded.width();
  let height = coded.height();
  let bhl = coded.height_log2();
  assert!(levels.len() >= levels_len(width, height));
  assert!(last_idx >= 1 && last_idx < width * height);
  assert!(tx_class != TX_CLASS_2D || last_idx >= 2);
  let ls = levels.as_ptr();
  let cc = coeff_contexts.as_mut_ptr();
  // SAFETY: the column counts are at most `width`, so the loads stay in the
  // `levels_len` bytes checked above and the stores in the `width * height`
  // bytes of `coeff_contexts`.
  unsafe {
    if tx_size == TxSize::TX_4X4 && tx_class == TX_CLASS_2D {
      get_4x4_nz_map_contexts_2d(ls, cc);
      return true;
    }
    if tx_class == TX_CLASS_2D {
      let n_cols = nz_diag_n_cols_2d(last_idx, width, height);
      if height == 4 {
        get_4_nz_map_contexts_2d(ls, n_cols, cc);
      } else if height == 8 {
        get_8_coeff_contexts_2d(ls, width, n_cols, cc);
      } else {
        get_16n_coeff_contexts_2d(
          ls,
          tx_size.width(),
          tx_size.height(),
          n_cols,
          height,
          cc,
        );
      }
    } else if tx_class == TX_CLASS_HORIZ {
      let n_cols = ((last_idx - 1) >> bhl) + 1;
      if height == 4 {
        get_4_nz_map_contexts_hor(ls, (n_cols + 3) & !3, cc);
      } else if height == 8 {
        get_8_coeff_contexts_hor(ls, (n_cols + 1) & !1, cc);
      } else {
        get_16n_coeff_contexts_hor(ls, n_cols, height, cc);
      }
    } else {
      let n_cols = width.min(last_idx);
      if height == 4 {
        get_4_nz_map_contexts_ver(ls, (n_cols + 3) & !3, cc);
      } else if height == 8 {
        get_8_coeff_contexts_ver(ls, (n_cols + 1) & !1, cc);
      } else {
        get_16n_coeff_contexts_ver(ls, n_cols, height, cc);
      }
    }
  }
  true
}
