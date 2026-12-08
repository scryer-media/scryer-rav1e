// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! NEON quantizer kernels. Each one returns the result of the scalar code in
//! `crate::quantize`, bit for bit, or declines and leaves the work to it.

use crate::cpu_features::CpuFeatureLevel;
use crate::quantize::optimize::FpQuant;
use crate::quantize::*;
use crate::transform::TxSize;
use crate::util::*;
use core::arch::aarch64::*;
use std::mem::MaybeUninit;

/// The FP quantizer kernel that runs for a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FpKernel {
  /// 16-bit lanes: 8-bit coefficients without a matrix.
  Lowbd,
  /// 32-bit lanes with a weight per position, or the flat weight, and the
  /// 8-bit clamp where it applies.
  Weighted,
  /// 32-bit lanes: high bit depth without a matrix.
  Highbd,
}

/// The kernel `quantize_fp` runs at `cpu`, if any.
pub(crate) fn fp_kernel<T: Coefficient>(
  fq: &FpQuant, forward: Option<&[u8]>, cpu: CpuFeatureLevel,
) -> Option<FpKernel> {
  // The inverse quantizer must fit the kernels' 16-bit lanes.
  if cpu < CpuFeatureLevel::NEON
    || fq.shift > 2
    || fq.dequant.iter().any(|&d| d < 4)
  {
    return None;
  }
  let lowbd_clamp = fq.clamp == i16::MAX as u32;
  match (<T::Pixel as Pixel>::type_enum(), forward.is_some(), lowbd_clamp) {
    (PixelType::U8, false, true) => Some(FpKernel::Lowbd),
    (PixelType::U8, true, true) | (PixelType::U16, true, _) => {
      Some(FpKernel::Weighted)
    }
    (PixelType::U16, false, true) => Some(FpKernel::Weighted),
    (PixelType::U16, false, false) => Some(FpKernel::Highbd),
    (PixelType::U8, _, false) => None,
  }
}

/// `FpQuant::quantize` in a kernel: returns the end of block, or `None` when
/// no kernel runs.
#[inline(always)]
pub(crate) fn quantize_fp<T: Coefficient>(
  fq: &FpQuant, coeffs: &[T], qcoeffs: &mut [T], iscan: &[u16],
  forward: Option<&[u8]>, cpu: CpuFeatureLevel,
) -> Option<u16> {
  let kernel = fp_kernel::<T>(fq, forward, cpu)?;
  let n = qcoeffs.len();
  if n == 0
    || n % 8 != 0
    || coeffs.len() < n
    || iscan.len() < n
    || forward.is_some_and(|f| f.len() < n)
  {
    return None;
  }
  let weights = forward.map(<[u8]>::as_ptr);
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them.
  unsafe {
    Some(match (kernel, <T::Pixel as Pixel>::type_enum()) {
      (FpKernel::Lowbd, _) => quantize_fp_lowbd(
        fq,
        coeffs.as_ptr() as *const i16,
        qcoeffs.as_mut_ptr() as *mut i16,
        iscan.as_ptr(),
        n,
      ),
      (FpKernel::Weighted, PixelType::U8) => quantize_fp_weighted(
        fq,
        coeffs.as_ptr() as *const i16,
        qcoeffs.as_mut_ptr() as *mut i16,
        iscan.as_ptr(),
        weights,
        n,
      ),
      (FpKernel::Weighted, PixelType::U16) => quantize_fp_weighted(
        fq,
        coeffs.as_ptr() as *const i32,
        qcoeffs.as_mut_ptr() as *mut i32,
        iscan.as_ptr(),
        weights,
        n,
      ),
      (FpKernel::Highbd, _) => quantize_fp_highbd(
        fq,
        coeffs.as_ptr() as *const i32,
        qcoeffs.as_mut_ptr() as *mut i32,
        iscan.as_ptr(),
        n,
      ),
    })
  }
}

/// Eight coefficients as two vectors of 32-bit lanes.
trait Lanes: Copy {
  unsafe fn load(p: *const Self) -> (int32x4_t, int32x4_t);
  /// Narrows by truncation, as `CastFromPrimitive` does.
  unsafe fn store(p: *mut Self, v: (int32x4_t, int32x4_t));
}

impl Lanes for i16 {
  #[inline(always)]
  unsafe fn load(p: *const i16) -> (int32x4_t, int32x4_t) {
    let v = vld1q_s16(p);
    (vmovl_s16(vget_low_s16(v)), vmovl_high_s16(v))
  }
  #[inline(always)]
  unsafe fn store(p: *mut i16, v: (int32x4_t, int32x4_t)) {
    vst1q_s16(p, vmovn_high_s32(vmovn_s32(v.0), v.1));
  }
}

impl Lanes for i32 {
  #[inline(always)]
  unsafe fn load(p: *const i32) -> (int32x4_t, int32x4_t) {
    (vld1q_s32(p), vld1q_s32(p.add(4)))
  }
  #[inline(always)]
  unsafe fn store(p: *mut i32, v: (int32x4_t, int32x4_t)) {
    vst1q_s32(p, v.0);
    vst1q_s32(p.add(4), v.1);
  }
}

/// A vector with the DC value in lane 0 and the AC value in the others.
#[inline(always)]
unsafe fn dc_ac_s16(v: [u32; 2]) -> int16x8_t {
  vsetq_lane_s16::<0>(v[0] as i16, vdupq_n_s16(v[1] as i16))
}

#[inline(always)]
unsafe fn dc_ac_s32(dc: i32, ac: i32) -> int32x4_t {
  vsetq_lane_s32::<0>(dc, vdupq_n_s32(ac))
}

/// Folds the scan index of each nonzero lane into the running maximum.
// libaom: get_max_lane_eob
#[inline(always)]
unsafe fn max_lane_eob(
  iscan: *const u16, eobmax: int16x8_t, nonzero: uint16x8_t,
) -> int16x8_t {
  let iscan = vreinterpretq_s16_u16(vld1q_u16(iscan));
  vmaxq_s16(eobmax, vbslq_s16(nonzero, iscan, vdupq_n_s16(-1)))
}

// libaom: get_max_eob
#[inline(always)]
unsafe fn max_eob(eobmax: int16x8_t) -> u16 {
  (vmaxvq_s16(eobmax) + 1) as u16
}

// libaom: av1_quantize_fp_neon, quantize_fp_no_qmatrix_neon,
// quantize_fp_logscale_8, quantize_fp_logscale2_8
#[inline(always)]
unsafe fn quantize_fp_lowbd(
  fq: &FpQuant, coeffs: *const i16, qcoeffs: *mut i16, iscan: *const u16,
  n: usize,
) -> u16 {
  let s = fq.shift;
  let zero = vdupq_n_s16(0);
  let mut quant = dc_ac_s16(fq.inverse.map(|q| q as u32));
  let mut round = dc_ac_s16(fq.round);
  // The unscaled kernel compares with dequant / 2 and lets the product
  // reach zero; the scaled ones compare with the exact zero bin.
  let mut thresh = vreinterpretq_u16_s16(dc_ac_s16(fq.dequant.map(|d| {
    if s == 0 {
      d >> 1
    } else {
      d.div_ceil(2 << s)
    }
  })));
  let mut eobmax = vdupq_n_s16(-1);
  for i in (0..n).step_by(8) {
    let coeff = vld1q_s16(coeffs.add(i));
    // vqabsq, where libaom has vabsq: -32768 saturates as the scalar clamp
    // does.
    let abs = vqabsq_s16(coeff);
    let mask = vcgeq_u16(vreinterpretq_u16_s16(abs), thresh);
    if vmaxvq_u16(mask) != 0 {
      let sign = vshrq_n_s16::<15>(coeff);
      let tmp = vqaddq_s16(abs, round);
      let level = match s {
        0 => vshrq_n_s16::<1>(vqdmulhq_s16(tmp, quant)),
        1 => vqdmulhq_s16(vandq_s16(tmp, vreinterpretq_s16_u16(mask)), quant),
        _ => {
          let tmp = vandq_s16(tmp, vreinterpretq_s16_u16(mask));
          vorrq_s16(
            vshlq_n_s16::<1>(vqdmulhq_s16(tmp, quant)),
            vreinterpretq_s16_u16(vshrq_n_u16::<14>(vreinterpretq_u16_s16(
              vmulq_s16(tmp, quant),
            ))),
          )
        }
      };
      vst1q_s16(qcoeffs.add(i), vsubq_s16(veorq_s16(level, sign), sign));
      eobmax = max_lane_eob(iscan.add(i), eobmax, vcgtq_s16(level, zero));
    } else {
      vst1q_s16(qcoeffs.add(i), zero);
    }
    if i == 0 {
      quant = vdupq_laneq_s16::<1>(quant);
      round = vdupq_laneq_s16::<1>(round);
      thresh = vdupq_laneq_u16::<1>(thresh);
    }
  }
  max_eob(eobmax)
}

/// `weights` holds the forward matrix; without one the weight is flat.
// libaom: av1_quantize_fp_qm_neon, av1_highbd_quantize_fp_qm_neon,
// quantize_fp_qm_8_neon, highbd_quantize_fp_qm_8_neon
#[inline(always)]
unsafe fn quantize_fp_weighted<C: Lanes>(
  fq: &FpQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  weights: Option<*const u8>, n: usize,
) -> u16 {
  let s = fq.shift as i32;
  let zero = vdupq_n_s32(0);
  let log_scale = vdupq_n_s32(s);
  let clamp = (fq.clamp == i16::MAX as u32).then(|| vdupq_n_s32(32767));
  let thr = fq.dequant.map(|d| (d << (4 - s)) as i32);
  let round = fq.round.map(|r| r as i32);
  let quant = fq.inverse.map(|q| ((q as u32) << 15) as i32);
  let (mut thr0, thr1) = (dc_ac_s32(thr[0], thr[1]), vdupq_n_s32(thr[1]));
  let (mut round0, round1) =
    (dc_ac_s32(round[0], round[1]), vdupq_n_s32(round[1]));
  let (mut quant0, quant1) =
    (dc_ac_s32(quant[0], quant[1]), vdupq_n_s32(quant[1]));
  let flat = vdupq_n_s32(32);
  let mut eobmax = vdupq_n_s16(-1);
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let (wt0, wt1) = match weights {
      Some(w) => {
        let wt = vmovl_u8(vld1_u8(w.add(i)));
        (
          vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(wt))),
          vreinterpretq_s32_u32(vmovl_high_u16(wt)),
        )
      }
      None => (flat, flat),
    };
    let abs0 = vabsq_s32(c0);
    let abs1 = vabsq_s32(c1);
    let mask0 = vcgeq_s32(vmulq_s32(abs0, wt0), thr0);
    let mask1 = vcgeq_s32(vmulq_s32(abs1, wt1), thr1);
    if vmaxvq_u32(vorrq_u32(mask0, mask1)) != 0 {
      let mut tmp0 = vaddq_s32(abs0, round0);
      let mut tmp1 = vaddq_s32(abs1, round1);
      if let Some(max) = clamp {
        tmp0 = vminq_s32(tmp0, max);
        tmp1 = vminq_s32(tmp1, max);
      }
      let tmp0 = vandq_s32(tmp0, vreinterpretq_s32_u32(mask0));
      let tmp1 = vandq_s32(tmp1, vreinterpretq_s32_u32(mask1));
      let q0 = vshrq_n_s32::<5>(vqdmulhq_s32(
        vshlq_s32(vmulq_s32(tmp0, wt0), log_scale),
        quant0,
      ));
      let q1 = vshrq_n_s32::<5>(vqdmulhq_s32(
        vshlq_s32(vmulq_s32(tmp1, wt1), log_scale),
        quant1,
      ));
      let sign0 = vshrq_n_s32::<31>(c0);
      let sign1 = vshrq_n_s32::<31>(c1);
      C::store(
        qcoeffs.add(i),
        (
          vsubq_s32(veorq_s32(q0, sign0), sign0),
          vsubq_s32(veorq_s32(q1, sign1), sign1),
        ),
      );
      // libaom: update_qm_eob
      let nonzero = vuzp1q_u16(
        vreinterpretq_u16_u32(vcgtq_s32(q0, zero)),
        vreinterpretq_u16_u32(vcgtq_s32(q1, zero)),
      );
      eobmax = max_lane_eob(iscan.add(i), eobmax, nonzero);
    } else {
      C::store(qcoeffs.add(i), (zero, zero));
    }
    thr0 = thr1;
    round0 = round1;
    quant0 = quant1;
  }
  max_eob(eobmax)
}

// libaom: av1_highbd_quantize_fp_neon, quantize_4_from_abs
#[inline(always)]
unsafe fn quantize_fp_highbd(
  fq: &FpQuant, coeffs: *const i32, qcoeffs: *mut i32, iscan: *const u16,
  n: usize,
) -> u16 {
  let s = fq.shift as i32;
  let zero = vdupq_n_s32(0);
  let log_scale = vdupq_n_s32(s);
  let one_plus_log_scale = vdupq_n_s32(1 + s);
  let dequant = fq.dequant.map(|d| d as i32);
  let round = fq.round.map(|r| r as i32);
  let quant = fq.inverse.map(|q| ((q as u32) << 15) as i32);
  let (mut dequant0, dequant1) =
    (dc_ac_s32(dequant[0], dequant[1]), vdupq_n_s32(dequant[1]));
  let (mut round0, round1) =
    (dc_ac_s32(round[0], round[1]), vdupq_n_s32(round[1]));
  let (mut quant0, quant1) =
    (dc_ac_s32(quant[0], quant[1]), vdupq_n_s32(quant[1]));
  let mut eobmax = vdupq_n_s16(-1);
  for i in (0..n).step_by(8) {
    let (c0, c1) = i32::load(coeffs.add(i));
    let abs0 = vabsq_s32(c0);
    let abs1 = vabsq_s32(c1);
    let mask0 = vcgeq_s32(vshlq_s32(abs0, one_plus_log_scale), dequant0);
    let mask1 = vcgeq_s32(vshlq_s32(abs1, one_plus_log_scale), dequant1);
    // libaom: hbd_zero_skip_u32
    if vmaxvq_u32(vorrq_u32(mask0, mask1)) != 0 {
      let tmp0 =
        vandq_s32(vaddq_s32(abs0, round0), vreinterpretq_s32_u32(mask0));
      let tmp1 =
        vandq_s32(vaddq_s32(abs1, round1), vreinterpretq_s32_u32(mask1));
      let q0 = vqdmulhq_s32(vshlq_s32(tmp0, log_scale), quant0);
      let q1 = vqdmulhq_s32(vshlq_s32(tmp1, log_scale), quant1);
      let sign0 = vshrq_n_s32::<31>(c0);
      let sign1 = vshrq_n_s32::<31>(c1);
      i32::store(
        qcoeffs.add(i),
        (
          vsubq_s32(veorq_s32(q0, sign0), sign0),
          vsubq_s32(veorq_s32(q1, sign1), sign1),
        ),
      );
      let nonzero = vcombine_u16(
        vmovn_u32(vcgtq_s32(q0, zero)),
        vmovn_u32(vcgtq_s32(q1, zero)),
      );
      eobmax = max_lane_eob(iscan.add(i), eobmax, nonzero);
    } else {
      i32::store(qcoeffs.add(i), (zero, zero));
    }
    dequant0 = dequant1;
    round0 = round1;
    quant0 = quant1;
  }
  max_eob(eobmax)
}

/// `crate::quantize::dequantize_levels` in a kernel: returns `false` when
/// no kernel runs.
#[inline(always)]
pub(crate) fn dequantize_levels<T: Coefficient>(
  qcoeffs: &[T], rcoeffs: &mut [MaybeUninit<T>], quants: [u32; 2],
  matrix: Option<&[u8]>, log_tx_scale: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) -> bool {
  let n = qcoeffs.len().min(rcoeffs.len());
  if cpu < CpuFeatureLevel::NEON
    || n == 0
    || n % 8 != 0
    || log_tx_scale > 2
    || matrix.is_some_and(|m| m.len() < n)
  {
    return false;
  }
  let weights = matrix.map(<[u8]>::as_ptr);
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => dequantize_levels_kernel(
        qcoeffs.as_ptr() as *const i16,
        rcoeffs.as_mut_ptr() as *mut i16,
        quants,
        weights,
        log_tx_scale,
        bit_depth,
        n,
      ),
      PixelType::U16 => dequantize_levels_kernel(
        qcoeffs.as_ptr() as *const i32,
        rcoeffs.as_mut_ptr() as *mut i32,
        quants,
        weights,
        log_tx_scale,
        bit_depth,
        n,
      ),
    }
  }
  true
}

/// The weighted step and the scaled magnitude are those of the qm kernels'
/// dequantization; the 24-bit mask and the clip are the decoder's.
// libaom: av1_quantize_fp_qm_neon, av1_highbd_quantize_fp_qm_neon (dqcoeff)
#[inline(always)]
unsafe fn dequantize_levels_kernel<C: Lanes>(
  qcoeffs: *const C, rcoeffs: *mut C, quants: [u32; 2],
  weights: Option<*const u8>, log_tx_scale: usize, bit_depth: usize, n: usize,
) {
  let neg_log_scale = vdupq_n_s32(-(log_tx_scale as i32));
  let mask24 = vdupq_n_u32(0xff_ffff);
  let limit = 1i32 << (bit_depth + 7);
  let (min, max) = (vdupq_n_s32(-limit), vdupq_n_s32(limit - 1));
  let dq_round = vdupq_n_u32(16);
  let (mut quant0, quant1) = (
    vsetq_lane_u32::<0>(quants[0], vdupq_n_u32(quants[1])),
    vdupq_n_u32(quants[1]),
  );
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(qcoeffs.add(i));
    let (step0, step1) = match weights {
      Some(w) => {
        let iwt = vmovl_u8(vld1_u8(w.add(i)));
        (
          vshrq_n_u32::<5>(vmlaq_u32(
            dq_round,
            quant0,
            vmovl_u16(vget_low_u16(iwt)),
          )),
          vshrq_n_u32::<5>(vmlaq_u32(dq_round, quant1, vmovl_high_u16(iwt))),
        )
      }
      None => (quant0, quant1),
    };
    let reconstruct = |c: int32x4_t, step: uint32x4_t| {
      let abs = vreinterpretq_u32_s32(vabsq_s32(c));
      let magnitude = vreinterpretq_s32_u32(vshlq_u32(
        vandq_u32(vmulq_u32(abs, step), mask24),
        neg_log_scale,
      ));
      let sign = vshrq_n_s32::<31>(c);
      vminq_s32(
        vmaxq_s32(vsubq_s32(veorq_s32(magnitude, sign), sign), min),
        max,
      )
    };
    C::store(rcoeffs.add(i), (reconstruct(c0, step0), reconstruct(c1, step1)));
    quant0 = quant1;
  }
}

/// The kernel that runs for a plain dequantization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DqKernel {
  Neon,
}

/// The kernel `dequantize` runs for `n` coefficients at `cpu`, if any.
pub(crate) fn dequantize_kernel<T: Coefficient>(
  n: usize, cpu: CpuFeatureLevel,
) -> Option<DqKernel> {
  (cpu >= CpuFeatureLevel::NEON && n != 0 && n % 8 == 0)
    .then_some(DqKernel::Neon)
}

/// `crate::quantize::rust::dequantize` in a kernel where one runs.
#[inline(always)]
pub fn dequantize<T: Coefficient>(
  qindex: u8, coeffs: &[T], eob: u16, rcoeffs: &mut [MaybeUninit<T>],
  tx_size: TxSize, bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8,
  cpu: CpuFeatureLevel,
) {
  let n = coeffs.len().min(rcoeffs.len());
  let log_tx_scale = get_log_tx_scale(tx_size);
  if dequantize_kernel::<T>(n, cpu).is_none() {
    return crate::quantize::rust::dequantize(
      qindex, coeffs, eob, rcoeffs, tx_size, bit_depth, dc_delta_q,
      ac_delta_q, cpu,
    );
  }
  let quants = [
    i32::from(dc_q(qindex, dc_delta_q, bit_depth).get()),
    i32::from(ac_q(qindex, ac_delta_q, bit_depth).get()),
  ];
  // SAFETY: every load and store lies in the first `n` elements of both
  // slices.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => dequantize_neon(
        coeffs.as_ptr() as *const i16,
        rcoeffs.as_mut_ptr() as *mut i16,
        quants,
        log_tx_scale,
        n,
      ),
      PixelType::U16 => dequantize_neon(
        coeffs.as_ptr() as *const i32,
        rcoeffs.as_mut_ptr() as *mut i32,
        quants,
        log_tx_scale,
        n,
      ),
    }
  }
  #[cfg(any(feature = "check_asm", test))]
  {
    let mut want = vec![MaybeUninit::new(T::cast_from(0)); n];
    crate::quantize::rust::dequantize(
      qindex, coeffs, eob, &mut want, tx_size, bit_depth, dc_delta_q,
      ac_delta_q, cpu,
    );
    // SAFETY: both buffers were initialized above.
    unsafe {
      assert_eq!(
        slice_assume_init_mut(&mut rcoeffs[..n]),
        slice_assume_init_mut(&mut want)
      );
    }
  }
}

/// `(c * quant + ((c >> 31) & offset)) >> log_tx_scale` in wrapping 32-bit
/// arithmetic, as the scalar code computes it.
#[inline(always)]
unsafe fn dequantize_neon<C: Lanes>(
  coeffs: *const C, rcoeffs: *mut C, quants: [i32; 2], log_tx_scale: usize,
  n: usize,
) {
  let neg_log_scale = vdupq_n_s32(-(log_tx_scale as i32));
  let offset = vdupq_n_s32((1 << log_tx_scale) - 1);
  let (mut quant0, quant1) =
    (dc_ac_s32(quants[0], quants[1]), vdupq_n_s32(quants[1]));
  for i in (0..n).step_by(8) {
    let (c0, c1) = C::load(coeffs.add(i));
    let scale = |c: int32x4_t, quant: int32x4_t| {
      let bias = vandq_s32(vshrq_n_s32::<31>(c), offset);
      vshlq_s32(vmlaq_s32(bias, c, quant), neg_log_scale)
    };
    C::store(rcoeffs.add(i), (scale(c0, quant0), scale(c1, quant1)));
    quant0 = quant1;
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::quantize::simd_tests::*;

  fn fp(
    wide_kernel: FpKernel,
  ) -> impl Fn(bool, CpuFeatureLevel) -> Option<FpKernel> {
    move |weighted, cpu| {
      (cpu >= CpuFeatureLevel::NEON).then_some(if weighted {
        FpKernel::Weighted
      } else {
        wide_kernel
      })
    }
  }

  #[test]
  fn quantize_fp_8bit_matches_scalar() {
    let runs = check_fp::<i16>(8, i16::MAX as i32, fp(FpKernel::Lowbd));
    print_runs("8-bit", &runs);
    assert!(runs.keys().any(|k| k.ends_with("Lowbd")));
    assert!(runs.keys().any(|k| k.ends_with("Weighted")));
  }

  #[test]
  fn quantize_fp_8bit_wide_matches_scalar() {
    // 8-bit coefficients stored in 32 bits, as with 16-bit pixels.
    let runs = check_fp::<i32>(8, 1 << 20, fp(FpKernel::Weighted));
    print_runs("8-bit wide", &runs);
    assert!(!runs.is_empty());
  }

  #[test]
  fn quantize_fp_high_bit_depth_matches_scalar() {
    for bit_depth in [10, 12] {
      let runs = check_fp::<i32>(bit_depth, 1 << 20, fp(FpKernel::Highbd));
      print_runs(&format!("{bit_depth}-bit"), &runs);
      assert!(runs.keys().any(|k| k.ends_with("Highbd")));
      assert!(runs.keys().any(|k| k.ends_with("Weighted")));
    }
  }

  #[test]
  fn dequantize_levels_matches_scalar() {
    let neon = |cpu| cpu >= CpuFeatureLevel::NEON;
    let runs = check_dequantize_levels::<i16>(8, i16::MAX as i32, neon);
    print_runs("8-bit", &runs);
    assert!(!runs.is_empty());
    for bit_depth in [8, 10, 12] {
      let runs = check_dequantize_levels::<i32>(bit_depth, i32::MAX, neon);
      print_runs(&format!("{bit_depth}-bit wide"), &runs);
      assert!(!runs.is_empty());
    }
  }

  #[test]
  fn dequantize_matches_scalar() {
    let neon = |cpu| (cpu >= CpuFeatureLevel::NEON).then_some(DqKernel::Neon);
    let runs = check_dequantize::<i16>(8, i16::MAX as i32, neon);
    print_runs("8-bit", &runs);
    assert!(!runs.is_empty());
    for bit_depth in [8, 10, 12] {
      let runs = check_dequantize::<i32>(bit_depth, 1 << 20, neon);
      print_runs(&format!("{bit_depth}-bit wide"), &runs);
      assert!(!runs.is_empty());
    }
  }
}
