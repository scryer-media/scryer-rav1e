// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! x86 quantizer kernels. Each one returns the result of the scalar code in
//! `crate::quantize`, bit for bit, or declines and leaves the work to it.

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::cpu_features::CpuFeatureLevel;
use crate::quantize::optimize::FpQuant;
use crate::util::*;
use std::mem::MaybeUninit;

/// Coefficient storage of the 32-bit lane kernels.
pub(super) trait Lanes: Copy {
  /// Whether a coefficient takes 32 bits.
  const WIDE: bool;
}

impl Lanes for i16 {
  const WIDE: bool = false;
}

impl Lanes for i32 {
  const WIDE: bool = true;
}

/// Eight coefficients as two vectors of 32-bit lanes.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn load8_sse4_1<C: Lanes>(p: *const C) -> (__m128i, __m128i) {
  if C::WIDE {
    (_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.cast::<i32>().add(4).cast()))
  } else {
    let v = _mm_loadu_si128(p.cast());
    (_mm_cvtepi16_epi32(v), _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v)))
  }
}

/// Narrows by truncation, as `CastFromPrimitive` does.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn store8_sse4_1<C: Lanes>(p: *mut C, v: (__m128i, __m128i)) {
  if C::WIDE {
    _mm_storeu_si128(p.cast(), v.0);
    _mm_storeu_si128(p.cast::<i32>().add(4).cast(), v.1);
  } else {
    let low = _mm_set1_epi32(0xffff);
    _mm_storeu_si128(
      p.cast(),
      _mm_packus_epi32(_mm_and_si128(v.0, low), _mm_and_si128(v.1, low)),
    );
  }
}

/// Eight coefficients in 32-bit lanes.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load8_avx2<C: Lanes>(p: *const C) -> __m256i {
  if C::WIDE {
    _mm256_loadu_si256(p.cast())
  } else {
    _mm256_cvtepi16_epi32(_mm_loadu_si128(p.cast()))
  }
}

/// Narrows by truncation, as `CastFromPrimitive` does.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn store8_avx2<C: Lanes>(p: *mut C, v: __m256i) {
  if C::WIDE {
    _mm256_storeu_si256(p.cast(), v);
  } else {
    let low = _mm256_and_si256(v, _mm256_set1_epi32(0xffff));
    _mm_storeu_si128(
      p.cast(),
      _mm_packus_epi32(
        _mm256_castsi256_si128(low),
        _mm256_extracti128_si256::<1>(low),
      ),
    );
  }
}

/// A vector with the DC value in lane 0 and the AC value in the others.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn dc_ac_epi16(v: [i16; 2]) -> __m128i {
  _mm_insert_epi16::<0>(_mm_set1_epi16(v[1]), i32::from(v[0]))
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn dc_ac_epi32(v: [i32; 2]) -> __m128i {
  _mm_insert_epi32::<0>(_mm_set1_epi32(v[1]), v[0])
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dc_ac_epi16_avx2(v: [i16; 2]) -> __m256i {
  _mm256_insert_epi16::<0>(_mm256_set1_epi16(v[1]), v[0])
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dc_ac_epi32_avx2(v: [i32; 2]) -> __m256i {
  _mm256_insert_epi32::<0>(_mm256_set1_epi32(v[1]), v[0])
}

/// Folds one past the scan index of each nonzero 16-bit lane into the
/// running maximum.
// libaom: get_max_lane_eob
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn max_lane_eob(
  iscan: *const u16, eob: __m128i, nonzero: __m128i,
) -> __m128i {
  let iscan = _mm_loadu_si128(iscan.cast());
  _mm_max_epi16(eob, _mm_and_si128(_mm_sub_epi16(iscan, nonzero), nonzero))
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn max_lane_eob_avx2(
  iscan: *const u16, eob: __m256i, nonzero: __m256i,
) -> __m256i {
  let iscan = _mm256_loadu_si256(iscan.cast());
  _mm256_max_epi16(
    eob,
    _mm256_and_si256(_mm256_sub_epi16(iscan, nonzero), nonzero),
  )
}

/// The 32-bit lane form.
// libaom: get_max_lane_eob_qm
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn max_lane_eob_qm_avx2(
  iscan: *const u16, eob: __m256i, nonzero: __m256i,
) -> __m256i {
  let iscan = _mm256_cvtepu16_epi32(_mm_loadu_si128(iscan.cast()));
  _mm256_max_epi32(
    eob,
    _mm256_and_si256(_mm256_sub_epi32(iscan, nonzero), nonzero),
  )
}

/// The largest lane, for lanes in `0..=i16::MAX`.
// libaom: quant_gather_eob
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn gather_eob(eob: __m128i) -> u16 {
  let max = _mm_set1_epi16(i16::MAX);
  let min = _mm_minpos_epu16(_mm_subs_epu16(max, eob));
  (i16::MAX as i32 - _mm_extract_epi16::<0>(min)) as u16
}

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn gather_eob_avx2(eob: __m256i) -> u16 {
  gather_eob(_mm_max_epi16(
    _mm256_castsi256_si128(eob),
    _mm256_extracti128_si256::<1>(eob),
  ))
}

/// The FP quantizer kernel that runs for a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FpKernel {
  /// 16-bit lanes: 8-bit coefficients without a matrix.
  LowbdSse41,
  LowbdAvx2,
  /// 32-bit lanes with a weight per position, or the flat weight, and the
  /// 8-bit clamp where it applies.
  WeightedAvx2,
  /// 32-bit lanes with a weight per position, without a clamp.
  WeightedAvx512,
  /// 32-bit lanes: high bit depth without a matrix.
  HighbdSse41,
  HighbdAvx2,
  HighbdAvx512,
}

/// The kernel `quantize_fp` runs at `cpu`, if any.
pub(crate) fn fp_kernel<T: Coefficient>(
  fq: &FpQuant, forward: Option<&[u8]>, cpu: CpuFeatureLevel,
) -> Option<FpKernel> {
  // The inverse quantizer must fit the kernels' 16-bit lanes.
  if cpu < CpuFeatureLevel::SSE4_1
    || fq.shift > 2
    || fq.dequant.iter().any(|&d| d < 4)
  {
    return None;
  }
  let avx2 = cpu >= CpuFeatureLevel::AVX2;
  let avx512 = cpu >= CpuFeatureLevel::AVX512;
  let lowbd_clamp = fq.clamp == i16::MAX as u32;
  match (<T::Pixel as Pixel>::type_enum(), forward.is_some(), lowbd_clamp) {
    (PixelType::U8, false, true) => {
      Some(if avx2 { FpKernel::LowbdAvx2 } else { FpKernel::LowbdSse41 })
    }
    (PixelType::U8, true, true) | (PixelType::U16, _, true) => {
      avx2.then_some(FpKernel::WeightedAvx2)
    }
    (PixelType::U16, true, false) => {
      if avx512 {
        Some(FpKernel::WeightedAvx512)
      } else {
        avx2.then_some(FpKernel::WeightedAvx2)
      }
    }
    (PixelType::U16, false, false) => Some(if avx512 {
      FpKernel::HighbdAvx512
    } else if avx2 {
      FpKernel::HighbdAvx2
    } else {
      FpKernel::HighbdSse41
    }),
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
    || n % 16 != 0
    || coeffs.len() < n
    || iscan.len() < n
    || forward.is_some_and(|f| f.len() < n)
  {
    return None;
  }
  let weights = forward.map(<[u8]>::as_ptr);
  let (c16, q16) =
    (coeffs.as_ptr() as *const i16, qcoeffs.as_mut_ptr() as *mut i16);
  let (c32, q32) =
    (coeffs.as_ptr() as *const i32, qcoeffs.as_mut_ptr() as *mut i32);
  let iscan = iscan.as_ptr();
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them, and `fp_kernel` checked the CPU level.
  unsafe {
    Some(match (kernel, <T::Pixel as Pixel>::type_enum()) {
      (FpKernel::LowbdSse41, _) => {
        quantize_fp_lowbd_sse4_1(fq, c16, q16, iscan, n)
      }
      (FpKernel::LowbdAvx2, _) => {
        quantize_fp_lowbd_avx2(fq, c16, q16, iscan, n)
      }
      (FpKernel::WeightedAvx2, PixelType::U8) => {
        quantize_fp_weighted_avx2(fq, c16, q16, iscan, weights, n)
      }
      (FpKernel::WeightedAvx2, PixelType::U16) => {
        quantize_fp_weighted_avx2(fq, c32, q32, iscan, weights, n)
      }
      (FpKernel::WeightedAvx512, _) => quantize_fp_avx512::<true>(
        fq,
        c32,
        q32,
        iscan,
        weights.unwrap_or(std::ptr::null()),
        n,
      ),
      (FpKernel::HighbdSse41, _) => {
        quantize_fp_highbd_sse4_1(fq, c32, q32, iscan, n)
      }
      (FpKernel::HighbdAvx2, _) => {
        quantize_fp_highbd_avx2(fq, c32, q32, iscan, n)
      }
      (FpKernel::HighbdAvx512, _) => {
        quantize_fp_avx512::<false>(fq, c32, q32, iscan, std::ptr::null(), n)
      }
    })
  }
}

/// The constants of the 16-bit lane kernels, DC then AC: the inverse
/// quantizer, the rounding and the zero bin threshold less one.
fn lowbd_constants(fq: &FpQuant) -> [[i16; 2]; 3] {
  let s = fq.shift;
  // The 32x32 kernel multiplies unsigned by twice the inverse.
  let quant =
    fq.inverse.map(|q| ((q as u32) << u32::from(s == 1)) as u16 as i16);
  let round = fq.round.map(|r| r as i16);
  // The unscaled kernel compares with dequant / 2 and lets the product
  // reach zero; the scaled ones compare with the exact zero bin and mask.
  let thresh = fq
    .dequant
    .map(|d| (if s == 0 { d >> 1 } else { d.div_ceil(2 << s) }) as i16 - 1);
  [quant, round, thresh]
}

// SAH: svt_av1_quantize_fp_sse4_1, svt_av1_quantize_fp_32x32_sse4_1,
// svt_av1_quantize_fp_64x64_sse4_1
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_fp_lowbd_sse4_1(
  fq: &FpQuant, coeffs: *const i16, qcoeffs: *mut i16, iscan: *const u16,
  n: usize,
) -> u16 {
  let s = fq.shift;
  let [quant, round, thresh] = lowbd_constants(fq);
  let (mut quant_v, mut round_v, mut thresh_v) =
    (dc_ac_epi16(quant), dc_ac_epi16(round), dc_ac_epi16(thresh));
  let max_abs = _mm_set1_epi16(i16::MAX);
  let zero = _mm_setzero_si128();
  let mut eob = zero;
  for i in (0..n).step_by(8) {
    let coeff = _mm_loadu_si128(coeffs.add(i).cast());
    // The magnitude saturates where the source's wraps: -32768 meets the
    // scalar clamp.
    let abs = _mm_min_epu16(_mm_abs_epi16(coeff), max_abs);
    let mask = _mm_cmpgt_epi16(abs, thresh_v);
    if _mm_movemask_epi8(mask) != 0 {
      let mut tmp = _mm_adds_epi16(abs, round_v);
      if s != 0 {
        tmp = _mm_and_si128(tmp, mask);
      }
      let level = match s {
        0 => _mm_mulhi_epi16(tmp, quant_v),
        1 => _mm_mulhi_epu16(tmp, quant_v),
        _ => _mm_or_si128(
          _mm_slli_epi16::<2>(_mm_mulhi_epi16(tmp, quant_v)),
          _mm_srli_epi16::<14>(_mm_mullo_epi16(tmp, quant_v)),
        ),
      };
      _mm_storeu_si128(qcoeffs.add(i).cast(), _mm_sign_epi16(level, coeff));
      eob = max_lane_eob(iscan.add(i), eob, _mm_cmpgt_epi16(level, zero));
    } else {
      _mm_storeu_si128(qcoeffs.add(i).cast(), zero);
    }
    if i == 0 {
      quant_v = _mm_set1_epi16(quant[1]);
      round_v = _mm_set1_epi16(round[1]);
      thresh_v = _mm_set1_epi16(thresh[1]);
    }
  }
  gather_eob(eob)
}

// libaom: av1_quantize_fp_avx2, av1_quantize_fp_32x32_avx2,
// av1_quantize_fp_64x64_avx2
#[target_feature(enable = "avx2")]
unsafe fn quantize_fp_lowbd_avx2(
  fq: &FpQuant, coeffs: *const i16, qcoeffs: *mut i16, iscan: *const u16,
  n: usize,
) -> u16 {
  let s = fq.shift;
  let [quant, round, thresh] = lowbd_constants(fq);
  let (mut quant_v, mut round_v, mut thresh_v) = (
    dc_ac_epi16_avx2(quant),
    dc_ac_epi16_avx2(round),
    dc_ac_epi16_avx2(thresh),
  );
  let max_abs = _mm256_set1_epi16(i16::MAX);
  let zero = _mm256_setzero_si256();
  let mut eob = zero;
  for i in (0..n).step_by(16) {
    let coeff = _mm256_loadu_si256(coeffs.add(i).cast());
    // The magnitude saturates where the source's wraps: -32768 meets the
    // scalar clamp.
    let abs = _mm256_min_epu16(_mm256_abs_epi16(coeff), max_abs);
    let mask = _mm256_cmpgt_epi16(abs, thresh_v);
    if _mm256_movemask_epi8(mask) != 0 {
      let mut tmp = _mm256_adds_epi16(abs, round_v);
      if s != 0 {
        tmp = _mm256_and_si256(tmp, mask);
      }
      let level = match s {
        0 => _mm256_mulhi_epi16(tmp, quant_v),
        1 => _mm256_mulhi_epu16(tmp, quant_v),
        _ => _mm256_or_si256(
          _mm256_slli_epi16::<2>(_mm256_mulhi_epi16(tmp, quant_v)),
          _mm256_srli_epi16::<14>(_mm256_mullo_epi16(tmp, quant_v)),
        ),
      };
      _mm256_storeu_si256(
        qcoeffs.add(i).cast(),
        _mm256_sign_epi16(level, coeff),
      );
      eob =
        max_lane_eob_avx2(iscan.add(i), eob, _mm256_cmpgt_epi16(level, zero));
    } else {
      _mm256_storeu_si256(qcoeffs.add(i).cast(), zero);
    }
    if i == 0 {
      quant_v = _mm256_set1_epi16(quant[1]);
      round_v = _mm256_set1_epi16(round[1]);
      thresh_v = _mm256_set1_epi16(thresh[1]);
    }
  }
  gather_eob_avx2(eob)
}

/// The constants of the 32-bit lane kernels without a matrix, DC then AC:
/// the rounding, the inverse quantizer and the dequantizer.
fn highbd_constants(fq: &FpQuant) -> [[i32; 2]; 3] {
  [
    fq.round.map(|r| r as i32),
    fq.inverse.map(|q| q as i32),
    fq.dequant.map(|d| d as i32),
  ]
}

/// Four coefficients.
// SAH: quantize_coeff_phase1, quantize_coeff_phase2
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn quantize_4_highbd_sse4_1(
  coeff: __m128i, round: __m128i, quant: __m128i, dequant: __m128i,
  shift: __m128i, scale: __m128i,
) -> __m128i {
  let abs = _mm_abs_epi32(coeff);
  let tmp = _mm_add_epi32(abs, round);
  let lo = _mm_srl_epi64(_mm_mul_epi32(tmp, quant), shift);
  let hi = _mm_srl_epi64(
    _mm_mul_epi32(_mm_srli_epi64::<32>(tmp), _mm_srli_epi64::<32>(quant)),
    shift,
  );
  let q = _mm_blend_epi16::<0xcc>(lo, _mm_slli_epi64::<32>(hi));
  let below = _mm_cmplt_epi32(_mm_sll_epi32(abs, scale), dequant);
  _mm_sign_epi32(_mm_andnot_si128(below, q), coeff)
}

// SAH: svt_av1_highbd_quantize_fp_sse4_1, find_eob
#[target_feature(enable = "sse4.1")]
unsafe fn quantize_fp_highbd_sse4_1(
  fq: &FpQuant, coeffs: *const i32, qcoeffs: *mut i32, iscan: *const u16,
  n: usize,
) -> u16 {
  let s = fq.shift as i32;
  let shift = _mm_cvtsi32_si128(16 - s);
  let scale = _mm_cvtsi32_si128(1 + s);
  let [round, quant, dequant] = highbd_constants(fq);
  let (mut round0, round1) = (dc_ac_epi32(round), _mm_set1_epi32(round[1]));
  let (mut quant0, quant1) = (dc_ac_epi32(quant), _mm_set1_epi32(quant[1]));
  let (mut dequant0, dequant1) =
    (dc_ac_epi32(dequant), _mm_set1_epi32(dequant[1]));
  let zero = _mm_setzero_si128();
  let mut eob = zero;
  for i in (0..n).step_by(8) {
    let (c0, c1) = load8_sse4_1(coeffs.add(i));
    let q0 =
      quantize_4_highbd_sse4_1(c0, round0, quant0, dequant0, shift, scale);
    let q1 =
      quantize_4_highbd_sse4_1(c1, round1, quant1, dequant1, shift, scale);
    store8_sse4_1(qcoeffs.add(i), (q0, q1));
    let nonzero = _mm_packs_epi32(
      _mm_cmpeq_epi32(_mm_cmpeq_epi32(q0, zero), zero),
      _mm_cmpeq_epi32(_mm_cmpeq_epi32(q1, zero), zero),
    );
    eob = max_lane_eob(iscan.add(i), eob, nonzero);
    round0 = round1;
    quant0 = quant1;
    dequant0 = dequant1;
  }
  gather_eob(eob)
}

// libaom: av1_highbd_quantize_fp_avx2, quantize
#[target_feature(enable = "avx2")]
unsafe fn quantize_fp_highbd_avx2(
  fq: &FpQuant, coeffs: *const i32, qcoeffs: *mut i32, iscan: *const u16,
  n: usize,
) -> u16 {
  let s = fq.shift as i32;
  let shift = _mm_cvtsi32_si128(16 - s);
  let scale = _mm_cvtsi32_si128(1 + s);
  let [round, quant, dequant] = highbd_constants(fq);
  let (mut round_v, mut quant_v, mut dequant_v) = (
    dc_ac_epi32_avx2(round),
    dc_ac_epi32_avx2(quant),
    dc_ac_epi32_avx2(dequant),
  );
  let zero = _mm256_setzero_si256();
  let mut eob = zero;
  for i in (0..n).step_by(8) {
    let coeff = _mm256_loadu_si256(coeffs.add(i).cast());
    let abs = _mm256_abs_epi32(coeff);
    let tmp = _mm256_add_epi32(abs, round_v);
    let lo = _mm256_srl_epi64(_mm256_mul_epi32(tmp, quant_v), shift);
    let hi = _mm256_srl_epi64(
      _mm256_mul_epi32(
        _mm256_srli_epi64::<32>(tmp),
        _mm256_srli_epi64::<32>(quant_v),
      ),
      shift,
    );
    let q = _mm256_or_si256(lo, _mm256_slli_epi64::<32>(hi));
    let below = _mm256_cmpgt_epi32(dequant_v, _mm256_sll_epi32(abs, scale));
    let q = _mm256_andnot_si256(below, q);
    let nonzero = _mm256_cmpgt_epi32(q, zero);
    _mm256_storeu_si256(qcoeffs.add(i).cast(), _mm256_sign_epi32(q, coeff));
    eob = max_lane_eob_qm_avx2(iscan.add(i), eob, nonzero);
    round_v = _mm256_set1_epi32(round[1]);
    quant_v = _mm256_set1_epi32(quant[1]);
    dequant_v = _mm256_set1_epi32(dequant[1]);
  }
  gather_eob_avx2(eob)
}

/// `weights` holds the forward matrix; without one the weight is flat.
// libaom: av1_quantize_fp_qm_avx2, av1_highbd_quantize_fp_qm_avx2,
// quantize_fp_qm_8
#[target_feature(enable = "avx2")]
unsafe fn quantize_fp_weighted_avx2<C: Lanes>(
  fq: &FpQuant, coeffs: *const C, qcoeffs: *mut C, iscan: *const u16,
  weights: Option<*const u8>, n: usize,
) -> u16 {
  let s = fq.shift as i32;
  let lowbd = fq.clamp == i16::MAX as u32;
  let shift = _mm_cvtsi32_si128(21 - s);
  let thresh = fq.dequant.map(|d| (d << (4 - s)) as i32 - 1);
  let round = fq.round.map(|r| r as i32);
  let quant = fq.inverse.map(|q| q as i32);
  let (mut thresh_v, mut round_v, mut quant_v) = (
    dc_ac_epi32_avx2(thresh),
    dc_ac_epi32_avx2(round),
    dc_ac_epi32_avx2(quant),
  );
  let max16 = _mm256_set1_epi32(i16::MAX as i32);
  let flat = _mm256_set1_epi32(32);
  let zero = _mm256_setzero_si256();
  let mut eob = zero;
  for i in (0..n).step_by(8) {
    let coeff = load8_avx2(coeffs.add(i));
    let abs = _mm256_abs_epi32(coeff);
    let wt = match weights {
      Some(w) => _mm256_cvtepu8_epi32(_mm_loadl_epi64(w.add(i).cast())),
      None => flat,
    };
    let abs_wt = if lowbd {
      _mm256_madd_epi16(_mm256_min_epi32(abs, max16), wt)
    } else {
      _mm256_mullo_epi32(abs, wt)
    };
    let mask = _mm256_cmpgt_epi32(abs_wt, thresh_v);
    if _mm256_movemask_epi8(mask) != 0 {
      // The low bit depth clamp to INT16_MAX matches the C reference.
      let tmp = _mm256_add_epi32(abs, round_v);
      let tmp_wt = if lowbd {
        _mm256_madd_epi16(_mm256_min_epi32(tmp, max16), wt)
      } else {
        _mm256_mullo_epi32(tmp, wt)
      };
      let lo = _mm256_srl_epi64(_mm256_mul_epu32(tmp_wt, quant_v), shift);
      let hi = _mm256_slli_epi64::<32>(_mm256_srl_epi64(
        _mm256_mul_epu32(
          _mm256_srli_epi64::<32>(tmp_wt),
          _mm256_srli_epi64::<32>(quant_v),
        ),
        shift,
      ));
      let abs_q = _mm256_and_si256(_mm256_or_si256(lo, hi), mask);
      store8_avx2(qcoeffs.add(i), _mm256_sign_epi32(abs_q, coeff));
      eob = max_lane_eob_qm_avx2(
        iscan.add(i),
        eob,
        _mm256_cmpgt_epi32(abs_q, zero),
      );
    } else {
      store8_avx2(qcoeffs.add(i), zero);
    }
    if i == 0 {
      thresh_v = _mm256_set1_epi32(thresh[1]);
      round_v = _mm256_set1_epi32(round[1]);
      quant_v = _mm256_set1_epi32(quant[1]);
    }
  }
  gather_eob_avx2(eob)
}

#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn dc_ac_avx512(dc: i32, ac: i32) -> __m512i {
  _mm512_mask_set1_epi32(_mm512_set1_epi32(ac), 1, dc)
}

/// `WEIGHTED` takes the forward matrix at `weights`; otherwise `weights` is
/// unused.
// SAH: svt_av1_highbd_quantize_fp_avx512, svt_av1_highbd_quantize_fp_qm_avx512,
// quantize
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512dq")]
unsafe fn quantize_fp_avx512<const WEIGHTED: bool>(
  fq: &FpQuant, coeffs: *const i32, qcoeffs: *mut i32, iscan: *const u16,
  weights: *const u8, n: usize,
) -> u16 {
  let scale = fq.shift as u32;
  let extra = if WEIGHTED { 5 } else { 0 };
  let base_shift = 16 - scale + extra;
  let half = 1u32 << (1 + scale);
  let threshold =
    fq.dequant.map(|d| (((d << extra) + half - 1) / half) as i32);
  let rounding = fq.round.map(|r| r as i32);
  let factor = fq.inverse.map(|q| q as i32);
  let mut thresh = dc_ac_avx512(threshold[0], threshold[1]);
  let mut mul = dc_ac_avx512(factor[0], factor[1]);
  let mut rnd = dc_ac_avx512(rounding[0], rounding[1]);
  let even_shift = _mm_cvtsi32_si128(base_shift as i32);
  let odd_shift = _mm_cvtsi32_si128(32 - base_shift as i32);
  let unit = _mm512_set1_epi32(1 << extra);
  let mut last = _mm256_set1_epi16(-1);
  for i in (0..n).step_by(16) {
    let mask: __mmask16 =
      if n - i >= 16 { 0xffff } else { (1u16 << (n - i)) - 1 };
    let c = _mm512_maskz_loadu_epi32(mask, coeffs.add(i));
    let mag = _mm512_abs_epi32(c);
    let wt = if WEIGHTED {
      _mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(mask, weights.add(i).cast()))
    } else {
      unit
    };
    // Capping at the threshold makes the comparison exact even for a
    // weighted magnitude that would overflow a dword.
    let candidate = if WEIGHTED {
      _mm512_mullo_epi32(_mm512_min_epu32(mag, thresh), wt)
    } else {
      mag
    };
    let active = _mm512_mask_cmpge_epu32_mask(mask, candidate, thresh);
    let mut q = _mm512_setzero_si512();
    if active != 0 {
      let a = _mm512_add_epi32(mag, rnd);
      let b = if WEIGHTED { _mm512_mullo_epi32(mul, wt) } else { mul };
      let even = _mm512_mul_epu32(a, b);
      let odd = _mm512_mul_epu32(
        _mm512_srli_epi64::<32>(a),
        _mm512_srli_epi64::<32>(b),
      );
      // Shift each widened product directly into its final dword.
      q = _mm512_mask_blend_epi32(
        0xaaaa,
        _mm512_srl_epi64(even, even_shift),
        _mm512_sll_epi64(odd, odd_shift),
      );
      q = _mm512_maskz_mov_epi32(active, q);
      let neg = _mm512_movepi32_mask(c);
      q = _mm512_mask_sub_epi32(q, neg, _mm512_setzero_si512(), q);
      let pos = _mm256_maskz_loadu_epi16(mask, iscan.add(i).cast());
      last =
        _mm256_mask_max_epi16(last, _mm512_test_epi32_mask(q, q), last, pos);
    }
    _mm512_mask_storeu_epi32(qcoeffs.add(i), mask, q);
    thresh = _mm512_set1_epi32(threshold[1]);
    mul = _mm512_set1_epi32(factor[1]);
    rnd = _mm512_set1_epi32(rounding[1]);
  }
  let maximum = _mm_max_epi16(
    _mm256_castsi256_si128(last),
    _mm256_extracti128_si256::<1>(last),
  );
  // Min-position on complemented nonnegative scan positions reduces eight
  // word lanes in one instruction. Position -1 denotes an empty block.
  let inverted = _mm_sub_epi16(_mm_set1_epi16(i16::MAX), maximum);
  (32768 - _mm_extract_epi16::<0>(_mm_minpos_epu16(inverted))) as u16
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
  if cpu < CpuFeatureLevel::AVX2
    || n == 0
    || n % 8 != 0
    || log_tx_scale > 2
    || matrix.is_some_and(|m| m.len() < n)
  {
    return false;
  }
  let weights = matrix.map(<[u8]>::as_ptr);
  // SAFETY: every load and store lies in the first `n` elements of slices
  // checked above to hold them, and the CPU level was checked.
  unsafe {
    match <T::Pixel as Pixel>::type_enum() {
      PixelType::U8 => dequantize_levels_avx2(
        qcoeffs.as_ptr() as *const i16,
        rcoeffs.as_mut_ptr() as *mut i16,
        quants,
        weights,
        log_tx_scale,
        bit_depth,
        n,
      ),
      PixelType::U16 => dequantize_levels_avx2(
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
// libaom: av1_quantize_fp_qm_avx2, quantize_fp_qm_8 (dqcoeff)
#[target_feature(enable = "avx2")]
unsafe fn dequantize_levels_avx2<C: Lanes>(
  qcoeffs: *const C, rcoeffs: *mut C, quants: [u32; 2],
  weights: Option<*const u8>, log_tx_scale: usize, bit_depth: usize, n: usize,
) {
  let scale = _mm_cvtsi32_si128(log_tx_scale as i32);
  let mask24 = _mm256_set1_epi32(0xff_ffff);
  let limit = 1i32 << (bit_depth + 7);
  let (min, max) = (_mm256_set1_epi32(-limit), _mm256_set1_epi32(limit - 1));
  let dq_round = _mm256_set1_epi32(16);
  let mut quant = dc_ac_epi32_avx2(quants.map(|q| q as i32));
  for i in (0..n).step_by(8) {
    let c = load8_avx2(qcoeffs.add(i));
    let step = match weights {
      Some(w) => {
        let iwt = _mm256_cvtepu8_epi32(_mm_loadl_epi64(w.add(i).cast()));
        _mm256_srai_epi32::<5>(_mm256_add_epi32(
          _mm256_madd_epi16(quant, iwt),
          dq_round,
        ))
      }
      None => quant,
    };
    let magnitude = _mm256_srl_epi32(
      _mm256_and_si256(_mm256_mullo_epi32(_mm256_abs_epi32(c), step), mask24),
      scale,
    );
    let level = _mm256_sign_epi32(magnitude, c);
    store8_avx2(
      rcoeffs.add(i),
      _mm256_min_epi32(_mm256_max_epi32(level, min), max),
    );
    quant = _mm256_set1_epi32(quants[1] as i32);
  }
}

/// The sign times `(|c| * quant) >> log_tx_scale`, as the high bit depth
/// kernels dequantize: the scalar `(c * quant + ((c >> 31) & offset)) >>
/// log_tx_scale` wherever the product fits 32 bits.
#[inline(always)]
pub(super) unsafe fn dequantize_widened<C: Lanes>(
  avx2: bool, coeffs: *const C, rcoeffs: *mut C, quants: [i32; 2],
  log_tx_scale: usize, n: usize,
) {
  if avx2 {
    dequantize_widened_avx2(coeffs, rcoeffs, quants, log_tx_scale, n)
  } else {
    dequantize_widened_sse4_1(coeffs, rcoeffs, quants, log_tx_scale, n)
  }
}

// SAH: svt_av1_highbd_quantize_fp_sse4_1 (dqcoeff)
#[target_feature(enable = "sse4.1")]
unsafe fn dequantize_widened_sse4_1<C: Lanes>(
  coeffs: *const C, rcoeffs: *mut C, quants: [i32; 2], log_tx_scale: usize,
  n: usize,
) {
  let scale = _mm_cvtsi32_si128(log_tx_scale as i32);
  let (mut quant0, quant1) = (dc_ac_epi32(quants), _mm_set1_epi32(quants[1]));
  for i in (0..n).step_by(8) {
    let (c0, c1) = load8_sse4_1(coeffs.add(i));
    let r0 = _mm_sign_epi32(
      _mm_sra_epi32(_mm_mullo_epi32(_mm_abs_epi32(c0), quant0), scale),
      c0,
    );
    let r1 = _mm_sign_epi32(
      _mm_sra_epi32(_mm_mullo_epi32(_mm_abs_epi32(c1), quant1), scale),
      c1,
    );
    store8_sse4_1(rcoeffs.add(i), (r0, r1));
    quant0 = quant1;
  }
}

// libaom: av1_highbd_quantize_fp_avx2, quantize (dqcoeff)
#[target_feature(enable = "avx2")]
unsafe fn dequantize_widened_avx2<C: Lanes>(
  coeffs: *const C, rcoeffs: *mut C, quants: [i32; 2], log_tx_scale: usize,
  n: usize,
) {
  let scale = _mm_cvtsi32_si128(log_tx_scale as i32);
  let mut quant = dc_ac_epi32_avx2(quants);
  for i in (0..n).step_by(8) {
    let c = load8_avx2(coeffs.add(i));
    let r = _mm256_sign_epi32(
      _mm256_sra_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(c), quant), scale),
      c,
    );
    store8_avx2(rcoeffs.add(i), r);
    quant = _mm256_set1_epi32(quants[1]);
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::asm::x86::quantize::DqKernel;
  use crate::quantize::simd_tests::*;

  fn at_least(
    cpu: CpuFeatureLevel, kernels: &[(CpuFeatureLevel, FpKernel)],
  ) -> Option<FpKernel> {
    kernels.iter().find(|&&(level, _)| cpu >= level).map(|&(_, k)| k)
  }

  #[test]
  fn quantize_fp_8bit_matches_scalar() {
    use CpuFeatureLevel::{AVX2, SSE4_1};
    let runs = check_fp::<i16>(8, i16::MAX as i32, |weighted, cpu| {
      if weighted {
        at_least(cpu, &[(AVX2, FpKernel::WeightedAvx2)])
      } else {
        at_least(
          cpu,
          &[(AVX2, FpKernel::LowbdAvx2), (SSE4_1, FpKernel::LowbdSse41)],
        )
      }
    });
    print_runs("8-bit", &runs);
    assert_eq!(runs.is_empty(), CpuFeatureLevel::default() < SSE4_1);
  }

  #[test]
  fn quantize_fp_8bit_wide_matches_scalar() {
    // 8-bit coefficients stored in 32 bits, as with 16-bit pixels.
    let runs = check_fp::<i32>(8, 1 << 20, |_, cpu| {
      at_least(cpu, &[(CpuFeatureLevel::AVX2, FpKernel::WeightedAvx2)])
    });
    print_runs("8-bit wide", &runs);
    assert_eq!(
      runs.is_empty(),
      CpuFeatureLevel::default() < CpuFeatureLevel::AVX2
    );
  }

  fn high_bit_depth(weighted: bool, cpu: CpuFeatureLevel) -> Option<FpKernel> {
    use CpuFeatureLevel::{AVX2, AVX512, SSE4_1};
    if weighted {
      at_least(
        cpu,
        &[(AVX512, FpKernel::WeightedAvx512), (AVX2, FpKernel::WeightedAvx2)],
      )
    } else {
      at_least(
        cpu,
        &[
          (AVX512, FpKernel::HighbdAvx512),
          (AVX2, FpKernel::HighbdAvx2),
          (SSE4_1, FpKernel::HighbdSse41),
        ],
      )
    }
  }

  #[test]
  fn quantize_fp_high_bit_depth_matches_scalar() {
    for bit_depth in [10, 12] {
      let runs = check_fp::<i32>(bit_depth, 1 << 20, high_bit_depth);
      print_runs(&format!("{bit_depth}-bit"), &runs);
      assert_eq!(
        runs.is_empty(),
        CpuFeatureLevel::default() < CpuFeatureLevel::SSE4_1
      );
    }
  }

  #[test]
  fn quantize_fp_avx512_matches_scalar() {
    if CpuFeatureLevel::default() < CpuFeatureLevel::AVX512 {
      println!("SKIPPED: this CPU runs no AVX-512 kernel");
      return;
    }
    for bit_depth in [10, 12] {
      let runs = check_fp::<i32>(bit_depth, 1 << 20, high_bit_depth);
      print_runs(&format!("{bit_depth}-bit"), &runs);
      for kernel in ["HighbdAvx512", "WeightedAvx512"] {
        assert!(
          runs.keys().any(|k| k.starts_with("AVX512") && k.ends_with(kernel)),
          "{kernel} did not run"
        );
      }
    }
  }

  #[test]
  fn dequantize_levels_matches_scalar() {
    let avx2 = |cpu| cpu >= CpuFeatureLevel::AVX2;
    let none = !avx2(CpuFeatureLevel::default());
    let runs = check_dequantize_levels::<i16>(8, i16::MAX as i32, avx2);
    print_runs("8-bit", &runs);
    assert_eq!(runs.is_empty(), none);
    for bit_depth in [8, 10, 12] {
      let runs = check_dequantize_levels::<i32>(bit_depth, i32::MAX, avx2);
      print_runs(&format!("{bit_depth}-bit wide"), &runs);
      assert_eq!(runs.is_empty(), none);
    }
  }

  #[test]
  fn dequantize_matches_scalar() {
    use CpuFeatureLevel::{AVX2, SSE4_1};
    let kernel = |avx2: DqKernel| {
      move |cpu| {
        if cpu >= AVX2 {
          Some(avx2)
        } else {
          (cpu >= SSE4_1).then_some(DqKernel::WidenedSse41)
        }
      }
    };
    let none = CpuFeatureLevel::default() < SSE4_1;
    let runs =
      check_dequantize::<i16>(8, i16::MAX as i32, kernel(DqKernel::Avx2));
    print_runs("8-bit", &runs);
    assert_eq!(runs.is_empty(), none);
    for bit_depth in [8, 10, 12] {
      let runs = check_dequantize::<i32>(
        bit_depth,
        1 << 20,
        kernel(DqKernel::WidenedAvx2),
      );
      print_runs(&format!("{bit_depth}-bit wide"), &runs);
      assert_eq!(runs.is_empty(), none);
    }
  }
}
