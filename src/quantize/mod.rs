// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(non_upper_case_globals)]

mod levels;
mod matrices;
pub(crate) mod optimize;
pub(crate) use optimize::forward_weight;
mod tables;
#[cfg(all(test, any(nasm_x86_64, asm_neon)))]
pub(crate) mod simd_tests;

cfg_if::cfg_if! {
  if #[cfg(nasm_x86_64)] {
    use crate::asm::x86::quantize as simd;
  } else if #[cfg(asm_neon)] {
    use crate::asm::aarch64::quantize as simd;
  } else {
    /// No vector kernels: the scalar code runs.
    mod simd {
      use super::*;

      pub use super::rust::dequantize;

      #[inline(always)]
      pub(crate) fn quantize_fp<T: Coefficient>(
        _: &optimize::FpQuant, _: &[T], _: &mut [T], _: &[u16],
        _: Option<&[u8]>, _: CpuFeatureLevel,
      ) -> Option<u16> {
        None
      }

      #[inline(always)]
      pub(crate) fn dequantize_levels<T: Coefficient>(
        _: &[T], _: &mut [MaybeUninit<T>], _: [u32; 2], _: Option<&[u8]>,
        _: usize, _: usize, _: CpuFeatureLevel,
      ) -> bool {
        false
      }
    }
  }
}

pub use simd::dequantize;

pub(crate) use levels::quant_matrix_levels;
pub(crate) use matrices::{forward_quant_matrix, quant_matrix};
pub use tables::*;

use crate::cpu_features::CpuFeatureLevel;
use crate::scan_order::av1_scan_orders;
use crate::transform::{TxSize, TxType};
use crate::util::*;
use std::mem;
use std::mem::MaybeUninit;
use std::num::{NonZeroU16, NonZeroU32, NonZeroU64};

pub fn get_log_tx_scale(tx_size: TxSize) -> usize {
  let num_pixels = tx_size.area();

  Into::<usize>::into(num_pixels > 256)
    + Into::<usize>::into(num_pixels > 1024)
}

pub fn dc_q(qindex: u8, delta_q: i8, bit_depth: usize) -> NonZeroU16 {
  let dc_q: [&[NonZeroU16; 256]; 3] =
    [&dc_qlookup_Q3, &dc_qlookup_10_Q3, &dc_qlookup_12_Q3];
  let bd = ((bit_depth ^ 8) >> 1).min(2);
  dc_q[bd][((qindex as isize + delta_q as isize).max(0) as usize).min(255)]
}

pub fn ac_q(qindex: u8, delta_q: i8, bit_depth: usize) -> NonZeroU16 {
  let ac_q: [&[NonZeroU16; 256]; 3] =
    [&ac_qlookup_Q3, &ac_qlookup_10_Q3, &ac_qlookup_12_Q3];
  let bd = ((bit_depth ^ 8) >> 1).min(2);
  ac_q[bd][((qindex as isize + delta_q as isize).max(0) as usize).min(255)]
}

// TODO: Handle lossless properly.
fn select_qi(quantizer: i64, qlookup: &[NonZeroU16; QINDEX_RANGE]) -> u8 {
  if quantizer < qlookup[MINQ].get() as i64 {
    MINQ as u8
  } else if quantizer >= qlookup[MAXQ].get() as i64 {
    MAXQ as u8
  } else {
    match qlookup
      .binary_search(&NonZeroU16::new(quantizer as u16).expect("Not zero"))
    {
      Ok(qi) => qi as u8,
      Err(qi) => {
        debug_assert!(qi > MINQ);
        debug_assert!(qi <= MAXQ);
        // Pick the closest quantizer in the log domain.
        let qthresh =
          (qlookup[qi - 1].get() as i32) * (qlookup[qi].get() as i32);
        let q2_i32 = (quantizer as i32) * (quantizer as i32);
        if q2_i32 < qthresh {
          (qi - 1) as u8
        } else {
          qi as u8
        }
      }
    }
  }
}

pub fn select_dc_qi(quantizer: i64, bit_depth: usize) -> u8 {
  let qlookup = match bit_depth {
    8 => &dc_qlookup_Q3,
    10 => &dc_qlookup_10_Q3,
    12 => &dc_qlookup_12_Q3,
    _ => unimplemented!(),
  };
  select_qi(quantizer, qlookup)
}

pub fn select_ac_qi(quantizer: i64, bit_depth: usize) -> u8 {
  let qlookup = match bit_depth {
    8 => &ac_qlookup_Q3,
    10 => &ac_qlookup_10_Q3,
    12 => &ac_qlookup_12_Q3,
    _ => unimplemented!(),
  };
  select_qi(quantizer, qlookup)
}

fn matrix_step(quant: u32, weight: u8) -> u32 {
  (quant * u32::from(weight) + 16) >> 5
}

fn reconstruct_level(
  level: i32, step: u32, log_scale: usize, limit: i32,
) -> i32 {
  // AV1 scales the low 24 bits of the magnitude, then clips the signed
  // coefficient before the inverse transform.
  let magnitude = level.unsigned_abs().wrapping_mul(step) & 0xff_ffff;
  copysign(magnitude >> log_scale, level).clamp(-limit, limit - 1)
}

// Offsets are fractions of the coefficient's step, in units of 1/256.
#[derive(Debug, Clone, Copy, Default)]
struct RoundingBias {
  large: u32,
  small: u32,
  eob: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct QuantizationContext {
  log_tx_scale: usize,
  bias: RoundingBias,
  dc_quant: NonZeroU16,
  dc_offset: u32,
  dc_mul_add: (u32, u32, u32),

  ac_quant: NonZeroU16,
  ac_offset_eob: u32,
  ac_offset0: u32,
  ac_offset1: u32,
  ac_mul_add: (u32, u32, u32),
}

impl Default for QuantizationContext {
  fn default() -> Self {
    QuantizationContext {
      dc_quant: NonZeroU16::new(1).expect("Not zero"),
      ac_quant: NonZeroU16::new(1).expect("Not zero"),
      log_tx_scale: Default::default(),
      bias: Default::default(),
      dc_offset: Default::default(),
      dc_mul_add: Default::default(),
      ac_offset_eob: Default::default(),
      ac_offset0: Default::default(),
      ac_offset1: Default::default(),
      ac_mul_add: Default::default(),
    }
  }
}

fn divu_gen(d: NonZeroU32) -> (u32, u32, u32) {
  let nbits = (mem::size_of_val(&d) as u64) * 8;
  let m = nbits - d.leading_zeros() as u64 - 1;
  if d.is_power_of_two() {
    (0xFFFF_FFFF, 0xFFFF_FFFF, m as u32)
  } else {
    let d = NonZeroU64::from(d);
    let t = (1u64 << (m + nbits)) / d;

    let d = d.get();
    let r = (t * d + d) & ((1 << nbits) - 1);
    if r <= 1u64 << m {
      (t as u32 + 1, 0u32, m as u32)
    } else {
      (t as u32, t as u32, m as u32)
    }
  }
}

#[inline]
const fn divu_pair(x: u32, d: (u32, u32, u32)) -> u32 {
  let x = x as u64;
  let (a, b, shift) = d;
  let shift = shift as u64;
  let a = a as u64;
  let b = b as u64;

  (((a * x + b) >> 32) >> shift) as u32
}

#[inline]
const fn copysign(value: u32, signed: i32) -> i32 {
  if signed < 0 {
    -(value as i32)
  } else {
    value as i32
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::cpu_features::CpuFeatureLevel;
  use crate::transform::TxSize::*;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;
  use std::mem::MaybeUninit;

  #[test]
  fn test_divu_pair() {
    for d in 1..1024 {
      for x in 0..1000 {
        let ab = divu_gen(NonZeroU32::new(d).unwrap());
        assert_eq!(x / d, divu_pair(x, ab));
      }
    }
  }
  #[test]
  fn gen_divu_table() {
    let b: Vec<(u32, u32, u32)> =
      dc_qlookup_Q3.iter().map(|&v| divu_gen(v.into())).collect();

    println!("{:?}", b);
  }
  const TX_SIZES_AND_SCALES: [(TxSize, usize); TxSize::TX_SIZES_ALL] = [
    (TX_4X4, 0),
    (TX_8X8, 0),
    (TX_16X16, 0),
    (TX_32X32, 1),
    (TX_64X64, 2),
    (TX_4X8, 0),
    (TX_8X4, 0),
    (TX_8X16, 0),
    (TX_16X8, 0),
    (TX_16X32, 1),
    (TX_32X16, 1),
    (TX_32X64, 2),
    (TX_64X32, 2),
    (TX_4X16, 0),
    (TX_16X4, 0),
    (TX_8X32, 0),
    (TX_32X8, 0),
    (TX_16X64, 1),
    (TX_64X16, 1),
  ];

  #[test]
  fn test_tx_log_scale() {
    for (tx_size, scale) in TX_SIZES_AND_SCALES {
      assert_eq!(scale, get_log_tx_scale(tx_size));
    }
  }

  #[test]
  fn quantize_matrix_round_trip() {
    let mut rng = ChaChaRng::from_seed([7; 32]);
    for (tx_size, log_scale) in TX_SIZES_AND_SCALES {
      let len = tx_size.width().min(32) * tx_size.height().min(32);
      let coeffs: Vec<i32> =
        (0..tx_size.area()).map(|_| rng.random_range(-2048..=2048)).collect();
      for (level, qindex, depth) in [(0, 32, 8), (7, 120, 10), (14, 200, 12)] {
        for chroma in [false, true] {
          let matrix = quant_matrix(level, chroma, tx_size).unwrap();
          let mut qc = QuantizationContext::default();
          qc.update(qindex, tx_size, !chroma, depth, -7, 3);
          let mut qcoeffs = vec![0; len];
          let eob = qc.quantize_with_matrix(
            &coeffs,
            &mut qcoeffs,
            tx_size,
            TxType::DCT_DCT,
            Some(matrix),
          );
          let mut recon = vec![MaybeUninit::new(i32::MAX); len];
          dequantize_with_matrix(
            qindex,
            &qcoeffs,
            eob,
            &mut recon,
            tx_size,
            depth,
            -7,
            3,
            CpuFeatureLevel::RUST,
            Some(matrix),
          );
          for i in 0..len {
            let base = if i == 0 {
              dc_q(qindex, -7, depth)
            } else {
              ac_q(qindex, 3, depth)
            };
            let step =
              (i32::from(base.get()) * i32::from(matrix[i]) + 16) / 32;
            let scale = 1 << log_scale;
            // SAFETY: Each element was initialized before reconstruction.
            let actual = unsafe { recon[i].assume_init() };
            assert_eq!(actual, qcoeffs[i] * step / scale);
            assert!(
              (coeffs[i] - actual).abs() <= (step + scale - 1) / scale,
              "{tx_size:?} level {level} chroma {chroma} coefficient {i}"
            );
          }
        }
      }
    }
  }

  #[test]
  fn quantize_matrix_clips_extreme_residuals() {
    fn check<T: Coefficient>(depth: usize, qindex: u8, token: i32) {
      let tx_size = TX_16X16;
      let tx_type = TxType::DCT_DCT;
      let matrix = quant_matrix(
        quant_matrix_levels(qindex, [0; 3], true)[0],
        false,
        tx_size,
      );
      let mut qc = QuantizationContext::default();
      qc.update(qindex, tx_size, true, depth, 0, 0);
      let limit = 1 << (depth + 7);
      for sign in [-1, 1] {
        let residual = (sign * ((1 << depth) - 1)) as i16;
        let mut coeffs = [MaybeUninit::<T>::uninit(); 256];
        crate::transform::forward::rust::forward_transform(
          &[residual; 256],
          &mut coeffs,
          16,
          tx_size,
          tx_type,
          depth,
          CpuFeatureLevel::RUST,
        );
        // SAFETY: The forward transform wrote all 256 coefficients.
        let coeffs = unsafe { slice_assume_init_mut(&mut coeffs) };
        assert_eq!(i32::cast_from(coeffs[0]), i32::from(residual) * 128);
        let mut quantized = [T::cast_from(0); 256];
        let eob = qc.quantize_with_matrix(
          coeffs,
          &mut quantized,
          tx_size,
          tx_type,
          matrix,
        );
        assert_eq!(eob, 1);
        assert_eq!(i32::cast_from(quantized[0]), sign * token);
        let mut recon = [MaybeUninit::new(T::cast_from(0)); 256];
        dequantize_with_matrix(
          qindex,
          &quantized,
          eob,
          &mut recon,
          tx_size,
          depth,
          0,
          0,
          CpuFeatureLevel::RUST,
          matrix,
        );
        // SAFETY: The buffer was initialized before reconstruction.
        let dc = i32::cast_from(unsafe { recon[0].assume_init() });
        assert_eq!(dc, if sign < 0 { -limit } else { limit - 1 });
      }
    }

    check::<i16>(8, 202, 82);
    check::<i32>(10, 125, 246);
    check::<i32>(12, 36, 1118);
  }

  #[test]
  fn dequantize_matrix_masks_before_transform_scale() {
    let matrix = quant_matrix(13, false, TX_32X32);
    let mut coeffs = [0i32; 1024];
    coeffs[1] = 1695;
    coeffs[2] = -1695;
    let mut recon = [MaybeUninit::new(0); 1024];
    dequantize_with_matrix(
      200,
      &coeffs,
      1024,
      &mut recon,
      TX_32X32,
      12,
      0,
      0,
      CpuFeatureLevel::RUST,
      matrix,
    );
    // 1695 * 9901 = 2^24 + 4979. The transform shifts the magnitude by one.
    // SAFETY: The buffer was initialized before reconstruction.
    let recon = unsafe { slice_assume_init_mut(&mut recon) };
    assert_eq!(&recon[1..3], &[2489, -2489]);
  }

  #[test]
  fn quantize_matrix_dead_zone() {
    let tx_size = TX_4X4;
    let tx_type = TxType::ADST_DCT;
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
    let last = usize::from(scan[15]);
    let mut matrix = [32; 16];
    matrix[0] = 64;
    matrix[last] = 96;
    for intra in [false, true] {
      let mut qc = QuantizationContext::default();
      qc.update(100, tx_size, intra, 8, 1, -1);
      let dc_step = 2 * dc_q(100, 1, 8).get() as i16;
      let ac_step = 3 * i32::from(ac_q(100, -1, 8).get());
      let eob_bias = if intra { 88 } else { 44 };
      let threshold = (ac_step - ac_step * eob_bias / 256) as i16;
      for (ac, expected_eob) in [(threshold - 1, 1), (threshold, 16)] {
        let mut coeffs = [0; 16];
        coeffs[0] = -dc_step;
        coeffs[last] = -ac;
        let mut quantized = [0; 16];
        let eob = qc.quantize_with_matrix(
          &coeffs,
          &mut quantized,
          tx_size,
          tx_type,
          Some(&matrix),
        );
        assert_eq!(eob, expected_eob);
        assert_eq!(quantized[0], -1);
        assert_eq!(quantized[last], if eob == 16 { -1 } else { 0 });
      }
    }
  }

  #[test]
  fn quantize_flat_matrix_matches_scalar() {
    let mut rng = ChaChaRng::from_seed([9; 32]);
    for (tx_size, _) in TX_SIZES_AND_SCALES {
      let scan =
        av1_scan_orders[tx_size as usize][TxType::DCT_DCT as usize].scan;
      let mut coeffs = vec![0i32; tx_size.area()];
      // Leave a trailing run of small values to exercise the EOB dead zone.
      for (i, &pos) in scan.iter().enumerate() {
        let limit = if i < scan.len() / 2 { 512 } else { 16 };
        coeffs[usize::from(pos)] = rng.random_range(-limit..=limit);
      }
      let flat = vec![32; scan.len()];
      for intra in [false, true] {
        let mut qc = QuantizationContext::default();
        qc.update(97, tx_size, intra, 8, -3, 2);
        let mut reference = vec![0; scan.len()];
        let expected_eob =
          qc.quantize(&coeffs, &mut reference, tx_size, TxType::DCT_DCT);
        let mut expected = vec![MaybeUninit::new(i32::MAX); scan.len()];
        rust::dequantize(
          97,
          &reference,
          expected_eob,
          &mut expected,
          tx_size,
          8,
          -3,
          2,
          CpuFeatureLevel::RUST,
        );
        for matrix in [None, Some(flat.as_slice())] {
          let mut quantized = vec![0; scan.len()];
          let eob = qc.quantize_with_matrix(
            &coeffs,
            &mut quantized,
            tx_size,
            TxType::DCT_DCT,
            matrix,
          );
          assert_eq!(eob, expected_eob);
          assert_eq!(quantized, reference);
          let mut actual = vec![MaybeUninit::new(i32::MIN); scan.len()];
          dequantize_with_matrix(
            97,
            &quantized,
            eob,
            &mut actual,
            tx_size,
            8,
            -3,
            2,
            CpuFeatureLevel::RUST,
            matrix,
          );
          // SAFETY: Both buffers were initialized before reconstruction.
          unsafe {
            assert_eq!(
              slice_assume_init_mut(&mut actual),
              slice_assume_init_mut(&mut expected)
            );
          }
        }
      }
    }
  }

  #[test]
  fn quantize_matrix_matches_c_oracle() {
    fn fnv(values: &[i32]) -> u64 {
      let mut hash = 0xcbf2_9ce4_8422_2325_u64;
      for byte in values.iter().flat_map(|v| v.to_le_bytes()) {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
      }
      hash
    }

    // Inputs are a fixed LCG stream. Expected values come from a C program
    // built on libaom's matrix, quantizer and scan tables and its decoder
    // dequantization (get_dqv, 24-bit mask, shift, clamp); its forward
    // rounding is this encoder's biased rule on the weighted step.
    // (tx, level, chroma, qindex, depth, dc_delta, ac_delta, intra, seed,
    //  eob, quantized hash, reconstructed hash, q[0], r[0], r[1])
    let cases = [
      (
        TX_4X4,
        6,
        false,
        40,
        8,
        0,
        0,
        true,
        1,
        15,
        0x9e5d_7b1e_a9bd_379f_u64,
        0x33ed_1ede_31e6_b101_u64,
        -42,
        -1722,
        -768,
      ),
      (
        TX_8X8,
        7,
        false,
        100,
        8,
        0,
        0,
        false,
        2,
        57,
        0xbbdc_41bc_d6ae_c045,
        0xa28a_bbc4_e978_97f8,
        -32,
        -2880,
        2800,
      ),
      (
        TX_8X16,
        11,
        true,
        100,
        10,
        -4,
        3,
        true,
        3,
        125,
        0x9769_f9d1_07ed_c721,
        0xb058_830a_fad8_098d,
        41,
        14063,
        -7667,
      ),
      (
        TX_32X32,
        8,
        false,
        128,
        8,
        0,
        0,
        false,
        4,
        997,
        0x3e73_18e9_3f09_39b2,
        0x7302_743f_7675_640f,
        41,
        2870,
        1624,
      ),
      (
        TX_16X64,
        13,
        true,
        180,
        10,
        2,
        -5,
        true,
        5,
        502,
        0x63b8_79f6_7eda_6db2,
        0x9122_46fc_3dc9_2411,
        0,
        0,
        12424,
      ),
      (
        TX_64X64,
        10,
        false,
        220,
        12,
        0,
        0,
        false,
        6,
        935,
        0x9901_ea0d_4943_7c02,
        0xb5cf_f799_0505_72b1,
        24,
        50112,
        32532,
      ),
    ];
    for (
      tx_size,
      level,
      chroma,
      qindex,
      depth,
      dc_delta,
      ac_delta,
      intra,
      seed,
      eob_expected,
      qhash,
      rhash,
      q0,
      r0,
      r1,
    ) in cases
    {
      let len = tx_size.width().min(32) * tx_size.height().min(32);
      let mut state: u64 = seed;
      let mut coeffs = vec![0i32; tx_size.area()];
      for (i, c) in coeffs.iter_mut().take(len).enumerate() {
        state = state
          .wrapping_mul(6_364_136_223_846_793_005)
          .wrapping_add(1_442_695_040_888_963_407);
        let amp = (4095 >> (6 * i / len)) << (depth - 8);
        *c = ((state >> 33) as u32 % (2 * amp + 1) as u32) as i32 - amp;
      }
      let matrix = quant_matrix(level, chroma, tx_size).unwrap();
      let mut qc = QuantizationContext::default();
      qc.update(qindex, tx_size, intra, depth, dc_delta, ac_delta);
      let mut quantized = vec![0i32; len];
      let eob = qc.quantize_with_matrix(
        &coeffs,
        &mut quantized,
        tx_size,
        TxType::DCT_DCT,
        Some(matrix),
      );
      let mut recon = vec![MaybeUninit::new(0i32); len];
      dequantize_with_matrix(
        qindex,
        &quantized,
        eob,
        &mut recon,
        tx_size,
        depth,
        dc_delta,
        ac_delta,
        CpuFeatureLevel::RUST,
        Some(matrix),
      );
      // SAFETY: The buffer was initialized before reconstruction.
      let recon = unsafe { slice_assume_init_mut(&mut recon) };
      assert_eq!(eob, eob_expected, "{tx_size:?}");
      assert_eq!(
        (quantized[0], recon[0], recon[1]),
        (q0, r0, r1),
        "{tx_size:?}"
      );
      assert_eq!(fnv(&quantized), qhash, "{tx_size:?}");
      assert_eq!(fnv(recon), rhash, "{tx_size:?}");
    }
  }
}

impl QuantizationContext {
  pub fn update(
    &mut self, qindex: u8, tx_size: TxSize, is_intra: bool, bit_depth: usize,
    dc_delta_q: i8, ac_delta_q: i8,
  ) {
    self.log_tx_scale = get_log_tx_scale(tx_size);

    self.dc_quant = dc_q(qindex, dc_delta_q, bit_depth);
    self.dc_mul_add = divu_gen(self.dc_quant.into());

    self.ac_quant = ac_q(qindex, ac_delta_q, bit_depth);
    self.ac_mul_add = divu_gen(self.ac_quant.into());

    // All of these biases were derived by measuring the cost of coding
    // a zero vs coding a one on any given coefficient position, or, in
    // the case of the EOB bias, the cost of coding the block with
    // the chosen EOB (rounding to one) vs rounding to zero and continuing
    // to choose a new EOB. This was done over several clips, with the
    // average of the bit costs taken over all blocks in the set, and a new
    // bias derived via the method outlined in Jean-Marc Valin's
    // Journal of Dubious Theoretical Results[1], aka:
    //
    // lambda = ln(2) / 6.0
    // threshold = 0.5 + (lambda * avg_rate_diff) / 2.0
    // bias = 1 - threshold
    //
    // lambda is a constant since our offsets are already adjusted for the
    // quantizer.
    //
    // Biases were then updated, and cost collection was re-run, until
    // the calculated biases started to converge after 2-4 iterations.
    //
    // In theory, the rounding biases for inter should be somewhat smaller
    // than the biases for intra, but this turns out to only be the case
    // for EOB optimization, or at least, is covered by EOB optimization.
    // The RD-optimal rounding biases for the actual coefficients seem
    // to be quite close (+/- 1/256), for both inter and intra,
    // post-deadzoning.
    //
    // [1] https://jmvalin.ca/notes/theoretical_results.pdf
    self.bias = if is_intra {
      RoundingBias { large: 109, small: 98, eob: 88 }
    } else {
      RoundingBias { large: 108, small: 97, eob: 44 }
    };
    self.dc_offset = u32::from(self.dc_quant.get()) * self.bias.large / 256;
    self.ac_offset0 = u32::from(self.ac_quant.get()) * self.bias.small / 256;
    self.ac_offset1 = u32::from(self.ac_quant.get()) * self.bias.large / 256;
    self.ac_offset_eob = u32::from(self.ac_quant.get()) * self.bias.eob / 256;
  }

  #[inline]
  pub fn quantize<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T], tx_size: TxSize, tx_type: TxType,
  ) -> u16 {
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
    let iscan = av1_scan_orders[tx_size as usize][tx_type as usize].iscan;

    qcoeffs[0] = {
      let coeff: i32 = i32::cast_from(coeffs[0]) << self.log_tx_scale;
      let abs_coeff = coeff.unsigned_abs();
      T::cast_from(copysign(
        divu_pair(abs_coeff + self.dc_offset, self.dc_mul_add),
        coeff,
      ))
    };

    // Find the last non-zero coefficient using our smaller biases and
    // zero everything else.
    // This threshold is such that `abs(coeff) < deadzone` implies:
    // (abs(coeff << log_tx_scale) + ac_offset_eob) / ac_quant == 0
    let deadzone = T::cast_from(
      (self.ac_quant.get() as usize - self.ac_offset_eob as usize)
        .align_power_of_two_and_shift(self.log_tx_scale),
    );
    let eob = {
      let eob_minus_one = iscan
        .iter()
        .zip(coeffs)
        .map(|(&i, &c)| if c.abs() >= deadzone { i } else { 0 })
        .max()
        .unwrap_or(0);
      // We skip the DC coefficient since it has its own quantizer index.
      if eob_minus_one > 0 {
        eob_minus_one + 1
      } else {
        u16::from(qcoeffs[0] != T::cast_from(0))
      }
    };

    // Here we use different rounding biases depending on whether we've
    // had recent coefficients that are larger than one, or less than
    // one. The reason for this is that a block usually has a chunk of
    // large coefficients and a tail of zeroes and ones, and the tradeoffs
    // for coding these two are different. In the tail of zeroes and ones,
    // you'll likely end up spending most bits just saying where that
    // coefficient is in the block, whereas in the chunk of larger
    // coefficients, most bits will be spent on coding its magnitude.
    // To that end, we want to bias more toward rounding to zero for
    // that tail of zeroes and ones than we do for the larger coefficients.
    let mut level_mode = 1;
    let ac_quant = self.ac_quant.get() as u32;
    for &pos in scan.iter().take(usize::from(eob)).skip(1) {
      let coeff = i32::cast_from(coeffs[pos as usize]) << self.log_tx_scale;
      let abs_coeff = coeff.unsigned_abs();

      let level0 = divu_pair(abs_coeff, self.ac_mul_add);
      let offset = if level0 > 1 - level_mode {
        self.ac_offset1
      } else {
        self.ac_offset0
      };

      let abs_qcoeff: u32 =
        level0 + (abs_coeff + offset >= (level0 + 1) * ac_quant) as u32;
      if level_mode != 0 && abs_qcoeff == 0 {
        level_mode = 0;
      } else if abs_qcoeff > 1 {
        level_mode = 1;
      }

      qcoeffs[pos as usize] = T::cast_from(copysign(abs_qcoeff, coeff));
    }

    // Rather than zeroing the tail in scan order, assume that qcoeffs is
    // pre-filled with zeros.

    // Check the eob is correct
    debug_assert_eq!(
      usize::from(eob),
      scan
        .iter()
        .rposition(|&i| qcoeffs[i as usize] != T::cast_from(0))
        .map(|n| n + 1)
        .unwrap_or(0)
    );

    eob
  }

  pub(crate) fn quantize_with_matrix<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T], tx_size: TxSize, tx_type: TxType,
    matrix: Option<&[u8]>,
  ) -> u16 {
    let Some(matrix) = matrix else {
      return self.quantize(coeffs, qcoeffs, tx_size, tx_type);
    };
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
    debug_assert_eq!(scan.len(), matrix.len());
    let scaled = |pos: usize| i32::cast_from(coeffs[pos]) << self.log_tx_scale;
    let dc = scaled(0);
    let step = matrix_step(u32::from(self.dc_quant.get()), matrix[0]);
    qcoeffs[0] = T::cast_from(copysign(
      (dc.unsigned_abs() + step * self.bias.large / 256) / step,
      dc,
    ));

    // Each position has its own threshold for extending the coded block.
    let last_ac = scan[1..].iter().rposition(|&pos| {
      let pos = usize::from(pos);
      let step = matrix_step(u32::from(self.ac_quant.get()), matrix[pos]);
      scaled(pos).unsigned_abs() >= step - step * self.bias.eob / 256
    });
    let eob = last_ac
      .map_or(u16::from(qcoeffs[0] != T::cast_from(0)), |i| (i + 2) as u16);

    let mut level_mode = 1;
    for &pos in scan.iter().take(usize::from(eob)).skip(1) {
      let pos = usize::from(pos);
      let coeff = scaled(pos);
      let magnitude = coeff.unsigned_abs();
      let step = matrix_step(u32::from(self.ac_quant.get()), matrix[pos]);
      let level0 = magnitude / step;
      let bias = if level0 > 1 - level_mode {
        self.bias.large
      } else {
        self.bias.small
      };
      let offset = step * bias / 256;
      let level =
        level0 + u32::from(magnitude + offset >= (level0 + 1) * step);
      if level == 0 {
        level_mode = 0;
      } else if level > 1 {
        level_mode = 1;
      }
      qcoeffs[pos] = T::cast_from(copysign(level, coeff));
    }

    debug_assert_eq!(
      usize::from(eob),
      scan
        .iter()
        .rposition(|&i| qcoeffs[usize::from(i)] != T::cast_from(0))
        .map_or(0, |i| i + 1)
    );
    eob
  }
}

pub(crate) fn dequantize_with_matrix<T: Coefficient>(
  qindex: u8, coeffs: &[T], eob: u16, rcoeffs: &mut [MaybeUninit<T>],
  tx_size: TxSize, bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8,
  cpu: CpuFeatureLevel, matrix: Option<&[u8]>,
) {
  if matrix.is_none() {
    return dequantize(
      qindex, coeffs, eob, rcoeffs, tx_size, bit_depth, dc_delta_q,
      ac_delta_q, cpu,
    );
  }
  let quants = [
    u32::from(dc_q(qindex, dc_delta_q, bit_depth).get()),
    u32::from(ac_q(qindex, ac_delta_q, bit_depth).get()),
  ];
  dequantize_levels(
    coeffs,
    rcoeffs,
    quants,
    matrix,
    get_log_tx_scale(tx_size),
    bit_depth,
    cpu,
  );
}

/// The decoder's reconstruction of every level: the low 24 bits of the
/// magnitude times the step, shifted down by the transform scale and
/// clipped to `bit_depth + 8` signed bits. `quants` holds the DC and AC
/// quantizers, which a matrix weights per position.
pub(crate) fn dequantize_levels<T: Coefficient>(
  qcoeffs: &[T], rcoeffs: &mut [MaybeUninit<T>], quants: [u32; 2],
  matrix: Option<&[u8]>, log_tx_scale: usize, bit_depth: usize,
  cpu: CpuFeatureLevel,
) {
  if !simd::dequantize_levels(
    qcoeffs,
    rcoeffs,
    quants,
    matrix,
    log_tx_scale,
    bit_depth,
    cpu,
  ) {
    rust::dequantize_levels(
      qcoeffs,
      rcoeffs,
      quants,
      matrix,
      log_tx_scale,
      bit_depth,
    );
    return;
  }
  #[cfg(any(feature = "check_asm", test))]
  {
    let mut want = vec![MaybeUninit::new(T::cast_from(0)); qcoeffs.len()];
    rust::dequantize_levels(
      qcoeffs,
      &mut want,
      quants,
      matrix,
      log_tx_scale,
      bit_depth,
    );
    // SAFETY: both buffers were initialized above.
    unsafe {
      assert_eq!(
        slice_assume_init_mut(&mut rcoeffs[..qcoeffs.len()]),
        slice_assume_init_mut(&mut want)
      );
    }
  }
}

pub mod rust {
  use super::*;
  use crate::cpu_features::CpuFeatureLevel;
  use std::mem::MaybeUninit;

  pub(crate) fn dequantize_levels<T: Coefficient>(
    qcoeffs: &[T], rcoeffs: &mut [MaybeUninit<T>], quants: [u32; 2],
    matrix: Option<&[u8]>, log_tx_scale: usize, bit_depth: usize,
  ) {
    let limit = 1 << (bit_depth + 7);
    for (pos, (r, &q)) in rcoeffs.iter_mut().zip(qcoeffs).enumerate() {
      let quant = quants[usize::from(pos != 0)];
      let step = matrix.map_or(quant, |m| {
        matrix_step(quant, m[pos])
      });
      r.write(T::cast_from(reconstruct_level(
        i32::cast_from(q),
        step,
        log_tx_scale,
        limit,
      )));
    }
  }

  pub fn dequantize<T: Coefficient>(
    qindex: u8, coeffs: &[T], _eob: u16, rcoeffs: &mut [MaybeUninit<T>],
    tx_size: TxSize, bit_depth: usize, dc_delta_q: i8, ac_delta_q: i8,
    _cpu: CpuFeatureLevel,
  ) {
    let log_tx_scale = get_log_tx_scale(tx_size) as i32;
    let offset = (1 << log_tx_scale) - 1;

    let dc_quant = dc_q(qindex, dc_delta_q, bit_depth).get() as i32;
    let ac_quant = ac_q(qindex, ac_delta_q, bit_depth).get() as i32;

    for (i, (r, c)) in rcoeffs
      .iter_mut()
      .zip(coeffs.iter().map(|&c| i32::cast_from(c)))
      .enumerate()
    {
      let quant = if i == 0 { dc_quant } else { ac_quant };
      r.write(T::cast_from(
        (c * quant + ((c >> 31) & offset)) >> log_tx_scale,
      ));
    }
  }
}
