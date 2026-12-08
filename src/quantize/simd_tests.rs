// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Checks of the quantizer kernels against the scalar code, shared by every
//! architecture. Each check runs at every CPU level up to the host's and
//! asserts which kernel ran.

use super::simd::{self, DqKernel, FpKernel};
use super::*;
use crate::context::av1_get_coded_tx_size;
use crate::scan_order::av1_scan_orders;
use std::collections::BTreeMap;

pub(crate) const TX_SIZES: [TxSize; 19] = {
  use TxSize::*;
  [
    TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16,
    TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4,
    TX_8X32, TX_32X8, TX_16X64, TX_64X16,
  ]
};

/// Quantizer indices across the whole range, and the last.
fn qindices() -> impl Iterator<Item = u8> {
  (1..=255u8).step_by(17).chain([255])
}

struct Rng(u64);

impl Rng {
  fn next(&mut self) -> u32 {
    self.0 ^= self.0 << 13;
    self.0 ^= self.0 >> 7;
    self.0 ^= self.0 << 17;
    (self.0 >> 16) as u32
  }
  /// Uniform in `-max..=max`.
  fn signed(&mut self, max: i32) -> i32 {
    let span = 2 * i64::from(max) + 1;
    ((i64::from(self.next()) << 16 ^ i64::from(self.next())) % span
      - i64::from(max)) as i32
  }
}

/// The CPU levels this host can run.
pub(crate) fn levels() -> impl Iterator<Item = CpuFeatureLevel> {
  CpuFeatureLevel::all()
    .iter()
    .copied()
    .filter(|&l| l <= CpuFeatureLevel::default())
}

/// Blocks of coefficients for a block of `n` positions: random ones at
/// several scales, the zero bin edges and the extremes.
fn inputs(n: usize, max: i32, dequant: [u32; 2], seed: u64) -> Vec<Vec<i32>> {
  let mut rng = Rng(seed | 1);
  let mut blocks = vec![vec![0; n]];
  for scale in [max, max >> 4, 4 * dequant[1] as i32, dequant[1] as i32] {
    let scale = scale.clamp(1, max);
    for _ in 0..2 {
      blocks.push((0..n).map(|_| rng.signed(scale)).collect());
    }
  }
  for value in [max, -max, -max - 1] {
    blocks.push(vec![value.max(-max - 1); n]);
  }
  for pos in [0, 1, n / 2, n - 1] {
    let mut block = vec![0; n];
    block[pos] = rng.signed(max);
    blocks.push(block);
  }
  // Every magnitude near each zero bin and rounding edge.
  for d in dequant {
    let d = d as i32;
    let centers = [d >> 3, d >> 2, d >> 1, d, d * 3 >> 1];
    blocks.push(
      (0..n)
        .map(|i| {
          let v = (centers[i % 5] + ((i / 5) % 9) as i32 - 4).clamp(0, max);
          if i % 2 == 0 {
            v
          } else {
            -v
          }
        })
        .collect(),
    );
  }
  blocks
}

/// Runs per CPU level and kernel, for the report of a test.
pub(crate) type Runs = BTreeMap<String, usize>;

pub(crate) fn print_runs(name: &str, runs: &Runs) {
  for (key, count) in runs {
    println!("{name}: {key}: {count} blocks");
  }
}

/// Compares `quantize_fp` with `FpQuant::quantize` for every transform size,
/// quantizer and matrix level. `expected` names the kernel for a matrix flag
/// and a CPU level.
pub(crate) fn check_fp<T: Coefficient>(
  bit_depth: usize, max: i32,
  expected: impl Fn(bool, CpuFeatureLevel) -> Option<FpKernel>,
) -> Runs {
  let mut runs = Runs::new();
  for (t, &tx) in TX_SIZES.iter().enumerate() {
    let n = av1_get_coded_tx_size(tx).area();
    let iscan = av1_scan_orders[tx as usize][TxType::DCT_DCT as usize].iscan;
    for qindex in qindices() {
      let mut qc = QuantizationContext::default();
      qc.update(qindex, tx, false, bit_depth, 0, 0);
      let fq = qc.fp_quant(bit_depth);
      for qm_level in [None, Some(0), Some(8), Some(14)] {
        let forward =
          qm_level.and_then(|l| forward_quant_matrix(l, false, tx));
        if qm_level.is_some() && forward.is_none() {
          continue;
        }
        let seed = (t * 1000 + usize::from(qindex)) as u64;
        for (b, block) in
          inputs(n, max, fq.dequant, seed).into_iter().enumerate()
        {
          let coeffs: Vec<T> =
            block.iter().map(|&c| T::cast_from(c)).collect();
          let mut want = vec![T::cast_from(0); n];
          let want_eob = fq.quantize(&coeffs, &mut want, iscan, forward);
          for cpu in levels() {
            let kernel = simd::fp_kernel::<T>(&fq, forward, cpu);
            assert_eq!(kernel, expected(forward.is_some(), cpu), "{cpu:?}");
            let Some(kernel) = kernel else { continue };
            let mut got = vec![T::cast_from(7); n];
            let eob =
              simd::quantize_fp(&fq, &coeffs, &mut got, iscan, forward, cpu);
            assert_eq!(
              (eob, &got),
              (Some(want_eob), &want),
              "{tx:?} {bit_depth}-bit q{qindex} qm {qm_level:?} block {b} {cpu:?}"
            );
            *runs.entry(format!("{cpu:?} {kernel:?}")).or_default() += 1;
          }
        }
      }
    }
  }
  runs
}

/// Compares `simd::dequantize_levels` with the scalar reconstruction.
/// `runs_at` says at which CPU levels a kernel runs.
pub(crate) fn check_dequantize_levels<T: Coefficient>(
  bit_depth: usize, max: i32, runs_at: impl Fn(CpuFeatureLevel) -> bool,
) -> Runs {
  let mut runs = Runs::new();
  for (t, &tx) in TX_SIZES.iter().enumerate() {
    let n = av1_get_coded_tx_size(tx).area();
    let log_tx_scale = get_log_tx_scale(tx);
    for qindex in qindices() {
      let quants = [
        u32::from(dc_q(qindex, 0, bit_depth).get()),
        u32::from(ac_q(qindex, 0, bit_depth).get()),
      ];
      for qm_level in [None, Some(0), Some(8), Some(14)] {
        let matrix = qm_level.and_then(|l| quant_matrix(l, false, tx));
        if qm_level.is_some() && matrix.is_none() {
          continue;
        }
        let seed = (t * 1000 + usize::from(qindex)) as u64;
        for (b, block) in inputs(n, max, quants, seed).into_iter().enumerate()
        {
          let qcoeffs: Vec<T> =
            block.iter().map(|&c| T::cast_from(c)).collect();
          let mut want = vec![MaybeUninit::new(T::cast_from(0)); n];
          rust::dequantize_levels(
            &qcoeffs,
            &mut want,
            quants,
            matrix,
            log_tx_scale,
            bit_depth,
          );
          // SAFETY: initialized above.
          let want = unsafe { slice_assume_init_mut(&mut want) };
          for cpu in levels() {
            let mut got = vec![MaybeUninit::new(T::cast_from(7)); n];
            let ran = simd::dequantize_levels(
              &qcoeffs,
              &mut got,
              quants,
              matrix,
              log_tx_scale,
              bit_depth,
              cpu,
            );
            assert_eq!(ran, runs_at(cpu), "{cpu:?}");
            if !ran {
              continue;
            }
            // SAFETY: initialized above.
            let got = unsafe { slice_assume_init_mut(&mut got) };
            assert_eq!(
              got, want,
              "{tx:?} {bit_depth}-bit q{qindex} qm {qm_level:?} block {b} {cpu:?}"
            );
            *runs.entry(format!("{cpu:?}")).or_default() += 1;
          }
        }
      }
    }
  }
  runs
}

/// Compares `simd::dequantize` with the scalar code. `expected` names the
/// kernel that runs at a CPU level.
pub(crate) fn check_dequantize<T: Coefficient>(
  bit_depth: usize, max: i32,
  expected: impl Fn(CpuFeatureLevel) -> Option<DqKernel>,
) -> Runs {
  let mut runs = Runs::new();
  for (t, &tx) in TX_SIZES.iter().enumerate() {
    let n = av1_get_coded_tx_size(tx).area();
    for qindex in qindices() {
      let quants = [
        u32::from(dc_q(qindex, 0, bit_depth).get()),
        u32::from(ac_q(qindex, 0, bit_depth).get()),
      ];
      // The product fits the coefficient type, as a dequantized coefficient
      // does; the existing 16-bit AVX2 kernel saturates beyond it.
      let product_max = if std::mem::size_of::<T>() == 2 {
        i32::from(i16::MAX)
      } else {
        i32::MAX
      };
      let max = max.min(product_max / quants[0].max(quants[1]) as i32);
      let seed = (t * 1000 + usize::from(qindex)) as u64;
      for (b, block) in inputs(n, max, quants, seed).into_iter().enumerate() {
        // Aligned, as some kernels require.
        let mut coeffs = Aligned::new([T::cast_from(0); 1024]);
        for (c, &v) in coeffs.data.iter_mut().zip(&block) {
          *c = T::cast_from(v.max(-max));
        }
        let coeffs = &coeffs.data[..n];
        let mut want = vec![MaybeUninit::new(T::cast_from(0)); n];
        rust::dequantize(
          qindex,
          coeffs,
          n as u16,
          &mut want,
          tx,
          bit_depth,
          0,
          0,
          CpuFeatureLevel::RUST,
        );
        // SAFETY: initialized above.
        let want = unsafe { slice_assume_init_mut(&mut want) };
        for cpu in levels() {
          let kernel = simd::dequantize_kernel::<T>(n, cpu);
          assert_eq!(kernel, expected(cpu), "{cpu:?}");
          let mut got =
            Aligned::new([MaybeUninit::new(T::cast_from(7)); 1024]);
          let got = &mut got.data[..n];
          simd::dequantize(
            qindex, coeffs, n as u16, got, tx, bit_depth, 0, 0, cpu,
          );
          // SAFETY: initialized above.
          let got = unsafe { slice_assume_init_mut(got) };
          assert_eq!(
            got, want,
            "{tx:?} {bit_depth}-bit q{qindex} block {b} {cpu:?}"
          );
          if let Some(kernel) = kernel {
            *runs.entry(format!("{cpu:?} {kernel:?}")).or_default() += 1;
          }
        }
      }
    }
  }
  runs
}
