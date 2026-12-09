// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The reference encoder's default perceptual tuning, enabled with
//! `sah_tune`: separate chroma quantizer offsets, deblocking sharpness,
//! noise normalization of luma coefficients, and the rounding that its
//! coefficient optimization applies to delta-q luma and to near-empty chroma
//! blocks.
//!
//! The reference encoder decides coefficient rounding with a rate-distortion
//! trellis whose rate term is weighted per block. This encoder has no
//! trellis: its rounding biases are derived from the rate of each decision
//! (`threshold = 0.5 + lambda * rate / 2`), so the same rate weight is
//! applied to the rate part of those biases (see
//! [`QuantizationContext::with_rate_weight`]).

#[cfg(test)]
pub(crate) mod oracle;

use crate::api::color::{
  ColorDescription, ColorPrimaries, TransferCharacteristics,
};
use crate::api::EncoderConfig;
use crate::context::av1_get_coded_tx_size;
use crate::encoder::FrameInvariants;
use crate::quantize::{get_log_tx_scale, QuantizationContext};
use crate::scan_order::av1_scan_orders;
use crate::transform::{TxSize, TxType};
use crate::util::{CastFromPrimitive, Coefficient, Pixel};

/// Rate weight, in percent, of luma coefficient rounding when delta-q is
/// signalled.
// SAH: svt_av1_optimize_b (sharp_tx)
const SHARP_TX_RATE_WEIGHT: u32 = 0;
/// Rate weight, in percent, of the light coefficient optimization of
/// near-empty chroma blocks.
// SAH: svt_av1_optimize_b (light_rdoq)
const LIGHT_RDOQ_RATE_WEIGHT: u32 = 10;

/// Deblocking filter sharpness signalled in every frame header.
// SAH: svt_av1_pick_filter_level
pub fn deblock_sharpness(config: &EncoderConfig) -> u8 {
  if config.sah_tune {
    config.sharpness.min(7)
  } else {
    0
  }
}

/// Chroma quantizer deltas `[u_dc, u_ac, v_dc, v_ac]`, relative to the
/// frame's base quantizer index `qindex`.
// SAH: svt_av1_rc_calc_qindex_crf_cqp (chroma qindex block)
pub fn chroma_delta_q(
  qindex: u8, color_description: Option<ColorDescription>,
) -> [i8; 4] {
  let new_qindex = i32::from(qindex);
  if new_qindex == 0 {
    return [0; 4];
  }
  let (primaries, transfer) = color_description.map_or(
    (ColorPrimaries::Unspecified, TransferCharacteristics::Unspecified),
    |cd| (cd.color_primaries, cd.transfer_characteristics),
  );
  // The reference encoder's chroma qindex offsets default to zero.
  let mut chroma_qindex = new_qindex;
  let mut chroma_ac_qindex = new_qindex;
  let adjustment = chroma_qindex;

  let cicp_rampdown = adjustment / 6 - 8;
  // Boost chroma on PQ transfer with ramp down.
  if transfer == TransferCharacteristics::SMPTE2084 {
    chroma_qindex -= cicp_rampdown.clamp(0, 4);
    chroma_ac_qindex -= cicp_rampdown.clamp(0, 4);
  }
  // Boost chroma on wide color (P3) primaries with ramp down.
  if primaries == ColorPrimaries::SMPTE431
    || primaries == ColorPrimaries::SMPTE432
  {
    chroma_qindex -= cicp_rampdown.clamp(0, 4);
    chroma_ac_qindex -= cicp_rampdown.clamp(0, 4);
  }
  // Boost chroma on wide color (BT.2020) primaries with ramp down.
  if primaries == ColorPrimaries::BT2020 {
    chroma_qindex -= cicp_rampdown.clamp(0, 8);
    chroma_ac_qindex -= cicp_rampdown.clamp(0, 8);
  }

  // SAH: clamp_qindex (automatic minimum and maximum quantizers)
  let clamp_qindex = |q: i32| q.clamp(0, 255);
  let global_rampdown = adjustment / 6;
  let u_offset = global_rampdown.clamp(0, 4);
  let v_offset = global_rampdown.clamp(0, 8);
  [
    clamp_qindex(chroma_qindex + u_offset) - new_qindex,
    clamp_qindex(chroma_ac_qindex + u_offset) - new_qindex,
    clamp_qindex(chroma_qindex - v_offset) - new_qindex,
    clamp_qindex(chroma_ac_qindex - v_offset) - new_qindex,
  ]
  .map(|delta| delta.clamp(-64, 63) as i8)
}

/// Whether a chroma block gets the light coefficient optimization: a DC
/// level of at most one with few coefficients, or a DC level of at most four
/// with nothing else.
// SAH: svt_aom_quantize_inv_quantize (light_rdoq)
fn light_rdoq<T: Coefficient>(
  qcoeffs: &[T], eob: u16, tx_size: TxSize, tx_type: TxType,
) -> bool {
  if tx_type == TxType::IDTX || eob == 0 {
    return false;
  }
  let dc = i32::cast_from(qcoeffs[0]);
  let n_coeffs = av1_get_coded_tx_size(tx_size).area();
  ((-1..=1).contains(&dc) && usize::from(eob) <= n_coeffs / 16)
    || ((-4..=4).contains(&dc) && eob <= 1)
}

/// Raise one quantized luma AC coefficient by a level where that brings the
/// reconstruction closer to the source: the last suitable one inside the eob
/// of a textured block, or for a block with only a DC coefficient, the low
/// frequency one that lands closest to its source value. Returns the new
/// eob.
// SAH: svt_av1_perform_noise_normalization
pub fn noise_normalization<T: Coefficient>(
  coeffs: &[T], qcoeffs: &mut [T], eob: u16, tx_size: TxSize, tx_type: TxType,
  ac_quant: u32, strength: u8,
) -> u16 {
  let coded = av1_get_coded_tx_size(tx_size);
  let (width, height) = (coded.width(), coded.height());
  if (width == 4 && height == 4) || strength < 1 || eob == 0 {
    return eob;
  }
  let thresh = match strength {
    1 => 9,
    2 => 8,
    3 => 6,
    _ => 4,
  };
  let shift = get_log_tx_scale(tx_size);
  let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
  let dqv = ac_quant as i32;
  // SAH: get_qc_dqc_low
  let level = |abs_qc: i32, negative: bool| {
    let abs_dqc = (abs_qc * dqv) >> shift;
    if negative {
      (-abs_qc, -abs_dqc)
    } else {
      (abs_qc, abs_dqc)
    }
  };

  let mut best: Option<(usize, i32)> = None;
  if eob > 1 {
    // Textured block: boost the most suitable AC coefficient within the
    // eob range.
    for si in 1..usize::from(eob) {
      let ci = scan[si] as usize;
      let tqc = i32::cast_from(coeffs[ci]);
      let qc = i32::cast_from(qcoeffs[ci]);
      let dqc = level(qc.abs(), qc < 0).1;
      if dqc != 0 && tqc.abs() - dqc.abs() > 0 {
        let (qc_low, dqc_low) = level(qc.abs() + 1, tqc < 0);
        let energy_gap = (dqc_low - tqc).abs();
        let dq_step_size = (dqc_low - dqc).abs();
        let ratio = ((dq_step_size - energy_gap) << 4) / dq_step_size;
        if ratio >= thresh {
          best = Some((si, qc_low));
        }
      }
    }
  } else {
    // Flat block: revive the most suitable AC coefficient not too far from
    // DC.
    let mut best_energy_gap = i32::MAX;
    for si in 1..(width * height / 16) {
      let ci = scan[si] as usize;
      let tqc = i32::cast_from(coeffs[ci]);
      let dqc = level(i32::cast_from(qcoeffs[ci]).abs(), false).1;
      if dqc == 0 && tqc != 0 {
        let (qc_low, dqc_low) = level(1, tqc < 0);
        let energy_gap = (dqc_low - tqc).abs();
        let dq_step_size = (dqc_low - dqc).abs();
        let ratio = ((dq_step_size - energy_gap) << 4) / dq_step_size;
        if ratio >= thresh && energy_gap < best_energy_gap {
          best_energy_gap = energy_gap;
          best = Some((si, qc_low));
        }
      }
    }
  }

  match best {
    Some((si, qc_low)) => {
      qcoeffs[scan[si] as usize] = T::cast_from(qc_low);
      eob.max(si as u16 + 1)
    }
    None => eob,
  }
}

/// Quantize one transform block with the tuning's rounding and noise
/// normalization. `qcoeffs` must be zero-filled; returns the eob.
#[allow(clippy::too_many_arguments)]
pub fn quantize<T: Pixel>(
  fi: &FrameInvariants<T>, qc: &QuantizationContext, encode_pass: bool,
  p: usize, coeffs: &[T::Coeff], qcoeffs: &mut [T::Coeff], tx_size: TxSize,
  tx_type: TxType,
) -> u16 {
  // SAH: svt_av1_optimize_b (sharp_tx)
  let qc = if p == 0 && fi.delta_q_present {
    qc.with_rate_weight(SHARP_TX_RATE_WEIGHT)
  } else {
    *qc
  };
  let mut eob = qc.quantize(coeffs, qcoeffs, tx_size, tx_type);
  if !encode_pass {
    return eob;
  }
  if p > 0 && light_rdoq(qcoeffs, eob, tx_size, tx_type) {
    // SAH: svt_av1_optimize_b (light_rdoq)
    qcoeffs.fill(T::Coeff::cast_from(0));
    eob = qc
      .with_rate_weight(LIGHT_RDOQ_RATE_WEIGHT)
      .quantize(coeffs, qcoeffs, tx_size, tx_type);
  } else if p == 0 && tx_type != TxType::IDTX {
    eob = noise_normalization(
      coeffs,
      qcoeffs,
      eob,
      tx_size,
      tx_type,
      qc.ac_quant(),
      fi.config.noise_norm_strength,
    );
  }
  eob
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::api::color::MatrixCoefficients;
  use crate::transform::TxSize::*;

  const ALL_TX_SIZES: [TxSize; 19] = [
    TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16,
    TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4,
    TX_8X32, TX_32X8, TX_16X64, TX_64X16,
  ];

  // In the reference encoder's order.
  const ALL_TX_TYPES: [TxType; 16] = [
    TxType::DCT_DCT,
    TxType::ADST_DCT,
    TxType::DCT_ADST,
    TxType::ADST_ADST,
    TxType::FLIPADST_DCT,
    TxType::DCT_FLIPADST,
    TxType::FLIPADST_FLIPADST,
    TxType::ADST_FLIPADST,
    TxType::FLIPADST_ADST,
    TxType::IDTX,
    TxType::V_DCT,
    TxType::H_DCT,
    TxType::V_ADST,
    TxType::H_ADST,
    TxType::V_FLIPADST,
    TxType::H_FLIPADST,
  ];

  #[test]
  fn chroma_delta_q_matches_reference() {
    let primaries = |n: u32| match n {
      1 => ColorPrimaries::BT709,
      2 => ColorPrimaries::Unspecified,
      9 => ColorPrimaries::BT2020,
      11 => ColorPrimaries::SMPTE431,
      12 => ColorPrimaries::SMPTE432,
      _ => unreachable!(),
    };
    let transfer = |n: u32| match n {
      1 => TransferCharacteristics::BT709,
      2 => TransferCharacteristics::Unspecified,
      16 => TransferCharacteristics::SMPTE2084,
      18 => TransferCharacteristics::HLG,
      _ => unreachable!(),
    };
    for &(cp, tc, ref table) in oracle::CHROMA_DELTA_Q.iter() {
      let cd = Some(ColorDescription {
        color_primaries: primaries(cp),
        transfer_characteristics: transfer(tc),
        matrix_coefficients: MatrixCoefficients::Unspecified,
      });
      for (q, expected) in table.iter().enumerate() {
        assert_eq!(
          chroma_delta_q(q as u8, cd),
          *expected,
          "primaries {cp} transfer {tc} qindex {q}"
        );
      }
    }
    // No color description behaves as unspecified primaries and transfer.
    let unspecified = &oracle::CHROMA_DELTA_Q
      .iter()
      .find(|(cp, tc, _)| *cp == 2 && *tc == 2)
      .unwrap()
      .2;
    for (q, expected) in unspecified.iter().enumerate() {
      assert_eq!(chroma_delta_q(q as u8, None), *expected);
    }
  }

  /// The reference oracle's generator: 64-bit LCG, top bits.
  struct Lcg(u64);
  impl Lcg {
    fn next(&mut self) -> u32 {
      self.0 = self
        .0
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
      (self.0 >> 33) as u32
    }
  }

  #[test]
  fn noise_normalization_matches_reference() {
    let mut rng = Lcg(0x5a17_c0de);
    let mut expected = oracle::NOISE_NORMALIZATION.iter();
    let mut checked = 0;
    for tx_size in ALL_TX_SIZES {
      let big = tx_size.width() > 16 || tx_size.height() > 16;
      for tx_type in ALL_TX_TYPES {
        if tx_type == TxType::IDTX || (big && tx_type != TxType::DCT_DCT) {
          continue;
        }
        for strength in 1..=4u8 {
          for kind in 0..2 {
            let coded = av1_get_coded_tx_size(tx_size);
            let n = coded.area();
            let shift = get_log_tx_scale(tx_size) as i32;
            let bd10 = rng.next() & 1 != 0;
            let up = if bd10 { 2 } else { 0 };
            let dq = [
              ((8 + rng.next() % 300) << up) as i32,
              ((8 + rng.next() % 400) << up) as i32,
            ];
            let scan =
              av1_scan_orders[tx_size as usize][tx_type as usize].scan;
            let mut coeffs = vec![0i32; n];
            let mut qcoeffs = vec![0i32; n];
            // Generated in scan order, as the oracle does.
            for i in 0..n {
              let q = dq[(i != 0) as usize];
              let amp =
                if kind == 0 { (q * 3) >> shift } else { (q / 3) >> shift };
              let r = rng.next();
              let mut mag =
                if amp > 0 { (r % (amp as u32 + 1)) as i32 } else { 0 };
              let negative = rng.next() & 1 != 0;
              if i == 0 {
                mag = ((q * 2) >> shift)
                  + (rng.next() % (((q * 4) >> shift) as u32 + 1)) as i32;
              }
              let ci = scan[i] as usize;
              coeffs[ci] = if negative { -mag } else { mag };
              let mut a = ((mag << shift) + ((q * 80) >> 8)) / q;
              if kind == 1 && i != 0 {
                a = 0;
              }
              qcoeffs[ci] = if negative { -a } else { a };
            }
            let eob = scan[..n]
              .iter()
              .rposition(|&ci| qcoeffs[ci as usize] != 0)
              .map_or(0, |si| si as u16 + 1);
            let &(want_eob, want_si, want_val) = expected.next().unwrap();
            if eob == 0 {
              assert_eq!(want_eob, 0);
              continue;
            }
            let before = qcoeffs.clone();
            let new_eob = noise_normalization(
              &coeffs,
              &mut qcoeffs,
              eob,
              tx_size,
              tx_type,
              dq[1] as u32,
              strength,
            );
            let changed = (0..n)
              .rev()
              .find(|&si| {
                qcoeffs[scan[si] as usize] != before[scan[si] as usize]
              })
              .map_or((-1, 0), |si| (si as i32, qcoeffs[scan[si] as usize]));
            assert_eq!(
              (new_eob, changed),
              (want_eob, (want_si, want_val)),
              "{tx_size:?} {tx_type:?} strength {strength} kind {kind}"
            );
            checked += 1;
          }
        }
      }
    }
    assert!(expected.next().is_none());
    assert!(checked > 1000);
  }

  #[test]
  fn rate_weight_100_keeps_biases() {
    for qindex in [1u8, 40, 100, 200, 255] {
      for bit_depth in [8, 10, 12] {
        for is_intra in [false, true] {
          let mut qc = QuantizationContext::default();
          qc.update(qindex, TX_16X16, is_intra, bit_depth, 0, 0);
          let coeffs: Vec<i32> =
            (0..256).map(|i| (i * 37 % 211 - 105) * 9).collect();
          let mut a = vec![0i32; 256];
          let mut b = vec![0i32; 256];
          let ea = qc.quantize(&coeffs, &mut a, TX_16X16, TxType::DCT_DCT);
          let eb = qc.with_rate_weight(100).quantize(
            &coeffs,
            &mut b,
            TX_16X16,
            TxType::DCT_DCT,
          );
          assert_eq!((ea, a), (eb, b));
        }
      }
    }
  }

  #[test]
  fn rate_weight_zero_rounds_to_nearest() {
    let mut qc = QuantizationContext::default();
    qc.update(120, TX_8X8, false, 8, 0, 0);
    let qc = qc.with_rate_weight(0);
    let q = qc.ac_quant() as i32;
    let mut coeffs = vec![0i32; 64];
    // Just above and just below half a step, on AC coefficients.
    coeffs[1] = q / 2 + 1;
    coeffs[8] = -(q / 2 + 1);
    coeffs[9] = q + q / 2 - 1;
    coeffs[2] = q / 2 - 1;
    let mut qcoeffs = vec![0i32; 64];
    qc.quantize(&coeffs, &mut qcoeffs, TX_8X8, TxType::DCT_DCT);
    assert_eq!(
      (qcoeffs[1], qcoeffs[8], qcoeffs[9], qcoeffs[2]),
      (1, -1, 1, 0)
    );
  }

  #[test]
  fn light_rdoq_condition() {
    let mut q = vec![0i32; 256];
    q[0] = 1;
    assert!(light_rdoq(&q, 16, TX_16X16, TxType::DCT_DCT));
    assert!(!light_rdoq(&q, 17, TX_16X16, TxType::DCT_DCT));
    q[0] = -4;
    assert!(light_rdoq(&q, 1, TX_16X16, TxType::DCT_DCT));
    assert!(!light_rdoq(&q, 2, TX_16X16, TxType::DCT_DCT));
    q[0] = 5;
    assert!(!light_rdoq(&q, 1, TX_16X16, TxType::DCT_DCT));
    q[0] = 0;
    assert!(!light_rdoq(&q, 1, TX_16X16, TxType::IDTX));
    assert!(!light_rdoq(&q, 0, TX_16X16, TxType::DCT_DCT));
  }
}
