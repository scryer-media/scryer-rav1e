use super::*;
use crate::context::{CoeffRateModel, ContextWriter, TX_PAD_2D, TX_PAD_HOR};

// SAH: RDCOST.
fn rd_cost(rate: u32, distortion: i64, rdmult: u64) -> i128 {
  i128::from((rdmult * u64::from(rate) + 256) >> 9)
    + (i128::from(distortion) << 7)
}

pub(crate) fn forward_weight(matrix: Option<&[u8]>, pos: usize) -> u32 {
  let inverse = matrix.map_or(32, |m| u32::from(m[pos]));
  (1024 + inverse / 2) / inverse
}

/// Per-transform settings of the coefficient optimization that the
/// reference encoder's tuning changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OptimizeTune {
  /// Code luma at zero rate weight and keep the end of block and the skip
  /// decision as quantized.
  // SAH: svt_av1_optimize_b (sharp_tx)
  pub sharp: bool,
  /// Right shift of the rate multiplier, at least 2.
  // SAH: svt_av1_optimize_b (rshift)
  pub rshift: u32,
}

impl OptimizeTune {
  pub(crate) const NEUTRAL: Self = Self { sharp: false, rshift: 2 };
}

/// Per-block constants of the FP quantizer, indexed by `pos != 0`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FpQuant {
  pub(crate) dequant: [u32; 2],
  pub(crate) zbin: [u64; 2],
  pub(crate) round: [u32; 2],
  pub(crate) inverse: [u64; 2],
  pub(crate) shift: usize,
  pub(crate) clamp: u32,
}

impl QuantizationContext {
  pub(crate) fn step_at(&self, pos: usize, matrix: Option<&[u8]>) -> u32 {
    let quant = u32::from(if pos == 0 { self.dc_quant } else { self.ac_quant }.get());
    matrix.map_or(quant, |m| matrix_step(quant, m[pos]))
  }

  pub(crate) fn fp_quant(&self, bit_depth: usize) -> FpQuant {
    FpQuant::new(
      [u32::from(self.dc_quant.get()), u32::from(self.ac_quant.get())],
      self.log_tx_scale,
      bit_depth,
    )
  }

  #[cfg(test)]
  fn fp_level(
    &self, c: i32, pos: usize, matrix: Option<&[u8]>, bit_depth: usize,
  ) -> i32 {
    self.fp_quant(bit_depth).level(
      c,
      pos,
      matrix.map_or(32, |_| forward_weight(matrix, pos)),
    )
  }
}

impl FpQuant {
  /// The quantizer for the DC and AC steps `dequant` and the transform
  /// scale `shift`.
  // libaom: av1_build_quantizer (quant_fp, round_fp)
  pub(crate) fn new(dequant: [u32; 2], shift: usize, bit_depth: usize) -> Self {
    FpQuant {
      dequant,
      zbin: dequant.map(|r| u64::from(r << (4 - shift))),
      round: dequant.map(|r| ((r >> 1) + ((1 << shift) >> 1)) >> shift),
      inverse: dequant.map(|r| u64::from(65536 / r)),
      shift,
      clamp: if bit_depth == 8 { 32767 } else { u32::MAX },
    }
  }

  #[inline(always)]
  fn level(&self, c: i32, pos: usize, forward: u32) -> i32 {
    // SAH: quantize_fp_helper_c, svt_av1_highbd_quantize_fp_facade.
    let ac = usize::from(pos != 0);
    let abs = c.unsigned_abs();
    if u64::from(abs) * u64::from(forward) < self.zbin[ac] {
      return 0;
    }
    let rounded = abs.saturating_add(self.round[ac]).min(self.clamp);
    let level = u64::from(rounded) * u64::from(forward) * self.inverse[ac]
      >> (21 - self.shift);
    copysign(level as u32, c)
  }

  /// Quantizes every coefficient and returns the end of block: one past the
  /// last nonzero level in scan order. `forward` holds the forward weights
  /// of a quantization matrix.
  pub(crate) fn quantize<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T], iscan: &[u16],
    forward: Option<&[u8]>,
  ) -> u16 {
    let mut eob = 0;
    for (pos, (q_out, &c)) in qcoeffs.iter_mut().zip(coeffs).enumerate() {
      let weight = forward.map_or(32, |f| u32::from(f[pos]));
      let q = self.level(i32::cast_from(c), pos, weight);
      *q_out = T::cast_from(q);
      if q != 0 {
        eob = eob.max(iscan[pos] + 1);
      }
    }
    eob
  }

  /// `quantize` in a vector kernel where the build and the CPU have one.
  pub(crate) fn quantize_dispatch<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T], iscan: &[u16],
    forward: Option<&[u8]>, cpu: CpuFeatureLevel,
  ) -> u16 {
    let Some(eob) =
      super::simd::quantize_fp(self, coeffs, qcoeffs, iscan, forward, cpu)
    else {
      return self.quantize(coeffs, qcoeffs, iscan, forward);
    };
    #[cfg(any(feature = "check_asm", test))]
    {
      let mut want = vec![T::cast_from(0); qcoeffs.len()];
      let want_eob = self.quantize(coeffs, &mut want, iscan, forward);
      assert_eq!((eob, &qcoeffs[..]), (want_eob, &want[..]));
    }
    eob
  }
}

impl QuantizationContext {
  pub(crate) fn quantize_optimized<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T], tx_size: TxSize, tx_type: TxType,
    matrix: Option<&[u8]>, forward: Option<&[u8]>, bit_depth: usize,
    lambda: u64, is_inter: bool, chroma: bool, encode_pass: bool,
    tune: OptimizeTune, cpu: CpuFeatureLevel,
    create_model: impl FnOnce() -> CoeffRateModel,
  ) -> u16 {
    debug_assert_eq!(matrix.is_some(), forward.is_some());
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
    // The quantized output is stored by position, so visit positions in
    // memory order and track the last coded scan index with the inverse scan.
    let iscan = av1_scan_orders[tx_size as usize][tx_type as usize].iscan;
    let mut eob = self.fp_quant(bit_depth).quantize_dispatch(
      coeffs, qcoeffs, iscan, forward, cpu,
    );
    // SAH: set_rdoq_controls, svt_aom_quantize_inv_quantize. Level 1 optimizes
    // all nonempty transforms, without the fast EOB pass or scan cutoff.
    if eob == 0 {
      return 0;
    }
    let dc_abs = i32::cast_from(qcoeffs[0]).unsigned_abs();
    // SAH: svt_aom_quantize_inv_quantize (encode-pass light chroma RDOQ).
    let light = encode_pass
      && chroma
      && tx_type != TxType::IDTX
      && ((dc_abs <= 1 && usize::from(eob) <= scan.len() / 16)
        || (dc_abs <= 4 && eob == 1));
    // SAH: svt_av1_optimize_b. Light RDOQ overrides the sharp weight.
    let plane_mult =
      [[17, 13], [16, 10]][usize::from(is_inter)][usize::from(chroma)];
    let sharp = tune.sharp && !chroma;
    let weight = if light {
      10
    } else if sharp {
      0
    } else {
      100
    };
    let rdmult =
      (lambda * plane_mult * weight / 100 + 2) >> tune.rshift.max(2);
    let steps =
      [u32::from(self.dc_quant.get()), u32::from(self.ac_quant.get())];
    let model = create_model();
    let mut levels = [0; TX_PAD_2D];
    let height = tx_size.height().min(32);
    let padded = |pos: usize| pos + pos / height * TX_PAD_HOR;
    // libaom: av1_txb_init_levels. Positions after the end of block are zero.
    ContextWriter::txb_init_levels(
      qcoeffs,
      height,
      &mut levels,
      height + TX_PAD_HOR,
      cpu,
    );
    const EMPTY: [u8; TX_PAD_2D] = [0; TX_PAD_2D];
    let original_end = usize::from(eob);
    let mut rate = model.eob_cost(eob);
    let mut distortion = 0;
    let mut nonzero = 0;
    for si in (0..original_end).rev() {
      let pos = usize::from(scan[si]);
      let q = i32::cast_from(qcoeffs[pos]);
      let last = si + 1 == original_end;
      // SAH: svt_av1_optimize_b. Only the four-nonzero suffix searches the EOB.
      let search_end = nonzero <= 4;
      if q == 0 {
        if search_end {
          rate += model.coeff_cost(si, pos, 0, false, &levels);
        }
        continue;
      }
      let source = i64::from(i32::cast_from(coeffs[pos]));
      let step = i64::from(match matrix {
        None => steps[usize::from(pos != 0)],
        Some(_) => self.step_at(pos, matrix),
      });
      let reconstructed = |q: i32| {
        (i64::from(q.unsigned_abs()) * step >> self.log_tx_scale)
          * i64::from(q.signum())
      };
      // SAH: update_coeff_simple. Only overshoots are eligible before the suffix, except DC.
      if !search_end && si != 0 && reconstructed(q).abs() < source.abs() {
        continue;
      }
      // SAH: get_coeff_dist_diff0, svt_qm_coeff_dist. Round each weighted square separately.
      let weight = i64::from(match matrix {
        None => 32,
        Some(_) => forward_weight(matrix, pos),
      });
      let squared = |err: i64| {
        let diff = err << self.log_tx_scale;
        (diff * diff * weight * weight + 512) >> 10
      };
      let delta =
        |q: i32| squared(source - reconstructed(q)) - squared(source);
      let lower = q - q.signum();
      // SAH: update_coeff_general, update_coeff_eob. Ties retain the original level and boundary.
      let mut best = q;
      let mut coeff_rate = model.coeff_cost(si, pos, q, last, &levels);
      let mut coeff_dist = delta(q);
      let prefix_rate = if !last && search_end { rate } else { 0 };
      let mut best_rd = rd_cost(prefix_rate + coeff_rate, coeff_dist, rdmult);
      if !last || lower != 0 {
        let low_rate = model.coeff_cost(si, pos, lower, last, &levels);
        let low_dist = delta(lower);
        let low_rd = rd_cost(prefix_rate + low_rate, low_dist, rdmult);
        if low_rd < best_rd {
          best = lower;
          best_rd = low_rd;
          coeff_rate = low_rate;
          coeff_dist = low_dist;
        }
      }
      // SAH: update_coeff_eob. Sharpness keeps the end of block.
      if search_end && !last && !sharp {
        let new_end = (si + 1) as u16;
        let end_rate = model.eob_cost(new_end);
        let mut suffix_rd = best_rd + (i128::from(distortion) << 7);
        for level in [q, lower].into_iter().filter(|&q| q != 0) {
          let new_rate =
            end_rate + model.coeff_cost(si, pos, level, true, &EMPTY);
          let new_dist = delta(level);
          let new_rd = rd_cost(new_rate, new_dist, rdmult);
          if new_rd < suffix_rd {
            best = level;
            coeff_rate = new_rate;
            coeff_dist = new_dist;
            suffix_rd = new_rd;
            if eob != new_end {
              for &p in &scan[si + 1..usize::from(eob)] {
                qcoeffs[usize::from(p)] = T::cast_from(0);
                levels[padded(usize::from(p))] = 0;
              }
              eob = new_end;
              rate = 0;
              distortion = 0;
              nonzero = 0;
            }
          }
        }
      }
      qcoeffs[pos] = T::cast_from(best);
      levels[padded(pos)] = best.unsigned_abs().min(127) as u8;
      if search_end {
        rate += coeff_rate;
        distortion += coeff_dist;
        nonzero += usize::from(best != 0);
      }
    }
    // SAH: update_skip. A dense block no longer participates in the skip
    // comparison, and sharpness keeps the block coded.
    if nonzero <= 4
      && !sharp
      && rd_cost(model.skip_cost(true), 0, rdmult)
        < rd_cost(rate + model.skip_cost(false), distortion, rdmult)
    {
      qcoeffs.fill(T::cast_from(0));
      eob = 0;
    }
    eob
  }

  pub(crate) fn dequantize_optimized<T: Coefficient>(
    &self, qcoeffs: &[T], rcoeffs: &mut [MaybeUninit<T>],
    matrix: Option<&[u8]>, bit_depth: usize, cpu: CpuFeatureLevel,
  ) {
    dequantize_levels(
      qcoeffs,
      rcoeffs,
      [u32::from(self.dc_quant.get()), u32::from(self.ac_quant.get())],
      matrix,
      self.log_tx_scale,
      bit_depth,
      cpu,
    );
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::context::*;
  use crate::predict::PredictionMode;

  fn model(tx: TxSize, ty: TxType) -> CoeffRateModel {
    let mut frame = FrameBlocks::new(16, 16);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(100);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    cw.refresh_coeff_costs();
    cw.coeff_rate_model(
      0,
      TileBlockOffset(BlockOffset { x: 0, y: 0 }),
      PredictionMode::DC_PRED,
      tx,
      ty,
      tx.block_size(),
      0,
      0,
      false,
      tx.width(),
      tx.height(),
    )
  }

  fn test_lambda(pixel_lambda: f64) -> u64 {
    // For intra luma, RDCOST multiplies coefficient distortion by 128
    // and the plane multiplier is 17/4. A pixel SSE unit is 64 coefficient SSE units.
    (pixel_lambda * 64.0 * 128.0 * 4.0 / 17.0).round() as u64
  }

  fn padded_levels_match<T: Coefficient>(max: i32) {
    use crate::transform::TxSize::*;
    let mut seed = 0x9e37_79b9u32;
    for tx in [
      TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16,
      TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4,
      TX_8X32, TX_32X8, TX_16X64, TX_64X16,
    ] {
      let n = av1_get_coded_tx_size(tx).area();
      let height = tx.height().min(32);
      let qcoeffs: Vec<T> = (0..n)
        .map(|i| {
          seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
          let v = (seed >> 8) as i32 % (max + 1);
          let v = match i % 7 {
            0 => 0,
            1 => max,
            _ => v,
          };
          T::cast_from(if seed & 1 != 0 { -v } else { v })
        })
        .collect();
      // The build the search used before the kernels.
      let mut want = [0u8; TX_PAD_2D];
      for (pos, &q) in qcoeffs.iter().enumerate() {
        want[pos + pos / height * TX_PAD_HOR] =
          i32::cast_from(q).unsigned_abs().min(127) as u8;
      }
      for &cpu in CpuFeatureLevel::all() {
        if cpu > CpuFeatureLevel::default() {
          continue;
        }
        let mut levels = [0u8; TX_PAD_2D];
        ContextWriter::txb_init_levels(
          &qcoeffs,
          height,
          &mut levels,
          height + TX_PAD_HOR,
          cpu,
        );
        assert_eq!(levels, want, "{tx:?} {cpu:?}");
      }
    }
  }

  #[test]
  fn coeff_opt_padded_levels_match_scalar_build() {
    padded_levels_match::<i16>(i16::MAX as i32);
    padded_levels_match::<i32>(1 << 20);
  }

  #[test]
  fn coeff_opt_zero_levels_need_no_rate_model() {
    let tx = TxSize::TX_4X4;
    let mut qc = QuantizationContext::default();
    qc.update(100, tx, false, 8, 0, 0);
    let mut q = [7i32; 16];
    let eob = qc.quantize_optimized(
      &[1; 16],
      &mut q,
      tx,
      TxType::DCT_DCT,
      None,
      None,
      8,
      test_lambda(2.0),
      false,
      false,
      false,
      OptimizeTune::NEUTRAL,
      CpuFeatureLevel::default(),
      || panic!("unused rate model"),
    );
    assert_eq!((eob, q), (0, [0; 16]));
  }

  #[test]
  fn coeff_opt_isolated_signs_and_whole_block_skip() {
    let tx = TxSize::TX_8X8;
    let ty = TxType::DCT_DCT;
    let mut qc = QuantizationContext::default();
    qc.update(100, tx, true, 8, 0, 0);
    let step = i32::from(qc.ac_quant.get());
    let last = usize::from(av1_scan_orders[tx as usize][ty as usize].scan[61]);
    for sign in [-1, 1] {
      let mut coeffs = [0; 64];
      coeffs[last] = sign * step;
      let mut q = [0; 64];
      assert_eq!(
        qc.quantize_optimized(
          &coeffs,
          &mut q,
          tx,
          ty,
          None,
          None,
          8,
          test_lambda(0.0),
          false,
          false,
          false,
          OptimizeTune::NEUTRAL,
          CpuFeatureLevel::default(),
          || model(tx, ty),
        ),
        62
      );
      assert_eq!(q[last], sign);
      assert_eq!(
        qc.quantize_optimized(
          &coeffs,
          &mut q,
          tx,
          ty,
          None,
          None,
          8,
          test_lambda(1e8),
          false,
          false,
          false,
          OptimizeTune::NEUTRAL,
          CpuFeatureLevel::default(),
          || model(tx, ty),
        ),
        0
      );
      assert_eq!(q, [0; 64]);
      coeffs[1] = -sign * step;
      coeffs[8] = sign * step;
      assert_eq!(
        qc.quantize_optimized(
          &coeffs,
          &mut q,
          tx,
          ty,
          None,
          None,
          8,
          test_lambda(1e8),
          false,
          false,
          false,
          OptimizeTune::NEUTRAL,
          CpuFeatureLevel::default(),
          || model(tx, ty),
        ),
        0
      );
      assert_eq!(q, [0; 64]);
    }
  }

  #[test]
  fn coeff_opt_light_chroma_only_during_encode() {
    let tx = TxSize::TX_4X4;
    let mut qc = QuantizationContext::default();
    qc.update(100, tx, false, 8, 0, 0);
    let step = i32::from(qc.dc_quant.get());
    let mut coeffs = [0; 16];
    coeffs[0] = step * 9 / 16;
    let lambda = (4 * step * step) as u64;
    let code = |chroma, encode_pass, ty| {
      let mut q = [0; 16];
      qc.quantize_optimized(
        &coeffs,
        &mut q,
        tx,
        ty,
        None,
        None,
        8,
        lambda,
        false,
        chroma,
        encode_pass,
        OptimizeTune::NEUTRAL,
        CpuFeatureLevel::default(),
        || model(tx, ty),
      );
      q[0]
    };
    assert_eq!(code(true, false, TxType::DCT_DCT), 0);
    assert_eq!(code(true, true, TxType::DCT_DCT), 1);
    for (chroma, ty) in [(false, TxType::DCT_DCT), (true, TxType::IDTX)] {
      assert_eq!(code(chroma, false, ty), code(chroma, true, ty));
    }
  }

  #[test]
  fn coeff_opt_sharp_luma_keeps_end_and_rounds_to_nearest() {
    // SAH: svt_av1_optimize_b (sharp_tx). The rate weight is zero, so a
    // level is lowered exactly when that lowers the error, and neither the
    // end of block nor the skip decision changes.
    let tx = TxSize::TX_8X8;
    let ty = TxType::DCT_DCT;
    let mut qc = QuantizationContext::default();
    qc.update(100, tx, false, 8, 0, 0);
    let scan = av1_scan_orders[tx as usize][ty as usize].scan;
    let steps = [i32::from(qc.dc_quant.get()), i32::from(qc.ac_quant.get())];
    let mut seed = 0x2545_f491u32;
    let sharp = OptimizeTune { sharp: true, rshift: 2 };
    for round in 0..200 {
      let mut coeffs = [0i32; 64];
      let n = 1 + round % 64;
      for &p in &scan[..n] {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let step = steps[usize::from(p != 0)];
        let mag = (seed >> 8) as i32 % (step * 3);
        coeffs[usize::from(p)] = if seed & 1 != 0 { -mag } else { mag };
      }
      let mut plain = [0i32; 64];
      for (pos, (q, &c)) in plain.iter_mut().zip(&coeffs).enumerate() {
        *q = qc.fp_level(c, pos, None, 8);
      }
      let plain_eob = scan
        .iter()
        .rposition(|&p| plain[usize::from(p)] != 0)
        .map_or(0, |si| si as u16 + 1);
      let mut levels = [0i32; 64];
      let eob = qc.quantize_optimized(
        &coeffs,
        &mut levels,
        tx,
        ty,
        None,
        None,
        8,
        1 << 40,
        false,
        false,
        true,
        sharp,
        CpuFeatureLevel::default(),
        || model(tx, ty),
      );
      assert_eq!(eob, plain_eob, "round {round}");
      for pos in 0..64 {
        let (q, c) = (plain[pos], coeffs[pos]);
        let step = steps[usize::from(pos != 0)];
        let err = |q: i32| (c - q * step).abs();
        let lower = q - q.signum();
        let last = eob > 0 && usize::from(scan[usize::from(eob) - 1]) == pos;
        let want = if q != 0 && !(last && lower == 0) && err(lower) < err(q) {
          lower
        } else {
          q
        };
        assert_eq!(levels[pos], want, "round {round} pos {pos}");
      }
    }
  }

  #[test]
  fn coeff_opt_sharp_leaves_chroma_alone() {
    let tx = TxSize::TX_8X8;
    let ty = TxType::DCT_DCT;
    let mut qc = QuantizationContext::default();
    qc.update(100, tx, false, 8, 0, 0);
    let step = i32::from(qc.ac_quant.get());
    let mut coeffs = [0i32; 64];
    for (i, c) in coeffs.iter_mut().enumerate() {
      *c = (i as i32 * 37 % 23 - 11) * step / 7;
    }
    let code = |tune| {
      let mut levels = [0i32; 64];
      let eob = qc.quantize_optimized(
        &coeffs,
        &mut levels,
        tx,
        ty,
        None,
        None,
        8,
        test_lambda(4.0),
        false,
        true,
        true,
        tune,
        CpuFeatureLevel::default(),
        || model(tx, ty),
      );
      (eob, levels)
    };
    assert_eq!(
      code(OptimizeTune { sharp: true, rshift: 2 }),
      code(OptimizeTune::NEUTRAL)
    );
  }

  #[test]
  fn coeff_opt_rshift_divides_the_rate_multiplier() {
    // SAH: svt_av1_optimize_b. rdmult = (lambda * mult + 2) >> rshift, so
    // shifting one more bit equals halving lambda up to the rounding term.
    let tx = TxSize::TX_8X8;
    let ty = TxType::DCT_DCT;
    let mut qc = QuantizationContext::default();
    qc.update(100, tx, false, 8, 0, 0);
    let step = i32::from(qc.ac_quant.get());
    let mut coeffs = [0i32; 64];
    for (i, c) in coeffs.iter_mut().enumerate() {
      *c = (i as i32 * 53 % 29 - 14) * step / 5;
    }
    let lambda = test_lambda(8.0) & !7;
    let code = |lambda, rshift| {
      let mut levels = [0i32; 64];
      let eob = qc.quantize_optimized(
        &coeffs,
        &mut levels,
        tx,
        ty,
        None,
        None,
        8,
        lambda,
        false,
        false,
        false,
        OptimizeTune { sharp: false, rshift },
        CpuFeatureLevel::default(),
        || model(tx, ty),
      );
      (eob, levels)
    };
    assert_eq!(code(lambda, 3), code(lambda / 2, 2));
    assert_eq!(code(lambda, 1), code(lambda, 2));
  }

  #[test]
  fn coeff_opt_keeps_dc_and_drops_marginal_ac() {
    let tx = TxSize::TX_4X4;
    let ty = TxType::DCT_DCT;
    let mut qc = QuantizationContext::default();
    qc.update(100, tx, false, 8, 0, 0);
    let mut coeffs = [0i32; 16];
    let ac = usize::from(av1_scan_orders[tx as usize][ty as usize].scan[12]);
    let step = i32::from(qc.ac_quant.get());
    coeffs[0] = i32::from(qc.dc_quant.get()) * 2;
    coeffs[ac] = -9 * step / 16;
    // Each transform SSE unit is 1/64 of a pixel SSE unit. This lambda
    // prices eight bits at a full AC step squared. Rounding the AC to -1
    // saves only 1/8 of a step squared, less than the sign and extended EOB.
    let lambda = f64::from(step * step) / (8.0 * 64.0);
    let mut levels = [0; 16];
    let eob = qc.quantize_optimized(
      &coeffs,
      &mut levels,
      tx,
      ty,
      None,
      None,
      8,
      test_lambda(lambda),
      false,
      false,
      false,
      OptimizeTune::NEUTRAL,
      CpuFeatureLevel::default(),
      || model(tx, ty),
    );
    let mut expected = [0; 16];
    expected[0] = 2;
    assert_eq!(eob, 1);
    assert_eq!(levels, expected);
  }

  #[test]
  fn coeff_opt_preserves_level_and_cost_bounds() {
    for (tx, ty, depth, level) in [
      (TxSize::TX_4X8, TxType::V_DCT, 8, 15),
      (TxSize::TX_16X32, TxType::DCT_DCT, 10, 7),
      (TxSize::TX_64X64, TxType::DCT_DCT, 12, 13),
    ] {
      let matrix = quant_matrix(level, false, tx);
      let forward = forward_quant_matrix(level, false, tx);
      let mut qc = QuantizationContext::default();
      qc.update(73, tx, true, depth, -2, 0);
      let scan = av1_scan_orders[tx as usize][ty as usize].scan;
      let coeffs: Vec<i32> =
        (0..scan.len()).map(|i| (i as i32 * 991 % 1307) - 653).collect();
      let initial: Vec<i32> = coeffs
        .iter()
        .enumerate()
        .map(|(pos, &c)| qc.fp_level(c, pos, matrix, depth))
        .collect();
      let end = |q: &[i32]| {
        scan
          .iter()
          .rposition(|&p| q[usize::from(p)] != 0)
          .map_or(0, |i| i as u16 + 1)
      };
      let rate = model(tx, ty);
      let mut baseline = vec![0; scan.len()];
      qc.quantize_with_matrix(&coeffs, &mut baseline, tx, ty, matrix);
      for lambda in [0.0, 2.0, 150.0, 1e4] {
        let mut q = vec![0; scan.len()];
        let eob = qc.quantize_optimized(
          &coeffs,
          &mut q,
          tx,
          ty,
          matrix,
          forward,
          depth,
          test_lambda(lambda),
          false,
          false,
          false,
          OptimizeTune::NEUTRAL,
          CpuFeatureLevel::default(),
          || model(tx, ty),
        );
        assert_eq!(eob, end(&q));
        assert!(q
          .iter()
          .zip(&initial)
          .all(|(&a, &b)| a == 0
            || a.signum() == b.signum() && a.abs() <= b.abs()));
        let cost = |q: &[i32]| {
          let mut rec = vec![MaybeUninit::new(0); q.len()];
          qc.dequantize_optimized(q, &mut rec, matrix, depth, CpuFeatureLevel::default());
          // SAFETY: The buffer was initialized before reconstruction.
          let rec = unsafe { slice_assume_init_mut(&mut rec) };
          let sse: i64 = coeffs
            .iter()
            .zip(rec)
            .enumerate()
            .map(|(i, (&c, r))| {
              let weight = matrix.map_or(32, |m| {
                (1024 + i64::from(m[i]) / 2) / i64::from(m[i])
              });
              // SAH: get_coeff_dist_diff0. Transform scale precedes the
              // separate rounding of weighted residual and prediction energy.
              let square = |error: i64| {
                let v = (error << qc.log_tx_scale) * weight;
                (v * v + 512) >> 10
              };
              square(i64::from(c) - i64::from(*r)) - square(i64::from(c))
            })
            .sum();
          let block = sse as f64 / 64.0
            + lambda * f64::from(rate.txb_cost(q, end(q)))
              / (1 << COEFF_RATE_BITS) as f64;
          let model = model(tx, ty);
          let mut levels = [0; TX_PAD_2D];
          for (pos, &v) in q.iter().enumerate() {
            levels[pos + pos / tx.height().min(32) * TX_PAD_HOR] =
              v.unsigned_abs().min(127) as u8;
          }
          let eob = end(q);
          let mut frozen = model.skip_cost(eob == 0);
          if eob != 0 {
            frozen += model.eob_cost(eob);
            for (si, &p) in scan[..usize::from(eob)].iter().enumerate() {
              let p = usize::from(p);
              frozen += model.coeff_cost(
                si,
                p,
                q[p],
                si + 1 == usize::from(eob),
                &levels,
              );
            }
          }
          (block, rd_cost(frozen, sse, (test_lambda(lambda) * 17 + 2) >> 2))
        };
        let selected = cost(&q);
        // SAH: svt_av1_optimize_b, libaom: av1_optimize_txb. Levels only move
        // down from the FP quantizer. With a matrix, FP adds its rounding
        // before the weight, so where the weight is below 32 it rounds below
        // nearest and the deadzone quantizer can hold a larger, closer level
        // that the search never sees. The bound against that quantizer only
        // holds when its levels lie within the searched range.
        let reachable = baseline.iter().zip(&initial).all(|(&s, &f)| {
          s == 0 || s.signum() == f.signum() && s.abs() <= f.abs()
        });
        let mut others = vec![("quant-FP", cost(&initial))];
        if reachable {
          others.push(("scalar", cost(&baseline)));
        }
        // The block measure adds the transform type, which the search does
        // not price, and uses unrounded lambda, so it is only bounded when
        // rate is free.
        for (name, other) in others {
          assert!((lambda != 0.0 || selected.0 <= other.0) && selected.1 <= other.1,
            "{tx:?} {ty:?} {depth}-bit lambda={lambda}, (block, frozen): selected={selected:?}, {name}={other:?}");
        }
      }
    }
  }
}
