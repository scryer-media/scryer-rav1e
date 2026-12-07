use super::*;
use crate::context::COEFF_RATE_BITS;
use crate::context::{CoeffRateModel, TX_PAD_2D, TX_PAD_HOR};
use std::mem::MaybeUninit;

#[derive(Clone, Copy)]
struct Choice {
  level: i32,
  eob: u16,
  rate: u32,
  // Squared error relative to reconstructing the suffix as all zero.
  distortion: i64,
}

impl Choice {
  fn cost(self, lambda: f64) -> f64 {
    lambda.mul_add(f64::from(self.rate), self.distortion as f64)
  }
}

impl QuantizationContext {
  fn step_at(&self, pos: usize, matrix: Option<&[u8]>) -> u32 {
    let quant = if pos == 0 { self.dc_quant } else { self.ac_quant };
    matrix
      .map_or_else(|| u32::from(quant.get()), |m| matrix_step(quant, m[pos]))
  }

  fn nearest<T: Coefficient>(&self, coeff: T, step: u32) -> i32 {
    let c = i32::cast_from(coeff);
    let magnitude =
      ((c.unsigned_abs() << self.log_tx_scale) + step / 2) / step;
    // The coefficient syntax retains 20 magnitude bits. The 8-bit encoder
    // stores its signed levels in i16 and takes their absolute value in i16.
    let max =
      if mem::size_of::<T>() == 2 { i16::MAX as u32 } else { 0xf_ffff };
    copysign(magnitude.min(max), c)
  }

  pub(crate) fn quantize_optimized<T: Coefficient>(
    &self, coeffs: &[T], qcoeffs: &mut [T], tx_size: TxSize, tx_type: TxType,
    matrix: Option<&[u8]>, bit_depth: usize, pixel_lambda: f64,
    create_model: impl FnOnce() -> CoeffRateModel,
    mut final_score: impl FnMut(&[T], u16, f64) -> f64,
  ) -> u16 {
    let scan = av1_scan_orders[tx_size as usize][tx_type as usize].scan;
    let limit = 1 << (bit_depth + 7);
    let distortion = |pos: usize, step: u32, level: i32| {
      let dq =
        i64::from(reconstruct_level(level, step, self.log_tx_scale, limit));
      let delta = dq * (dq - 2 * i64::from(i32::cast_from(coeffs[pos])));
      // get_coeff_dist_qm weights squared error by the forward matrix.
      // The decoder stores its inverse in Q5, with neutral weight 32.
      matrix.map_or(delta, |m| {
        let inv = i64::from(m[pos]);
        let forward = (1024 + inv / 2) / inv;
        (delta * forward * forward + 512) >> 10
      })
    };
    let mut nearest_eob = 0;
    for (si, &pos) in scan.iter().enumerate() {
      let pos = usize::from(pos);
      let step = self.step_at(pos, matrix);
      let level = self.nearest(coeffs[pos], step);
      qcoeffs[pos] = T::cast_from(level);
      if level != 0 {
        nearest_eob = (si + 1) as u16;
      }
    }
    if nearest_eob == 0 {
      return 0;
    }

    let mut model = create_model();
    let mut baseline = [T::cast_from(0); 32 * 32];
    let baseline = &mut baseline[..scan.len()];
    let baseline_eob =
      self.quantize_with_matrix(coeffs, baseline, tx_size, tx_type, matrix);
    let budget = model.total_cost(baseline, baseline_eob);

    // encode_tx_block divides coefficient SSE by 2^(2*(3-log_tx_scale)).
    // Work in unrounded coefficient SSE, with rates in 1/512-bit units.
    let lambda = pixel_lambda * (1 << (2 * (3 - self.log_tx_scale))) as f64
      / (1 << COEFF_RATE_BITS) as f64;
    let bits = |cost: u32| f64::from(cost) / (1 << COEFF_RATE_BITS) as f64;
    let original_cost = final_score(baseline, baseline_eob, bits(budget));
    let nearest_cost = if baseline == qcoeffs {
      original_cost
    } else {
      final_score(
        qcoeffs,
        nearest_eob,
        bits(model.total_cost(qcoeffs, nearest_eob)),
      )
    };
    // With a matrix, an inexpensive high-frequency level can displace bits
    // from a more useful band or plane. Bound speculative replacements by
    // the adaptive rate of the dead-zone block. Both complete scalar vectors
    // still compete unconditionally at their reconstructed cost.
    let mut score = |q: &[T], eob: u16, rate: u32| {
      if matrix.is_some() && rate > budget {
        f64::INFINITY
      } else {
        final_score(q, eob, bits(rate))
      }
    };
    let skipped = Choice {
      level: 0,
      eob: 0,
      rate: model.total_cost(qcoeffs, 0),
      distortion: 0,
    };
    let skipped_cost = if baseline_eob == 0 {
      original_cost
    } else {
      score(&[], 0, skipped.rate)
    };
    let mut tail = skipped;
    let height = tx_size.height().min(32);
    let padded = |pos| pos + (pos / height) * TX_PAD_HOR;
    let mut levels = [0; TX_PAD_2D];
    const EMPTY: [u8; TX_PAD_2D] = [0; TX_PAD_2D];

    for si in (0..usize::from(nearest_eob)).rev() {
      let pos = usize::from(scan[si]);
      let q = i32::cast_from(qcoeffs[pos]);
      if q == 0 {
        tail.rate += model.coeff_cost(si, pos, 0, false, &levels);
        continue;
      }
      let step = self.step_at(pos, matrix);
      let mut best = None;
      let mut consider = |choice: Choice| {
        if best.map_or(true, |b: Choice| choice.cost(lambda) < b.cost(lambda))
        {
          best = Some(choice);
        }
      };
      let lower = q - q.signum();
      let candidates = [q, lower, 0];
      let count = if lower == 0 { 2 } else { 3 };
      for &level in &candidates[..count] {
        let delta = distortion(pos, step, level);
        if tail.eob != 0 {
          consider(Choice {
            level,
            eob: tail.eob,
            rate: tail.rate + model.coeff_cost(si, pos, level, false, &levels),
            distortion: tail.distortion + delta,
          });
        }
        if level != 0 {
          // Ending here drops every later coefficient. Those neighbours are
          // zero when coding the new last coefficient, including its BR tokens.
          let eob = (si + 1) as u16;
          consider(Choice {
            level,
            eob,
            rate: model.header_cost(eob)
              + model.coeff_cost(si, pos, level, true, &EMPTY),
            distortion: delta,
          });
        }
      }
      let best = best.unwrap();
      if best.eob < tail.eob {
        for &dropped in &scan[usize::from(best.eob)..usize::from(tail.eob)] {
          let dropped = usize::from(dropped);
          qcoeffs[dropped] = T::cast_from(0);
          levels[padded(dropped)] = 0;
        }
      }
      qcoeffs[pos] = T::cast_from(best.level);
      levels[padded(pos)] = best.level.unsigned_abs().min(127) as u8;
      tail = best;
    }

    // The local decisions use cached probabilities. Score the surviving
    // alternatives with the actual adaptive symbol sequence and coder range.
    tail.rate = model.total_cost(qcoeffs, tail.eob);
    let tail_cost = if tail.eob == 0 {
      skipped_cost
    } else if qcoeffs == baseline {
      original_cost
    } else {
      score(qcoeffs, tail.eob, tail.rate)
    };
    let mut best_cost = original_cost
      .min(tail_cost)
      .min(skipped_cost)
      .min(if matrix.is_some() { f64::INFINITY } else { nearest_cost });
    let mut best_eob = if best_cost == original_cost {
      qcoeffs.copy_from_slice(baseline);
      baseline_eob
    } else if best_cost == skipped_cost {
      qcoeffs.fill(T::cast_from(0));
      0
    } else if matrix.is_none() && best_cost == nearest_cost {
      for (pos, q) in qcoeffs.iter_mut().enumerate() {
        *q =
          T::cast_from(self.nearest(coeffs[pos], self.step_at(pos, matrix)));
      }
      nearest_eob
    } else {
      tail.eob
    };
    if matrix.is_some() {
      // AV1's EOB groups double in length. Release bits from higher groups
      // first, then compare zero, nearest and truncated levels for each
      // group at its complete adaptive rate and reconstructed distortion.
      baseline.copy_from_slice(qcoeffs);
      let mut end = usize::from(nearest_eob);
      while end > 0 {
        let start = end.next_power_of_two() >> 1;
        for rounding in [0, 1, 2] {
          let mut changed = false;
          for &pos in &scan[start..end] {
            let pos = usize::from(pos);
            let c = i32::cast_from(coeffs[pos]);
            let step = self.step_at(pos, matrix);
            let near = self.nearest(coeffs[pos], step);
            let level = if rounding == 0 {
              0
            } else if rounding == 1 {
              near
            } else {
              let floor = ((c.unsigned_abs() << self.log_tx_scale) / step)
                .min(near.unsigned_abs());
              copysign(floor, c)
            };
            baseline[pos] = T::cast_from(level);
            changed |= baseline[pos] != qcoeffs[pos];
          }
          if changed {
            let eob = scan[..usize::from(nearest_eob)]
              .iter()
              .rposition(|&p| i32::cast_from(baseline[usize::from(p)]) != 0)
              .map_or(0, |i| (i + 1) as u16);
            let cost = score(baseline, eob, model.total_cost(baseline, eob));
            if cost < best_cost {
              best_cost = cost;
              best_eob = eob;
              for &p in &scan[start..end] {
                qcoeffs[usize::from(p)] = baseline[usize::from(p)];
              }
            }
          }
        }
        for &p in &scan[start..end] {
          baseline[usize::from(p)] = qcoeffs[usize::from(p)];
        }
        end = start;
      }
    }
    if nearest_cost < best_cost {
      for (pos, q) in qcoeffs.iter_mut().enumerate() {
        *q =
          T::cast_from(self.nearest(coeffs[pos], self.step_at(pos, matrix)));
      }
      return nearest_eob;
    }
    best_eob
  }

  pub(crate) fn dequantize_optimized<T: Coefficient>(
    &self, qcoeffs: &[T], rcoeffs: &mut [MaybeUninit<T>],
    matrix: Option<&[u8]>, bit_depth: usize,
  ) {
    let limit = 1 << (bit_depth + 7);
    for (pos, (&q, r)) in qcoeffs.iter().zip(rcoeffs).enumerate() {
      r.write(T::cast_from(reconstruct_level(
        i32::cast_from(q),
        self.step_at(pos, matrix),
        self.log_tx_scale,
        limit,
      )));
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::context::*;
  use crate::ec::WriterCounter;
  use crate::predict::PredictionMode;

  fn model(tx: TxSize, ty: TxType) -> CoeffRateModel {
    let mut frame = FrameBlocks::new(16, 16);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(100);
    let cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    cw.coeff_rate_model(
      &WriterCounter::new(),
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

  fn scorer<'a>(
    qc: &'a QuantizationContext, coeffs: &'a [i32], matrix: Option<&'a [u8]>,
    depth: usize, lambda: f64,
  ) -> impl FnMut(&[i32], u16, f64) -> f64 + 'a {
    move |q, _, bits| {
      let mut rec = vec![MaybeUninit::new(0); q.len()];
      qc.dequantize_optimized(q, &mut rec, matrix, depth);
      // SAFETY: dequantize_optimized initializes the entire output.
      let rec = unsafe { slice_assume_init_mut(&mut rec) };
      let energy: i64 = rec
        .iter()
        .enumerate()
        .map(|(i, &d)| {
          let forward = matrix
            .map_or(32, |m| (1024 + i64::from(m[i]) / 2) / i64::from(m[i]));
          let d = i64::from(d);
          (d * (d - 2 * i64::from(coeffs[i])) * forward * forward + 512) >> 10
        })
        .sum();
      energy as f64 / (1 << (2 * (3 - qc.log_tx_scale))) as f64 + lambda * bits
    }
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
      8,
      2.0,
      || panic!("unused rate model"),
      |_, _, _| panic!("unused reconstruction"),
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
          8,
          0.0,
          || model(tx, ty),
          scorer(&qc, &coeffs, None, 8, 0.0)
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
          8,
          1e8,
          || model(tx, ty),
          scorer(&qc, &coeffs, None, 8, 1e8)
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
          8,
          1e8,
          || model(tx, ty),
          scorer(&qc, &coeffs, None, 8, 1e8)
        ),
        0
      );
      assert_eq!(q, [0; 64]);
    }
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
      8,
      lambda,
      || model(tx, ty),
      scorer(&qc, &coeffs, None, 8, lambda),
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
      let mut qc = QuantizationContext::default();
      qc.update(73, tx, true, depth, -2, 0);
      let scan = av1_scan_orders[tx as usize][ty as usize].scan;
      let coeffs: Vec<i32> =
        (0..scan.len()).map(|i| (i as i32 * 991 % 1307) - 653).collect();
      let initial: Vec<i32> = coeffs
        .iter()
        .enumerate()
        .map(|(pos, &c)| qc.nearest(c, qc.step_at(pos, matrix)))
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
          depth,
          lambda,
          || model(tx, ty),
          scorer(&qc, &coeffs, matrix, depth, lambda),
        );
        assert_eq!(eob, end(&q));
        assert!(q
          .iter()
          .zip(&initial)
          .all(|(&a, &b)| a == 0
            || a.signum() == b.signum() && a.abs() <= b.abs()));
        let cost = |q: &[i32]| {
          let mut rec = vec![MaybeUninit::new(0); q.len()];
          qc.dequantize_optimized(q, &mut rec, matrix, depth);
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
              // Compare relative-to-zero distortion, rounding in Q10.
              let reconstructed = i64::from(*r);
              (reconstructed
                * (reconstructed - 2 * i64::from(c))
                * weight
                * weight
                + 512)
                >> 10
            })
            .sum();
          sse as f64 / (1 << (2 * (3 - qc.log_tx_scale))) as f64
            + lambda * f64::from(rate.total_cost(q, end(q)))
              / (1 << COEFF_RATE_BITS) as f64
        };
        assert!(cost(&q) <= cost(&initial));
        assert!(cost(&q) <= cost(&baseline));
      }
    }
  }
}
