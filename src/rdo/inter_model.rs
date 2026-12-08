// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Staging of the transform search over inter mode candidates.
//!
//! A tile learns, per block size, a linear model of the residual coding
//! cost from the prediction error. Once the model is ready, each candidate
//! is scored by the estimate and only the best are transform searched.
//! Rates are in 1/8 bit and distortions in `ScaledDistortion` units.

use crate::partition::BlockSize;

// libaom: INTER_MODE_RD_DATA_OVERALL_SIZE
const OVERALL_SIZE: u32 = 6400;

// libaom: InterModeRdModel
#[derive(Clone, Copy, Debug, Default)]
struct Model {
  ready: bool,
  num: u32,
  dist_sum: f64,
  ld_sum: f64,
  sse_sum: f64,
  sse_sse_sum: f64,
  sse_ld_sum: f64,
  dist_mean: f64,
  ld_mean: f64,
  sse_mean: f64,
  sse_sse_mean: f64,
  sse_ld_mean: f64,
  a: f64,
  b: f64,
}

/// One model per block size; a tile starts with none ready.
#[derive(Clone, Debug, Default)]
pub struct InterModeRdModels([Model; BlockSize::BLOCK_SIZES_ALL]);

// libaom: inter_mode_data_block_idx
const fn modelled(bsize: BlockSize) -> bool {
  !matches!(
    bsize,
    BlockSize::BLOCK_4X4
      | BlockSize::BLOCK_4X8
      | BlockSize::BLOCK_8X4
      | BlockSize::BLOCK_4X16
      | BlockSize::BLOCK_16X4
  )
}

impl InterModeRdModels {
  /// Whether candidates of `bsize` are scored by the model.
  pub fn ready(&self, bsize: BlockSize) -> bool {
    self.0[bsize as usize].ready
  }

  // libaom: inter_mode_data_push
  pub fn push(&mut self, bsize: BlockSize, sse: u64, dist: u64, residue: u32) {
    if residue == 0 || sse == dist || !modelled(bsize) {
      return;
    }
    let md = &mut self.0[bsize as usize];
    if md.num < OVERALL_SIZE {
      let sse = sse as f64;
      let ld = (sse - dist as f64) / f64::from(residue);
      md.num += 1;
      md.dist_sum += dist as f64;
      md.ld_sum += ld;
      md.sse_sum += sse;
      md.sse_sse_sum += sse * sse;
      md.sse_ld_sum += sse * ld;
    }
  }

  // libaom: av1_inter_mode_data_fit
  pub fn fit(&mut self) {
    for md in self.0.iter_mut() {
      if (!md.ready && md.num < 200) || (md.ready && md.num < 64) {
        continue;
      }
      let num = f64::from(md.num);
      if !md.ready {
        md.dist_mean = md.dist_sum / num;
        md.ld_mean = md.ld_sum / num;
        md.sse_mean = md.sse_sum / num;
        md.sse_sse_mean = md.sse_sse_sum / num;
        md.sse_ld_mean = md.sse_ld_sum / num;
      } else {
        let blend = |mean: f64, sum: f64| (mean * 3. + sum / num) / 4.;
        md.dist_mean = blend(md.dist_mean, md.dist_sum);
        md.ld_mean = blend(md.ld_mean, md.ld_sum);
        md.sse_mean = blend(md.sse_mean, md.sse_sum);
        md.sse_sse_mean = blend(md.sse_sse_mean, md.sse_sse_sum);
        md.sse_ld_mean = blend(md.sse_ld_mean, md.sse_ld_sum);
      }
      let my = md.ld_mean;
      let mx = md.sse_mean;
      let dx = md.sse_sse_mean.sqrt();
      let dxy = md.sse_ld_mean;
      md.a = (dxy - mx * my) / (dx * dx - mx * mx);
      md.b = my - md.a * mx;
      md.ready = true;
      md.num = 0;
      md.dist_sum = 0.;
      md.ld_sum = 0.;
      md.sse_sum = 0.;
      md.sse_sse_sum = 0.;
      md.sse_ld_sum = 0.;
    }
  }

  /// Estimated residual rate and distortion of a prediction with error
  /// `sse`.
  // libaom: get_est_rate_dist
  pub fn estimate(
    &self, bsize: BlockSize, sse: u64, bit_depth: usize,
  ) -> (u32, u64) {
    const CAP: u32 = i32::MAX as u32 / 2;
    let md = &self.0[bsize as usize];
    debug_assert!(md.ready);
    let sse_f = sse as f64;
    if sse_f < md.dist_mean {
      return (0, sse);
    }
    let dist = md.dist_mean.round() as u64;
    let est_ld = md.a * sse_f + md.b;
    // libaom clamps |est_ld| < 1e-2 with rates in 1/512 bit and distortion
    // at 8 bits scaled by 16; the slope here is four times libaom's at
    // 8 bits and grows with the square of the sample range.
    let min_ld = 4e-2 * f64::from(1u32 << (2 * (bit_depth - 8)));
    let rate = if est_ld.abs() < min_ld {
      CAP
    } else {
      let rate = (sse_f - md.dist_mean) / est_ld;
      if rate < 0. {
        0
      } else {
        rate.round().min(f64::from(CAP)) as u32
      }
    };
    if rate == 0 {
      (0, sse)
    } else {
      (rate, dist)
    }
  }
}

/// Whether the transform search of a candidate with skip cost `skip_rd` is
/// worth running against the skip cost `best_skip_rd` of the best mode.
/// `var_sum` is the sum of squared deviations of the source luma block.
// libaom: check_txfm_eval, is_luma_only = 0
pub fn check_txfm_eval(
  best_skip_rd: f64, skip_rd: f64, level: usize, qindex: u8, var_sum: u64,
) -> bool {
  const SCALE: [u64; 6] = [u64::MAX, 4, 3, 2, 2, 1];
  const LEVEL_TO_QINDEX: [u8; 6] = [0, 0, 0, 80, 100, 140];
  if level == 0 || best_skip_rd == f64::MAX {
    return true;
  }
  let mut aggr: u64 = 4;
  if level <= 2 {
    let slope = (255 - u64::from(qindex)) * 2;
    aggr = 4 * ((slope + 128) >> 8).max(1);
  }
  // libaom compares RDCOST, distortion scaled by 2^11, against the
  // per-pixel variance scaled by 2^7: the block's squared deviations / 16.
  if best_skip_rd > var_sum as f64 / 16. && qindex >= LEVEL_TO_QINDEX[level] {
    aggr *= SCALE[level];
  } else if level <= 1 {
    aggr = (aggr >> 2) * 6;
  }
  let thresh = best_skip_rd * (aggr * 16) as f64 / 64.;
  skip_rd <= thresh
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn inter_model_ready_after_fit() {
    let mut models = InterModeRdModels::default();
    let bsize = BlockSize::BLOCK_16X16;
    for i in 0..199u64 {
      models.push(bsize, 1000 + 10 * i, 200 + i, 100 + i as u32);
    }
    models.fit();
    assert!(!models.ready(bsize));
    models.push(bsize, 5000, 900, 400);
    models.fit();
    assert!(models.ready(bsize));
    // A prediction better than the mean residual distortion codes nothing.
    assert_eq!(models.estimate(bsize, 10, 8), (0, 10));
    let (rate, dist) = models.estimate(bsize, 3000, 8);
    assert!(rate > 0 && dist < 3000);
  }

  #[test]
  fn inter_model_skips_small_blocks() {
    let mut models = InterModeRdModels::default();
    for _ in 0..300 {
      models.push(BlockSize::BLOCK_4X16, 1000, 100, 50);
    }
    models.fit();
    assert!(!models.ready(BlockSize::BLOCK_4X16));
  }

  #[test]
  fn txfm_gate_thresholds() {
    // Level 0 never gates.
    assert!(check_txfm_eval(1., 1e9, 0, 100, 0));
    // No best mode yet.
    assert!(check_txfm_eval(f64::MAX, 1e9, 1, 100, 0));
    // Poor prediction at q 100: four times the best skip cost.
    assert!(check_txfm_eval(1000., 4000., 1, 100, 0));
    assert!(!check_txfm_eval(1000., 4001., 1, 100, 0));
    // Good prediction: one and a half times.
    assert!(check_txfm_eval(1000., 1500., 1, 100, 1 << 20));
    assert!(!check_txfm_eval(1000., 1501., 1, 100, 1 << 20));
    // Poor prediction at q 0: the slope rounds to 2, eight times.
    assert!(check_txfm_eval(1000., 8000., 1, 0, 0));
    assert!(!check_txfm_eval(1000., 8001., 1, 0, 0));
    // Good prediction at q 0: (8 >> 2) * 6, three times.
    assert!(check_txfm_eval(1000., 3000., 1, 0, 1 << 20));
    assert!(!check_txfm_eval(1000., 3001., 1, 0, 1 << 20));
  }

  /// Two samples, slopes 10 and 20 at errors 1100 and 2100, fit the line
  /// ld = 0.01 * sse - 1 with a mean distortion of 100.
  fn two_point_model() -> InterModeRdModels {
    let mut models = InterModeRdModels::default();
    let bsize = BlockSize::BLOCK_16X16;
    for _ in 0..100 {
      models.push(bsize, 1100, 100, 100);
      models.push(bsize, 2100, 100, 100);
    }
    models.fit();
    models
  }

  #[test]
  fn inter_model_estimate_follows_fit() {
    let bsize = BlockSize::BLOCK_16X16;
    let models = two_point_model();
    assert!(models.ready(bsize));
    // ld = 30, rate = (3100 - 100) / 30.
    assert_eq!(models.estimate(bsize, 3100, 8), (100, 100));
    assert_eq!(models.estimate(bsize, 3100, 10), (100, 100));
    // ld = 0.5: above the 8-bit clamp, below the 10-bit one.
    assert_eq!(models.estimate(bsize, 150, 8), (100, 100));
    assert_eq!(models.estimate(bsize, 150, 10), (i32::MAX as u32 / 2, 100));
    // Below the mean distortion nothing is coded.
    assert_eq!(models.estimate(bsize, 99, 8), (0, 99));
  }

  #[test]
  fn inter_model_refit_blends_three_to_one() {
    let bsize = BlockSize::BLOCK_16X16;
    let mut models = two_point_model();
    // Ignored: no residual rate, or nothing gained by coding.
    models.push(bsize, 5000, 300, 0);
    models.push(bsize, 5000, 5000, 100);
    for _ in 0..63 {
      models.push(bsize, 3100, 300, 100);
    }
    models.fit();
    // 63 samples do not refit a ready model.
    assert_eq!(models.estimate(bsize, 120, 8).1, 100);
    models.push(bsize, 3100, 300, 100);
    models.fit();
    // The mean distortion becomes (3 * 100 + 300) / 4.
    assert_eq!(models.estimate(bsize, 149, 8), (0, 149));
    assert_eq!(models.estimate(bsize, 3100, 8).1, 150);
  }
}
