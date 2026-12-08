// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! The sequence quantizer: the one encoder-wide quantizer that
//! sequence-level controls key on, in place of each frame's own.
//!
//! In bitrate mode `quantizer` is the rate control's ceiling, not a quality
//! setting, so the sequence quantizer is chosen from the target bitrate.

use crate::api::EncoderConfig;

/// The SAH 0..63 qp for a target bitrate in bits per second, from the target
/// bits per luma sample and frame, scaled by 60.
// SAH: set_param_based_on_input, initial qp for VBR
fn bitrate_qp(
  bitrate: i32, width: usize, height: usize, frame_rate: f64,
) -> u8 {
  const TBR_BANDS: [u64; 5] = [1, 2, 4, 6, 8];
  const BAND_QP: [u8; 6] = [55, 50, 45, 40, 35, 30];
  let src_samples = (width * height) as u64;
  let target_bit_rate =
    (bitrate as f64 * 60.0 / (frame_rate * src_samples as f64)) as u64;
  let band = TBR_BANDS.iter().take_while(|&&th| target_bit_rate >= th).count();
  BAND_QP[band]
}

/// The sequence quantizer, on the `quantizer` scale (0-255): the configured
/// quantizer in constant-quantizer mode, and in bitrate mode the quantizer
/// index of the qp chosen from the target bitrate, whatever the configured
/// ceiling.
// SAH: set_param_based_on_input replaces static_config.qp in VBR; the
//  sequence controls read static_config.qp.
pub(crate) fn sequence_quantizer(config: &EncoderConfig) -> usize {
  if config.bitrate > 0 {
    // SAH: quantizer_to_qindex is 4 * qp at every qp the bands choose.
    4 * bitrate_qp(
      config.bitrate,
      config.width,
      config.height,
      config.frame_rate(),
    ) as usize
  } else {
    config.quantizer
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::api::Rational;

  // 1920x1080 at 30 fps: 2073600 samples, so the scaled target is
  // bitrate * 60 / (30 * 2073600) = bitrate / 1036800.
  const STEP: i32 = 1_036_800;

  #[test]
  fn bands_and_edges() {
    let qp = |bitrate| bitrate_qp(bitrate, 1920, 1080, 30.0);
    // Target 0
    assert_eq!(qp(1), 55);
    assert_eq!(qp(500_000), 55);
    assert_eq!(qp(STEP - 1), 55);
    // Target 1
    assert_eq!(qp(STEP), 50);
    assert_eq!(qp(2 * STEP - 1), 50);
    // Targets 2 and 3
    assert_eq!(qp(2 * STEP), 45);
    assert_eq!(qp(3 * STEP), 45);
    assert_eq!(qp(4 * STEP - 1), 45);
    // Targets 4 and 5
    assert_eq!(qp(4 * STEP), 40);
    assert_eq!(qp(6 * STEP - 1), 40);
    // Targets 6 and 7
    assert_eq!(qp(6 * STEP), 35);
    assert_eq!(qp(8 * STEP - 1), 35);
    // Target 8 and above
    assert_eq!(qp(8 * STEP), 30);
    assert_eq!(qp(100_000_000), 30);
  }

  #[test]
  fn bitrate_mode_ignores_the_ceiling() {
    // 960x540 at 24000/1001 fps and 400 kbps:
    // 400000 * 60 / (23.976 * 518400) = 1.93, band 1, qp 50.
    let config = EncoderConfig {
      width: 960,
      height: 540,
      time_base: Rational { num: 1001, den: 24000 },
      bitrate: 400_000,
      quantizer: 255,
      ..Default::default()
    };
    assert_eq!(sequence_quantizer(&config), 200);
    let config = EncoderConfig { quantizer: 120, ..config };
    assert_eq!(sequence_quantizer(&config), 200);
  }

  #[test]
  fn constant_quantizer_is_unchanged() {
    for quantizer in [0, 1, 63, 140, 141, 254, 255] {
      let config = EncoderConfig { quantizer, ..Default::default() };
      assert_eq!(config.bitrate, 0);
      assert_eq!(sequence_quantizer(&config), quantizer);
    }
  }
}
