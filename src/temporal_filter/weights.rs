// Copyright (c) 2019 Netflix, Inc.
// Copyright (c) 2019 Intel Corporation
// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Also subject to the Alliance for Open Media Patent License 1.0.
// https://www.aomedia.org/license/ and https://www.aomedia.org/license/patent-license/

use crate::frame::{Frame, Plane};
use crate::mc::MotionVector;
use crate::quantize::ac_q;
use crate::util::{CastFromPrimitive, Pixel};

// SAH: svt_aom_noise_log1p_fp16. Only nonnegative estimates and the failure sentinel occur.
const LOG: [i32; 193] = [
  0, 2016, 3973, 5872, 7719, 9514, 11262, 12964, 14623, 16242, 17821, 19363,
  20870, 22342, 23783, 25192, 26572, 27923, 29247, 30545, 31818, 33066, 34291,
  35494, 36674, 37834, 38974, 40095, 41196, 42279, 43345, 44394, 45426, 46442,
  47442, 48428, 49399, 50355, 51298, 52228, 53145, 54049, 54940, 55820, 56688,
  57545, 58390, 59225, 60050, 60864, 61668, 62462, 63247, 64023, 64789, 65547,
  66296, 67036, 67769, 68493, 69209, 69917, 70618, 71312, 71998, 72677, 73349,
  74015, 74673, 75326, 75971, 76611, 77244, 77871, 78492, 79108, 79717, 80321,
  80920, 81513, 82101, 82683, 83261, 83833, 84400, 84963, 85521, 86074, 86622,
  87166, 87705, 88240, 88771, 89297, 89820, 90338, 90852, 91362, 91868, 92370,
  92868, 93363, 93854, 94341, 94825, 95305, 95782, 96255, 96725, 97191, 97654,
  98114, 98571, 99024, 99475, 99922, 100366, 100808, 101246, 101681, 102114,
  102544, 102971, 103395, 103816, 104235, 104651, 105065, 105476, 105884,
  106290, 106693, 107094, 107492, 107888, 108282, 108673, 109062, 109449,
  109833, 110215, 110595, 110973, 111348, 111722, 112093, 112462, 112830,
  113195, 113558, 113919, 114278, 114635, 114990, 115344, 115695, 116044,
  116392, 116738, 117082, 117424, 117765, 118103, 118440, 118776, 119109,
  119441, 119771, 120100, 120426, 120752, 121075, 121397, 121718, 122037,
  122354, 122670, 122984, 123297, 123608, 123918, 124227, 124534, 124839,
  125143, 125446, 125747, 126047, 126346, 126643, 126939, 127233, 127527,
];

// SAH: svt_av1_apply_temporal_filter_planewise_medium_partial_c.
const EXP: [u32; 113] = [
  65536, 61565, 57835, 54331, 51039, 47947, 45042, 42313, 39749, 37341, 35078,
  32953, 30957, 29081, 27319, 25664, 24109, 22648, 21276, 19987, 18776, 17638,
  16570, 15566, 14623, 13737, 12904, 12122, 11388, 10698, 10050, 9441, 8869,
  8331, 7827, 7352, 6907, 6488, 6095, 5726, 5379, 5053, 4747, 4459, 4189,
  3935, 3697, 3473, 3262, 3065, 2879, 2704, 2541, 2387, 2242, 2106, 1979,
  1859, 1746, 1640, 1541, 1447, 1360, 1277, 1200, 1127, 1059, 995, 934, 878,
  824, 774, 728, 683, 642, 603, 566, 532, 500, 470, 441, 414, 389, 366, 343,
  323, 303, 285, 267, 251, 236, 222, 208, 195, 184, 172, 162, 152, 143, 134,
  126, 118, 111, 104, 98, 92, 86, 81, 76, 72, 67, 63, 59,
];

fn noise_log(noise: i32) -> i32 {
  if noise < 0 {
    i32::MIN
  } else if noise < 6 << 16 {
    let index = (noise >> 11) as usize;
    LOG[index] + ((noise & 2047) * (LOG[index + 1] - LOG[index]) >> 11)
  } else {
    ((1860 * (noise >> 8)) >> 8) + 116456
  }
}

// SAH: svt_estimate_noise_fp16_c, svt_estimate_noise_highbd_fp16_c.
fn estimate_noise<T: Pixel>(
  plane: &Plane<T>, size: (usize, usize), padded: (usize, usize), depth: usize,
) -> i32 {
  let stride = plane.cfg.stride;
  let samples = plane.data_origin();
  let mut sum = 0i64;
  let mut count = 0i64;
  let shift = depth - 8;
  let rounded = |v: i32| (v.abs() + ((1 << shift) >> 1)) >> shift;
  for y in 1..padded.1.saturating_sub(1) {
    let rows = [y - 1, y, y + 1].map(|r| r.min(size.1 - 1) * stride);
    for x in 1..padded.0.saturating_sub(1) {
      let cols = [x - 1, x, x + 1].map(|c| c.min(size.0 - 1));
      let [[a, b, c], [d, e, f], [g, h, j]] =
        rows.map(|r| cols.map(|c| i32::cast_from(samples[r + c])));
      let gx = (a - c) + (g - j) + 2 * (d - f);
      let gy = (a - g) + (c - j) + 2 * (b - h);
      if rounded(gx.abs() + gy.abs()) < 50 {
        sum += i64::from(rounded(4 * e - 2 * (d + f + b + h) + a + c + g + j));
        count += 1;
      }
    }
  }
  if count < 16 {
    -65536
  } else {
    (sum * 82137 / (6 * count)) as i32
  }
}

// SAH: derive_tf_window_params. Re-estimate each enabled plane at level one.
pub(super) fn noise_levels<T: Pixel>(
  frame: &Frame<T>, width: usize, height: usize, bit_depth: usize,
) -> [i32; 3] {
  std::array::from_fn(|p| {
    let plane = &frame.planes[p];
    if plane.cfg.width == 0 {
      return i32::MIN;
    }
    noise_log(estimate_noise(
      plane,
      (
        width.div_ceil(1 << plane.cfg.xdec),
        height.div_ceil(1 << plane.cfg.ydec),
      ),
      (
        width.next_multiple_of(8) >> plane.cfg.xdec,
        height.next_multiple_of(8) >> plane.cfg.ydec,
      ),
      bit_depth,
    ))
  })
}

// SAH: compute_b64_variance, compute_picture_spatial_statistics.
// BLOCK_MEAN_PREC_SUB samples every other row of the eight-bit luma plane.
pub(super) fn average_variance<T: Pixel>(
  frame: &Frame<T>, width: usize, height: usize, bit_depth: usize,
) -> u32 {
  let plane = &frame.planes[0];
  let mut total = 0u64;
  let mut count = 0;
  for by in (0..height).step_by(64) {
    for bx in (0..width).step_by(64) {
      let mut sums = [0u64; 4];
      let mut squares = 0u64;
      for y in (0..64).step_by(2) {
        let offset = (by + y).min(height - 1) * plane.cfg.stride;
        for x in 0..64 {
          let v = u64::from(u32::cast_from(
            plane.data_origin()[offset + (bx + x).min(width - 1)],
          )) >> (bit_depth - 8);
          sums[(y / 32) * 2 + x / 32] += v;
          squares += v * v;
        }
      }
      // Two preceding 2x2 reductions preserve full precision; truncate the 32x32 means before the last reduction.
      let mean_fp8 = sums.iter().map(|v| v >> 1).sum::<u64>() >> 2;
      total += ((squares << 5) - mean_fp8 * mean_fp8) >> 16;
      count += 1;
    }
  }
  total.checked_div(count).unwrap_or(0) as u32
}

// SAH: filt_unfilt_dist. The stored eight-bit luma SSE is averaged per 64x64 block.
pub(super) fn key_difference<T: Pixel>(
  original: &Frame<T>, filtered: &Frame<T>, width: usize, height: usize,
  bit_depth: usize,
) -> u32 {
  let a = &original.planes[0];
  let b = &filtered.planes[0];
  let mut sse = 0u32;
  for y in 0..height.next_multiple_of(8) {
    for x in 0..width.next_multiple_of(8) {
      let x = x.min(width - 1);
      let y = y.min(height - 1);
      let before = u32::cast_from(a.data_origin()[y * a.cfg.stride + x])
        >> (bit_depth - 8);
      let after = u32::cast_from(b.data_origin()[y * b.cfg.stride + x])
        >> (bit_depth - 8);
      sse = sse.wrapping_add(before.abs_diff(after).pow(2));
    }
  }
  sse
    .checked_div((width.div_ceil(64) * height.div_ceil(64)) as u32)
    .unwrap_or(0)
}

// SAH: str_to_crf, svt_av1_rc_calc_qindex_crf_cqp and produce_temporally_filtered_pic.
// TF uses the integer QP's table entry, omitting the fractional configured offset.
pub(super) fn configured_tf_qindex(qindex: u8) -> u8 {
  match qindex {
    0..=247 => qindex & !3,
    249..=252 => 249,
    // 255 is the last integer QP. Native 248, 253 and 254 have no exact SAH setting.
    _ => qindex,
  }
}

// SAH: svt_av1_convert_qindex_to_q_fp8, svt_av1_compute_qdelta_fp, produce_temporally_filtered_pic.
// SAH: percents, the first row for six or more layers.
fn filter_qindex(
  base: u8, bit_depth: usize, offset_index: usize, levels: u64,
) -> u32 {
  let qval = |i| {
    u32::from(ac_q(i, 0, bit_depth).get())
      << match bit_depth {
        8 => 6,
        10 => 4,
        _ => 3,
      }
  };
  let percents =
    if levels <= 4 { [76, 60, 30, 15, 8, 4] } else { [75, 70, 60, 20, 15, 0] };
  let percent = percents[offset_index.min(5)];
  let q = qval(base);
  let target = q - q * percent / 100;
  let index = |value| (0..255).find(|&i| qval(i) >= value).unwrap_or(254);
  u32::from(base) + u32::from(index(target)) - u32::from(index(q))
}

// SAH: svt_aom_tf_n_decay_fp10, svt_av1_calculate_decay_factor, produce_temporally_filtered_pic.
pub(super) fn decay(
  noise: [i32; 3], key_diff: u32, variance: u32, visual: bool, key: bool,
  level: usize, levels: u64, base: u8, bit_depth: usize,
) -> [u32; 3] {
  let q =
    filter_qindex(base, bit_depth, if key { 0 } else { level + 1 }, levels);
  let q_decay = if q >= 128 { q * q >> 5 } else { (q << 2).max(1) };
  let ratio =
    key_diff.wrapping_mul(100).checked_div(noise[0] as u32).unwrap_or(0);
  let controls = if visual && noise[0] >= 15000 && variance < 1000 {
    [1, 1, 1]
  } else {
    [3 + i64::from(!key && ratio > 150), 6, 6]
  };
  std::array::from_fn(|p| {
    let n = controls[p] * (45875 + i64::from(noise[p].max(0))) / 64;
    // Reference defaults enable_tf=1, tf_strength=1 and kf_tf_strength=1.
    ((n * n * i64::from(q_decay)) >> 13) as u32
  })
}

// SAH: sqrt_fast.
fn sqrt_fast(x: u32) -> u32 {
  const ROOT: [u32; 16] = [
    0, 65536, 92681, 113511, 131072, 146542, 160529, 173391, 185363, 196608,
    207243, 217358, 227023, 236293, 245213, 253819,
  ];
  if x > 15 {
    let half_log = x.ilog2() >> 1;
    ROOT[(x >> (2 * half_log - 2)) as usize] >> (17 - half_log)
  } else {
    ROOT[x as usize] >> 16
  }
}

// SAH: svt_av1_apply_temporal_filter_planewise_medium_partial_c and its highbd counterpart.
pub(super) fn weight(
  window: u32, luma_window: Option<u32>, err: u64, mv: MotionVector,
  split: bool, highbd: bool, decay: u32, motion_threshold: u32,
) -> u32 {
  let window = luma_window.map_or(window, |y| (5 * window + y) / 6);
  let shift = 4 * u32::from(highbd) + 2 * u32::from(!split);
  let combined = (5 * u64::from(window) + (err >> shift)) / 6;
  let row = i32::from(mv.row);
  let col = i32::from(mv.col);
  let distance = sqrt_fast(((row * row + col * col) as u32) << 8);
  let threshold = ((motion_threshold << 16) / 10).max(1 << 16);
  let factor = ((distance << 12) / (threshold >> 8)).max(256);
  let avg_error = (combined >> 3) * u64::from(factor >> 3);
  let denom = ((decay << u32::from(!split)) >> 10).max(1);
  let index = (avg_error / u64::from(denom)).min(112) as usize;
  EXP[index] * 1000 >> 16
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::color::ChromaSampling;
  use crate::frame::FrameAlloc;

  #[test]
  fn temporal_filter_noise_sobel_and_laplacian() {
    let mut frame = Frame::<u16>::new(32, 32, ChromaSampling::Cs400);
    let plane = &mut frame.planes[0];
    let stride = plane.cfg.stride;
    for (depth, noise, log) in
      [(8, 134902, 73261), (10, 143298, 75951), (12, 136758, 73866)]
    {
      for y in 0..32 {
        for x in 0..32 {
          let (xx, yy) = (x as u16, y as u16);
          plane.data_origin_mut()[y * stride + x] =
            ((80 + (3 * xx + 5 * yy + 2 * xx * yy) % 7) << (depth - 8))
              + ((xx + 3 * yy) & ((1 << (depth - 8)) - 1));
        }
      }
      assert_eq!(estimate_noise(plane, (32, 32), (32, 32), depth), noise);
      assert_eq!(noise_log(noise), log);
    }
    // A checkerboard of 100/101 has zero Sobel gradients and absolute Laplacian 8 everywhere.
    for y in 0..8 {
      for x in 0..8 {
        plane.data_origin_mut()[y * stride + x] = 100 + ((x + y) % 2) as u16;
      }
    }
    assert_eq!(estimate_noise(plane, (8, 8), (8, 8), 8), 8 * 82137 / 6);
    assert_eq!(noise_log(estimate_noise(plane, (5, 5), (5, 5), 8)), i32::MIN);
  }

  #[test]
  fn temporal_filter_key_stats_partial_blocks() {
    let (w, h) = (65, 63);
    let mut a = Frame::<u16>::new(w, h, ChromaSampling::Cs400);
    let mut b = a.clone();
    let stride = a.planes[0].cfg.stride;
    for y in 0..h {
      for x in 0..w {
        let v = u16::from(x >= 32) * 200 * 4;
        a.planes[0].data_origin_mut()[y * stride + x] = v;
        b.planes[0].data_origin_mut()[y * stride + x] =
          v + u16::from(x == 64) * 8 + 3;
      }
    }
    // The first block has half 0s and half 200s. The second is constant.
    assert_eq!(average_variance(&a, w, h, 10), 5000);
    // Eight aligned edge columns differ by two in the eight-bit luma plane.
    assert_eq!(key_difference(&a, &b, w, h, 10), 8 * 64 * 4 / 2);
  }

  #[test]
  fn temporal_filter_reference_decay() {
    let noise = [73261, 0, i32::MIN];
    for depth in [8, 10, 12] {
      for (level, key) in [(0, true), (0, false), (1, false)] {
        let offset = if key { 0 } else { level + 1 };
        let index =
          if key && depth == 8 { 110 } else { [111, 142, 173][offset] };
        assert_eq!(filter_qindex(192, depth, offset, 2), index);
        let expected = match (key, level, depth) {
          (true, _, 8) => [186018, 27535, 27535],
          (true, _, _) => [187709, 27785, 27785],
          (false, 0, _) => [2397957, 1421960, 1421960],
          _ => [6328018, 2110369, 2110369],
        };
        let diff = if level == 1 { 200_000 } else { 0 };
        let variance = if key { 999 } else { 1000 };
        assert_eq!(
          decay(noise, diff, variance, true, key, level, 2, 192, depth),
          expected
        );
      }
    }
  }

  #[test]
  fn temporal_filter_six_layer_strength() {
    for depth in [8, 10, 12] {
      // The last offset of the six-layer row leaves the quantizer as is.
      assert_eq!(filter_qindex(192, depth, 5, 5), 192);
      // 75, 70 and 60 percent below the quantizer instead of 76, 60 and 30.
      assert!(
        filter_qindex(192, depth, 0, 5) >= filter_qindex(192, depth, 0, 4)
      );
      for offset in [1, 2] {
        assert!(
          filter_qindex(192, depth, offset, 5)
            < filter_qindex(192, depth, offset, 4)
        );
      }
      assert_eq!(
        filter_qindex(192, depth, 1, 4),
        filter_qindex(192, depth, 1, 2)
      );
    }
  }

  #[test]
  fn temporal_filter_configured_qindex_covers_native_range() {
    for qp in 0..=63u8 {
      let anchor = match qp {
        62 => 249,
        63 => 255,
        _ => qp * 4,
      };
      for fraction in 0..=3 {
        if let Some(q) = anchor.checked_add(fraction) {
          assert_eq!(configured_tf_qindex(q), anchor);
        }
      }
    }
    for native_only in [248, 253, 254] {
      assert_eq!(configured_tf_qindex(native_only), native_only);
    }
    // Frame Qs observed in the reference CLI at CRF 27.5 on the 8-bit moving fixture.
    assert_eq!(
      [0, 1, 2].map(|i| filter_qindex(configured_tf_qindex(110), 8, i, 2)),
      [24, 45, 83]
    );
  }

  #[test]
  fn temporal_filter_equal_and_poor_matches() {
    let zero = MotionVector::default();
    assert_eq!(weight(0, None, 0, zero, true, false, 65536, 64), 1000);
    assert_eq!(
      weight(255 * 255 * 256, None, 0, zero, true, false, 65536, 64),
      0
    );
    // A one-level bias gives window=block error=256. With unit decay the scaled
    // error index is 16, and floor(exp(-1) * 1000) is 367.
    assert_eq!(weight(256, None, 256, zero, true, false, 65536, 64), 367);
  }
}
