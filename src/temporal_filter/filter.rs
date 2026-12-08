// Copyright (c) 2019 Netflix, Inc.
// Copyright (c) 2019 Intel Corporation
// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// Also subject to the Alliance for Open Media Patent License 1.0.
// https://www.aomedia.org/license/ and https://www.aomedia.org/license/patent-license/

use super::motion::{self, Prediction, Source};
use super::weights;
use crate::encoder::{FrameInvariants, Tune};
use crate::frame::{Frame, FramePad};
use crate::util::{CastFromPrimitive, Pixel};
use rayon::iter::*;

struct Block<T: Pixel> {
  x: usize,
  y: usize,
  centre: [Vec<T>; 3],
  accum: [Vec<u32>; 3],
  // Every pixel in a 16x16 luma quadrant has the same weight.
  count: [[u32; 16]; 3],
}

impl<T: Pixel> Block<T> {
  fn new(
    frame: &Frame<T>, width: usize, height: usize, x: usize, y: usize,
    planes: usize,
  ) -> Self {
    let centre: [Vec<T>; 3] = std::array::from_fn(|p| {
      if p >= planes {
        return Vec::new();
      }
      let plane = &frame.planes[p];
      let (xs, ys) = (plane.cfg.xdec, plane.cfg.ydec);
      let (w, h) = (width.div_ceil(1 << xs), height.div_ceil(1 << ys));
      let (bw, bh) = (64 >> xs, 64 >> ys);
      let mut block = Vec::with_capacity(bw * bh);
      for j in 0..bh {
        let offset = ((y >> ys) + j).min(h - 1) * plane.cfg.stride;
        for i in 0..bw {
          block.push(plane.data_origin()[offset + ((x >> xs) + i).min(w - 1)]);
        }
      }
      block
    });
    // SAH: svt_aom_apply_filtering_central_c, svt_aom_apply_filtering_central_highbd_c.
    let accum = std::array::from_fn(|p| {
      centre[p].iter().map(|&v| u32::cast_from(v) * 1000).collect()
    });
    Self { x, y, centre, accum, count: [[1000; 16]; 3] }
  }

  fn accumulate(
    &mut self, frame: &Frame<T>, prediction: &Prediction<T>, decay: [u32; 3],
    bit_depth: usize, motion_threshold: u32, planes: usize,
  ) {
    // SAH: apply_filtering_block_plane_wise. Evaluate luma first for the chroma error blend.
    let mut luma_error = [0; 16];
    for (p, &plane_decay) in decay.iter().enumerate().take(planes) {
      let (xs, ys) = (frame.planes[p].cfg.xdec, frame.planes[p].cfg.ydec);
      let (w, h, stride) = (16 >> xs, 16 >> ys, 64 >> xs);
      for (quadrant, luma) in luma_error.iter_mut().enumerate() {
        let (qx, qy) = (quadrant % 4, quadrant / 4);
        let (b, s) = ((qy / 2) * 2 + qx / 2, (qy % 2) * 2 + qx % 2);
        let split = prediction.split32[b];
        let (mv, err) = if split {
          (prediction.mv16[b][s], prediction.error16[b][s])
        } else {
          (prediction.mv32[b], prediction.error32[b])
        };
        let start = qy * h * stride + qx * w;
        let mut sse = 0u32;
        for y in 0..h {
          let i = start + y * stride;
          for (&src, &pred) in self.centre[p][i..i + w]
            .iter()
            .zip(&prediction.planes[p][i..i + w])
          {
            sse += u32::cast_from(src).abs_diff(u32::cast_from(pred)).pow(2);
          }
        }
        // SAH: calculate_squared_errors_sum_highbd and both medium partial kernels.
        let sum = sse >> (2 * (bit_depth - 8));
        let window = (((sum << 4) / w as u32) << 4) / h as u32;
        let weight = weights::weight(
          window,
          (p != 0).then_some(*luma),
          err,
          mv,
          split,
          bit_depth > 8,
          plane_decay,
          motion_threshold,
        );
        if p == 0 {
          *luma = window;
        }
        self.count[p][quadrant] += weight;
        for y in 0..h {
          let i = start + y * stride;
          for (acc, &pred) in self.accum[p][i..i + w]
            .iter_mut()
            .zip(&prediction.planes[p][i..i + w])
          {
            *acc += weight * u32::cast_from(pred);
          }
        }
      }
    }
  }

  fn write(
    self, output: &mut Frame<T>, width: usize, height: usize, planes: usize,
  ) {
    // SAH: svt_aom_get_final_filtered_pixels_c. Only visible samples are copied into the output.
    for (p, plane) in output.planes.iter_mut().enumerate().take(planes) {
      let (xs, ys) = (plane.cfg.xdec, plane.cfg.ydec);
      let (x0, y0) = (self.x >> xs, self.y >> ys);
      let (w, h) = (64 >> xs, 64 >> ys);
      let (cw, ch) = (
        w.min(width.div_ceil(1 << xs) - x0),
        h.min(height.div_ceil(1 << ys) - y0),
      );
      let stride = plane.cfg.stride;
      let dst = plane.data_origin_mut();
      for y in 0..ch {
        for x in 0..cw {
          let n = self.count[p][(y / (h / 4)) * 4 + x / (w / 4)];
          dst[(y0 + y) * stride + x0 + x] =
            T::cast_from((self.accum[p][y * w + x] + (n >> 1)) / n);
        }
      }
    }
  }
}

pub(super) fn filter_frame<T: Pixel>(
  fi: &FrameInvariants<T>, centre: &Frame<T>,
  neighbours: &[(usize, &Frame<T>)], noise: [i32; 3], key_diff: u32,
  avg_variance: u32, levels: u64,
) -> Frame<T> {
  let (width, height, depth) = (fi.width, fi.height, fi.sequence.bit_depth);
  let mut output = centre.clone();
  if neighbours.is_empty() {
    return output;
  }
  let planes =
    if fi.sequence.chroma_sampling == crate::prelude::ChromaSampling::Cs400 {
      1
    } else {
      3
    };
  let source = Source::new(centre, width, height, depth, fi.cpu_feature_level);
  let decay = weights::decay(
    noise,
    key_diff,
    avg_variance,
    fi.config.tune == Tune::Psychovisual,
    fi.intra_only,
    fi.pyramid_level as usize,
    levels,
    weights::configured_tf_qindex(fi.config.quantizer as u8),
    depth,
  );
  // SAH: svt_av1_init_temporal_filtering.
  let min_dim = width.min(height).next_multiple_of(8);
  let motion_threshold = min_dim.saturating_sub(150).clamp(64, 450) as u32;
  // SAH: produce_temporally_filtered_pic. Keep one neighbour's search pyramid live at a time.
  let mut blocks =
    Vec::with_capacity(width.div_ceil(64) * height.div_ceil(64));
  for y in (0..height).step_by(64) {
    for x in (0..width).step_by(64) {
      blocks.push(Block::new(centre, width, height, x, y, planes));
    }
  }
  for &(distance, frame) in neighbours {
    let reference =
      Source::new(frame, width, height, depth, fi.cpu_feature_level);
    blocks.par_iter_mut().for_each(|block| {
      let prediction = motion::predict(
        &source,
        &reference,
        block.x,
        block.y,
        distance,
        planes > 1,
      );
      block.accumulate(
        centre,
        &prediction,
        decay,
        depth,
        motion_threshold,
        planes,
      );
    });
  }
  for block in blocks {
    block.write(&mut output, width, height, planes);
  }
  output.pad(width, height, planes);
  output
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::color::ChromaSampling;
  use crate::frame::FrameAlloc;
  use crate::mc::MotionVector;

  // SAH: TemporalFilterTestPlanewiseMedium::RunTest. Expected quadrant
  // weights come from the scalar reference on the same two fixed predictors.
  fn check_c_weights<T: Pixel>(depth: usize, expected: [[u32; 8]; 2]) {
    let mut frame = Frame::<T>::new(64, 64, ChromaSampling::Cs420);
    let pred = std::array::from_fn(|p| {
      let plane = &mut frame.planes[p];
      let (width, stride) = (64 >> plane.cfg.xdec, plane.cfg.stride);
      let mut pixels = Vec::new();
      for y in 0..width {
        for x in 0..width {
          let (xx, yy) = ((x % 32) as u32, (y % 32) as u32);
          let mask = (1 << (depth - 8)) - 1;
          let s = (80 + (3 * xx + 5 * yy + 2 * xx * yy) % 7) << (depth - 8);
          let r = (80 + (2 * xx + 7 * yy + 3 * xx * yy) % 7) << (depth - 8);
          plane.data_origin_mut()[y * stride + x] =
            T::cast_from(s + ((xx + 3 * yy) & mask));
          pixels.push(T::cast_from(r + ((3 * xx + yy) & mask)));
        }
      }
      pixels
    });
    let mut predictor = Prediction {
      planes: pred,
      error64: 0,
      split32: [false; 4],
      mv32: [MotionVector { col: 4, row: -7 }; 4],
      error32: [2048; 4],
      mv16: [std::array::from_fn(|i| MotionVector {
        col: 2 + 3 * i as i16,
        row: -3 * (i as i16),
      }); 4],
      error16: [[200, 667, 1134, 1601]; 4],
    };
    for (split, expected) in expected.into_iter().enumerate() {
      predictor.split32.fill(split != 0);
      let mut block = Block::new(&frame, 64, 64, 0, 0, 3);
      block.accumulate(&frame, &predictor, [312856; 3], depth, 64, 3);
      for p in 0..3 {
        for (i, q) in [0, 1, 4, 5].into_iter().enumerate() {
          assert_eq!(
            block.count[p][q] - 1000,
            expected[usize::from(p != 0) * 4 + i]
          );
        }
      }
    }
  }

  #[test]
  fn temporal_filter_static_sources_and_independent_noise() {
    use crate::prelude::{EncoderConfig, Sequence};
    use std::sync::Arc;
    let (w, h) = (69, 65);
    let config = EncoderConfig {
      width: w,
      height: h,
      chroma_sampling: ChromaSampling::Cs400,
      quantizer: 192,
      ..EncoderConfig::with_speed_preset(2)
    };
    let seq = Arc::new(Sequence::new(&config));
    let fi =
      FrameInvariants::new_key_frame(Arc::new(config), seq, 0, Box::new([]));
    let make_frame = |mut seed: u32, noisy: bool| {
      let mut f = Frame::<u8>::new(w, h, ChromaSampling::Cs400);
      let plane = &mut f.planes[0];
      let stride = plane.cfg.stride;
      for y in 0..h {
        for x in 0..w {
          seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
          let clean = 78 + (x / 10 + y / 9) as i32 * 4;
          let noise = if noisy { ((seed >> 16) % 9) as i32 - 4 } else { 0 };
          plane.data_origin_mut()[y * stride + x] = (clean + noise) as u8;
        }
      }
      f
    };
    let clean = make_frame(0, false);
    let noise = weights::noise_levels(&clean, w, h, 8);
    let restored = filter_frame(
      &fi,
      &clean,
      &[(1, &clean)],
      noise,
      0,
      weights::average_variance(&clean, w, h, 8),
      2,
    );
    let sse = |img: &Frame<u8>| -> u64 {
      (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .map(|(x, y)| {
          let sample = |p: &Frame<u8>| {
            i32::from(
              p.planes[0].data_origin()[y * p.planes[0].cfg.stride + x],
            )
          };
          (sample(&clean) - sample(img)).unsigned_abs().pow(2) as u64
        })
        .sum()
    };
    assert_eq!(sse(&restored), 0);
    let frames = [1, 2, 3, 4, 5].map(|s| make_frame(s, true));
    let mid = &frames[2];
    let noise = weights::noise_levels(mid, w, h, 8);
    let refs =
      [(2, &frames[0]), (1, &frames[1]), (1, &frames[3]), (2, &frames[4])];
    let out = filter_frame(
      &fi,
      mid,
      &refs,
      noise,
      0,
      weights::average_variance(mid, w, h, 8),
      2,
    );
    assert!(
      sse(&out) < sse(mid),
      "filtered {}, source {}",
      sse(&out),
      sse(mid)
    );
  }

  #[test]
  fn temporal_filter_reference_quadrants() {
    check_c_weights::<u8>(
      8,
      [
        [416, 391, 416, 416, 391, 443, 367, 416],
        [237, 223, 105, 32, 237, 252, 77, 34],
      ],
    );
    check_c_weights::<u16>(
      10,
      [
        [416, 416, 443, 416, 416, 443, 367, 416],
        [237, 237, 127, 46, 237, 286, 93, 46],
      ],
    );
    check_c_weights::<u16>(
      12,
      [
        [416, 416, 416, 416, 416, 472, 391, 443],
        [252, 237, 127, 43, 237, 286, 98, 49],
      ],
    );
  }
}
