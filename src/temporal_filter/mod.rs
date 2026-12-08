// Copyright (c) 2019 Intel Corporation and Netflix, Inc.
// SPDX-License-Identifier: BSD-3-Clause-Clear
// This source is also subject to the Alliance for Open Media Patent License 1.0.

mod filter;
mod motion;
mod weights;

use crate::api::internal::FrameData;
use crate::encoder::FrameInvariants;
use crate::frame::Frame;
use crate::prelude::FrameType;
use crate::util::{CastFromPrimitive, Pixel};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[derive(Default)]
pub(crate) struct FilterState {
  key_difference: u32,
}

/// The hierarchy a filtered picture sits in.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layers {
  /// The deepest hierarchy of the sequence, which bounds every window.
  pub(crate) sequence: u64,
  /// The hierarchy of the picture's group; for a key frame, of the group
  ///  coded after it.
  pub(crate) group: u64,
  /// The pictures of the group shown before this one.
  pub(crate) past: u64,
}

// SAH: svt_aom_tf_max_ref_per_struct.
fn max_l1_refs(levels: u64) -> u64 {
  if levels < 5 {
    1
  } else {
    2
  }
}

// SAH: tf_controls, ref_pics_modulation, derive_tf_window_params and svt_aom_tf_max_ref_per_struct.
fn window(
  key: bool, level: u64, layers: Layers, noise: i32, key_diff: u32,
) -> (u64, u64) {
  let (sequence, group) = (1 << layers.sequence, 1 << layers.group);
  if key {
    let extra = if noise < 26572 {
      6
    } else if noise < 45426 {
      4
    } else if noise < 71998 {
      2
    } else {
      0
    };
    return (0, (24 + extra).min(sequence).min(group));
  }
  let ratio =
    key_diff.wrapping_mul(100).checked_div(noise as u32).unwrap_or(0);
  let count = if level == 0 {
    // modulate_pics 2 on one past and one future picture.
    let offset = if ratio < 50 {
      3
    } else if ratio < 100 {
      5
    } else {
      6
    };
    (1 + offset).min(sequence.min(7))
  } else {
    // modulate_pics 1 on one past and one future picture.
    (1 + u64::from(ratio >= 25))
      .min((sequence / 2).min(max_l1_refs(layers.sequence)))
      .min(max_l1_refs(layers.group))
  };
  (count, count)
}

// libaom: tf_setup_filtering_buffer clamps the window to actual sources and key boundaries.
fn source_range(
  input: u64, past: u64, future: u64, keys: &BTreeSet<u64>,
  forced: &BTreeSet<u64>, known_end: u64,
) -> std::ops::Range<u64> {
  let mut start = input.saturating_sub(past);
  let mut end = known_end.min(input.saturating_add(future).saturating_add(1));
  for set in [keys, forced] {
    if let Some(&key) = set.range(..=input).next_back() {
      start = start.max(key);
    }
    if let Some(&key) = set.range(input.saturating_add(1)..).next() {
      end = end.min(key);
    }
  }
  start..end.max(start)
}

fn window_sources<'a, T: Pixel>(
  fi: &FrameInvariants<T>, queue: &'a BTreeMap<u64, Option<Arc<Frame<T>>>>,
  keys: &BTreeSet<u64>, forced: &BTreeSet<u64>, known_end: u64,
  layers: Layers, (past, future): (u64, u64),
) -> impl Iterator<Item = (u64, &'a Frame<T>)> {
  let input = fi.input_frameno;
  // SAH: avail_past_pictures only counts earlier pictures in this mini-GOP.
  let past = past.min(layers.past);
  let range = source_range(input, past, future, keys, forced, known_end);
  queue.range(range).filter_map(move |(&id, frame)| {
    (id != input).then_some((id, frame.as_deref()?))
  })
}

struct Histogram {
  bins: Vec<[u32; 256]>,
  means: Vec<u8>,
  mean: u64,
}

struct Candidate<'a, T: Pixel> {
  input: u64,
  frame: &'a Frame<T>,
  mean: u64,
  regional_means: Vec<u8>,
  histogram_difference: i64,
}

impl Histogram {
  // SAH: svt_aom_gathering_picture_statistics and sub_sample_luma_generate_pixel_intensity_histogram_bins.
  fn new<T: Pixel>(
    frame: &Frame<T>, w: usize, h: usize, depth: usize,
  ) -> Self {
    // SAH: svt_av1_verify_settings disables scene_change_detection, selecting decim_step 4.
    let step = 4;
    let (cols, rows) =
      (if w >= 64 { 4 } else { 1 }, if h >= 64 { 4 } else { 1 });
    let (qw, qh) = (w.next_multiple_of(8) / 4, h.next_multiple_of(8) / 4);
    let (rw, rh) = (qw / cols, qh / rows);
    let plane = &frame.planes[0];
    let data = plane.data_origin();
    let pixel = |x: usize, y: usize| {
      u32::cast_from(data[y.min(h - 1) * plane.cfg.stride + x.min(w - 1)])
        >> (depth - 8)
    };
    // SAH: svt_aom_downsample_2d_c, successive 2x2 averages in the 8-bit plane.
    let half = |x, y| {
      (pixel(x, y)
        + pixel(x + 1, y)
        + pixel(x, y + 1)
        + pixel(x + 1, y + 1)
        + 2)
        >> 2
    };
    let mut stats = Self {
      bins: Vec::with_capacity(cols * rows),
      means: Vec::with_capacity(cols * rows),
      mean: 0,
    };
    for ry in 0..rows {
      for rx in 0..cols {
        let x0 = rx * rw;
        let y0 = ry * rh;
        let x1 = if rx + 1 == cols { qw } else { x0 + rw };
        let y1 = if ry + 1 == rows { qh } else { y0 + rh };
        let mut bins = [0; 256];
        let mut sum = 0u64;
        for y in (y0..y1).step_by(step) {
          for x in (x0..x1).step_by(step) {
            let (x, y) = (4 * x, 4 * y);
            let value = (half(x, y)
              + half(x + 2, y)
              + half(x, y + 2)
              + half(x + 2, y + 2)
              + 2)
              >> 2;
            bins[value as usize] += (16 * step * step) as u32;
            sum += u64::from(value);
          }
        }
        let pixels = ((x1 - x0) * (y1 - y0)) as u64;
        sum *= (step * step) as u64;
        stats.mean += sum;
        stats.means.push(((sum + pixels / 2) / pixels) as u8);
        stats.bins.push(bins);
      }
    }
    stats.mean /= (qw * qh) as u64;
    stats
  }

  // SAH: calc_ahd accumulates absolute histogram differences region by region.
  fn difference(&self, other: &Self) -> i64 {
    self
      .bins
      .iter()
      .flatten()
      .zip(other.bins.iter().flatten())
      .map(|(&a, &b)| i64::from(a.abs_diff(b)))
      .sum()
  }
}

impl FilterState {
  pub(crate) fn prepare<T: Pixel>(
    &mut self, data: &mut FrameData<T>,
    queue: &BTreeMap<u64, Option<Arc<Frame<T>>>>, keys: &BTreeSet<u64>,
    forced: &BTreeSet<u64>, known_end: u64, layers: Layers,
  ) {
    let fi = &data.fi;
    let key = fi.frame_type == FrameType::KEY;
    // SAH: derive_tf_params and copy_tf_params use random-access key, base and internal alt-ref frames.
    // The top layer of a group is never filtered.
    if layers.sequence == 0
      || fi.sequence.still_picture
      || (fi.config.quantizer == 0 && fi.config.bitrate == 0)
      || fi.is_show_existing_frame()
      || fi.pyramid_level >= layers.group
      || (!key && fi.pyramid_level > 1)
    {
      return;
    }
    let centre = &data.fs.input;
    let (w, h, bd) = (fi.width, fi.height, fi.sequence.bit_depth);
    let noise = weights::noise_levels(centre, w, h, bd);
    if key {
      self.key_difference = u32::MAX;
    }
    let limits =
      window(key, fi.pyramid_level, layers, noise[0], self.key_difference);
    let hist = Histogram::new(centre, w, h, bd);
    let mut candidates: Vec<_> =
      window_sources(fi, queue, keys, forced, known_end, layers, limits)
        .map(|(id, frame)| {
          let other = Histogram::new(frame, w, h, bd);
          let diff = hist.difference(&other);
          Candidate {
            input: id,
            frame,
            mean: other.mean,
            regional_means: other.means,
            histogram_difference: diff,
          }
        })
        .collect();
    if candidates.is_empty() {
      log::debug!("Temporal filter input {} references []", fi.input_frameno);
      if key {
        self.key_difference = 0;
      }
      return;
    }
    let avg_luma =
      candidates.iter().map(|c| c.mean).sum::<u64>() / candidates.len() as u64;
    let avg_diff =
      candidates.iter().map(|c| c.histogram_difference).sum::<i64>()
        / candidates.len() as i64;
    // SAH: produce_temporally_filtered_pic rejects histogram and regional brightness outliers.
    candidates.retain(|other| {
      let threshold = if key { 20 } else { 40 };
      let diff = other.histogram_difference;
      let outlier = diff
        > (w.next_multiple_of(8) * h.next_multiple_of(8)) as i64
        && (diff - avg_diff) * 100 > threshold * avg_diff;
      let bright_regions = if other.mean != avg_luma {
        hist
          .means
          .iter()
          .zip(&other.regional_means)
          .filter(|(a, b)| a.abs_diff(**b) > 2)
          .count()
      } else {
        0
      };
      !outlier && bright_regions < 14 * hist.means.len() / 16
    });
    log::debug!(
      "Temporal filter input {} references {:?}",
      fi.input_frameno,
      candidates.iter().map(|c| c.input).collect::<Vec<_>>()
    );
    let neighbours: Vec<_> = candidates
      .into_iter()
      .map(|c| (fi.input_frameno.abs_diff(c.input) as usize, c.frame))
      .collect();
    if neighbours.is_empty() {
      if key {
        self.key_difference = 0;
      }
      return;
    }
    let variance = weights::average_variance(centre, w, h, bd);
    let filtered = filter::filter_frame(
      fi,
      centre,
      &neighbours,
      noise,
      self.key_difference,
      variance,
      layers.group,
    );
    if key {
      self.key_difference =
        weights::key_difference(centre, &filtered, w, h, bd);
    }
    // SAH: pad_and_decimate_filtered_pic supplies the coded reference's motion-search pyramid.
    let half = filtered.planes[0].downsampled(w, h);
    data.fs.input_qres = Arc::new(half.downsampled(w, h));
    data.fs.input_hres = Arc::new(half);
    data.fs.unfiltered_input =
      Some(std::mem::replace(&mut data.fs.input, Arc::new(filtered)));
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  #[test]
  fn temporal_filter_windows_follow_pyramid_and_cuts() {
    let keys = BTreeSet::from([0, 12]);
    let forced = BTreeSet::from([28]);
    let four = Layers { sequence: 2, group: 2, past: 3 };
    assert_eq!(window(true, 0, four, 0, 0), (0, 4));
    assert_eq!(window(false, 0, four, 0, 0), (4, 4));
    assert_eq!(window(false, 1, four, 0, 0), (1, 1));
    assert_eq!(source_range(0, 0, 4, &keys, &forced, 30), 0..5);
    assert_eq!(source_range(10, 4, 4, &keys, &forced, 30), 6..12);
    assert_eq!(source_range(12, 4, 4, &keys, &forced, 30), 12..17);
    assert_eq!(source_range(26, 4, 4, &keys, &forced, 30), 22..28);
    assert_eq!(source_range(29, 4, 4, &keys, &forced, 30), 28..30);
  }

  #[test]
  fn temporal_filter_six_layer_windows() {
    let layers = |group, past| Layers { sequence: 5, group, past };
    // Key frames take up to 30 future pictures, bounded by the next group.
    assert_eq!(window(true, 0, layers(5, 0), 0, 0), (0, 30));
    assert_eq!(window(true, 0, layers(4, 0), 0, 0), (0, 16));
    assert_eq!(window(true, 0, layers(5, 0), 80000, 0), (0, 24));
    // Base pictures: modulate_pics 2 on the filtered key frame's error.
    for (diff, count) in [(0, 4), (49, 4), (50, 6), (99, 6), (100, 7)] {
      assert_eq!(window(false, 0, layers(5, 31), 100, diff), (count, count));
      assert_eq!(window(false, 0, layers(2, 3), 100, diff), (count, count));
    }
    // L1 pictures take two pictures only in six-layer groups.
    for (diff, count) in [(24, 1), (25, 2)] {
      assert_eq!(window(false, 1, layers(5, 15), 100, diff), (count, count));
      assert_eq!(window(false, 1, layers(4, 7), 100, diff), (1, 1));
    }
  }

  #[test]
  fn temporal_filter_mini_gop_past_and_short_tail() {
    use crate::frame::FrameAlloc;
    use crate::prelude::{ChromaSampling, EncoderConfig, Sequence};
    let config = Arc::new(EncoderConfig::with_speed_preset(2));
    let seq = Arc::new(Sequence::new(&config));
    let keys = BTreeSet::from([0, 8]);
    let frame = Arc::new(Frame::<u8>::new(64, 64, ChromaSampling::Cs400));
    let queue = (0..15).map(|t| (t, Some(frame.clone()))).collect();
    // SAH: derive_tf_window_params, measured with depth two and 15 inputs.
    // The next key at eight also bounds the earlier frames' future window.
    let windows: &[(u64, &[u64])] = &[
      (0, &[1, 2, 3, 4]),
      (2, &[1, 3]),
      (4, &[1, 2, 3, 5, 6, 7]),
      (6, &[5, 7]),
      (8, &[9, 10, 11, 12]),
      (10, &[9, 11]),
      (12, &[9, 10, 11, 13, 14]),
      (14, &[13]),
    ];
    for &(t, refs) in windows {
      let mut fi = FrameInvariants::new_key_frame(
        config.clone(),
        seq.clone(),
        t,
        Box::new([]),
      );
      if !keys.contains(&t) {
        fi.frame_type = FrameType::INTER;
        fi.intra_only = false;
        fi.pyramid_level = u64::from(t % 4 != 0);
      }
      let layers = Layers {
        sequence: 2,
        group: 2,
        past: (1 << (2 - fi.pyramid_level)) - 1,
      };
      let limits = window(keys.contains(&t), fi.pyramid_level, layers, 0, 0);
      let actual: Vec<_> = window_sources(
        &fi,
        &queue,
        &keys,
        &BTreeSet::new(),
        15,
        layers,
        limits,
      )
      .map(|(id, _)| id)
      .collect();
      assert_eq!(actual, refs, "input {t}");
    }
  }

  #[test]
  fn temporal_filter_hard_cut_matches_post_cut_sources() {
    use crate::encoder::FrameInvariants;
    use crate::frame::FrameAlloc;
    use crate::prelude::{ChromaSampling, EncoderConfig, Sequence};
    let (w, h) = (83, 79);
    let config = Arc::new(EncoderConfig {
      width: w,
      height: h,
      quantizer: 160,
      chroma_sampling: ChromaSampling::Cs400,
      ..EncoderConfig::with_speed_preset(2)
    });
    let seq = Arc::new(Sequence::new(&config));
    let mut fi = FrameInvariants::new_key_frame(config, seq, 6, Box::new([]));
    fi.frame_type = FrameType::INTER;
    fi.intra_only = false;
    let frames: BTreeMap<_, _> = (0..11u64)
      .map(|t| {
        let mut frame = Frame::<u8>::new(w, h, ChromaSampling::Cs400);
        let mut seed = (t as u32) + 1;
        let plane = &mut frame.planes[0];
        let stride = plane.cfg.stride;
        for (y, row) in
          plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
        {
          for (x, v) in row[..w].iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (if t < 4 { 35 } else { 145 })
              + (x / 16 + y / 16) as u8
              + ((seed >> 16) % 9) as u8;
          }
        }
        (t, Some(Arc::new(frame)))
      })
      .collect();
    let after = frames.range(4..).map(|(&t, f)| (t, f.clone())).collect();
    let prepare = |q| {
      let mut data =
        FrameData::new(fi.clone(), frames[&6].as_ref().unwrap().clone());
      FilterState::default().prepare(
        &mut data,
        q,
        &BTreeSet::from([0, 4]),
        &BTreeSet::new(),
        11,
        Layers { sequence: 2, group: 2, past: 1 },
      );
      assert!(data.fs.unfiltered_input.is_some());
      data.fs.input
    };
    let (all, later) = (prepare(&frames), prepare(&after));
    assert_eq!(all.planes[0].data_origin(), later.planes[0].data_origin());
  }
}
