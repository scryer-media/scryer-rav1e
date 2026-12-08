// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Palette mode: colour selection, colour and map syntax, prediction.

use arrayvec::ArrayVec;

use crate::context::PlaneBlockOffset;
use crate::partition::BlockSize;
use crate::tiling::{PlaneRegion, PlaneRegionMut};
use crate::util::{CastFromPrimitive, Pixel};

pub const PALETTE_MIN_SIZE: usize = 2;
pub const PALETTE_MAX_SIZE: usize = 8;
/// libaom: color_palette_thresh, max_colors_thresh
const PALETTE_COLOR_THRESH: usize = 64;
/// libaom: av1_k_means max_itr
const K_MEANS_MAX_ITR: usize = 50;

/// Palette sizes (luma, chroma) and colours (Y, U, V) of one block.
// libaom: PALETTE_MODE_INFO
#[derive(Copy, Clone, Default, PartialEq, Eq, Debug)]
pub struct PaletteInfo {
  pub size: [u8; 2],
  pub colors: [[u16; PALETTE_MAX_SIZE]; 3],
}

impl PaletteInfo {
  /// The colours of `plane` (0 Y, 1 U, 2 V).
  pub fn colors(&self, plane: usize) -> &[u16] {
    &self.colors[plane][..self.size[(plane != 0) as usize] as usize]
  }

  /// Whether `plane` is predicted from the palette.
  pub const fn is_used(&self, plane: usize) -> bool {
    self.size[(plane != 0) as usize] > 0
  }
}

/// libaom: av1_allow_palette
pub fn allow_palette(
  allow_screen_content_tools: bool, bsize: BlockSize,
) -> bool {
  allow_screen_content_tools
    && bsize.area() >= 64
    && bsize.width() <= 64
    && bsize.height() <= 64
}

/// libaom: av1_get_palette_bsize_ctx
pub fn bsize_ctx(bsize: BlockSize) -> usize {
  bsize.width_mi_log2() + bsize.height_mi_log2() - 2
}

/// The palette area of one plane of a block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BlockDims {
  /// Width and height of the colour map.
  pub width: usize,
  pub height: usize,
  /// Rows and columns inside the frame.
  pub rows: usize,
  pub cols: usize,
}

/// libaom: av1_get_block_dimensions
pub fn block_dims(
  bsize: BlockSize, plane: usize, xdec: usize, ydec: usize,
  frame_bo: PlaneBlockOffset, mi_cols: usize, mi_rows: usize,
) -> BlockDims {
  let (xdec, ydec) = if plane == 0 { (0, 0) } else { (xdec, ydec) };
  let block_rows = bsize.height().min((mi_rows - frame_bo.0.y) * 4);
  let block_cols = bsize.width().min((mi_cols - frame_bo.0.x) * 4);
  let plane_width = bsize.width() >> xdec;
  let plane_height = bsize.height() >> ydec;
  let sub8_x = if plane > 0 && plane_width < 4 { 2 } else { 0 };
  let sub8_y = if plane > 0 && plane_height < 4 { 2 } else { 0 };
  BlockDims {
    width: plane_width + sub8_x,
    height: plane_height + sub8_y,
    rows: (block_rows >> ydec) + sub8_y,
    cols: (block_cols >> xdec) + sub8_x,
  }
}

/// Source samples of a block over its rows and columns inside the frame, one
/// value per sample for luma and interleaved U and V pairs for chroma.
// libaom: fill_data_and_get_bounds, av1_rd_pick_palette_intra_sbuv
pub fn gather<T: Pixel>(
  planes: &[&PlaneRegion<'_, T>], x0: usize, y0: usize, dims: BlockDims,
  data: &mut Vec<i16>,
) {
  data.clear();
  for r in 0..dims.rows {
    for c in 0..dims.cols {
      for p in planes {
        data.push(sample(p, x0 + c, y0 + r));
      }
    }
  }
}

fn sample<T: Pixel>(plane: &PlaneRegion<'_, T>, x: usize, y: usize) -> i16 {
  let rect = plane.rect();
  let y = y.min(rect.height - 1);
  let x = x.min(rect.width - 1);
  i16::cast_from(plane[y][x])
}

/// Counts the distinct values of `data` into `counts` and returns that count
/// and the count after reducing the values to 8 bits, which gates the search.
// libaom: av1_count_colors, av1_count_colors_highbd
pub fn count_colors(
  data: impl Iterator<Item = i16>, bit_depth: usize, counts: &mut [u32],
) -> (usize, usize) {
  let mut bins = [0u32; 256];
  counts[..1 << bit_depth].fill(0);
  for v in data {
    counts[v as usize] += 1;
    bins[(v as usize) >> (bit_depth - 8)] += 1;
  }
  let colors = counts[..1 << bit_depth].iter().filter(|&&c| c > 0).count();
  let threshold = if bit_depth > 8 {
    bins.iter().filter(|&&c| c > 0).count()
  } else {
    colors
  };
  (colors, threshold)
}

/// Whether a block with `threshold` reduced colours searches a palette.
pub const fn search_allowed(threshold: usize) -> bool {
  threshold > 1 && threshold <= PALETTE_COLOR_THRESH
}

/// The `n` most frequent values of `counts`, most frequent first.
// libaom: find_top_colors
fn find_top_colors(counts: &[u32], n: usize) -> [i16; PALETTE_MAX_SIZE] {
  let mut top = [(0usize, 0u32); PALETTE_MAX_SIZE];
  let mut found = 0;
  let mut min_count = 0;
  for (i, &count) in counts.iter().enumerate() {
    if count > min_count {
      let mut j = if found < n {
        found += 1;
        found - 1
      } else {
        n - 1
      };
      while j >= 1 && count > top[j - 1].1 {
        top[j] = top[j - 1];
        j -= 1;
      }
      top[j] = (i, count);
      min_count = top[n - 1].1;
    }
  }
  let mut colors = [0; PALETTE_MAX_SIZE];
  for (c, &(i, _)) in colors.iter_mut().zip(&top[..n]) {
    *c = i as i16;
  }
  colors
}

fn calc_dist<const D: usize>(p1: &[i16], p2: &[i16]) -> i32 {
  if D == 1 {
    (p1[0] as i32 - p2[0] as i32).abs()
  } else {
    (0..D).map(|i| (p1[i] as i32 - p2[i] as i32).pow(2)).sum()
  }
}

/// Assigns each point to its first nearest centroid; returns the summed
/// squared distance.
// libaom: av1_calc_indices
fn calc_indices<const D: usize>(
  data: &[i16], centroids: &[i16], indices: &mut [u8],
) -> i64 {
  let mut dist = 0i64;
  for (point, index) in data.chunks_exact(D).zip(indices.iter_mut()) {
    let (i, d) = nearest::<D>(point, centroids);
    *index = i as u8;
    dist += if D == 1 { (d as i64) * (d as i64) } else { d as i64 };
  }
  dist
}

fn nearest<const D: usize>(point: &[i16], centroids: &[i16]) -> (usize, i32) {
  let mut best = (0, calc_dist::<D>(point, &centroids[..D]));
  for (j, c) in centroids.chunks_exact(D).enumerate().skip(1) {
    let d = calc_dist::<D>(point, c);
    if d < best.1 {
      best = (j, d);
    }
  }
  best
}

/// libaom: lcg_rand16
fn lcg_rand16(state: &mut u32) -> u32 {
  *state = state.wrapping_mul(1103515245).wrapping_add(12345);
  (*state / 65536) % 32768
}

// libaom: av1_calc_centroids
fn calc_centroids<const D: usize>(
  data: &[i16], centroids: &mut [i16], indices: &[u8],
) {
  let n = data.len() / D;
  let k = centroids.len() / D;
  let mut count = [0i32; PALETTE_MAX_SIZE];
  let mut sum = [0i32; 2 * PALETTE_MAX_SIZE];
  let mut state = data[0] as u32;
  for (point, &index) in data.chunks_exact(D).zip(indices) {
    let index = index as usize;
    count[index] += 1;
    for j in 0..D {
      sum[index * D + j] += point[j] as i32;
    }
  }
  for i in 0..k {
    if count[i] == 0 {
      let at = (lcg_rand16(&mut state) as usize % n) * D;
      centroids[i * D..(i + 1) * D].copy_from_slice(&data[at..at + D]);
    } else {
      for j in 0..D {
        centroids[i * D + j] =
          ((sum[i * D + j] + (count[i] >> 1)) / count[i]) as i16;
      }
    }
  }
}

/// Refines `centroids` in place.
// libaom: av1_k_means
fn k_means<const D: usize>(
  data: &[i16], centroids: &mut [i16], max_itr: usize,
) {
  let n = data.len() / D;
  let len = centroids.len();
  let mut meta_centroids = [[0i16; 2 * PALETTE_MAX_SIZE]; 2];
  meta_centroids[0][..len].copy_from_slice(centroids);
  let mut meta_indices = [vec![0u8; n], vec![0u8; n]];
  let mut dist =
    calc_indices::<D>(data, &meta_centroids[0][..len], &mut meta_indices[0]);
  let (mut l, mut best_l) = (0, 0);
  let mut i = 0;
  while i < max_itr {
    let prev_dist = dist;
    let prev_l = l;
    l ^= 1;
    let (lo, hi) = meta_centroids.split_at_mut(1);
    let (prev, cur) =
      if l == 1 { (&lo[0], &mut hi[0]) } else { (&hi[0], &mut lo[0]) };
    calc_centroids::<D>(data, &mut cur[..len], &meta_indices[prev_l]);
    if cur[..len] == prev[..len] {
      break;
    }
    dist = calc_indices::<D>(data, &cur[..len], &mut meta_indices[l]);
    if dist > prev_dist {
      best_l = prev_l;
      break;
    }
    i += 1;
  }
  if i == max_itr {
    best_l = l;
  }
  centroids.copy_from_slice(&meta_centroids[best_l][..len]);
}

/// Sorts `centroids` and removes duplicates; returns the unique count.
// libaom: remove_duplicates
fn remove_duplicates(centroids: &mut [i16]) -> usize {
  centroids.sort_unstable();
  let mut unique = 1;
  for i in 1..centroids.len() {
    if centroids[i] != centroids[i - 1] {
      centroids[unique] = centroids[i];
      unique += 1;
    }
  }
  unique
}

/// Moves each first-channel centroid within `4 << (bit_depth - 8)` of a cache
/// colour onto that colour.
// libaom: optimize_palette_colors
fn optimize_palette_colors(
  cache: &[u16], stride: usize, centroids: &mut [i16], bit_depth: usize,
) {
  if cache.is_empty() {
    return;
  }
  let min_threshold = 4 << (bit_depth - 8);
  for c in centroids.iter_mut().step_by(stride) {
    let mut min_diff = (*c as i32 - cache[0] as i32).abs();
    let mut idx = 0;
    for (j, &v) in cache.iter().enumerate().skip(1) {
      let diff = (*c as i32 - v as i32).abs();
      if diff < min_diff {
        min_diff = diff;
        idx = j;
      }
    }
    if min_diff <= min_threshold {
      *c = cache[idx] as i16;
    }
  }
}

fn clip(v: i16, bit_depth: usize) -> u16 {
  (v as i32).clamp(0, (1 << bit_depth) - 1) as u16
}

/// libaom: palette_rd_y before the RD
fn luma_candidate(
  centroids: &mut [i16], cache: &[u16], bit_depth: usize,
  rd_y: &mut impl FnMut(&[u16]) -> bool,
) -> bool {
  optimize_palette_colors(cache, 1, centroids, bit_depth);
  let n = remove_duplicates(centroids);
  if n < PALETTE_MIN_SIZE {
    return false;
  }
  let mut colors = [0u16; PALETTE_MAX_SIZE];
  for (c, &v) in colors.iter_mut().zip(&centroids[..n]) {
    *c = clip(v, bit_depth);
  }
  rd_y(&colors[..n])
}

/// Centroids spread evenly between the bounds.
// libaom: perform_k_means_palette_search, av1_rd_pick_palette_intra_sbuv
fn spread(lb: i32, ub: i32, i: usize, n: usize) -> i16 {
  (lb + (2 * i as i32 + 1) * (ub - lb) / n as i32 / 2) as i16
}

/// Tries palettes of `n` colours from `start` until `end` by `step`; returns
/// the last size that beat the best RD, or `end`.
// libaom: perform_top_color_palette_search, perform_k_means_palette_search
fn size_search(
  start: usize, end: usize, step: usize, mut try_n: impl FnMut(usize) -> bool,
) -> usize {
  let mut winner = end;
  let mut n = start;
  while n < end {
    if try_n(n) {
      winner = n;
    }
    n += step;
  }
  winner
}

/// libaom: set_stage2_params
const fn stage2(winner: usize, end_n: usize) -> (usize, usize, usize) {
  let min_n = if winner == PALETTE_MIN_SIZE {
    PALETTE_MIN_SIZE + 1
  } else if winner - 1 > PALETTE_MIN_SIZE {
    winner - 1
  } else {
    PALETTE_MIN_SIZE
  };
  let max_n = if winner == end_n {
    winner - 1
  } else if winner + 1 < PALETTE_MAX_SIZE {
    winner + 1
  } else {
    PALETTE_MAX_SIZE
  };
  let step = if max_n > min_n { max_n - min_n } else { 1 };
  (min_n, max_n, step)
}

/// Runs the luma palette search of libaom's speed 2 over the block samples
/// `data` with `colors` distinct values counted in `counts`. `rd_y` measures
/// one palette and returns whether it beat the best RD so far.
// libaom: av1_rd_pick_palette_intra_sby (prune_palette_search_level 1)
pub fn search_luma(
  data: &[i16], counts: &[u32], colors: usize, bit_depth: usize,
  cache: &[u16], mut rd_y: impl FnMut(&[u16]) -> bool,
) {
  let lb = *data.iter().min().unwrap() as i32;
  let ub = *data.iter().max().unwrap() as i32;
  let max_n = colors.min(PALETTE_MAX_SIZE);
  let top_colors = find_top_colors(counts, max_n);
  let mut top = |n: usize| {
    let mut centroids = top_colors;
    luma_candidate(&mut centroids[..n], cache, bit_depth, &mut rd_y)
  };
  if colors > PALETTE_MIN_SIZE {
    const START: [usize; PALETTE_MAX_SIZE + 1] = [0, 0, 0, 3, 3, 2, 3, 3, 2];
    const STEP: [usize; PALETTE_MAX_SIZE + 1] = [0, 0, 0, 3, 3, 3, 3, 3, 3];
    let (min_n, step) = (START[max_n], STEP[max_n]);
    let winner = size_search(min_n, max_n + 1, step, &mut top);
    if winner <= max_n {
      let (lo, hi, step) = stage2(winner, max_n);
      size_search(lo, hi + 1, step, &mut top);
    }
    drop(top);
    let mut k_means_n = |n: usize| {
      let mut centroids = [0i16; PALETTE_MAX_SIZE];
      for (i, c) in centroids[..n].iter_mut().enumerate() {
        *c = spread(lb, ub, i, n);
      }
      k_means::<1>(data, &mut centroids[..n], K_MEANS_MAX_ITR);
      luma_candidate(&mut centroids[..n], cache, bit_depth, &mut rd_y)
    };
    let winner = size_search(min_n, max_n + 1, step, &mut k_means_n);
    if winner <= max_n {
      let (lo, hi, step) = stage2(winner, max_n);
      size_search(lo, hi + 1, step, &mut k_means_n);
    }
  } else {
    top(PALETTE_MIN_SIZE);
    drop(top);
    let mut centroids = [lb as i16, ub as i16];
    luma_candidate(&mut centroids, cache, bit_depth, &mut rd_y);
  }
}

/// Runs the chroma palette search of libaom's speed 2 over interleaved U and
/// V samples `data`, `colors` being the larger distinct count of the two.
/// `rd_uv` measures one palette of U and V colours.
// libaom: av1_rd_pick_palette_intra_sbuv
pub fn search_chroma(
  data: &[i16], colors: usize, bit_depth: usize, cache: &[u16],
  mut rd_uv: impl FnMut(&[u16], &[u16]),
) {
  let bounds = |ch: usize| {
    let it = data.iter().skip(ch).step_by(2);
    (*it.clone().min().unwrap() as i32, *it.max().unwrap() as i32)
  };
  let ((lb_u, ub_u), (lb_v, ub_v)) = (bounds(0), bounds(1));
  for n in PALETTE_MIN_SIZE..=colors.min(PALETTE_MAX_SIZE) {
    let mut centroids = [0i16; 2 * PALETTE_MAX_SIZE];
    for i in 0..n {
      centroids[2 * i] = spread(lb_u, ub_u, i, n);
      centroids[2 * i + 1] = spread(lb_v, ub_v, i, n);
    }
    let centroids = &mut centroids[..2 * n];
    k_means::<2>(data, centroids, K_MEANS_MAX_ITR);
    optimize_palette_colors(cache, 2, centroids, bit_depth);
    // Selection sort of the pairs by U.
    for i in (0..2 * (n - 1)).step_by(2) {
      let mut min_idx = i;
      for j in (i + 2..2 * n).step_by(2) {
        if centroids[j] < centroids[min_idx] {
          min_idx = j;
        }
      }
      if min_idx != i {
        centroids.swap(i, min_idx);
        centroids.swap(i + 1, min_idx + 1);
      }
    }
    let mut u = [0u16; PALETTE_MAX_SIZE];
    let mut v = [0u16; PALETTE_MAX_SIZE];
    for i in 0..n {
      u[i] = clip(centroids[2 * i], bit_depth);
      v[i] = clip(centroids[2 * i + 1], bit_depth);
    }
    rd_uv(&u[..n], &v[..n]);
  }
}

/// The sorted, deduplicated colours of the above (unless on a 64-sample row
/// boundary) and left palettes of `plane` (0 Y, 1 U).
// libaom: av1_get_palette_cache
pub fn palette_cache(
  above: Option<&PaletteInfo>, left: Option<&PaletteInfo>, plane: usize,
) -> ArrayVec<u16, { 2 * PALETTE_MAX_SIZE }> {
  let above = above.map_or(&[][..], |p| p.colors(plane));
  let left = left.map_or(&[][..], |p| p.colors(plane));
  let mut cache = ArrayVec::new();
  let mut add = |v: u16| {
    if cache.last() != Some(&v) {
      cache.push(v);
    }
  };
  let (mut a, mut l) = (0, 0);
  while a < above.len() && l < left.len() {
    if left[l] < above[a] {
      add(left[l]);
      l += 1;
    } else {
      if left[l] == above[a] {
        l += 1;
      }
      add(above[a]);
      a += 1;
    }
  }
  above[a..].iter().chain(&left[l..]).for_each(|&v| add(v));
  cache
}

/// The cache flags to write and the colours not found in the cache.
// libaom: av1_index_color_cache
fn index_color_cache(
  cache: &[u16], colors: &[u16],
) -> (ArrayVec<bool, { 2 * PALETTE_MAX_SIZE }>, ArrayVec<u16, PALETTE_MAX_SIZE>)
{
  let mut in_cache = [false; PALETTE_MAX_SIZE];
  let mut flags = ArrayVec::new();
  let mut n_in_cache = 0;
  for &c in cache {
    if n_in_cache >= colors.len() {
      break;
    }
    let found = colors.iter().position(|&v| v == c);
    if let Some(j) = found {
      in_cache[j] = true;
      n_in_cache += 1;
    }
    flags.push(found.is_some());
  }
  let out = colors
    .iter()
    .zip(in_cache)
    .filter(|&(_, f)| !f)
    .map(|(&c, _)| c)
    .collect();
  (flags, out)
}

/// libaom: aom_ceil_log2
const fn ceil_log2(n: i32) -> u8 {
  if n < 2 {
    0
  } else {
    (32 - (n - 1).leading_zeros()) as u8
  }
}

/// Literals of the colour syntax as (bit count, value), in writing order.
pub type ColorLiterals = ArrayVec<(u8, u32), 48>;

/// libaom: delta_encode_palette_colors
fn delta_encode(
  colors: &[u16], bit_depth: usize, min_val: i32, out: &mut ColorLiterals,
) {
  let Some(&first) = colors.first() else {
    return;
  };
  let bd = bit_depth as u8;
  out.push((bd, first as u32));
  if colors.len() == 1 {
    return;
  }
  let deltas = colors.windows(2).map(|w| w[1] as i32 - w[0] as i32);
  let max_delta = deltas.clone().max().unwrap_or(0).max(0);
  let min_bits = bd - 3;
  let mut bits = ceil_log2(max_delta + 1 - min_val).max(min_bits);
  let mut range = (1 << bit_depth) - first as i32 - min_val;
  out.push((2, (bits - min_bits) as u32));
  for d in deltas {
    out.push((bits, (d - min_val) as u32));
    range -= d;
    bits = bits.min(ceil_log2(range));
  }
}

/// Luma colour syntax: cache flags, then the other colours delta coded.
// libaom: write_palette_colors_y
pub fn color_literals_y(
  cache: &[u16], colors: &[u16], bit_depth: usize,
) -> ColorLiterals {
  let (flags, out) = index_color_cache(cache, colors);
  let mut lits: ColorLiterals = flags.iter().map(|&f| (1, f as u32)).collect();
  delta_encode(&out, bit_depth, 1, &mut lits);
  lits
}

/// Chroma colour syntax: U as luma with deltas from 0, then V delta coded
/// modulo the sample range or raw, whichever is shorter.
// libaom: write_palette_colors_uv, av1_get_palette_delta_bits_v
pub fn color_literals_uv(
  cache: &[u16], u: &[u16], v: &[u16], bit_depth: usize,
) -> ColorLiterals {
  let (flags, out) = index_color_cache(cache, u);
  let mut lits: ColorLiterals = flags.iter().map(|&f| (1, f as u32)).collect();
  delta_encode(&out, bit_depth, 0, &mut lits);

  let n = v.len() as i32;
  let bd = bit_depth as i32;
  let max_val = 1 << bit_depth;
  let min_bits = bd - 4;
  let mut max_d = 0;
  let mut zero_count = 0;
  for w in v.windows(2) {
    let delta = (w[1] as i32 - w[0] as i32).abs();
    let d = delta.min(max_val - delta);
    max_d = max_d.max(d);
    zero_count += (d == 0) as i32;
  }
  let bits_v = (ceil_log2(max_d + 1) as i32).max(min_bits);
  let using_delta = 2 + bd + (bits_v + 1) * (n - 1) - zero_count;
  if using_delta < bd * n {
    lits.push((1, 1));
    lits.push((2, (bits_v - min_bits) as u32));
    lits.push((bit_depth as u8, v[0] as u32));
    for w in v.windows(2) {
      if w[1] == w[0] {
        lits.push((bits_v as u8, 0));
        continue;
      }
      let delta = (w[1] as i32 - w[0] as i32).abs();
      let sign = w[1] < w[0];
      if delta <= max_val - delta {
        lits.push((bits_v as u8, delta as u32));
        lits.push((1, sign as u32));
      } else {
        lits.push((bits_v as u8, (max_val - delta) as u32));
        lits.push((1, !sign as u32));
      }
    }
  } else {
    lits.push((1, 0));
    lits.extend(v.iter().map(|&c| (bit_depth as u8, c as u32)));
  }
  lits
}

/// The context of the colour index at `(r, c)` of `map` and the coded symbol,
/// the index's rank among the neighbours' colours.
// libaom: av1_get_palette_color_index_context
pub fn color_context(
  map: &[u8], stride: usize, r: usize, c: usize, n: usize,
) -> (usize, u32) {
  debug_assert!(r > 0 || c > 0);
  const LOOKUP: [i8; 9] = [-1, -1, 0, -1, -1, 4, 3, 2, 1];
  let neighbors = [
    (c > 0).then(|| map[r * stride + c - 1]),
    (c > 0 && r > 0).then(|| map[(r - 1) * stride + c - 1]),
    (r > 0).then(|| map[(r - 1) * stride + c]),
  ];
  let mut scores = [0u8; PALETTE_MAX_SIZE];
  for (neighbor, weight) in neighbors.into_iter().zip([2, 1, 2]) {
    if let Some(i) = neighbor {
      scores[i as usize] += weight;
    }
  }
  let mut order = [0u8, 1, 2, 3, 4, 5, 6, 7];
  for i in 0..3 {
    let mut max_idx = i;
    for j in i + 1..n {
      if scores[j] > scores[max_idx] {
        max_idx = j;
      }
    }
    if max_idx != i {
      scores[i..=max_idx].rotate_right(1);
      order[i..=max_idx].rotate_right(1);
    }
  }
  let index = map[r * stride + c];
  let rank = order.iter().position(|&o| o == index).unwrap() as u32;
  let hash =
    scores[0] as usize + 2 * scores[1] as usize + 2 * scores[2] as usize;
  (LOOKUP[hash] as usize, rank)
}

/// Visits the positions after the first in the order the colour indices are
/// coded: anti-diagonals, each from its top-right end.
// AV1: palette_tokens
pub fn wavefront(rows: usize, cols: usize, mut f: impl FnMut(usize, usize)) {
  for k in 1..rows + cols - 1 {
    let hi = k.min(cols - 1);
    let lo = k.saturating_sub(rows - 1);
    for j in (lo..=hi).rev() {
      f(k - j, j);
    }
  }
}

/// The colour index of each sample of one plane of a block, extended past
/// the frame edge by repeating the last row and column.
// libaom: av1_calc_indices, extend_palette_color_map
pub fn color_map<T: Pixel>(
  planes: &[&PlaneRegion<'_, T>], x0: usize, y0: usize, dims: BlockDims,
  info: &PaletteInfo, map: &mut [u8],
) {
  let centroids = centroids(planes.len(), info);
  for r in 0..dims.height {
    for c in 0..dims.width {
      map[r * dims.width + c] =
        index_at(planes, x0, y0, dims, &centroids, r, c) as u8;
    }
  }
}

fn centroids(
  d: usize, info: &PaletteInfo,
) -> ArrayVec<i16, { 2 * PALETTE_MAX_SIZE }> {
  if d == 1 {
    info.colors(0).iter().map(|&c| c as i16).collect()
  } else {
    info
      .colors(1)
      .iter()
      .zip(info.colors(2))
      .flat_map(|(&u, &v)| [u as i16, v as i16])
      .collect()
  }
}

fn index_at<T: Pixel>(
  planes: &[&PlaneRegion<'_, T>], x0: usize, y0: usize, dims: BlockDims,
  centroids: &[i16], r: usize, c: usize,
) -> usize {
  let (x, y) = (x0 + c.min(dims.cols - 1), y0 + r.min(dims.rows - 1));
  if planes.len() == 1 {
    nearest::<1>(&[sample(planes[0], x, y)], centroids).0
  } else {
    let point = [sample(planes[0], x, y), sample(planes[1], x, y)];
    nearest::<2>(&point, centroids).0
  }
}

/// Predicts the transform block at `(tx_x, tx_y)` of the block from its
/// palette: the colour of each sample's index.
// libaom: av1_predict_intra_block (palette)
pub fn predict<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, width: usize, height: usize,
  planes: &[&PlaneRegion<'_, T>], x0: usize, y0: usize, dims: BlockDims,
  info: &PaletteInfo, plane: usize, tx_x: usize, tx_y: usize,
) {
  let centroids = centroids(planes.len(), info);
  let colors = info.colors(plane);
  for y in 0..height {
    let row = &mut dst[y];
    for x in 0..width {
      let i = index_at(planes, x0, y0, dims, &centroids, tx_y + y, tx_x + x);
      row[x] = T::cast_from(colors[i]);
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::context::BlockOffset;

  #[test]
  fn cache_merges_sorted_neighbors() {
    let mut above = PaletteInfo::default();
    above.size = [3, 2];
    above.colors[0][..3].copy_from_slice(&[10, 20, 30]);
    above.colors[1][..2].copy_from_slice(&[5, 7]);
    let mut left = PaletteInfo::default();
    left.size = [4, 0];
    left.colors[0][..4].copy_from_slice(&[15, 20, 20, 40]);
    // libaom: equal heads take above once and drop left's; runs dedup.
    assert_eq!(
      palette_cache(Some(&above), Some(&left), 0).as_slice(),
      &[10, 15, 20, 30, 40]
    );
    assert_eq!(
      palette_cache(Some(&above), Some(&left), 1).as_slice(),
      &[5, 7]
    );
    assert!(palette_cache(None, Some(&left), 1).is_empty());
  }

  #[test]
  fn index_cache_flags_stop_when_all_found() {
    // One colour is never found, so every cache entry gets a flag.
    let (flags, out) = index_color_cache(&[3, 9, 12, 50, 60], &[9, 12, 70]);
    assert_eq!(flags.as_slice(), &[false, true, true, false, false]);
    assert_eq!(out.as_slice(), &[70]);
    // Flags stop once every colour is found.
    let (flags, out) = index_color_cache(&[3, 9, 12, 50, 60], &[9, 12]);
    assert_eq!(flags.as_slice(), &[false, true, true]);
    assert!(out.is_empty());
    let (flags, out) = index_color_cache(&[], &[1, 2]);
    assert!(flags.is_empty());
    assert_eq!(out.as_slice(), &[1, 2]);
  }

  /// libaom: delta_encode_cost
  fn delta_cost(colors: &[u16], bd: i32, min_val: i32) -> i32 {
    if colors.is_empty() {
      return 0;
    }
    if colors.len() == 1 {
      return bd;
    }
    let deltas: Vec<i32> =
      colors.windows(2).map(|w| w[1] as i32 - w[0] as i32).collect();
    let max_delta = *deltas.iter().max().unwrap();
    let mut bits = (ceil_log2(max_delta + 1 - min_val) as i32).max(bd - 3);
    let mut cost = bd + 2;
    let mut range = (1 << bd) - colors[0] as i32 - min_val;
    for d in deltas {
      cost += bits;
      range -= d;
      bits = bits.min(ceil_log2(range) as i32);
    }
    cost
  }

  fn total(lits: &ColorLiterals) -> i32 {
    lits.iter().map(|&(b, _)| b as i32).sum()
  }

  #[test]
  fn luma_colors_delta_coding() {
    // 8-bit: max delta 40 -> ceil_log2(40) = 6 bits, 1 over the minimum 5;
    // deltas coded less one.
    let colors = [16, 56, 60, 100];
    let lits = color_literals_y(&[], &colors, 8);
    assert_eq!(lits.as_slice(), &[(8, 16), (2, 1), (6, 39), (6, 3), (6, 39)]);
    assert_eq!(total(&lits), delta_cost(&colors, 8, 1));
    // The remaining range 1024-1000-1 = 23 narrows the widths: 7, then
    // ceil_log2(3) = 2, then ceil_log2(1) = 0.
    let colors = [1000, 1020, 1022, 1023];
    let lits = color_literals_y(&[], &colors, 10);
    assert_eq!(
      lits.as_slice(),
      &[(10, 1000), (2, 0), (7, 19), (2, 1), (0, 0)]
    );
    assert_eq!(total(&lits), delta_cost(&colors, 10, 1));
    // Cached colours become flags.
    let lits = color_literals_y(&[16, 60], &[16, 56, 60], 8);
    assert_eq!(lits.as_slice(), &[(1, 1), (1, 1), (8, 56)]);
  }

  #[test]
  fn chroma_colors_v_delta_and_raw() {
    let bd = 8;
    // U as luma from min 0; V deltas wrap around the range.
    let u = [10, 10, 200];
    let v = [250, 5, 5];
    let lits = color_literals_uv(&[], &u, &v, bd);
    let u_len = 1 + 1 + 2;
    assert_eq!(&lits[..u_len], &[(8, 10), (2, 3), (8, 0), (8, 190)]);
    assert_eq!(
      total(&lits[..u_len].iter().copied().collect()),
      delta_cost(&u, 8, 0)
    );
    // |5-250| = 245 > 256-245 = 11: code 11 with the flipped sign.
    // max_d 11 -> bits_v = max(4, 4) = 4; delta 2+8+5*2-1 = 19 < 24.
    assert_eq!(
      &lits[u_len..],
      &[(1, 1), (2, 0), (8, 250), (4, 11), (1, 0), (4, 0)]
    );
    // Large spread: raw is shorter.
    let lits = color_literals_uv(&[], &[0, 1], &[0, 128], bd);
    assert_eq!(&lits[lits.len() - 3..], &[(1, 0), (8, 0), (8, 128)]);
  }

  #[test]
  fn context_ranks_neighbors() {
    // Map 3 wide:
    // 0 1 2
    // 1 1 ?
    let map = [0, 1, 2, 1, 1, 2];
    // left 1 (2), top-left 1 (1), top 2 (2): scores 1:3, 2:2 -> hash 3+4=7.
    let (ctx, rank) = color_context(&map, 3, 1, 2, 3);
    assert_eq!(ctx, 2);
    assert_eq!(rank, 1);
    // Only a left neighbour (0): hash 2 -> ctx 0; index 1 ranks second.
    let (ctx, rank) = color_context(&map, 3, 0, 1, 3);
    assert_eq!((ctx, rank), (0, 1));
    // All three equal: hash 5 -> ctx 4.
    let map = [3, 3, 3, 0];
    let (ctx, rank) = color_context(&map, 2, 1, 1, 4);
    assert_eq!((ctx, rank), (4, 1));
    // Three different neighbours, ties keep index order: scores 2,2,1 sorted
    // 2(left=1),2(top=2),1(tl=0) -> hash 2+4+2 = 8 -> ctx 1.
    let map = [0, 2, 1, 3];
    let (ctx, rank) = color_context(&map, 2, 1, 1, 4);
    assert_eq!((ctx, rank), (1, 3));
  }

  #[test]
  fn wavefront_order() {
    let mut seen = vec![];
    wavefront(2, 3, |r, c| seen.push((r, c)));
    assert_eq!(seen, [(0, 1), (1, 0), (0, 2), (1, 1), (1, 2)]);
  }

  #[test]
  fn k_means_one_dim() {
    // Two clusters converge to their rounded means.
    let data = [0, 1, 2, 100, 101, 103];
    let mut c = [spread(0, 103, 0, 2), spread(0, 103, 1, 2)];
    assert_eq!(c, [25, 77]);
    k_means::<1>(&data, &mut c, K_MEANS_MAX_ITR);
    assert_eq!(c, [1, 101]);
  }

  #[test]
  fn k_means_refills_empty_cluster() {
    // Centroid 2 attracts nothing; lcg from data[0] = 7 picks a sample.
    // 7 * 1103515245 + 12345 mod 2^32 = 3429651764; / 65536 = 52332;
    // % 32768 = 19564; % 4 = 0.
    let data = [7, 7, 9, 9];
    let mut c = [8, 500];
    calc_centroids::<1>(&data, &mut c, &[0, 0, 0, 0]);
    let mut state = 7;
    assert_eq!(lcg_rand16(&mut state), 19564);
    assert_eq!(state, 3429651764);
    assert_eq!(c, [8, 7]);
  }

  #[test]
  fn k_means_two_dim() {
    let data = [10, 200, 12, 202, 100, 50, 102, 52];
    // (10, 50) is nearer the last two points, (100, 200) the first two.
    let mut c = [10, 50, 100, 200];
    k_means::<2>(&data, &mut c, K_MEANS_MAX_ITR);
    assert_eq!(c, [101, 51, 11, 201]);
  }

  #[test]
  fn duplicates_and_cache_bias() {
    let mut c = [30, 10, 30, 20];
    assert_eq!(remove_duplicates(&mut c), 3);
    assert_eq!(&c[..3], &[10, 20, 30]);
    // Within 4 (8-bit) of a cached colour moves onto it; 16 at 10-bit.
    let mut c = [14, 40, 90];
    optimize_palette_colors(&[10, 44, 95], 1, &mut c, 8);
    assert_eq!(c, [10, 44, 90]);
    let mut c = [56, 0, 200, 0];
    optimize_palette_colors(&[40, 216], 2, &mut c, 10);
    assert_eq!(c, [40, 0, 216, 0]);
  }

  #[test]
  fn top_colors_by_count() {
    let mut counts = [0u32; 256];
    counts[5] = 3;
    counts[9] = 7;
    counts[200] = 3;
    counts[17] = 1;
    let top = find_top_colors(&counts, 3);
    // Ties keep the lower value first.
    assert_eq!(&top[..3], &[9, 5, 200]);
  }

  #[test]
  fn color_counts_gate_on_eight_bits() {
    let mut counts = vec![0u32; 1024];
    let (colors, threshold) =
      count_colors([4, 5, 6, 7, 8].into_iter(), 10, &mut counts);
    // 4..=7 share one 8-bit bin, 8 another.
    assert_eq!((colors, threshold), (5, 2));
  }

  #[test]
  fn stage2_neighbors() {
    assert_eq!(stage2(2, 8), (3, 3, 1));
    assert_eq!(stage2(5, 8), (4, 6, 2));
    assert_eq!(stage2(8, 8), (7, 7, 1));
    assert_eq!(stage2(3, 7), (2, 4, 2));
  }

  #[test]
  fn luma_search_order() {
    // Eight colours, nothing ever beats: coarse 2, 5, 8 for top colours and
    // for k-means.
    let data: Vec<i16> = (0..64).map(|i| (i % 8) as i16 * 30).collect();
    let mut counts = vec![0u32; 256];
    let (colors, _) = count_colors(data.iter().copied(), 8, &mut counts);
    let mut sizes = vec![];
    search_luma(&data, &counts, colors, 8, &[], |c| {
      sizes.push(c.len());
      false
    });
    assert_eq!(sizes, [2, 5, 8, 2, 5, 8]);
    // Size 5 wins each time: its neighbours 4 and 6 follow.
    let mut sizes = vec![];
    search_luma(&data, &counts, colors, 8, &[], |c| {
      sizes.push(c.len());
      c.len() == 5
    });
    assert_eq!(sizes, [2, 5, 8, 4, 6, 2, 5, 8, 4, 6]);
  }

  #[test]
  fn two_color_search() {
    let data = [3i16, 3, 90, 90];
    let mut counts = vec![0u32; 256];
    let (colors, _) = count_colors(data.iter().copied(), 8, &mut counts);
    let mut seen = vec![];
    search_luma(&data, &counts, colors, 8, &[], |c| {
      seen.push(c.to_vec());
      false
    });
    assert_eq!(seen, [vec![3, 90], vec![3, 90]]);
  }

  #[test]
  fn dims_at_frame_edge() {
    let bo = PlaneBlockOffset(BlockOffset { x: 6, y: 2 });
    // 16x16 at mi (6, 2) in an 8x4 mi frame: 8 columns and 8 rows inside.
    let d = block_dims(BlockSize::BLOCK_16X16, 0, 1, 1, bo, 8, 4);
    assert_eq!(d, BlockDims { width: 16, height: 16, rows: 8, cols: 8 });
    let d = block_dims(BlockSize::BLOCK_16X16, 1, 1, 1, bo, 8, 4);
    assert_eq!(d, BlockDims { width: 8, height: 8, rows: 4, cols: 4 });
    // Chroma of a 4x16 in 4:2:0 widens by two.
    let bo = PlaneBlockOffset(BlockOffset { x: 1, y: 0 });
    let d = block_dims(BlockSize::BLOCK_4X16, 1, 1, 1, bo, 8, 8);
    assert_eq!(d, BlockDims { width: 4, height: 8, rows: 8, cols: 4 });
  }
}
