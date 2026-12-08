// Copyright (c) 2019 Netflix, Inc.
// Copyright (c) 2019 Intel Corporation
// Copyright (c) 2016, Alliance for Open Media. All rights reserved.
//
// The hierarchical and integer motion search is derived from code under the
// BSD 2 Clause License and the Alliance for Open Media Patent License 1.0.
// The temporal subpixel search, partitioning and prediction are derived from
// code under the BSD 3-Clause Clear License and the same patent license.
// The licenses are available at https://www.aomedia.org/license/software-license,
// https://www.aomedia.org/license and https://www.aomedia.org/license/patent-license.

use crate::cpu_features::CpuFeatureLevel;
use crate::dist::get_sad;
use crate::frame::{AsRegion, Frame, Plane, PlaneOffset};
use crate::mc::{put_8tap, FilterMode, MotionVector};
use crate::tiling::Area;
use crate::util::{CastFromPrimitive, Pixel};

pub(super) struct Source<T: Pixel> {
  native: Vec<Plane<T>>,
  pyramid: [Plane<u8>; 3],
  depth: usize,
  cpu: CpuFeatureLevel,
}

impl<T: Pixel> Source<T> {
  pub(super) fn new(
    frame: &Frame<T>, width: usize, height: usize, bit_depth: usize,
    cpu: CpuFeatureLevel,
  ) -> Self {
    // SAH: svt_aom_downsample_filtering_input_picture uses edge-extended source pictures.
    let mut native = Vec::new();
    for p in &frame.planes {
      if p.cfg.width == 0 || p.cfg.height == 0 {
        break;
      }
      let w = width.div_ceil(1 << p.cfg.xdec);
      let h = height.div_ceil(1 << p.cfg.ydec);
      // Space for an entire partial superblock and the interpolation kernel.
      let mut copy = Plane::new(w, h, p.cfg.xdec, p.cfg.ydec, 96, 96);
      let stride = copy.cfg.stride;
      for (to, from) in copy
        .data_origin_mut()
        .chunks_mut(stride)
        .zip(p.data_origin().chunks(p.cfg.stride))
        .take(h)
      {
        to[..w].copy_from_slice(&from[..w]);
      }
      copy.pad(width, height);
      native.push(copy);
    }
    // SAH: svt_aom_motion_estimation_b64 aligns the picture to 8 for edge HME blocks.
    let (w, h) = (width.next_multiple_of(8), height.next_multiple_of(8));
    let mut full = Plane::new(w, h, 0, 0, 96, 96);
    let stride = full.cfg.stride;
    for (to, from) in full
      .data_origin_mut()
      .chunks_mut(stride)
      .zip(native[0].data_origin().chunks(native[0].cfg.stride))
      .take(h)
    {
      for (out, &sample) in to[..w].iter_mut().zip(from) {
        *out = (u32::cast_from(sample) >> (bit_depth - 8)) as u8;
      }
    }
    full.pad(w, h);
    let half = downsample(&full);
    let quarter = downsample(&half);
    Self { native, pyramid: [full, half, quarter], depth: bit_depth, cpu }
  }
}

// SAH: svt_aom_downsample_2d_c averages and rounds each 2x2 at each pyramid level.
fn downsample(src: &Plane<u8>) -> Plane<u8> {
  let (w, h) = (src.cfg.width / 2, src.cfg.height / 2);
  let mut dst = Plane::new(w, h, 0, 0, 32, 32);
  let stride = dst.cfg.stride;
  let rows = src.data_origin();
  for (y, row) in dst.data_origin_mut().chunks_mut(stride).take(h).enumerate()
  {
    let start = 2 * y * src.cfg.stride;
    let upper = &rows[start..];
    let lower = &upper[src.cfg.stride..];
    for (x, v) in row[..w].iter_mut().enumerate() {
      let i = x * 2;
      *v = ((u16::from(upper[i])
        + u16::from(upper[i + 1])
        + u16::from(lower[i])
        + u16::from(lower[i + 1])
        + 2)
        >> 2) as u8;
    }
  }
  dst.pad(w, h);
  dst
}

#[derive(Copy, Clone)]
struct Window {
  x: isize,
  y: isize,
  w: usize,
  h: usize,
}

impl Window {
  // SAH: hme_level_0, hme_l1_window and integer_search_b64 crop candidate origins, then round width down.
  fn crop(mut self, x: usize, y: usize, p: &Plane<u8>, border: usize) -> Self {
    let rx = (x as isize + self.x)
      .clamp(1 - border as isize, p.cfg.width as isize - 1);
    let ry = (y as isize + self.y)
      .clamp(1 - border as isize, p.cfg.height as isize - 1);
    self.x = rx - x as isize;
    self.y = ry - y as isize;
    self.w = self.w.min((p.cfg.width as isize - rx) as usize);
    self.h = self.h.min((p.cfg.height as isize - ry) as usize);
    if self.w >= 8 {
      self.w &= !7;
    }
    self
  }
}

fn rect(x: isize, y: isize, width: usize, height: usize) -> Area {
  Area::Rect { x, y, width, height }
}

fn sad_search(
  src: &Plane<u8>, reference: &Plane<u8>, x: usize, y: usize, w: usize,
  h: usize, window: Window, cpu: CpuFeatureLevel,
) -> (u32, MotionVector) {
  let src = src.region(rect(x as isize, y as isize, w, h));
  let mut best = (u32::MAX, MotionVector::default());
  for dy in window.y..window.y + window.h as isize {
    for dx in window.x..window.x + window.w as isize {
      let dst = reference.region(rect(x as isize + dx, y as isize + dy, w, h));
      let sad = get_sad(&src, &dst, w, h, 8, cpu);
      if sad < best.0 {
        best = (sad, MotionVector { row: dy as i16, col: dx as i16 });
      }
    }
  }
  best
}

fn alternating_sad(
  src: &Plane<u8>, reference: &Plane<u8>, x: usize, y: usize, w: usize,
  h: usize, mv: MotionVector,
) -> u32 {
  let a = src.slice(PlaneOffset { x: x as isize, y: y as isize });
  let b = reference.slice(PlaneOffset {
    x: x as isize + mv.col as isize,
    y: y as isize + mv.row as isize,
  });
  (0..h)
    .step_by(2)
    .map(|j| {
      a[j][..w]
        .iter()
        .zip(&b[j][..w])
        .map(|(&x, &y)| u32::from(x.abs_diff(y)))
        .sum::<u32>()
    })
    .sum()
}

fn search_center<T: Pixel>(
  src: &Source<T>, reference: &Source<T>, x: usize, y: usize, distance: usize,
) -> MotionVector {
  let (w, h) = (
    (src.pyramid[0].cfg.width - x).min(64),
    (src.pyramid[0].cfg.height - y).min(64),
  );
  // SAH: tf_set_me_hme_params_oq selects HME levels 0 and 1 at preset 0 (four regions, full SAD).
  // SAH: get_hme_l0_search_area scales temporal distance by 5/8, then rounds horizontal search size up to 16.
  let range_y = (8 * (5 * distance).div_ceil(8)).min(16);
  let range_x = 16;
  let mut best = (u32::MAX, MotionVector::default());
  let mut refined = arrayvec::ArrayVec::<MotionVector, 4>::new();
  for sy in 0..2 {
    for sx in 0..2 {
      let window = Window {
        x: (sx - 1) * range_x as isize,
        y: (sy - 1) * range_y as isize,
        w: range_x,
        h: range_y,
      }
      .crop(x / 4, y / 4, &reference.pyramid[2], 16);
      let (_, coarse) = sad_search(
        &src.pyramid[2],
        &reference.pyramid[2],
        x / 4,
        y / 4,
        w / 4,
        h / 4,
        window,
        src.cpu,
      );
      // SAH: hme_level_1_dedup uses raster ties in each 16x16 half-resolution window.
      // Visiting overlapping candidates again yields the same winner under the strict comparison,
      // so a repeated coarse vector cannot change the result.
      if refined.contains(&coarse) {
        continue;
      }
      refined.push(coarse);
      let window = Window {
        x: 2 * coarse.col as isize - 8,
        y: 2 * coarse.row as isize - 8,
        w: 16,
        h: 16,
      }
      .crop(x / 2, y / 2, &reference.pyramid[1], 32);
      let (sad, mv) = sad_search(
        &src.pyramid[1],
        &reference.pyramid[1],
        x / 2,
        y / 2,
        w / 2,
        h / 2,
        window,
        src.cpu,
      );
      if sad < best.0 {
        best = (sad, mv * 2i16);
      }
    }
  }
  // SAH: check_00_center compares every other row and prefers zero on ties for reference pictures.
  let mut mv = best.1;
  let full = &reference.pyramid[0];
  mv.col = (mv.col as isize)
    .clamp(-63 - x as isize, full.cfg.width as isize - 1 - x as isize)
    as i16;
  mv.row = (mv.row as isize)
    .clamp(-63 - y as isize, full.cfg.height as isize - 1 - y as isize)
    as i16;
  if !mv.is_zero()
    && alternating_sad(
      &src.pyramid[0],
      full,
      x,
      y,
      w,
      h,
      MotionVector::default(),
    ) <= alternating_sad(&src.pyramid[0], full, x, y, w, h, mv)
  {
    MotionVector::default()
  } else {
    mv
  }
}

#[derive(Clone, Copy)]
struct Match {
  mv: MotionVector,
  error: u64,
}

impl Match {
  const EMPTY: Self =
    Self { mv: MotionVector { row: 0, col: 0 }, error: u64::MAX };
  fn update(&mut self, mv: MotionVector, error: u64) {
    if error < self.error {
      *self = Self { mv, error };
    }
  }
}

struct IntegerMatches {
  b64: Match,
  b32: [Match; 4],
  b16: [Match; 16],
  b8: [Match; 64],
}

// SAH: open_loop_me_fullpel_search_sblock adds the same candidate's 8x8 SADs for every parent partition.
fn integer_matches<T: Pixel>(
  src: &Source<T>, reference: &Source<T>, x: usize, y: usize, distance: usize,
) -> IntegerMatches {
  let center = search_center(src, reference, x, y, distance);
  let src = &src.pyramid[0];
  let reference = &reference.pyramid[0];
  // SAH: integer_search_b64 uses actual picture distance for MCTF and caps the full search at 32x32.
  let range = (16 * distance).min(32);
  let window = Window {
    x: center.col as isize - (range / 2) as isize,
    y: center.row as isize - (range / 2) as isize,
    w: range,
    h: range,
  }
  .crop(x, y, reference, 64);
  let mut best = IntegerMatches {
    b64: Match::EMPTY,
    b32: [Match::EMPTY; 4],
    b16: [Match::EMPTY; 16],
    b8: [Match::EMPTY; 64],
  };
  let source = src.slice(PlaneOffset { x: x as isize, y: y as isize });
  for dy in window.y..window.y + window.h as isize {
    for dx in window.x..window.x + window.w as isize {
      let mv = MotionVector { row: dy as i16 * 8, col: dx as i16 * 8 };
      let ref_slice = reference
        .slice(PlaneOffset { x: x as isize + dx, y: y as isize + dy });
      let mut costs16 = [0u32; 16];
      for by in 0..8 {
        // Eight rows of absolute differences fit in 16-bit columns.
        let mut columns = [0u16; 64];
        for yy in 0..8 {
          let a = &source[8 * by + yy][..64];
          let b = &ref_slice[8 * by + yy][..64];
          for ((c, &s), &r) in columns.iter_mut().zip(a).zip(b) {
            *c += u16::from(s.abs_diff(r));
          }
        }
        for (bx, cols) in columns.chunks_exact(8).enumerate() {
          let v = cols.iter().map(|&c| u32::from(c)).sum::<u32>();
          best.b8[by * 8 + bx].update(mv, v.into());
          costs16[by / 2 * 4 + bx / 2] += v;
        }
      }
      let mut costs32 = [0u32; 4];
      for (i, &v) in costs16.iter().enumerate() {
        best.b16[i].update(mv, v.into());
        costs32[i / 8 * 2 + i % 4 / 2] += v;
      }
      for (i, &v) in costs32.iter().enumerate() {
        best.b32[i].update(mv, v.into());
      }
      best.b64.update(mv, costs32.iter().sum::<u32>().into());
    }
  }
  best
}

pub(super) struct Prediction<T: Pixel> {
  pub(super) planes: [Vec<T>; 3],
  #[cfg(test)]
  pub(super) error64: u64,
  pub(super) split32: [bool; 4],
  pub(super) mv32: [MotionVector; 4],
  pub(super) error32: [u64; 4],
  pub(super) mv16: [[MotionVector; 4]; 4],
  pub(super) error16: [[u64; 4]; 4],
}

struct Search<'a, T: Pixel> {
  source: &'a Source<T>,
  reference: &'a Source<T>,
  tmp: Plane<T>,
  x: usize,
  y: usize,
}

impl<T: Pixel> Search<'_, T> {
  // SAH: svt_check_position uses regular interpolation for search; tf_32x32_inter_prediction
  // and tf_64x64_inter_prediction use sharp interpolation for final prediction.
  fn interpolate(
    &mut self, p: usize, x: usize, y: usize, n: usize, mv: MotionVector,
    mode: FilterMode,
  ) {
    let src = &self.reference.native[p];
    let (xd, yd) = (src.cfg.xdec, src.cfg.ydec);
    let (w, h) = (n >> xd, n >> yd);
    let (dx, dy) =
      ((i32::from(mv.col) * 2) >> xd, (i32::from(mv.row) * 2) >> yd);
    let pos = PlaneOffset {
      x: ((self.x + x) >> xd) as isize + (dx >> 4) as isize,
      y: ((self.y + y) >> yd) as isize + (dy >> 4) as isize,
    };
    put_8tap(
      &mut self.tmp.region_mut(rect(0, 0, w, h)),
      src.slice(pos),
      w,
      h,
      dx & 15,
      dy & 15,
      mode,
      mode,
      self.source.depth,
      self.source.cpu,
    );
  }

  fn variance(
    &self, x: usize, y: usize, px: usize, py: usize, n: usize,
  ) -> u64 {
    let src = self.source.native[0].slice(PlaneOffset {
      x: (self.x + x) as isize,
      y: (self.y + y) as isize,
    });
    let pred = self.tmp.slice(PlaneOffset { x: px as isize, y: py as isize });
    let mut sum = 0i64;
    let mut sse = 0i64;
    for j in 0..n {
      // A row of at most 64 twelve-bit differences fits in 32 bits.
      let (mut row_sum, mut row_sse) = (0i32, 0u32);
      for (&a, &b) in pred[j][..n].iter().zip(&src[j][..n]) {
        let d = i32::cast_from(a) - i32::cast_from(b);
        row_sum += d;
        row_sse += d.unsigned_abs() * d.unsigned_abs();
      }
      sum += i64::from(row_sum);
      sse += i64::from(row_sse);
    }
    // SAH: highbd_10_variance rounds SSE and signed sum separately before subtracting the squared mean.
    let shift = self.source.depth - 8;
    if shift > 0 {
      sse = (sse + (1 << (2 * shift - 1))) >> (2 * shift);
      sum = (sum + (1 << (shift - 1))) >> shift;
    }
    (sse - sum * sum / (n * n) as i64).max(0) as u64
  }

  fn refine(&mut self, x: usize, y: usize, n: usize, initial: Match) -> Match {
    let mut best = Match::EMPTY;
    // SAH: tf_subpel_search evaluates the seed, then the eight neighbours of each stage's winner, x-major.
    for step in [0, 4, 2, 1] {
      let base = if step == 0 { initial.mv } else { best.mv };
      for dx in -1..=1 {
        for dy in -1..=1 {
          if (step == 0) != (dx == 0 && dy == 0) {
            continue;
          }
          if best.error == 0 {
            return best;
          }
          let mv = MotionVector {
            col: base.col + step * dx,
            row: base.row + step * dy,
          };
          self.interpolate(0, x, y, n, mv, FilterMode::REGULAR);
          best.update(mv, self.variance(x, y, 0, 0, n));
        }
      }
    }
    best
  }

  fn emit(
    &mut self, out: &mut Prediction<T>, x: usize, y: usize, n: usize,
    mv: MotionVector, recompute_32: bool,
  ) {
    for p in 0..self.reference.native.len() {
      if out.planes[p].is_empty() {
        continue;
      }
      let cfg = &self.reference.native[p].cfg;
      let (xd, yd) = (cfg.xdec, cfg.ydec);
      self.interpolate(p, x, y, n, mv, FilterMode::SHARP);
      if p == 0 && recompute_32 {
        // SAH: convert_64x64_info_to_32x32_info measures four variances of the final sharp predictor.
        for i in 0..4 {
          let (px, py) = (i % 2 * 32, i / 2 * 32);
          out.error32[i] = self.variance(px, py, px, py, 32);
          out.mv32[i] = mv;
        }
      }
      let stride = 64 >> xd;
      let width = n >> xd;
      for (j, row) in self
        .tmp
        .data_origin()
        .chunks(self.tmp.cfg.stride)
        .take(n >> yd)
        .enumerate()
      {
        let start = ((y >> yd) + j) * stride + (x >> xd);
        out.planes[p][start..start + width].copy_from_slice(&row[..width]);
      }
    }
  }
}

// SAH: tf_controls sets pred_error_32x32_th to 8 * 32 * 32 for every frame type at preset 2.
const PRED_ERROR_32X32_TH: u64 = 8 * 32 * 32;

pub(super) fn predict<T: Pixel>(
  centre: &Source<T>, reference: &Source<T>, x: usize, y: usize,
  distance: usize, chroma: bool,
) -> Prediction<T> {
  let ints = integer_matches(centre, reference, x, y, distance);
  let mut search = Search {
    source: centre,
    reference,
    tmp: Plane::new(64, 64, 0, 0, 0, 0),
    x,
    y,
  };
  let root = search.refine(0, 0, 64, ints.b64);
  let mut out = Prediction {
    planes: std::array::from_fn(|p| {
      if p >= centre.native.len() || (p > 0 && !chroma) {
        return Vec::new();
      }
      let cfg = &centre.native[p].cfg;
      vec![T::cast_from(0u8); (64 >> cfg.xdec) * (64 >> cfg.ydec)]
    }),
    #[cfg(test)]
    error64: root.error,
    split32: [false; 4],
    mv32: [MotionVector::default(); 4],
    error32: [0; 4],
    mv16: [[MotionVector::default(); 4]; 4],
    error16: [[0; 4]; 4],
  };
  let quadrants: [Match; 4] = std::array::from_fn(|i| {
    search.refine(i % 2 * 32, i / 2 * 32, 32, ints.b32[i])
  });
  // SAH: produce_temporally_filtered_pic compares refined variance; preset 0 disables the integer-SAD 64-only shortcut.
  if root.error * 14 < quadrants.iter().map(|m| m.error).sum::<u64>() * 16
    && root.error < (1 << 18)
  {
    search.emit(&mut out, 0, 0, 64, root.mv, true);
    return out;
  }
  for (q, quad) in quadrants.into_iter().enumerate() {
    let (qx, qy) = (q % 2 * 32, q / 2 * 32);
    out.mv32[q] = quad.mv;
    out.error32[q] = quad.error;
    // SAH: produce_temporally_filtered_pic keeps a 32x32 whole below tf_ctrls.pred_error_32x32_th.
    if quad.error < PRED_ERROR_32X32_TH {
      search.emit(&mut out, qx, qy, 32, quad.mv, false);
      continue;
    }
    let mut sub16 = [Match::EMPTY; 4];
    let mut sub8 = [[Match::EMPTY; 4]; 4];
    let mut split16 = [false; 4];
    for i in 0..4 {
      let (sx, sy) = (qx + i % 2 * 16, qy + i / 2 * 16);
      sub16[i] = search.refine(sx, sy, 16, ints.b16[sy / 16 * 4 + sx / 16]);
      for j in 0..4 {
        let (tx, ty) = (sx + j % 2 * 8, sy + j / 2 * 8);
        sub8[i][j] = search.refine(tx, ty, 8, ints.b8[ty / 8 * 8 + tx / 8]);
      }
      // SAH: derive_tf_32x32_block_split_flag replaces a split 16's error with its four 8x8 errors, keeping its MV.
      let sum8 = sub8[i].iter().map(|m| m.error).sum::<u64>();
      split16[i] = sub16[i].error * 8 >= sum8 * 16;
      out.error16[q][i] = if split16[i] { sum8 } else { sub16[i].error };
      out.mv16[q][i] = sub16[i].mv;
    }
    out.split32[q] =
      quad.error * 14 >= out.error16[q].iter().sum::<u64>() * 16;
    if !out.split32[q] {
      search.emit(&mut out, qx, qy, 32, quad.mv, false);
      continue;
    }
    for i in 0..4 {
      let (sx, sy) = (qx + i % 2 * 16, qy + i / 2 * 16);
      if split16[i] {
        for (j, child) in sub8[i].iter().enumerate() {
          search.emit(
            &mut out,
            sx + j % 2 * 8,
            sy + j / 2 * 8,
            8,
            child.mv,
            false,
          );
        }
      } else {
        search.emit(&mut out, sx, sy, 16, sub16[i].mv, false);
      }
    }
  }
  out
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::frame::FrameAlloc;
  use crate::prelude::ChromaSampling;

  fn motion_fixture<T: Pixel>(
    moving: bool, sampling: ChromaSampling, depth: usize,
  ) -> Source<T> {
    let texture = |x: i32, y: i32| {
      let (x, y) = (x.clamp(0, 127), y.clamp(0, 127));
      (x * 29 + y * 17 + x * y % 71 + (x ^ y) * 9) & 255
    };
    let mut frame = Frame::<T>::new(128, 128, sampling);
    for (p, plane) in frame
      .planes
      .iter_mut()
      .enumerate()
      .take(if sampling == ChromaSampling::Cs400 { 1 } else { 3 })
    {
      let cfg = &plane.cfg;
      let (xd, yd, stride) = (cfg.xdec, cfg.ydec, cfg.stride);
      for (y, row) in
        plane.data_origin_mut().chunks_mut(stride).take(128 >> yd).enumerate()
      {
        for (x, sample) in row[..128 >> xd].iter_mut().enumerate() {
          let (lx, ly) = ((x << xd) as i32, (y << yd) as i32);
          let dx = (lx / 16 + ly / 32) % 3 - 1;
          let dy = (ly / 16 + lx / 32) % 3 - 1;
          let value = if moving {
            (3 * texture(lx + 3 * dx, ly + 2 * dy)
              + texture(lx + 3 * dx + 1, ly + 2 * dy)
              + 2)
              >> 2
          } else {
            texture(lx, ly)
          };
          let value = if depth == 10 {
            value * 4 + ((x + y + p + usize::from(moving)) & 3) as i32
          } else {
            value
          };
          *sample = T::cast_from(value);
        }
      }
    }
    Source::new(&frame, 128, 128, depth, CpuFeatureLevel::default())
  }

  fn checksum<T: Pixel>(pixels: &[T]) -> u64 {
    pixels.iter().fold(0u64, |hash, &p| {
      hash.wrapping_mul(31).wrapping_add(u64::from(u32::cast_from(p)))
    })
  }

  #[test]
  fn temporal_filter_motion_reference() {
    let source = motion_fixture::<u8>(false, ChromaSampling::Cs400, 8);
    let reference = motion_fixture::<u8>(true, ChromaSampling::Cs400, 8);
    // SAH: svt_aom_motion_estimation_b64, tf_subpel_search and tf_32x32_inter_prediction.
    // The reference ran the same moving texture through its native search and convolution.
    for (x, y, distance, error, expected_checksum) in [
      (0, 0, 1, 30_524_572, 1_023_748_479_723_846_559u64),
      (0, 64, 2, 28_609_820, 3_020_281_651_051_911_018),
      (64, 0, 3, 31_169_675, 5_825_222_548_730_605_166),
      (64, 64, 4, 28_617_203, 14_764_022_947_259_936_473),
    ] {
      let pred = predict(&source, &reference, x, y, distance, false);
      assert_eq!(pred.error64, error);
      assert_eq!(pred.split32, [true; 4]);
      assert_eq!(checksum(&pred.planes[0]), expected_checksum);
    }

    // SAH: convert_64x64_info_to_32x32_info measures four final variances when the 64x64 wins.
    let mut translated = Frame::<u8>::new(128, 128, ChromaSampling::Cs400);
    let dst = &mut translated.planes[0];
    let stride = dst.cfg.stride;
    for (y, row) in
      dst.data_origin_mut().chunks_mut(stride).take(128).enumerate()
    {
      for (x, sample) in row[..128].iter_mut().enumerate() {
        let input = source.native[0].p((x + 2).min(127), (y + 1).min(127));
        *sample = (i32::from(input) + ((x + 2 * y) % 3) as i32 - 1)
          .clamp(0, 255) as u8;
      }
    }
    let translated =
      Source::new(&translated, 128, 128, 8, CpuFeatureLevel::default());
    let pred = predict(&source, &translated, 64, 64, 3, false);
    assert_eq!(pred.error64, 2721);
    assert_eq!(pred.split32, [false; 4]);
    assert_eq!(pred.error32, [679, 679, 681, 682]);
    assert_eq!(pred.mv32, [MotionVector { col: -16, row: -8 }; 4]);
    assert_eq!(checksum(&pred.planes[0]), 14_873_990_296_013_878_681);
  }

  #[test]
  fn temporal_filter_motion_keeps_small_error_32x32_whole() {
    // SAH: produce_temporally_filtered_pic skips the 16x16 and 8x8 searches of a 32x32 whose
    // error is below pred_error_32x32_th, so it is never split even where zero-error children
    // would satisfy derive_tf_32x32_block_split_flag.
    let source = motion_fixture::<u8>(false, ChromaSampling::Cs400, 8);
    let moving = motion_fixture::<u8>(true, ChromaSampling::Cs400, 8);
    let mut mixed = Frame::<u8>::new(128, 128, ChromaSampling::Cs400);
    let dst = &mut mixed.planes[0];
    let stride = dst.cfg.stride;
    for (y, row) in
      dst.data_origin_mut().chunks_mut(stride).take(128).enumerate()
    {
      for (x, sample) in row[..128].iter_mut().enumerate() {
        let from = if x < 32 && y < 32 { &source } else { &moving };
        *sample = from.native[0].p(x, y);
      }
    }
    let mixed = Source::new(&mixed, 128, 128, 8, CpuFeatureLevel::default());
    let pred = predict(&source, &mixed, 0, 0, 1, false);
    assert_eq!(pred.error32[0], 0);
    assert!(pred.error32[1..].iter().all(|&e| e >= PRED_ERROR_32X32_TH));
    assert_eq!(pred.split32, [false, true, true, true]);
    assert_eq!(pred.mv32[0], MotionVector::default());
  }

  #[test]
  fn temporal_filter_motion_highbd_reference() {
    for (sampling, x, y, distance, error, hashes) in [
      (
        ChromaSampling::Cs420,
        0,
        0,
        1,
        30_520_823,
        [12984497495099709091u64, 14141065924629463424, 1192230920445431480],
      ),
      (
        ChromaSampling::Cs444,
        64,
        64,
        4,
        28_620_264,
        [18381678530726716237, 17267969182865145113, 12235786736999888494],
      ),
    ] {
      let source = motion_fixture::<u16>(false, sampling, 10);
      let reference = motion_fixture::<u16>(true, sampling, 10);
      let pred = predict(&source, &reference, x, y, distance, true);
      assert_eq!(pred.error64, error);
      assert_eq!(pred.planes.each_ref().map(|p| checksum(p)), hashes);
    }
  }
}
