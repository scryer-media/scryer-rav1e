// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Overlapped block motion compensation: the neighbours that overlap a
//! block, their predictions, the blend, and the OBMC motion refinement.

use arrayvec::ArrayVec;

use crate::context::{BlockOffset, TileBlockOffset, MI_SIZE};
use crate::cpu_features::CpuFeatureLevel;
use crate::encoder::FrameInvariants;
use crate::frame::*;
use crate::mc::{regular_4tap_kernel, FilterMode, MotionVector};
use crate::partition::{BlockSize, RefType, RefType::INTRA_FRAME};
use crate::predict::PredictionMode;
use crate::tiling::*;
use crate::util::*;

// libaom: obmc_mask_1 .. obmc_mask_32. Weight of the block's own prediction,
// out of 64, by distance from the shared edge.
const OBMC_MASK_1: [u8; 1] = [64];
const OBMC_MASK_2: [u8; 2] = [45, 64];
const OBMC_MASK_4: [u8; 4] = [39, 50, 59, 64];
const OBMC_MASK_8: [u8; 8] = [36, 42, 48, 53, 57, 61, 64, 64];
const OBMC_MASK_16: [u8; 16] =
  [34, 37, 40, 43, 46, 49, 52, 54, 56, 58, 60, 61, 64, 64, 64, 64];
const OBMC_MASK_32: [u8; 32] = [
  33, 35, 36, 38, 40, 41, 43, 44, 45, 47, 48, 50, 51, 52, 53, 55, 56, 57, 58,
  59, 60, 60, 61, 62, 64, 64, 64, 64, 64, 64, 64, 64,
];

/// The OBMC blend weights for an overlap of `len` samples.
///
/// libaom: av1_get_obmc_mask
pub fn obmc_mask(len: usize) -> &'static [u8] {
  match len {
    1 => &OBMC_MASK_1,
    2 => &OBMC_MASK_2,
    4 => &OBMC_MASK_4,
    8 => &OBMC_MASK_8,
    16 => &OBMC_MASK_16,
    32 => &OBMC_MASK_32,
    _ => unreachable!("no OBMC mask of length {len}"),
  }
}

/// One inter neighbour along an edge of the block.
#[derive(Clone, Copy, Debug)]
pub struct Overlap {
  /// Start along the shared edge, in 4x4 units from the block origin.
  pub offset: usize,
  /// Length along the shared edge, in 4x4 units.
  pub len: usize,
  pub ref_frame: RefType,
  pub mv: MotionVector,
  /// Interpolation filters, vertical then horizontal.
  pub filters: [FilterMode; 2],
}

/// The inter neighbours above and to the left that overlap a block.
#[derive(Clone, Debug, Default)]
pub struct Overlaps {
  pub above: ArrayVec<Overlap, 4>,
  pub left: ArrayVec<Overlap, 4>,
}

// libaom: max_neighbor_obmc
const MAX_NEIGHBOR_OBMC: [usize; 6] = [0, 1, 2, 3, 4, 4];

impl Overlaps {
  /// Collect the overlapping neighbours inside the tile.
  ///
  /// libaom: foreach_overlappable_nb_above, foreach_overlappable_nb_left
  pub fn new(
    blocks: &TileBlocks<'_>, bo: TileBlockOffset, bsize: BlockSize,
  ) -> Self {
    let mut overlaps = Self::default();
    let (x, y) = (bo.0.x, bo.0.y);
    let (bw, bh) = (bsize.width_mi(), bsize.height_mi());
    if y > 0 {
      let end = (x + bw).min(blocks.cols());
      let max = MAX_NEIGHBOR_OBMC[bsize.width_mi_log2()];
      let mut col = x;
      while col < end && overlaps.above.len() < max {
        let mut nb = &blocks[y - 1][col];
        let mut step = nb.bsize.width_mi().min(16);
        // A 4-wide neighbour is half of a pair; the right one carries chroma.
        if step == 1 {
          col &= !1;
          nb = &blocks[y - 1][col + 1];
          step = 2;
        }
        if nb.ref_frames[0] > INTRA_FRAME {
          overlaps.above.push(Overlap {
            offset: col - x,
            len: bw.min(step),
            ref_frame: nb.ref_frames[0],
            mv: nb.mv[0],
            filters: nb.interp_filters,
          });
        }
        col += step;
      }
    }
    if x > 0 {
      let end = (y + bh).min(blocks.rows());
      let max = MAX_NEIGHBOR_OBMC[bsize.height_mi_log2()];
      let mut row = y;
      while row < end && overlaps.left.len() < max {
        let mut nb = &blocks[row][x - 1];
        let mut step = nb.bsize.height_mi().min(16);
        if step == 1 {
          row &= !1;
          nb = &blocks[row + 1][x - 1];
          step = 2;
        }
        if nb.ref_frames[0] > INTRA_FRAME {
          overlaps.left.push(Overlap {
            offset: row - y,
            len: bh.min(step),
            ref_frame: nb.ref_frames[0],
            mv: nb.mv[0],
            filters: nb.interp_filters,
          });
        }
        row += step;
      }
    }
    overlaps
  }
}

/// Rows of the above overlap and columns of the left overlap, in luma.
///
/// libaom: av1_build_obmc_inter_prediction
fn overlap_dims(bsize: BlockSize) -> (usize, usize) {
  (bsize.height().min(64) >> 1, bsize.width().min(64) >> 1)
}

/// Whether a plane blends its above neighbours.
///
/// dav1d: obmc (chroma needs w + h >= 16); libaom: av1_skip_u4x4_pred_in_obmc
fn plane_blends_above(
  p: usize, bsize: BlockSize, xdec: usize, ydec: usize,
) -> bool {
  p == 0 || (bsize.width() >> xdec) + (bsize.height() >> ydec) >= 16
}

/// Predictions of the neighbours' motion over the overlap regions.
///
/// libaom: av1_build_prediction_by_above_preds,
/// av1_build_prediction_by_left_preds
pub struct ObmcPreds<T: Pixel> {
  above: ArrayVec<Plane<T>, 3>,
  left: ArrayVec<Plane<T>, 3>,
}

impl<T: Pixel> ObmcPreds<T> {
  pub fn new(
    fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, overlaps: &Overlaps,
    bo: TileBlockOffset, bsize: BlockSize, num_planes: usize,
  ) -> Self {
    let (above_h, left_w) = overlap_dims(bsize);
    let mut above = ArrayVec::new();
    let mut left = ArrayVec::new();
    for p in 0..num_planes {
      let &PlaneConfig { xdec, ydec, .. } = ts.rec.planes[p].plane_cfg;
      let tile_rect = ts.tile_rect().decimated(xdec, ydec);
      let mut plane = Plane::new(
        bsize.width() >> xdec,
        (above_h >> ydec).max(1),
        0,
        0,
        0,
        0,
      );
      if plane_blends_above(p, bsize, xdec, ydec) {
        for ov in &overlaps.above {
          let at =
            TileBlockOffset(BlockOffset { x: bo.0.x + ov.offset, ..bo.0 });
          let w = (ov.len * MI_SIZE) >> xdec;
          let mut dst = plane.region_mut(Area::Rect {
            x: ((ov.offset * MI_SIZE) >> xdec) as isize,
            y: 0,
            width: w,
            height: above_h >> ydec,
          });
          PredictionMode::NEWMV.predict_inter_single(
            fi,
            tile_rect,
            p,
            at.plane_offset(ts.rec.planes[p].plane_cfg),
            &mut dst,
            w,
            above_h >> ydec,
            ov.ref_frame,
            ov.mv,
            ov.filters,
          );
        }
      }
      above.push(plane);

      let mut plane = Plane::new(
        (left_w >> xdec).max(1),
        bsize.height() >> ydec,
        0,
        0,
        0,
        0,
      );
      for ov in &overlaps.left {
        let at =
          TileBlockOffset(BlockOffset { y: bo.0.y + ov.offset, ..bo.0 });
        let h = (ov.len * MI_SIZE) >> ydec;
        let mut dst = plane.region_mut(Area::Rect {
          x: 0,
          y: ((ov.offset * MI_SIZE) >> ydec) as isize,
          width: left_w >> xdec,
          height: h,
        });
        PredictionMode::NEWMV.predict_inter_single(
          fi,
          tile_rect,
          p,
          at.plane_offset(ts.rec.planes[p].plane_cfg),
          &mut dst,
          left_w >> xdec,
          h,
          ov.ref_frame,
          ov.mv,
          ov.filters,
        );
      }
      left.push(plane);
    }
    Self { above, left }
  }

  /// Blend the neighbour predictions into the block's own prediction of
  /// plane `p`: the above neighbours first, then the left ones.
  ///
  /// libaom: av1_build_obmc_inter_prediction; dav1d: obmc
  pub fn blend(
    &self, p: usize, dst: &mut PlaneRegionMut<'_, T>, overlaps: &Overlaps,
    bsize: BlockSize, cpu: CpuFeatureLevel,
  ) {
    let &PlaneConfig { xdec, ydec, .. } = dst.plane_cfg;
    let (above_h, left_w) = overlap_dims(bsize);
    if plane_blends_above(p, bsize, xdec, ydec) {
      let h = above_h >> ydec;
      for ov in &overlaps.above {
        let x = (ov.offset * MI_SIZE) >> xdec;
        let w = (ov.len * MI_SIZE) >> xdec;
        let tmp = self.above[p].region(Area::Rect {
          x: x as isize,
          y: 0,
          width: w,
          height: h,
        });
        let mut d = dst.subregion_mut(Area::Rect {
          x: x as isize,
          y: 0,
          width: w,
          height: h,
        });
        blend_h(&mut d, &tmp, w, h, cpu);
      }
    }
    let w = left_w >> xdec;
    for ov in &overlaps.left {
      let y = (ov.offset * MI_SIZE) >> ydec;
      let h = (ov.len * MI_SIZE) >> ydec;
      let tmp = self.left[p].region(Area::Rect {
        x: 0,
        y: y as isize,
        width: w,
        height: h,
      });
      let mut d = dst.subregion_mut(Area::Rect {
        x: 0,
        y: y as isize,
        width: w,
        height: h,
      });
      blend_v(&mut d, &tmp, w, h, cpu);
    }
  }
}

#[inline(always)]
fn blend_px<T: Pixel>(own: T, nb: T, m: u8) -> T {
  let (own, nb, m) = (i32::cast_from(own), i32::cast_from(nb), i32::from(m));
  T::cast_from((own * m + nb * (64 - m) + 32) >> 6)
}

/// Blend an above neighbour over the top `h * 3 / 4` rows.
///
/// dav1d: blend_h_c; libaom: aom_blend_a64_vmask
pub fn blend_h<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, tmp: &PlaneRegion<'_, T>, w: usize,
  h: usize, cpu: CpuFeatureLevel,
) {
  #[cfg(asm_neon)]
  if crate::asm::aarch64::obmc::blend_h(dst, tmp, w, h, cpu) {
    return;
  }
  #[cfg(nasm_x86_64)]
  if crate::asm::x86::obmc::blend_h(dst, tmp, w, h, cpu) {
    return;
  }
  let _ = cpu;
  let mask = obmc_mask(h);
  for r in 0..(h * 3) >> 2 {
    let m = mask[r];
    let (d, t) = (&mut dst[r][..w], &tmp[r][..w]);
    for (d, &t) in d.iter_mut().zip(t) {
      *d = blend_px(*d, t, m);
    }
  }
}

/// Blend a left neighbour over the left `w * 3 / 4` columns.
///
/// dav1d: blend_v_c; libaom: aom_blend_a64_hmask
pub fn blend_v<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, tmp: &PlaneRegion<'_, T>, w: usize,
  h: usize, cpu: CpuFeatureLevel,
) {
  #[cfg(asm_neon)]
  if crate::asm::aarch64::obmc::blend_v(dst, tmp, w, h, cpu) {
    return;
  }
  #[cfg(nasm_x86_64)]
  if crate::asm::x86::obmc::blend_v(dst, tmp, w, h, cpu) {
    return;
  }
  let _ = cpu;
  let mask = &obmc_mask(w)[..(w * 3) >> 2];
  for r in 0..h {
    let (d, t) = (&mut dst[r][..mask.len()], &tmp[r][..mask.len()]);
    for ((d, &t), &m) in d.iter_mut().zip(t).zip(mask) {
      *d = blend_px(*d, t, m);
    }
  }
}

/// The source weighted against the neighbour predictions, so a candidate
/// prediction `P` of the block scores `wsrc - mask * P` (scaled by 64 * 64).
///
/// libaom: calc_target_weighted_pred
pub struct TargetWeighted {
  wsrc: Vec<i32>,
  mask: Vec<i32>,
  /// Row stride: the block width.
  stride: usize,
  /// Visible width and height inside the frame.
  w: usize,
  h: usize,
  bit_depth: usize,
}

impl TargetWeighted {
  pub fn new<T: Pixel>(
    src: &PlaneRegion<'_, T>, preds: &ObmcPreds<T>, overlaps: &Overlaps,
    bsize: BlockSize, bit_depth: usize,
  ) -> Self {
    let (bw, bh) = (bsize.width(), bsize.height());
    let mut wsrc = vec![0i32; bw * bh];
    let mut mask = vec![64i32; bw * bh];
    let (above_h, left_w) = overlap_dims(bsize);

    if !overlaps.above.is_empty() {
      let mask1d = obmc_mask(above_h);
      let tmp = preds.above[0].as_region();
      for ov in &overlaps.above {
        let cols = ov.offset * MI_SIZE..(ov.offset + ov.len) * MI_SIZE;
        for (row, &m0) in mask1d.iter().enumerate() {
          let m1 = 64 - i32::from(m0);
          for col in cols.clone() {
            wsrc[row * bw + col] = m1 * i32::cast_from(tmp[row][col]);
            mask[row * bw + col] = i32::from(m0);
          }
        }
      }
    }

    for (w, m) in wsrc.iter_mut().zip(mask.iter_mut()) {
      *w *= 64;
      *m *= 64;
    }

    if !overlaps.left.is_empty() {
      let mask1d = obmc_mask(left_w);
      let tmp = preds.left[0].as_region();
      for ov in &overlaps.left {
        for row in ov.offset * MI_SIZE..(ov.offset + ov.len) * MI_SIZE {
          for (col, &m0) in mask1d.iter().enumerate() {
            let m0 = i32::from(m0);
            let m1 = 64 - m0;
            let i = row * bw + col;
            wsrc[i] =
              (wsrc[i] >> 6) * m0 + (i32::cast_from(tmp[row][col]) << 6) * m1;
            mask[i] = (mask[i] >> 6) * m0;
          }
        }
      }
    }

    let (w, h) = (bw.min(src.rect().width), bh.min(src.rect().height));
    for row in 0..h {
      for col in 0..w {
        let i = row * bw + col;
        wsrc[i] = i32::cast_from(src[row][col]) * 4096 - wsrc[i];
      }
    }
    Self { wsrc, mask, stride: bw, w, h, bit_depth }
  }

  /// `wsrc - mask * P` for each visible sample, at sample precision.
  fn residuals<'a, T: Pixel>(
    &'a self, pre: &'a PlaneRegion<'a, T>,
  ) -> impl Iterator<Item = i64> + 'a {
    (0..self.h).flat_map(move |row| {
      let at = row * self.stride;
      let wsrc = &self.wsrc[at..at + self.w];
      let mask = &self.mask[at..at + self.w];
      pre[row][..self.w].iter().zip(wsrc).zip(mask).map(|((&p, &w), &m)| {
        round_signed(
          i64::from(w) - i64::from(i32::cast_from(p)) * i64::from(m),
        )
      })
    })
  }

  /// libaom: aom_obmc_sad, aom_highbd_obmc_sad
  pub fn sad<T: Pixel>(&self, pre: &PlaneRegion<'_, T>) -> u64 {
    self.residuals(pre).map(i64::unsigned_abs).sum()
  }

  /// libaom: aom_obmc_variance, aom_highbd_10_obmc_variance,
  /// aom_highbd_12_obmc_variance
  pub fn variance<T: Pixel>(&self, pre: &PlaneRegion<'_, T>) -> u64 {
    let (mut sse, mut sum) = (0i64, 0i64);
    for d in self.residuals(pre) {
      sse += d * d;
      sum += d;
    }
    // Normalized to the 8-bit range above eight bits.
    let shift = 2 * (self.bit_depth - 8);
    if shift > 0 {
      sse = (sse + (1 << (shift - 1))) >> shift;
      sum = (sum + (1 << (shift / 2 - 1))) >> (shift / 2);
    }
    let n = (self.w * self.h) as i64;
    (sse - sum * sum / n).max(0) as u64
  }
}

/// libaom: ROUND_POWER_OF_TWO_SIGNED(v, 12)
#[inline(always)]
const fn round_signed(v: i64) -> i64 {
  if v < 0 {
    -((-v + 2048) >> 12)
  } else {
    (v + 2048) >> 12
  }
}

/// The prediction the OBMC sub-pixel search scores: the 4-tap regular kernel
/// in one rounded, clipped pass per direction, horizontal first. A zero
/// phase is the identity kernel, so whole-sample directions pass through.
///
/// libaom: aom_upsampled_pred, aom_highbd_upsampled_pred (USE_4_TAPS)
fn upsampled_pred_4tap<T: Pixel>(
  dst: &mut Plane<T>, src: PlaneSlice<'_, T>, w: usize, h: usize,
  col_frac: i32, row_frac: i32, bit_depth: usize,
) {
  let max = (1i32 << bit_depth) - 1;
  // libaom: ROUND_POWER_OF_TWO(sum, FILTER_BITS), then clip_pixel.
  let clip = |sum: i32| ((sum + 64) >> 7).clamp(0, max);
  let kx = regular_4tap_kernel(col_frac as usize);
  let ky = regular_4tap_kernel(row_frac as usize);
  let base = src.go_left(3).go_up(3);
  let mut mid = vec![0i32; w * (h + 7)];
  for r in 0..h + 7 {
    let row = &base[r];
    for c in 0..w {
      mid[r * w + c] =
        clip((0..8).map(|k| kx[k] * i32::cast_from(row[c + k])).sum());
    }
  }
  let mut out = dst.as_region_mut();
  for r in 0..h {
    for c in 0..w {
      let v = clip((0..8).map(|k| ky[k] * mid[(r + k) * w + c]).sum());
      out[r][c] = T::cast_from(v);
    }
  }
}

/// Refine a NEWMV motion vector for OBMC: a full-pel cross search over the
/// weighted target, then a sub-pel tree search scored with the 4-tap filter.
///
/// libaom (speed 2 profile): av1_single_motion_search
/// for OBMC_CAUSAL, av1_obmc_full_pixel_search with obmc_refining_search_sad,
/// av1_find_best_obmc_sub_pixel_tree_up; SAH: svt_aom_obmc_motion_refinement.
/// The motion vector rate uses this encoder's motion search rate model in
/// place of libaom's mv cost tables.
pub fn obmc_motion_search<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, preds: &ObmcPreds<T>,
  overlaps: &Overlaps, bo: TileBlockOffset, bsize: BlockSize,
  ref_frame: RefType, mv: MotionVector, ref_mv: MotionVector,
) -> MotionVector {
  let Some(ref rec) =
    fi.rec_buffer.frames[fi.ref_frames[ref_frame.to_index()] as usize]
  else {
    return mv;
  };
  let (bw, bh) = (bsize.width(), bsize.height());
  let src =
    ts.input_tile.planes[0].subregion(Area::BlockStartingAt { bo: bo.0 });
  let target =
    TargetWeighted::new(&src, preds, overlaps, bsize, fi.sequence.bit_depth);
  let frame_bo = ts.to_frame_block_offset(bo);
  let (x_min, x_max, y_min, y_max) =
    crate::me::get_mv_range(fi.w_in_b, fi.h_in_b, frame_bo, bw, bh);
  let in_range = |m: MotionVector| {
    (x_min..=x_max).contains(&(m.col as isize))
      && (y_min..=y_max).contains(&(m.row as isize))
  };
  let rate = |m: MotionVector| {
    u64::from(crate::me::get_mv_rate(m, ref_mv, fi.allow_high_precision_mv))
  };

  // Full pel: libaom obmc_refining_search_sad, range 8, no diagonals.
  let plane = &rec.frame.planes[0];
  let po = frame_bo.to_luma_plane_offset();
  // SAH: svt_aom_obmc_motion_refinement takes the block's lambda.
  let sad_lambda =
    (crate::rdo::md_me_lambda(fi, frame_bo, bsize) * 256.0 * 0.5) as u64;
  let full_cost = |m: MotionVector| {
    let pre = plane.region(Area::StartingAt {
      x: po.x + (m.col / 8) as isize,
      y: po.y + (m.row / 8) as isize,
    });
    256 * target.sad(&pre) + rate(m) * sad_lambda
  };
  // libaom: GET_MV_RAWPEL, then clamp_fullmv.
  let raw = |v: i16| ((i32::from(v) + 3 + i32::from(v >= 0)) >> 3) as isize;
  let full = |v: isize, lo: isize, hi: isize| {
    (v.clamp((lo + 7).div_euclid(8), hi.div_euclid(8)) * 8) as i16
  };
  let mut best = MotionVector {
    row: full(raw(mv.row), y_min, y_max),
    col: full(raw(mv.col), x_min, x_max),
  };
  let mut best_cost = full_cost(best);
  for _ in 0..8 {
    let mut site = None;
    for (r, c) in [(-8, 0), (0, -8), (0, 8), (8, 0)] {
      let m = MotionVector { row: best.row + r, col: best.col + c };
      if in_range(m) {
        let cost = full_cost(m);
        if cost < best_cost {
          best_cost = cost;
          site = Some(m);
        }
      }
    }
    match site {
      Some(m) => best = m,
      None => break,
    }
  }
  if fi.force_integer_mv != 0 {
    return best;
  }

  // Sub pel: libaom av1_find_best_obmc_sub_pixel_tree_up, scoring each
  // candidate with the 4-tap regular prediction (use_accurate_subpel_search
  // is USE_4_TAPS from speed 1), and one iteration per step
  // (subpel_iters_per_step is 1 from speed 2). The block is still predicted
  // with its own filters once the vector is chosen.
  let sse_lambda = crate::rdo::block_lambda(fi, frame_bo, bsize)
    / f64::from(1 << (2 * (fi.sequence.bit_depth - 8)));
  let mut tmp = Plane::new(bw, bh, 0, 0, 0, 0);
  let err = |m: MotionVector| -> f64 {
    if !in_range(m) {
      return f64::MAX;
    }
    let (row_frac, col_frac, pre) =
      PredictionMode::get_mv_params(plane, po, m);
    upsampled_pred_4tap(
      &mut tmp,
      pre,
      bw,
      bh,
      col_frac,
      row_frac,
      fi.sequence.bit_depth,
    );
    target.variance(&tmp.as_region()) as f64 + sse_lambda * rate(m) as f64
  };
  obmc_subpel_tree(best, fi.allow_high_precision_mv, err)
}

/// The OBMC sub-pel tree search from `start`, at libaom speed 2: the force
/// stop is EIGHTH_PEL, so the round count is 3, or 2 without high precision,
/// and one iteration per step, so each round checks only the four cardinal
/// points and one diagonal. `err` scores a candidate; the center is scored
/// first.
///
/// libaom: av1_find_best_obmc_sub_pixel_tree_up, obmc_first_level_check
fn obmc_subpel_tree(
  start: MotionVector, allow_hp: bool,
  mut err: impl FnMut(MotionVector) -> f64,
) -> MotionVector {
  let mut best = start;
  let mut best_err = err(best);
  let mut check = |m: MotionVector, best: &mut MotionVector| -> f64 {
    let e = err(m);
    if e < best_err {
      best_err = e;
      *best = m;
    }
    e
  };
  let rounds = 3 - usize::from(!allow_hp);
  let mut step = 4i16;
  for _ in 0..rounds {
    let center = best;
    // libaom: obmc_first_level_check
    let at = |r: i16, c: i16| MotionVector {
      row: center.row + r,
      col: center.col + c,
    };
    let left = check(at(0, -step), &mut best);
    let right = check(at(0, step), &mut best);
    let up = check(at(-step, 0), &mut best);
    let down = check(at(step, 0), &mut best);
    // libaom: get_best_diag_step
    let diag_row = if up <= down { -step } else { step };
    let diag_col = if left <= right { -step } else { step };
    check(at(diag_row, diag_col), &mut best);
    step >>= 1;
  }
  best
}

#[cfg(test)]
mod tests {
  use super::*;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;

  // dav1d: dav1d_obmc_masks, the neighbour's weight out of 64.
  const DAV1D_OBMC_MASKS: [u8; 64] = [
    0, 0, 19, 0, 25, 14, 5, 0, 28, 22, 16, 11, 7, 3, 0, 0, 30, 27, 24, 21, 18,
    15, 12, 10, 8, 6, 4, 3, 0, 0, 0, 0, 31, 29, 28, 26, 24, 23, 21, 20, 19,
    17, 16, 14, 13, 12, 11, 9, 8, 7, 6, 5, 4, 4, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0,
  ];

  #[test]
  fn masks_match_decoder_table() {
    for len in [2, 4, 8, 16, 32] {
      let own = obmc_mask(len);
      let theirs = &DAV1D_OBMC_MASKS[len..2 * len];
      for (i, (&m, &n)) in own.iter().zip(theirs).enumerate() {
        assert_eq!(m, 64 - n, "length {len}, sample {i}");
      }
    }
    assert_eq!(obmc_mask(1), &[64]);
  }

  #[test]
  fn overlap_dims_follow_block_size() {
    // AV1: the overlap covers half the block, capped at 32 samples.
    assert_eq!(overlap_dims(BlockSize::BLOCK_8X8), (4, 4));
    assert_eq!(overlap_dims(BlockSize::BLOCK_16X64), (32, 8));
    assert_eq!(overlap_dims(BlockSize::BLOCK_128X128), (32, 32));
    // dav1d: chroma blends the above neighbours when w + h >= 16.
    assert!(!plane_blends_above(1, BlockSize::BLOCK_8X8, 1, 1));
    assert!(!plane_blends_above(1, BlockSize::BLOCK_8X16, 1, 1));
    assert!(plane_blends_above(1, BlockSize::BLOCK_16X16, 1, 1));
    assert!(plane_blends_above(1, BlockSize::BLOCK_8X16, 1, 0));
    assert!(plane_blends_above(0, BlockSize::BLOCK_8X8, 1, 1));
  }

  #[test]
  fn blend_rounds_like_the_decoder() {
    // dav1d: blend_h_c, (dst * (64 - m) + tmp * m + 32) >> 6, over h * 3 / 4
    // rows; the last quarter keeps the block's own prediction.
    let cpu = CpuFeatureLevel::default();
    let mut rng = ChaChaRng::seed_from_u64(3);
    for (w, h) in [(8, 4), (16, 8), (32, 16), (64, 32)] {
      let own: Vec<u16> =
        (0..w * h).map(|_| rng.random_range(0..1024)).collect();
      let nb: Vec<u16> =
        (0..w * h).map(|_| rng.random_range(0..1024)).collect();
      let mut dst = Plane::<u16>::new(w, h, 0, 0, 0, 0);
      let mut tmp = Plane::<u16>::new(w, h, 0, 0, 0, 0);
      for y in 0..h {
        dst.as_region_mut()[y][..w].copy_from_slice(&own[y * w..][..w]);
        tmp.as_region_mut()[y][..w].copy_from_slice(&nb[y * w..][..w]);
      }
      blend_h(&mut dst.as_region_mut(), &tmp.as_region(), w, h, cpu);
      for y in 0..h {
        let m = u32::from(DAV1D_OBMC_MASKS[h + y]);
        for x in 0..w {
          let (a, b) = (u32::from(own[y * w + x]), u32::from(nb[y * w + x]));
          let want =
            if y < h * 3 / 4 { (a * (64 - m) + b * m + 32) >> 6 } else { a };
          assert_eq!(
            u32::from(dst.as_region()[y][x]),
            want,
            "{w}x{h} at {x},{y}"
          );
        }
      }
    }
  }

  #[test]
  fn weighted_target_scores_the_overlapped_prediction() {
    // libaom: calc_target_weighted_pred. With src equal to the OBMC blend of
    // P and the neighbour predictions, every residual of wsrc - mask * P is
    // within the two blend roundings, so it rounds to zero or one.
    let bsize = BlockSize::BLOCK_16X16;
    let (w, h) = (16, 16);
    let mut rng = ChaChaRng::seed_from_u64(7);
    let mut random = |w, h| {
      let mut p = Plane::<u8>::new(w, h, 0, 0, 0, 0);
      let mut r = p.as_region_mut();
      for y in 0..h {
        for v in &mut r[y][..w] {
          *v = rng.random();
        }
      }
      p
    };
    let pred = random(w, h);
    let mut above = ArrayVec::new();
    above.push(random(w, 8));
    let mut left = ArrayVec::new();
    left.push(random(8, h));
    let preds = ObmcPreds { above, left };
    let ov = Overlap {
      offset: 0,
      len: 4,
      ref_frame: RefType::LAST_FRAME,
      mv: MotionVector::default(),
      filters: [FilterMode::REGULAR; 2],
    };
    let mut overlaps = Overlaps::default();
    overlaps.above.push(ov);
    overlaps.left.push(ov);
    let mut src = pred.clone();
    let cpu = CpuFeatureLevel::default();
    preds.blend(0, &mut src.as_region_mut(), &overlaps, bsize, cpu);
    let target =
      TargetWeighted::new(&src.as_region(), &preds, &overlaps, bsize, 8);
    for d in target.residuals(&pred.as_region()) {
      assert!(d.abs() <= 1, "residual {d}");
    }
    assert!(target.sad(&pred.as_region()) < (w * h / 4) as u64);
  }

  #[test]
  fn subpel_search_scores_with_the_4tap_filter() {
    // libaom: av1_sub_pel_filters_4 (USE_4_TAPS); aom_upsampled_pred filters
    // horizontally, then vertically, each pass rounded by 7 bits and clipped.
    const LIBAOM_4TAP: [[i32; 4]; 16] = [
      [0, 128, 0, 0],
      [-4, 126, 8, -2],
      [-8, 122, 18, -4],
      [-10, 116, 28, -6],
      [-12, 110, 38, -8],
      [-12, 102, 48, -10],
      [-14, 94, 58, -10],
      [-12, 84, 66, -10],
      [-12, 76, 76, -12],
      [-10, 66, 84, -12],
      [-10, 58, 94, -14],
      [-10, 48, 102, -12],
      [-8, 38, 110, -12],
      [-6, 28, 116, -10],
      [-4, 18, 122, -8],
      [-2, 8, 126, -4],
    ];
    let (w, h, bd) = (16usize, 8usize, 10usize);
    let max = (1i32 << bd) - 1;
    let mut rng = ChaChaRng::seed_from_u64(11);
    let mut p = Plane::<u16>::new(32, 32, 0, 0, 16, 16);
    for v in p.data.iter_mut() {
      *v = rng.random_range(0..1024);
    }
    let cfg = p.cfg.clone();
    let at = |x: isize, y: isize| {
      let i = (y + cfg.yorigin as isize) as usize * cfg.stride
        + (x + cfg.xorigin as isize) as usize;
      i32::from(p.data[i])
    };
    let clip = |s: i32| ((s + 64) >> 7).clamp(0, max);
    let (x0, y0) = (5isize, 7isize);
    let cpu = CpuFeatureLevel::default();
    let mut differs = false;
    for (cf, rf) in [(0, 0), (6, 0), (0, 10), (6, 10), (8, 2), (15, 15)] {
      let src = p.slice(PlaneOffset { x: x0, y: y0 });
      let mut got = Plane::<u16>::new(w, h, 0, 0, 0, 0);
      upsampled_pred_4tap(&mut got, src, w, h, cf, rf, bd);
      let (kx, ky) = (LIBAOM_4TAP[cf as usize], LIBAOM_4TAP[rf as usize]);
      let hpass = |x: isize, y: isize| {
        clip((0..4).map(|k| kx[k] * at(x - 1 + k as isize, y)).sum())
      };
      for r in 0..h as isize {
        for c in 0..w as isize {
          let want = clip(
            (0..4)
              .map(|k| ky[k] * hpass(x0 + c, y0 + r - 1 + k as isize))
              .sum(),
          );
          assert_eq!(
            i32::from(got.as_region()[r as usize][c as usize]),
            want,
            "phase {cf},{rf} at {c},{r}"
          );
        }
      }
      // The block's own prediction keeps the 8-tap regular filter.
      let mut real = Plane::<u16>::new(w, h, 0, 0, 0, 0);
      crate::mc::put_8tap(
        &mut real.as_region_mut(),
        p.slice(PlaneOffset { x: x0, y: y0 }),
        w,
        h,
        cf,
        rf,
        FilterMode::REGULAR,
        FilterMode::REGULAR,
        bd,
        cpu,
      );
      differs |=
        (0..h).any(|r| real.as_region()[r][..w] != got.as_region()[r][..w]);
    }
    assert!(differs);
  }

  #[test]
  fn subpel_tree_checks_one_level_per_round() {
    // libaom speed 2: four cardinal points and one diagonal per round, no
    // second-level points, three rounds with high precision and two without.
    let mv = |row: i16, col: i16| MotionVector { row, col };
    let run = |allow_hp: bool| {
      let mut seen = Vec::new();
      let best = obmc_subpel_tree(mv(0, 0), allow_hp, |m| {
        seen.push(m);
        let (r, c) = (f64::from(m.row - 3), f64::from(m.col + 5));
        r * r + c * c
      });
      (best, seen)
    };
    let rounds = [
      [mv(0, -4), mv(0, 4), mv(-4, 0), mv(4, 0), mv(4, -4)],
      [mv(4, -6), mv(4, -2), mv(2, -4), mv(6, -4), mv(2, -6)],
      [mv(4, -5), mv(4, -3), mv(3, -4), mv(5, -4), mv(3, -5)],
    ];
    let expected = |n: usize| {
      let mut v = vec![mv(0, 0)];
      v.extend(rounds[..n].iter().flatten().copied());
      v
    };

    let (best, seen) = run(true);
    assert_eq!(seen, expected(3));
    assert_eq!(best, mv(3, -5));

    let (best, seen) = run(false);
    assert_eq!(seen, expected(2));
    assert_eq!(best, mv(4, -4));
  }
}
