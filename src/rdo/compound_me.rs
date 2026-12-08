// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Motion search for the NEWMV parts of compound and inter-intra blocks.

use crate::context::{
  av1_get_mv_joint, get_mv_class, ContextWriter, NMVComponent,
  TileBlockOffset, MV_LOW, MV_UPP,
};
use crate::ec::symbol_cost_q9;
use crate::encoder::{get_qidx, FrameInvariants};
use crate::frame::*;
use crate::mc::{FilterMode, MotionVector, SUBPEL_FILTERS};
use crate::partition::{BlockSize, MvSubpelPrecision, RefType};
use crate::predict::PredictionMode;
use crate::tiling::*;
use crate::util::{CastFromPrimitive, Pixel};

/// The rate multiplier of `lambda` at eight-bit scale, as RDCOST uses it.
// libaom: x->rdmult
pub(super) fn rdmult<T: Pixel>(fi: &FrameInvariants<T>, lambda: f64) -> u64 {
  let norm = 1u64 << (2 * (fi.sequence.bit_depth - 8));
  (lambda * f64::from(16 * 128)).round() as u64 / norm
}

/// The rate multiplier of a coding block's mode decision lambda, for
/// searches that rank raw distortion.
// libaom: x->rdmult (setup_block_rdmult); SAH: full_lambda_md
pub(super) fn block_rdmult<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, tile_bo: TileBlockOffset,
  bsize: BlockSize,
) -> u64 {
  let lambda =
    super::block_lambda(fi, ts.to_frame_block_offset(tile_bo), bsize);
  rdmult(fi, lambda)
}

/// Symbol costs of one motion vector component, in Q9.
#[derive(Default)]
struct ComponentCosts {
  sign: [u32; 2],
  classes: [u32; 11],
  class0: [u32; 2],
  bits: [[u32; 2]; 10],
  class0_fp: [[u32; 4]; 2],
  fp: [u32; 4],
  class0_hp: [u32; 2],
  hp: [u32; 2],
}

impl ComponentCosts {
  fn new(c: &NMVComponent) -> Self {
    let mut out = ComponentCosts::default();
    for (s, v) in out.sign.iter_mut().enumerate() {
      *v = symbol_cost_q9(&c.sign_cdf, s);
    }
    for (s, v) in out.classes.iter_mut().enumerate() {
      *v = symbol_cost_q9(&c.classes_cdf, s);
    }
    for (s, v) in out.class0.iter_mut().enumerate() {
      *v = symbol_cost_q9(&c.class0_cdf, s);
    }
    for (i, bits) in out.bits.iter_mut().enumerate() {
      for (s, v) in bits.iter_mut().enumerate() {
        *v = symbol_cost_q9(&c.bits_cdf[i], s);
      }
    }
    for (d, fp) in out.class0_fp.iter_mut().enumerate() {
      for (s, v) in fp.iter_mut().enumerate() {
        *v = symbol_cost_q9(&c.class0_fp_cdf[d], s);
      }
    }
    for (s, v) in out.fp.iter_mut().enumerate() {
      *v = symbol_cost_q9(&c.fp_cdf, s);
    }
    for (s, v) in out.class0_hp.iter_mut().enumerate() {
      *v = symbol_cost_q9(&c.class0_hp_cdf, s);
    }
    for (s, v) in out.hp.iter_mut().enumerate() {
      *v = symbol_cost_q9(&c.hp_cdf, s);
    }
    out
  }

  // libaom: av1_build_nmv_component_cost_table
  fn cost(&self, v: i32, precision: MvSubpelPrecision) -> u32 {
    let (class, offset) = get_mv_class(v.unsigned_abs() - 1);
    let d = (offset >> 3) as usize;
    let fr = ((offset >> 1) & 3) as usize;
    let hp = (offset & 1) as usize;
    let mut cost = self.sign[usize::from(v < 0)] + self.classes[class];
    if class == 0 {
      cost += self.class0[d];
    } else {
      // CLASS0_BITS is 1, so a class n component carries n integer bits.
      for i in 0..class {
        cost += self.bits[i][(d >> i) & 1];
      }
    }
    if precision > MvSubpelPrecision::MV_SUBPEL_NONE {
      cost += if class == 0 { self.class0_fp[d][fr] } else { self.fp[fr] };
    }
    if precision > MvSubpelPrecision::MV_SUBPEL_LOW_PRECISION {
      cost += if class == 0 { self.class0_hp[hp] } else { self.hp[hp] };
    }
    cost
  }
}

/// Motion vector rates from the current frame context.
// libaom: MvCosts, av1_build_nmv_cost_table
struct MvCosts {
  joints: [u32; 4],
  comps: [ComponentCosts; 2],
  precision: MvSubpelPrecision,
}

impl MvCosts {
  fn new<T: Pixel>(fi: &FrameInvariants<T>, cw: &ContextWriter) -> Self {
    let nmv = &cw.fc.nmv_context;
    let mut joints = [0; 4];
    for (s, v) in joints.iter_mut().enumerate() {
      *v = symbol_cost_q9(&nmv.joints_cdf, s);
    }
    let precision = if fi.force_integer_mv != 0 {
      MvSubpelPrecision::MV_SUBPEL_NONE
    } else if fi.allow_high_precision_mv {
      MvSubpelPrecision::MV_SUBPEL_HIGH_PRECISION
    } else {
      MvSubpelPrecision::MV_SUBPEL_LOW_PRECISION
    };
    MvCosts {
      joints,
      comps: [
        ComponentCosts::new(&nmv.comps[0]),
        ComponentCosts::new(&nmv.comps[1]),
      ],
      precision,
    }
  }

  // libaom: mv_cost
  fn mv_cost(&self, row: i32, col: i32) -> u32 {
    let joint =
      av1_get_mv_joint(MotionVector { row: row as i16, col: col as i16 });
    let mut cost = self.joints[joint as usize];
    if row != 0 {
      cost += self.comps[0].cost(row, self.precision);
    }
    if col != 0 {
      cost += self.comps[1].cost(col, self.precision);
    }
    cost
  }
}

/// A motion vector in 1/8 or whole pixels, as (row, col).
type Mv = (i32, i32);

/// Inclusive motion vector limits.
#[derive(Clone, Copy)]
struct Limits {
  row_min: i32,
  row_max: i32,
  col_min: i32,
  col_max: i32,
}

impl Limits {
  fn contains(&self, (r, c): Mv) -> bool {
    r >= self.row_min
      && r <= self.row_max
      && c >= self.col_min
      && c <= self.col_max
  }

  fn clamp(&self, (r, c): Mv) -> Mv {
    (r.clamp(self.row_min, self.row_max), c.clamp(self.col_min, self.col_max))
  }
}

// libaom: GET_MV_RAWPEL
fn rawpel(x: i32) -> i32 {
  (x + 3 + i32::from(x >= 0)) >> 3
}

fn to_full(mv: MotionVector) -> Mv {
  (rawpel(mv.row.into()), rawpel(mv.col.into()))
}

fn to_mv((r, c): Mv) -> MotionVector {
  MotionVector { row: r as i16, col: c as i16 }
}

// libaom: MAX_FULL_PEL_VAL
const MAX_FULL_PEL_VAL: i32 = 1023;
// libaom: MV_COST_WEIGHT
const MV_COST_WEIGHT: u32 = 108;

/// One search over one reference with the other prediction fixed.
struct Pass<'b> {
  /// Which reference moves; 1 inverts the mask.
  id: usize,
  second: &'b [i32],
  mask: Option<&'b [u8]>,
  full: Limits,
  sub: Limits,
  ref_mv: Mv,
  full_ref: Mv,
}

/// Compound motion search state for one block and reference pair.
pub(super) struct CompoundMe<'a, T: Pixel> {
  fi: &'a FrameInvariants<T>,
  w: usize,
  h: usize,
  tile_rect: TileRect,
  po: PlaneOffset,
  frame_po: PlaneOffset,
  src: Vec<i32>,
  refs: [RefType; 2],
  planes: [&'a Plane<T>; 2],
  ref_mvs: [MotionVector; 2],
  costs: MvCosts,
  errorperbit: u64,
  sadperbit: u64,
  limits: Limits,
  allow_hp: bool,
  force_integer: bool,
  default_filters: [FilterMode; 2],
}

impl<'a, T: Pixel> CompoundMe<'a, T> {
  pub(super) fn new(
    fi: &'a FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
    bsize: BlockSize, tile_bo: TileBlockOffset, refs: [RefType; 2],
    ref_mvs: [MotionVector; 2],
  ) -> Option<Self> {
    let plane = |r: RefType| {
      fi.rec_buffer.frames[fi.ref_frames[r.to_index()] as usize]
        .as_ref()
        .map(|rec| &rec.frame.planes[0])
    };
    let first = plane(refs[0])?;
    // A single reference, for inter-intra, searches only the first.
    let second = match refs[1] {
      RefType::NONE_FRAME | RefType::INTRA_FRAME => first,
      r => plane(r)?,
    };
    let planes = [first, second];
    let (w, h) = (bsize.width(), bsize.height());
    let tile_rect = ts.tile_rect();
    let po = tile_bo.plane_offset(ts.rec.planes[0].plane_cfg);
    let frame_po = tile_rect.to_frame_plane_offset(po);
    let src_region = ts.input_tile.planes[0]
      .subregion(Area::BlockStartingAt { bo: tile_bo.0 });
    let src = (0..h)
      .flat_map(|r| src_region[r][..w].iter().map(|&v| i32::cast_from(v)))
      .collect();

    let depth = fi.sequence.bit_depth;
    let rdmult = block_rdmult(fi, ts, tile_bo, bsize);
    // libaom: av1_set_error_per_bit; SAH: svt_init_mv_cost_params
    let errorperbit = (rdmult >> 6).max(1);
    // libaom: av1_set_sad_per_bit, init_me_luts_bd, av1_convert_qindex_to_q
    let qidx = get_qidx(fi, ts, cw, tile_bo);
    let q = f64::from(crate::quantize::ac_q(qidx, 0, depth).get())
      / f64::from(1u32 << (depth - 6));
    let sadperbit = (0.0418 * q + 2.4107) as u64;

    // libaom: av1_set_mv_limits. The border term never binds for blocks of
    // at most 64 pixels.
    let (x, y) = (frame_po.x as i32, frame_po.y as i32);
    let limits = Limits {
      row_min: -(y + h as i32 + 8),
      row_max: (fi.h_in_b as i32 * 4 - y) + 8,
      col_min: -(x + w as i32 + 8),
      col_max: (fi.w_in_b as i32 * 4 - x) + 8,
    };
    // libaom: set_default_interp_filters
    let default_filter = if fi.is_filter_switchable {
      FilterMode::REGULAR
    } else {
      fi.default_filter
    };
    Some(CompoundMe {
      fi,
      w,
      h,
      tile_rect,
      po,
      frame_po,
      src,
      refs,
      planes,
      ref_mvs,
      costs: MvCosts::new(fi, cw),
      errorperbit,
      sadperbit,
      limits,
      allow_hp: fi.allow_high_precision_mv,
      force_integer: fi.force_integer_mv != 0,
      default_filters: [default_filter; 2],
    })
  }

  /// The rate of a motion vector against its reference, in Q9 weighted
  /// for the RD search.
  // libaom: av1_mv_bit_cost
  pub(super) fn bit_cost(&self, mv: MotionVector, idx: usize) -> u32 {
    let r = self.ref_mvs[idx];
    let cost = self.costs.mv_cost(
      i32::from(mv.row) - i32::from(r.row),
      i32::from(mv.col) - i32::from(r.col),
    );
    (cost * MV_COST_WEIGHT + 64) >> 7
  }

  /// The rate of the new motion vectors of a compound mode.
  // libaom: handle_newmv
  pub(super) fn rate_mv(
    &self, mode: PredictionMode, mvs: [MotionVector; 2],
  ) -> u32 {
    if mode == PredictionMode::NEW_NEWMV {
      self.bit_cost(mvs[0], 0) + self.bit_cost(mvs[1], 1)
    } else if let Some(which) = new_side(mode) {
      self.bit_cost(mvs[which], which)
    } else {
      0
    }
  }

  /// Refines the new motion vectors of a compound mode for a blend whose
  /// weights for the first prediction are `mask`, or the average without
  /// one. Returns the motion vectors and their rate.
  // libaom: av1_interinter_compound_motion_search,
  // do_masked_motion_search_indexed
  pub(super) fn interinter(
    &self, mode: PredictionMode, mvs: [MotionVector; 2], mask: Option<&[u8]>,
  ) -> ([MotionVector; 2], u32) {
    if mode == PredictionMode::NEW_NEWMV {
      // NUM_JOINT_ME_REFINE_ITER at enable_fast_compound_mode_search 1
      return self.joint(mvs, mask, 2);
    }
    let Some(which) = new_side(mode) else {
      return (mvs, 0);
    };
    // libaom: compound_single_motion_search_interinter,
    // build_second_inter_pred
    let second =
      self.single_pred(1 - which, mvs[1 - which], self.default_filters);
    let (mv, rate) = self.single(which, mvs[which], &second, mask);
    let mut out = mvs;
    out[which] = mv;
    (out, rate)
  }

  /// A normative single-reference luma prediction, row-major.
  fn single_pred(
    &self, idx: usize, mv: MotionVector, filters: [FilterMode; 2],
  ) -> Vec<i32> {
    let (w, h) = (self.w, self.h);
    let mut plane = Plane::new(w, h, 0, 0, 0, 0);
    PredictionMode::NEWMV.predict_inter_single(
      self.fi,
      self.tile_rect,
      0,
      self.po,
      &mut plane.as_region_mut(),
      w,
      h,
      self.refs[idx],
      mv,
      filters,
    );
    let region = plane.as_region();
    (0..h)
      .flat_map(|r| region[r][..w].iter().map(|&v| i32::cast_from(v)))
      .collect()
  }

  fn pass<'b>(
    &self, id: usize, second: &'b [i32], mask: Option<&'b [u8]>,
  ) -> Pass<'b> {
    let ref_mv = self.ref_mvs[id];
    let ref_mv = (i32::from(ref_mv.row), i32::from(ref_mv.col));
    let l = self.limits;
    // libaom: av1_set_mv_search_range
    let mut full = Limits {
      row_min: l.row_min.max(
        (((ref_mv.0 + 7) >> 3) - MAX_FULL_PEL_VAL).max((MV_LOW >> 3) + 1),
      ),
      row_max: l
        .row_max
        .min(((ref_mv.0 >> 3) + MAX_FULL_PEL_VAL).min((MV_UPP >> 3) - 1)),
      col_min: l.col_min.max(
        (((ref_mv.1 + 7) >> 3) - MAX_FULL_PEL_VAL).max((MV_LOW >> 3) + 1),
      ),
      col_max: l
        .col_max
        .min(((ref_mv.1 >> 3) + MAX_FULL_PEL_VAL).min((MV_UPP >> 3) - 1)),
    };
    full.row_max = full.row_max.max(full.row_min);
    full.col_max = full.col_max.max(full.col_min);
    // libaom: av1_set_subpel_mv_search_range
    let max_mv = MAX_FULL_PEL_VAL * 8;
    let minc = (l.col_min * 8).max(ref_mv.1 - max_mv);
    let maxc = (l.col_max * 8).min(ref_mv.1 + max_mv).max(minc);
    let minr = (l.row_min * 8).max(ref_mv.0 - max_mv);
    let maxr = (l.row_max * 8).min(ref_mv.0 + max_mv).max(minr);
    let sub = Limits {
      row_min: minr.max(MV_LOW + 1),
      row_max: maxr.min(MV_UPP - 1),
      col_min: minc.max(MV_LOW + 1),
      col_max: maxc.min(MV_UPP - 1),
    };
    Pass {
      id,
      second,
      mask,
      full,
      sub,
      ref_mv,
      full_ref: (rawpel(ref_mv.0), rawpel(ref_mv.1)),
    }
  }

  /// The reference block at a whole-pixel offset from the block.
  fn ref_slice(&self, id: usize, dy: i32, dx: i32) -> PlaneSlice<'a, T> {
    self.planes[id]
      .slice(PlaneOffset {
        x: self.frame_po.x + dx as isize,
        y: self.frame_po.y + dy as isize,
      })
      .clamp()
  }

  // libaom: AOM_BLEND_A64, comp_avg_pred, comp_mask_pred
  #[inline(always)]
  fn blend(pass: &Pass<'_>, k: usize, p: i32) -> i32 {
    let s = pass.second[k];
    match pass.mask {
      None => (p + s + 1) >> 1,
      Some(mask) => {
        let m = i32::from(mask[k]);
        let (a, b) = if pass.id == 0 { (p, s) } else { (s, p) };
        (m * a + (64 - m) * b + 32) >> 6
      }
    }
  }

  // libaom: mvsad_err_cost
  fn sad_cost(&self, pass: &Pass<'_>, (r, c): Mv) -> u64 {
    let cost =
      self.costs.mv_cost((r - pass.full_ref.0) * 8, (c - pass.full_ref.1) * 8);
    (u64::from(cost) * self.sadperbit + 256) >> 9
  }

  // libaom: mv_err_cost, MV_COST_ENTROPY
  fn err_cost(&self, pass: &Pass<'_>, (r, c): Mv) -> u64 {
    let cost = self.costs.mv_cost(r - pass.ref_mv.0, c - pass.ref_mv.1);
    (u64::from(cost) * self.errorperbit + (1 << 13)) >> 14
  }

  /// SAD of the blended prediction at a whole-pixel motion vector.
  // libaom: get_mvpred_compound_sad
  fn sad(&self, pass: &Pass<'_>, (r, c): Mv) -> u64 {
    let slice = self.ref_slice(pass.id, r, c);
    let mut sad = 0u64;
    for i in 0..self.h {
      let row = &slice[i][..self.w];
      for (j, &p) in row.iter().enumerate() {
        let k = i * self.w + j;
        let v = Self::blend(pass, k, i32::cast_from(p));
        sad += u64::from((self.src[k] - v).unsigned_abs());
      }
    }
    sad
  }

  // libaom: variance, highbd_10_variance, highbd_12_variance
  fn variance(&self, pred: impl Iterator<Item = i32>) -> u64 {
    let (mut sse, mut sum) = (0u64, 0i64);
    for (p, &s) in pred.zip(&self.src) {
      let d = p - s;
      sse += (d * d) as u64;
      sum += i64::from(d);
    }
    let n = (self.w * self.h) as i64;
    match self.fi.sequence.bit_depth {
      8 => sse - (sum * sum / n) as u64,
      depth => {
        let (ss, ps) = if depth == 10 { (4, 2) } else { (8, 4) };
        let sse = ((sse + (1 << (ss - 1))) >> ss) as i64;
        let sum = (sum + (1 << (ps - 1))) >> ps;
        (sse - sum * sum / n).max(0) as u64
      }
    }
  }

  /// Variance plus motion vector cost at a whole-pixel motion vector.
  // libaom: get_mvpred_compound_var_cost
  fn var_cost(&self, pass: &Pass<'_>, (r, c): Mv) -> u64 {
    let slice = self.ref_slice(pass.id, r, c);
    let (w, h) = (self.w, self.h);
    let pred = (0..h).flat_map(|i| {
      let row = &slice[i][..w];
      row
        .iter()
        .enumerate()
        .map(move |(j, &p)| Self::blend(pass, i * w + j, i32::cast_from(p)))
    });
    self.variance(pred) + self.err_cost(pass, (r * 8, c * 8))
  }

  /// The blended prediction error at a 1/8-pixel motion vector, with the
  /// regular 4-tap filter in two rounded passes.
  // libaom: upsampled_pref_error, aom_upsampled_pred, av1_get_filter,
  // USE_4_TAPS (use_accurate_subpel_search at speed 2)
  fn upsampled_error(&self, pass: &Pass<'_>, (r, c): Mv) -> u64 {
    let (w, h) = (self.w, self.h);
    let (sy, sx) = ((r & 7) as usize, (c & 7) as usize);
    let max = (1i32 << self.fi.sequence.bit_depth) - 1;
    // Taps 0, 1, 6 and 7 of the 4-tap kernels are zero.
    let filter = |k: &[i32; 8], taps: &mut dyn Iterator<Item = i32>| {
      let sum: i32 = k[2..6].iter().zip(taps).map(|(&f, t)| f * t).sum();
      ((sum + 64) >> 7).clamp(0, max)
    };
    let slice = self.ref_slice(pass.id, (r >> 3) - 1, (c >> 3) - 1);
    let kx = &SUBPEL_FILTERS[4][sx << 1];
    let ky = &SUBPEL_FILTERS[4][sy << 1];
    // Horizontal pass over h + 3 rows.
    let mut temp = vec![0i32; (h + 3) * w];
    for i in 0..h + 3 {
      let row = &slice[i];
      for j in 0..w {
        temp[i * w + j] = if sx == 0 {
          i32::cast_from(row[j + 1])
        } else {
          filter(kx, &mut row[j..j + 4].iter().map(|&p| i32::cast_from(p)))
        };
      }
    }
    let pred = (0..h).flat_map(|i| {
      let temp = &temp;
      (0..w).map(move |j| {
        let v = if sy == 0 {
          temp[(i + 1) * w + j]
        } else {
          filter(ky, &mut (0..4).map(|t| temp[(i + t) * w + j]))
        };
        Self::blend(pass, i * w + j, v)
      })
    });
    self.variance(pred)
  }

  // libaom: check_better
  fn check_better(
    &self, pass: &Pass<'_>, mv: Mv, best: &mut Mv, besterr: &mut u64,
  ) -> (u64, bool) {
    if !pass.sub.contains(mv) {
      return (i32::MAX as u64, false);
    }
    let cost = self.upsampled_error(pass, mv) + self.err_cost(pass, mv);
    if cost < *besterr {
      *besterr = cost;
      *best = mv;
      (cost, true)
    } else {
      (cost, false)
    }
  }

  // libaom: av1_find_best_sub_pixel_tree, first_level_check
  fn subpel_tree(&self, pass: &Pass<'_>, start: Mv) -> (Mv, u64) {
    debug_assert!(pass.sub.contains(start));
    let mut best = start;
    let mut besterr =
      self.upsampled_error(pass, start) + self.err_cost(pass, start);
    // forced_stop EIGHTH_PEL
    let rounds = if self.allow_hp { 3 } else { 2 };
    let mut hstep = 4;
    for _ in 0..rounds {
      let center = best;
      let (cr, cc) = center;
      let left =
        self.check_better(pass, (cr, cc - hstep), &mut best, &mut besterr).0;
      let right =
        self.check_better(pass, (cr, cc + hstep), &mut best, &mut besterr).0;
      let up =
        self.check_better(pass, (cr - hstep, cc), &mut best, &mut besterr).0;
      let down =
        self.check_better(pass, (cr + hstep, cc), &mut best, &mut besterr).0;
      // libaom: get_best_diag_step
      let diag = (
        if up <= down { -hstep } else { hstep },
        if left <= right { -hstep } else { hstep },
      );
      self.check_better(
        pass,
        (cr + diag.0, cc + diag.1),
        &mut best,
        &mut besterr,
      );
      // subpel_iters_per_step 1 at speed 2: no second_level_check_v2.
      hstep >>= 1;
    }
    (best, besterr)
  }

  // libaom: av1_refining_search_8p_c
  fn refining_8p(&self, pass: &Pass<'_>, start: Mv) -> (Mv, u64) {
    const NEIGHBORS: [Mv; 8] =
      [(-1, 0), (0, -1), (0, 1), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)];
    // SEARCH_RANGE_8P 3, SEARCH_GRID_STRIDE_8P 7
    let mut grid = [false; 49];
    let mut center = 24i32;
    let mut best = pass.full.clamp(start);
    let mut best_sad = self.sad(pass, best) + self.sad_cost(pass, best);
    grid[center as usize] = true;
    for _ in 0..3 {
      let mut best_site = None;
      let l = pass.full;
      let in_range = best.0 > l.row_min
        && best.0 < l.row_max
        && best.1 > l.col_min
        && best.1 < l.col_max;
      for (j, &(dr, dc)) in NEIGHBORS.iter().enumerate() {
        let coord = (center + dr * 7 + dc) as usize;
        if grid[coord] {
          continue;
        }
        grid[coord] = true;
        let mv = (best.0 + dr, best.1 + dc);
        if in_range || l.contains(mv) {
          let sad = self.sad(pass, mv);
          if sad < best_sad {
            let sad = sad + self.sad_cost(pass, mv);
            if sad < best_sad {
              best_sad = sad;
              best_site = Some(j);
            }
          }
        }
      }
      let Some(j) = best_site else { break };
      let (dr, dc) = NEIGHBORS[j];
      best = (best.0 + dr, best.1 + dc);
      center += dr * 7 + dc;
    }
    (best, best_sad)
  }

  // libaom: diamond_search_sad with a second prediction
  fn diamond(
    &self, pass: &Pass<'_>, sites: &NstepSites, start: Mv, start_sad: u64,
    search_step: usize,
  ) -> (Mv, usize) {
    let tot_steps = NSTEP_STAGES - search_step;
    let mut best = start;
    let mut bestsad = start_sad;
    let mut is_off_center = false;
    let mut num_center_steps = 0;
    let mut step = tot_steps as isize - 1;
    while step >= 0 {
      let s = step as usize;
      let mut best_site = 0;
      for (idx, &(dr, dc)) in sites.sites[s].iter().enumerate().skip(1) {
        let mv = (best.0 + dr, best.1 + dc);
        if pass.full.contains(mv) {
          let sad = self.sad(pass, mv);
          if sad < bestsad {
            let sad = sad + self.sad_cost(pass, mv);
            if sad < bestsad {
              bestsad = sad;
              best_site = idx;
            }
          }
        }
      }
      // UPDATE_SEARCH_STEP
      if best_site != 0 {
        let (dr, dc) = sites.sites[s][best_site];
        best = (best.0 + dr, best.1 + dc);
        is_off_center = true;
      }
      if !is_off_center {
        num_center_steps += 1;
      }
      if best_site == 0 && step > 2 {
        while sites.radius[step as usize - 1] == sites.radius[step as usize]
          && step > 2
        {
          num_center_steps += 1;
          step -= 1;
        }
      }
      step -= 1;
    }
    (best, num_center_steps)
  }

  // libaom: full_pixel_diamond, av1_full_pixel_search with NSTEP
  fn full_pixel_diamond(
    &self, pass: &Pass<'_>, start: Mv, step_param: usize,
  ) -> (Mv, u64) {
    let sites = NstepSites::new();
    let start = pass.full.clamp(start);
    let start_sad = self.sad_cost(pass, start) + self.sad(pass, start);
    let (mut best, mut n) =
      self.diamond(pass, &sites, start, start_sad, step_param);
    let mut bestsme = self.var_cost(pass, best);
    let further_steps = NSTEP_STAGES - 1 - step_param;
    while n < further_steps {
      n += 1;
      let (tmp, num00) =
        self.diamond(pass, &sites, start, start_sad, step_param + n);
      let thissme = self.var_cost(pass, tmp);
      if thissme < bestsme {
        bestsme = thissme;
        best = tmp;
      }
      n += num00;
    }
    (best, bestsme)
  }

  /// Searches one motion vector with the other prediction fixed.
  // libaom: av1_compound_single_motion_search
  pub(super) fn single(
    &self, which: usize, mv: MotionVector, second: &[i32], mask: Option<&[u8]>,
  ) -> (MotionVector, u32) {
    let pass = self.pass(which, second, mask);
    let (full, _) = self.full_pixel_diamond(&pass, to_full(mv), 5);
    let start = (full.0 * 8, full.1 * 8);
    let best = if self.force_integer {
      start
    } else {
      self.subpel_tree(&pass, start).0
    };
    let best = to_mv(best);
    (best, self.bit_cost(best, which))
  }

  /// Alternately refines both motion vectors.
  // libaom: av1_joint_motion_search with disable_extensive_joint_motion_search
  fn joint(
    &self, mvs: [MotionVector; 2], mask: Option<&[u8]>, iters: usize,
  ) -> ([MotionVector; 2], u32) {
    let init = mvs;
    let mut cur = mvs;
    let mut last_besterr = [u64::MAX; 2];
    for ite in 0..2 * iters {
      let id = ite % 2;
      if ite >= 2 && cur[1 - id] == init[1 - id] {
        if cur[id] == init[id] {
          break;
        }
        if (cur[id].row >> 3, cur[id].col >> 3)
          == (init[id].row >> 3, init[id].col >> 3)
        {
          break;
        }
      }
      let second =
        self.single_pred(1 - id, cur[1 - id], [FilterMode::REGULAR; 2]);
      let pass = self.pass(id, &second, mask);
      let (full, sad) = self.refining_8p(&pass, to_full(cur[id]));
      let start = (full.0 * 8, full.1 * 8);
      let (best, bestsme) = if self.force_integer {
        (start, sad)
      } else {
        self.subpel_tree(&pass, start)
      };
      if bestsme < last_besterr[id] {
        cur[id] = to_mv(best);
        last_besterr[id] = bestsme;
      } else {
        break;
      }
    }
    (cur, self.bit_cost(cur[0], 0) + self.bit_cost(cur[1], 1))
  }
}

/// Which motion vector of a one-sided compound NEWMV mode is new.
fn new_side(mode: PredictionMode) -> Option<usize> {
  use PredictionMode::*;
  match mode {
    NEAREST_NEWMV | NEAR_NEW0MV | NEAR_NEW1MV | NEAR_NEW2MV => Some(1),
    NEW_NEARESTMV | NEW_NEAR0MV | NEW_NEAR1MV | NEW_NEAR2MV => Some(0),
    _ => None,
  }
}

const NSTEP_STAGES: usize = 15;

/// Search sites of the n-step diamond, as (row, col), centre first.
// libaom: init_motion_compensation_nstep at level 0
struct NstepSites {
  sites: [arrayvec::ArrayVec<Mv, 13>; NSTEP_STAGES],
  radius: [i32; NSTEP_STAGES],
}

impl NstepSites {
  fn new() -> Self {
    let mut sites: [arrayvec::ArrayVec<Mv, 13>; NSTEP_STAGES] =
      Default::default();
    let mut radii = [0; NSTEP_STAGES];
    let mut radius = 1i32;
    for stage in 0..NSTEP_STAGES {
      let (tan, num) = if radius <= 5 {
        (radius, 8)
      } else {
        (((0.41 * f64::from(radius)) as i32).max(1), 12)
      };
      let all = [
        (0, 0),
        (-radius, 0),
        (radius, 0),
        (0, -radius),
        (0, radius),
        (-radius, -tan),
        (radius, tan),
        (-tan, radius),
        (tan, -radius),
        (-radius, tan),
        (radius, -tan),
        (tan, radius),
        (-tan, -radius),
      ];
      sites[stage].extend(all[..=num].iter().copied());
      radii[stage] = radius;
      if stage < 12 {
        radius =
          (f64::from(radius) * 1.5 + 0.5).max(f64::from(radius + 1)) as i32;
      }
    }
    NstepSites { sites, radius: radii }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn nstep_radii_match_libaom() {
    let sites = NstepSites::new();
    assert_eq!(
      sites.radius,
      [1, 2, 3, 5, 8, 12, 18, 27, 41, 62, 93, 140, 210, 210, 210]
    );
    assert_eq!(sites.sites[3].len(), 9);
    assert_eq!(sites.sites[4].len(), 13);
    assert_eq!(sites.sites[4][5], (-8, -3));
  }

  #[test]
  fn rawpel_rounds_like_libaom() {
    for (x, want) in
      [(0, 0), (3, 0), (4, 1), (-3, 0), (-4, -1), (-5, -1), (12, 2), (-12, -2)]
    {
      assert_eq!(rawpel(x), want, "{x}");
    }
  }
}
