// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Compound type and inter-intra search.

use arrayvec::ArrayVec;

use super::compound_me::{rdmult, CompoundMe};
use super::curvfit::model_rd_curvfit;
use super::{
  clip_visible_bsize, distortion_scale, sse_wxh, RDOType, ScaledDistortion,
};
use crate::compound::{
  diffwtd_mask_pixels, intermediate_to_pixel, interintra_allowed,
  interintra_blend, mask_blend, ref_distance, smooth_interintra_weight,
  wedge_allowed, wedge_mask, wedge_sse_from_residuals, CompoundTools,
  InterBlend,
};
use crate::context::{
  max_txsize_rect_lookup, BlockOffset, CandidateMV, ContextWriter,
  TileBlockOffset, MI_SIZE_LOG2, REF_CAT_LEVEL,
};
use crate::ec::{symbol_cost_q9, Writer, WriterCounter};
use crate::encoder::{
  encode_tx_block_sse, get_qidx, interintra_intra_pred, FrameInvariants,
};
use crate::mc::{FilterMode, MotionVector};
use crate::partition::{BlockSize, RefType};
use crate::predict::{InterIntraMode, IntraParam, PredictionMode};
use crate::tiling::{Area, TileStateMut};
use crate::transform::{TxSize, TxType};
use crate::util::{CastFromPrimitive, Pixel};

/// RD cost of a rate in Q9 and a distortion, in the units of
/// `compute_rd_cost`.
fn rd<T: Pixel>(fi: &FrameInvariants<T>, rate: u32, dist: ScaledDistortion) -> f64 {
  fi.lambda.mul_add(f64::from(rate) / 512., dist.0 as f64)
}

/// Scaled SSE of the visible part of a luma transform block between the
/// source and the reconstruction.
fn tx_sse<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, tx_bo: TileBlockOffset,
  tx_size: TxSize,
) -> ScaledDistortion {
  let area = Area::BlockStartingAt { bo: tx_bo.0 };
  let input = ts.input_tile.planes[0].subregion(area);
  let rec = ts.rec.planes[0].subregion(area);
  let frame_bo = ts.to_frame_block_offset(tx_bo);
  let (w, h) = clip_visible_bsize(
    fi.width,
    fi.height,
    tx_size.block_size(),
    frame_bo.0.x << MI_SIZE_LOG2,
    frame_bo.0.y << MI_SIZE_LOG2,
  );
  if w == 0 || h == 0 {
    return ScaledDistortion::zero();
  }
  sse_wxh(
    &input,
    &rec,
    w,
    h,
    |bias_area, bsize| {
      distortion_scale(
        fi,
        input.subregion(bias_area).frame_block_offset(),
        bsize,
      )
    },
    fi.sequence.bit_depth,
    fi.cpu_feature_level,
  ) * fi.dist_scale[0]
}

/// Luma rate in Q9, with the skip flag, and distortion of the prediction now
/// in the reconstruction, coded with the largest transform and DCT_DCT.
/// `None` when the running RD cost passes `thresh` with transform blocks
/// left to code.
// libaom: estimate_yrd_for_sb, av1_estimate_txfm_yrd
fn estimate_luma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  mode: PredictionMode, thresh: f64,
) -> Option<(u32, ScaledDistortion)> {
  if thresh < 0. {
    return None;
  }
  let zero = ScaledDistortion::zero();
  let tx_size = max_txsize_rect_lookup[bsize as usize];
  let skip_cdf = &cw.fc.skip_cdfs[cw.bc.skip_context(tile_bo)];
  let no_skip_rate = symbol_cost_q9(skip_cdf, 0);
  let skip_rate = symbol_cost_q9(skip_cdf, 1);
  let tx_size_rate = if fi.tx_mode_select && bsize > BlockSize::BLOCK_4X4 {
    let ctx = cw.txfm_partition_context(tile_bo, bsize, tx_size, 0, 0);
    symbol_cost_q9(&cw.fc.txfm_partition_cdf[ctx], 0)
  } else {
    0
  };
  let mut current =
    rd(fi, no_skip_rate + tx_size_rate, zero).min(rd(fi, skip_rate, zero));

  let qidx = get_qidx(fi, ts, cw, tile_bo);
  ts.qc.update(
    qidx,
    tx_size,
    mode.is_intra(),
    fi.sequence.bit_depth,
    fi.dc_delta_q[0],
    0,
  );
  // Transform-domain distortion is not weighted per importance block, so
  // temporal RDO measures it on the reconstruction.
  let pixel = fi.config.temporal_rdo();
  let rdo_type =
    if pixel { RDOType::PixelDistRealRate } else { RDOType::TxDistRealRate };
  let checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  let (rate, dist, sse, all_zero, incomplete) = {
    let (mut rate, mut dist, mut sse) = (0, zero, zero);
    let mut all_zero = true;
    let mut exceeded = false;
    let mut incomplete = false;
    'rows: for by in 0..bsize.height_mi() / tx_size.height_mi() {
      for bx in 0..bsize.width_mi() / tx_size.width_mi() {
        let tx_bo = TileBlockOffset(BlockOffset {
          x: tile_bo.0.x + bx * tx_size.width_mi(),
          y: tile_bo.0.y + by * tx_size.height_mi(),
        });
        if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
          continue;
        }
        if exceeded {
          incomplete = true;
          break 'rows;
        }
        // libaom: dist_block_tx_domain gives the skip SSE on the
        // coefficients; the pixel path measures it on the residual.
        let mut block_sse =
          if pixel { tx_sse(fi, ts, tx_bo, tx_size) } else { zero };
        let po = tx_bo.plane_offset(&ts.input.planes[0].cfg);
        let mut w = WriterCounter::new();
        let tell = w.tell_frac();
        let (has_coeff, tx_dist) = encode_tx_block_sse(
          fi,
          ts,
          cw,
          &mut w,
          0,
          tile_bo,
          0,
          0,
          tx_bo,
          mode,
          tx_size,
          TxType::DCT_DCT,
          bsize,
          po,
          false,
          qidx,
          &[],
          IntraParam::AngleDelta(0),
          rdo_type,
          pixel,
          (!pixel).then_some(&mut block_sse),
        );
        let r = ((w.tell_frac() - tell) << 6) as u32;
        let d = if pixel { tx_sse(fi, ts, tx_bo, tx_size) } else { tx_dist };
        all_zero &= !has_coeff;
        rate += r;
        dist += d;
        sse += block_sse;
        current += rd(fi, r, d).min(rd(fi, 0, block_sse));
        if current > thresh {
          exceeded = true;
        }
      }
    }
    (rate, dist, sse, all_zero, incomplete)
  };
  cw.rollback(&checkpoint);
  if incomplete {
    return None;
  }
  if all_zero {
    return Some((skip_rate, dist));
  }
  let coded = rd(fi, rate + no_skip_rate + tx_size_rate, dist);
  let lossless =
    qidx == 0 && fi.dc_delta_q == [0; 3] && fi.ac_delta_q == [0; 3];
  if !lossless && rd(fi, skip_rate, sse) <= coded {
    Some((skip_rate, sse))
  } else {
    Some((rate + tx_size_rate + no_skip_rate, dist))
  }
}

/// The curve-fit model and RD cost the search ranks masks and modes by, on a
/// luma SSE at eight-bit scale.
// libaom: model_rd_with_curvfit, RDCOST
struct Model {
  rdmult: u64,
  qstep: u64,
  bsize: BlockSize,
}

impl Model {
  fn new<T: Pixel>(
    fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
    tile_bo: TileBlockOffset, bsize: BlockSize,
  ) -> Self {
    let depth = fi.sequence.bit_depth;
    let qidx = get_qidx(fi, ts, cw, tile_bo);
    // dequant_QTX[1] >> (bd - 5)
    let qstep =
      u64::from(crate::quantize::ac_q(qidx, 0, depth).get()) >> (depth - 5);
    Model { rdmult: rdmult(fi), qstep, bsize }
  }

  fn rdcost(&self, rate: u32, dist: u64) -> i64 {
    (((u64::from(rate) * self.rdmult + 256) >> 9) + (dist << 7)) as i64
  }

  /// The model RD cost of an SSE over `n` samples, plus `rate`.
  fn cost(&self, sse: u64, n: usize, rate: u32) -> i64 {
    let (r, d) = model_rd_curvfit(self.bsize, sse, n, self.qstep, self.rdmult);
    self.rdcost(r as u32 + rate, d)
  }
}

/// Rounds a high bit depth SSE to eight-bit scale.
// libaom: ROUND_POWER_OF_TWO(sse, bd_round)
fn round_sse(sse: u64, bit_depth: usize) -> u64 {
  let shift = 2 * (bit_depth - 8);
  if shift == 0 {
    sse
  } else {
    (sse + (1 << (shift - 1))) >> shift
  }
}

/// Luma SSE at eight-bit scale of the visible part of the block in the
/// reconstruction, and its number of samples.
// libaom: model_rd_for_sb_with_curvfit, pixel_dist_visible_only
fn visible_sse<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, tile_bo: TileBlockOffset,
  bsize: BlockSize,
) -> (u64, usize) {
  let frame_bo = ts.to_frame_block_offset(tile_bo);
  let (w, h) = clip_visible_bsize(
    fi.width,
    fi.height,
    bsize,
    frame_bo.0.x << MI_SIZE_LOG2,
    frame_bo.0.y << MI_SIZE_LOG2,
  );
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let src = ts.input_tile.planes[0].subregion(area);
  let rec = ts.rec.planes[0].subregion(area);
  let sse: u64 = (0..h)
    .flat_map(|r| src[r][..w].iter().zip(&rec[r][..w]))
    .map(|(&a, &b)| {
      let e = u64::from(i32::cast_from(a).abs_diff(i32::cast_from(b)));
      e * e
    })
    .sum();
  (round_sse(sse, fi.sequence.bit_depth), w * h)
}

/// The source luma block, row-major.
fn source_luma<T: Pixel>(
  ts: &TileStateMut<'_, T>, tile_bo: TileBlockOffset, w: usize, h: usize,
) -> Vec<i32> {
  let src =
    ts.input_tile.planes[0].subregion(Area::BlockStartingAt { bo: tile_bo.0 });
  (0..h).flat_map(|r| src[r][..w].iter().map(|&v| i32::cast_from(v))).collect()
}

/// A mask that weights the first prediction, written over the luma block of
/// the reconstruction from two compound intermediates.
fn blend_luma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  tile_bo: TileBlockOffset, bsize: BlockSize, t1: &[i16], t2: &[i16],
  mask: &[u8],
) {
  let (w, h) = (bsize.width(), bsize.height());
  let mut dst =
    ts.rec.planes[0].subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
  mask_blend(&mut dst, t1, t2, w, h, fi.sequence.bit_depth, |r, c| {
    mask[r * w + c]
  });
}

/// The rate of the inter block header before the compound type: the
/// inter flag, the references, the mode and the reference motion vector
/// index.
// libaom: base_rate (ref_costs_single, ref_costs_comp, cost_mv_ref) and
// get_drl_cost in handle_inter_mode
pub(super) fn header_rate<T: Pixel>(
  fi: &FrameInvariants<T>, cw: &mut ContextWriter, bsize: BlockSize,
  tile_bo: TileBlockOffset, mode: PredictionMode, refs: [RefType; 2],
  mode_context: usize, mv_stack: &[CandidateMV],
) -> u32 {
  let checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  cw.bc.blocks.set_ref_frames(tile_bo, bsize, refs);
  let mut w = WriterCounter::new();
  let tell = w.tell_frac();
  cw.write_is_inter(&mut w, tile_bo, true);
  cw.fill_neighbours_ref_counts(tile_bo);
  cw.write_ref_frames(&mut w, fi, tile_bo);
  if mode.is_compound() {
    cw.write_compound_mode(&mut w, mode, mode_context);
  } else {
    cw.write_inter_mode(&mut w, mode, mode_context);
  }
  let drl = |idx: usize| {
    usize::from(mv_stack[idx].weight < REF_CAT_LEVEL)
      + usize::from(mv_stack[idx + 1].weight < REF_CAT_LEVEL)
  };
  if mode == PredictionMode::NEWMV || mode == PredictionMode::NEW_NEWMV {
    if mv_stack.len() > 1 {
      cw.write_drl_mode(&mut w, false, drl(0));
    }
  } else if mode.has_nearmv() {
    let ref_mv_idx = mode.ref_mv_idx();
    for idx in 1..3 {
      if mv_stack.len() > idx + 1 {
        let drl_mode = ref_mv_idx > idx;
        cw.write_drl_mode(&mut w, drl_mode, drl(idx));
        if !drl_mode {
          break;
        }
      }
    }
  }
  let rate = ((w.tell_frac() - tell) << 6) as u32;
  cw.rollback(&checkpoint);
  rate
}

/// A compound candidate the type search runs on.
pub(super) struct CompoundCandidate {
  pub mode: PredictionMode,
  pub refs: [RefType; 2],
  pub mvs: [MotionVector; 2],
  pub filters: [FilterMode; 2],
}

/// The state the compound and inter-intra searches keep for one block.
// libaom: HandleInterModeArgs (cmp_mode, inter_intra_mode),
// MACROBLOCK (top_comp_avg_est_rd, top_smooth_interintra_rd,
// source_variance)
pub(super) struct BlockSearch {
  /// Whether NEW_NEWMV chose the average for a reference pair.
  pub(super) cmp_avg: [[bool; 9]; 9],
  /// The best smooth inter-intra mode of each reference.
  ii_mode: [Option<InterIntraMode>; 9],
  /// skip_cmp_using_top_cmp_avg_est_rd_lvl 3: the two best estimates.
  top_comp_avg: [f64; 2],
  /// skip_interintra_using_top_smooth_rd_lvl 2: TOP_SMOOTH_INTERINTRA_RD_COUNT.
  top_smooth: [f64; 2],
  source_variance: u32,
  /// prune_comp_type_by_model_rd = boosted ? 0 : 1
  model_prune: bool,
  /// disable_interinter_wedge_newmv_search = is_boosted_arf2_bwd_type ? 0 : 1
  wedge_newmv: bool,
}

impl BlockSearch {
  pub(super) fn new<T: Pixel>(
    fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
    tile_bo: TileBlockOffset, bsize: BlockSize, pyramid_depth: u64,
  ) -> Self {
    // frame_is_boosted and is_boosted_arf2_bwd_type: the top of the
    // pyramid, and every level above the leaves.
    let boosted = pyramid_depth > 0 && fi.pyramid_level == 0;
    let arf2 = fi.pyramid_level < pyramid_depth;
    BlockSearch {
      cmp_avg: [[false; 9]; 9],
      ii_mode: [None; 9],
      top_comp_avg: [f64::MAX; 2],
      top_smooth: [f64::MAX; 2],
      source_variance: source_variance(fi, ts, tile_bo, bsize),
      model_prune: !boosted,
      wedge_newmv: arf2,
    }
  }

  /// Records the type NEW_NEWMV chose for its pair.
  pub(super) fn set_cmp_mode(&mut self, refs: [RefType; 2], blend: InterBlend) {
    self.cmp_avg[refs[0] as usize][refs[1] as usize] =
      blend == InterBlend::Average;
  }
}

/// Per-pixel variance of the source luma block, at eight-bit scale.
// libaom: av1_get_perpixel_variance against AV1_VAR_OFFS, the variance
// functions (highbd_10/12 round the sums), ROUND_POWER_OF_TWO
fn source_variance<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, tile_bo: TileBlockOffset,
  bsize: BlockSize,
) -> u32 {
  let (w, h) = (bsize.width(), bsize.height());
  let depth = fi.sequence.bit_depth;
  let offs = 128i64 << (depth - 8);
  let src = source_luma(ts, tile_bo, w, h);
  let (mut sse, mut sum) = (0i64, 0i64);
  for &v in &src {
    let d = i64::from(v) - offs;
    sse += d * d;
    sum += d;
  }
  let shift = depth - 8;
  if shift > 0 {
    sse = (sse + (1 << (2 * shift - 1))) >> (2 * shift);
    sum = (sum + (1 << (shift - 1))) >> shift;
  }
  let n = (w * h) as i64;
  let var = (sse - sum * sum / n).max(0) as u64;
  let log2 = (w * h).trailing_zeros();
  ((var + (1 << (log2 - 1))) >> log2) as u32
}

/// Whether the masked types of a pair are skipped: the pair is from one
/// list, or a neighbour above or left uses neither of its references.
// SAH: skip_compound_on_ref_types (skip_on_ref_info 1)
fn skip_on_ref_info(
  cw: &ContextWriter, tile_bo: TileBlockOffset, refs: [RefType; 2],
) -> bool {
  let list = |r: RefType| r >= RefType::BWDREF_FRAME;
  if list(refs[0]) == list(refs[1]) {
    return true;
  }
  let (left, up) = (tile_bo.0.x > 0, tile_bo.0.y > 0);
  if !left && !up {
    return false;
  }
  let uses = |b: &crate::context::Block| {
    if !b.is_inter() {
      false
    } else if b.mode.is_compound() {
      b.ref_frames == refs
    } else {
      b.ref_frames[0] == refs[0] || b.ref_frames[0] == refs[1]
    }
  };
  !(left && uses(cw.bc.blocks.left_of(tile_bo))
    || up && uses(cw.bc.blocks.above_of(tile_bo)))
}

/// Chooses the compound type of a compound candidate and, for a mode with a
/// new motion vector, refines it for that type. `header_rate` is the rate of
/// the block header before the compound type, without the motion vectors.
// libaom: av1_compound_type_rd at speed 2 (good quality), and the gate after
// it in process_compound_inter_mode; SAH: inj_comp_modes at inter compound
// level 4 for which types are tried
pub(super) fn search_compound_type<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cand: &CompoundCandidate, me: Option<&CompoundMe<'_, T>>,
  ref_best_rd: f64, header_rate: u32, st: &mut BlockSearch,
) -> CompoundChoice {
  let tools = CompoundTools::of(&fi.sequence);
  let CompoundCandidate { mode, refs, mvs: cur_mv, filters } = *cand;
  // libaom: handle_newmv
  let rate_mv = me.map_or(0, |me| me.rate_mv(mode, cur_mv));
  // rd_stats->rate
  let mode_rate = header_rate + rate_mv;
  let equal = ref_distance(fi, refs[0]) == ref_distance(fi, refs[1]);
  // The type with its mask, as get_interinter_compound_mask_rate adds it
  let rate = |cw: &ContextWriter, blend| {
    cw.compound_type_rate(tile_bo, bsize, blend, tools, equal)
  };
  // libaom: get_interinter_compound_mask_rate
  let mask_rate = |cw: &ContextWriter, blend| match blend {
    InterBlend::Wedge { index, .. } => {
      symbol_cost_q9(&cw.fc.wedge_idx_cdf[bsize as usize], usize::from(index))
        + 512
    }
    InterBlend::DiffWtd { .. } => 512,
    _ => 0,
  };
  let (w, h) = (bsize.width(), bsize.height());
  let tile_rect = ts.tile_rect();
  let po = tile_bo.plane_offset(ts.rec.planes[0].plane_cfg);
  let predict = |ts: &mut TileStateMut<'_, T>, blend, mvs| {
    let mut dst =
      ts.rec.planes[0].subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
    mode.predict_inter(
      fi,
      tile_rect,
      0,
      po,
      &mut dst,
      w,
      h,
      refs,
      mvs,
      filters,
      &mut ts.inter_compound_buffers,
      blend,
    );
  };
  let intermediates = |ts: &mut TileStateMut<'_, T>| {
    predict(ts, InterBlend::Average, cur_mv);
    let (t1, t2, _) = ts.inter_compound_buffers.split_mut();
    (t1[..w * h].to_vec(), t2[..w * h].to_vec())
  };
  let model = Model::new(fi, ts, cw, tile_bo, bsize);
  let bit_depth = fi.sequence.bit_depth;

  // The types SAH injects after the average at inter compound level 4.
  // SAH: is_valid_bipred_ref passes the closest pair rav1e searches
  // (closest_refs).
  let mut preds: Option<(Vec<i16>, Vec<i16>)> = None;
  // do_nearest_near_new 0: a mode with one new motion vector keeps the
  // average only.
  let mixed = mode.has_newmv() && mode != PredictionMode::NEW_NEWMV;
  let masked_ok = (tools.jnt || tools.masked)
    && (!super::TEMP_R3_A || !mixed && !skip_on_ref_info(cw, tile_bo, refs)
    // max_mv_length 32
    && cur_mv.iter().all(|mv| mv.row.abs() <= 32 && mv.col.abs() <= 32)
    && {
      // svt_aom_calc_pred_masked_compound: pred0_to_pred1_mult 4
      let (t1, t2) = preds.insert(intermediates(ts));
      let sad: u64 = t1
        .iter()
        .zip(t2.iter())
        .map(|(&a, &b)| {
          u64::from(
            intermediate_to_pixel(a, bit_depth)
              .abs_diff(intermediate_to_pixel(b, bit_depth)),
          )
        })
        .sum();
      sad >= ((w * h * 4) << (bit_depth - 8)) as u64
    });
  // get_rd_thresh_from_best_rd with COMP_TYPE_RD_THRESH_SHIFT 4,
  // COMP_TYPE_RD_THRESH_SCALE 11
  let rd_thresh = ref_best_rd / 11. * 16.;
  let mut types = ArrayVec::<InterBlend, 4>::new();
  types.push(InterBlend::Average);
  if masked_ok {
    // SAH: no_sym_dist skips the distance type for the two closest
    // references.
    let sym = super::TEMP_R3_A && refs == [RefType::LAST_FRAME, RefType::BWDREF_FRAME];
    if tools.jnt && !sym {
      types.push(InterBlend::Distance);
    }
    if tools.masked {
      // libaom: enable_wedge_interinter_search,
      // disable_interinter_wedge_var_thresh 100; cmp_mode skips the wedge
      // when NEW_NEWMV chose the average.
      if wedge_allowed(bsize)
        && st.source_variance > 100
        && !st.cmp_avg[refs[0] as usize][refs[1] as usize]
      {
        types.push(InterBlend::Wedge { index: 0, sign: false });
      }
      types.push(InterBlend::DiffWtd { inverse: false });
    }
  }

  let mut best: Option<(InterBlend, f64, [MotionVector; 2])> = None;
  // comp_best_model_rd
  let mut best_model = i64::MAX;
  let mut ref_best = ref_best_rd;
  for blend in types {
    let best_rd = best.map_or(f64::MAX, |(_, rd, _)| rd);
    ref_best = ref_best.min(best_rd);
    // masked_type_cost
    let type_rate = rate(cw, blend) - mask_rate(cw, blend);
    let mode_rd = rd(fi, type_rate + mode_rate, ScaledDistortion::zero());
    if mode_rd >= ref_best {
      continue;
    }
    // (blend, rd, mvs, comp_model_rd_cur)
    let found: Option<(InterBlend, f64, [MotionVector; 2], i64)> = match blend
    {
      InterBlend::Average => {
        // enable_fast_compound_mode_search 1 refines the average.
        let (mvs, tmp_rate_mv) = match me {
          Some(me) => me.interinter(mode, cur_mv, None),
          None => (cur_mv, rate_mv),
        };
        predict(ts, blend, mvs);
        let (sse, n) = visible_sse(fi, ts, tile_bo, bsize);
        let model_rd = model.cost(sse, n, type_rate + tmp_rate_mv);
        let found = estimate_luma(fi, ts, cw, bsize, tile_bo, mode, f64::MAX)
          .map(|(r, d)| {
            (blend, rd(fi, type_rate + tmp_rate_mv + r, d), mvs, model_rd)
          });
        // push_comp_avg_est_rd, prune_comp_eval_using_comp_avg_est_rd
        let est = found.map_or(f64::MAX, |f| f.1);
        let top = &mut st.top_comp_avg;
        if est < top[0] {
          top[1] = top[0];
          top[0] = est;
        } else if est < top[1] {
          top[1] = est;
        }
        if top[1] != f64::MAX && ref_best != f64::MAX && est > top[1] {
          return CompoundChoice { blend, mvs, accept: false };
        }
        found
      }
      InterBlend::Distance => {
        // SAH injects the distance type with the motion vectors of the
        // average; libaom: the skip_mv_refinement_for_avg_distwtd branch.
        let thresh = best_rd.min(rd_thresh) - mode_rd;
        if thresh < 0. {
          None
        } else {
          predict(ts, blend, cur_mv);
          let (sse, n) = visible_sse(fi, ts, tile_bo, bsize);
          let model_rd = model.cost(sse, n, type_rate + rate_mv);
          estimate_luma(fi, ts, cw, bsize, tile_bo, mode, thresh).map(
            |(r, d)| {
              (blend, rd(fi, type_rate + rate_mv + r, d), cur_mv, model_rd)
            },
          )
        }
      }
      InterBlend::Wedge { .. } | InterBlend::DiffWtd { .. } => {
        if let InterBlend::DiffWtd { .. } = blend {
          // comp_type_rd_threshold_mul / div at prune_comp_type_by_comp_avg 2
          if best_rd < f64::MAX && best_rd / 16. * 12. >= ref_best {
            continue;
          }
        }
        // libaom: masked_compound_type_rd
        let thresh = best_rd.min(rd_thresh);
        // min_mask_rate av1_cost_literal(1)
        if rd(fi, type_rate + 512 + mode_rate, ScaledDistortion::zero())
          > thresh
        {
          continue;
        }
        let (t1, t2) = &*preds.get_or_insert_with(|| intermediates(ts));
        let p0: Vec<i32> =
          t1.iter().map(|&t| intermediate_to_pixel(t, bit_depth)).collect();
        let p1: Vec<i32> =
          t2.iter().map(|&t| intermediate_to_pixel(t, bit_depth)).collect();
        // pick_interinter_wedge, pick_interinter_seg
        let (blend, pick_rd) = match blend {
          InterBlend::Wedge { .. } => {
            let (index, sign, pick_rd) =
              pick_wedge(fi, ts, cw, tile_bo, bsize, &model, &p0, &p1);
            (InterBlend::Wedge { index, sign }, pick_rd)
          }
          _ => {
            let inverse =
              pick_interinter_seg(fi, ts, cw, tile_bo, bsize, &p0, &p1);
            (InterBlend::DiffWtd { inverse }, i64::MAX)
          }
        };
        let rs2 = rate(cw, blend);
        let best_rd_cur = pick_rd.saturating_add(model.rdcost(rs2 + rate_mv, 0));
        if rd(fi, rs2 + mode_rate, ScaledDistortion::zero()) > thresh {
          continue;
        }
        let mask = match blend {
          InterBlend::Wedge { index, sign } => {
            wedge_mask(bsize, sign, index.into()).to_vec()
          }
          InterBlend::DiffWtd { inverse } => {
            let mut mask = vec![0u8; w * h];
            diffwtd_mask_pixels(&mut mask, &p0, &p1, inverse, bit_depth);
            mask
          }
          _ => unreachable!(),
        };
        let mut mvs = cur_mv;
        let mut tmp_rate_mv = rate_mv;
        let mut model_rd: i64;
        let mut prune = false;
        let newmv = matches!(blend, InterBlend::Wedge { .. }) && st.wedge_newmv;
        match me {
          Some(me) if newmv => {
            // wedge_newmv_search
            (mvs, tmp_rate_mv) = me.interinter(mode, cur_mv, Some(&mask));
            predict(ts, blend, mvs);
            let (sse, n) = visible_sse(fi, ts, tile_bo, bsize);
            model_rd = model.cost(sse, n, rs2 + tmp_rate_mv);
            if model_rd >= best_rd_cur {
              if st.model_prune
                && best_rd_cur > best_model
                && best_model != i64::MAX
              {
                prune = true;
              } else {
                mvs = cur_mv;
                tmp_rate_mv = rate_mv;
                blend_luma(fi, ts, tile_bo, bsize, t1, t2, &mask);
                model_rd = best_rd_cur;
              }
            }
          }
          _ => {
            blend_luma(fi, ts, tile_bo, bsize, t1, t2, &mask);
            let (sse, n) = visible_sse(fi, ts, tile_bo, bsize);
            model_rd = model.cost(sse, n, rs2 + rate_mv);
          }
        }
        // prune_comp_type_by_model_rd
        if prune
          || st.model_prune && model_rd > best_model && best_model != i64::MAX
        {
          None
        } else {
          let tmp_mode_rd = rd(fi, rs2 + tmp_rate_mv, ScaledDistortion::zero());
          estimate_luma(fi, ts, cw, bsize, tile_bo, mode, thresh - tmp_mode_rd)
            .map(|(r, d)| {
              (blend, rd(fi, rs2 + tmp_rate_mv + r, d), mvs, model_rd)
            })
        }
      }
      InterBlend::InterIntra { .. } => unreachable!(),
    };
    // update_best_info
    if let Some((blend, this_rd, mvs, model_rd)) = found {
      if this_rd < best_rd {
        best = Some((blend, this_rd, mvs));
        best_model = model_rd;
      }
    }
  }

  let accept = match best {
    Some((_, best_rd, _)) => {
      ref_best_rd == f64::MAX || best_rd / 16. * 11. <= ref_best_rd
    }
    None => ref_best_rd == f64::MAX,
  };
  let (blend, mvs) =
    best.map_or((InterBlend::Average, cur_mv), |(blend, _, mvs)| (blend, mvs));
  CompoundChoice { blend, mvs, accept }
}

/// The outcome of the compound type search.
pub(super) struct CompoundChoice {
  /// The best type, or the average when none was evaluated; libaom records
  /// it as `cmp_mode` for the pair.
  pub blend: InterBlend,
  pub mvs: [MotionVector; 2],
  /// Whether the candidate is good enough to evaluate in full.
  pub accept: bool,
}

/// The wedge with the best model RD, its sign chosen from the residuals, and
/// that RD without the index rate.
// libaom: pick_wedge (fast_wedge_sign_estimate 0),
// av1_wedge_compute_delta_squares, av1_wedge_sign_from_residuals
#[allow(clippy::too_many_arguments)]
fn pick_wedge<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
  tile_bo: TileBlockOffset, bsize: BlockSize, model: &Model, p0: &[i32],
  p1: &[i32],
) -> (u8, bool, i64) {
  let (w, h) = (bsize.width(), bsize.height());
  let bit_depth = fi.sequence.bit_depth;
  let src = source_luma(ts, tile_bo, w, h);
  let residual0: Vec<i16> =
    src.iter().zip(p0).map(|(&s, &p)| (s - p) as i16).collect();
  let residual1: Vec<i16> =
    src.iter().zip(p1).map(|(&s, &p)| (s - p) as i16).collect();
  let diff10: Vec<i16> =
    p1.iter().zip(p0).map(|(&a, &b)| (a - b) as i16).collect();
  let squares = |r: &[i16]| -> i64 { r.iter().map(|&v| i64::from(v).pow(2)).sum() };
  // WEDGE_WEIGHT_BITS 6
  let sign_limit = (squares(&residual0) - squares(&residual1)) * 64 / 2;
  let ds: Vec<i32> = residual0
    .iter()
    .zip(&residual1)
    .map(|(&a, &b)| {
      (i32::from(a) * i32::from(a) - i32::from(b) * i32::from(b))
        .clamp(i16::MIN.into(), i16::MAX.into())
    })
    .collect();
  let idx_cost = |index: u8| {
    symbol_cost_q9(&cw.fc.wedge_idx_cdf[bsize as usize], usize::from(index))
  };
  let mut best = (i64::MAX, 0u8, false);
  for index in 0..16u8 {
    let m = wedge_mask(bsize, false, index.into());
    let acc: i64 =
      ds.iter().zip(m).map(|(&d, &m)| i64::from(d) * i64::from(m)).sum();
    let sign = acc > sign_limit;
    let mask = wedge_mask(bsize, sign, index.into());
    let sse =
      round_sse(wedge_sse_from_residuals(&residual1, &diff10, mask), bit_depth);
    let cost = model.cost(sse, w * h, idx_cost(index));
    if cost < best.0 {
      best = (cost, index, sign);
    }
  }
  let (cost, index, sign) = best;
  (index, sign, cost - model.rdcost(idx_cost(index), 0))
}

/// Whether the inverse difference-weighted mask is the better one.
// libaom: pick_interinter_seg, get_inter_predictors_masked_compound
fn pick_interinter_seg<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
  tile_bo: TileBlockOffset, bsize: BlockSize, p0: &[i32], p1: &[i32],
) -> bool {
  let (w, h) = (bsize.width(), bsize.height());
  let bit_depth = fi.sequence.bit_depth;
  let src = source_luma(ts, tile_bo, w, h);
  let residual1: Vec<i16> =
    src.iter().zip(p1).map(|(&s, &p)| (s - p) as i16).collect();
  let diff10: Vec<i16> =
    p1.iter().zip(p0).map(|(&a, &b)| (a - b) as i16).collect();
  let model = Model::new(fi, ts, cw, tile_bo, bsize);
  let mut mask = vec![0u8; w * h];
  let mut best = (i64::MAX, false);
  for inverse in [false, true] {
    diffwtd_mask_pixels(&mut mask, p0, p1, inverse, bit_depth);
    let sse = round_sse(
      wedge_sse_from_residuals(&residual1, &diff10, &mask),
      bit_depth,
    );
    let cost = model.cost(sse, w * h, 0);
    if cost < best.0 {
      best = (cost, inverse);
    }
  }
  best.1
}

const II_MODES: [InterIntraMode; 4] = [
  InterIntraMode::II_DC_PRED,
  InterIntraMode::II_V_PRED,
  InterIntraMode::II_H_PRED,
  InterIntraMode::II_SMOOTH_PRED,
];

/// Chooses the inter-intra blend of a single-reference candidate. `None`
/// means inter-intra is not worth evaluating in full.
// libaom: av1_handle_inter_intra_mode at speed 2 (good quality)
#[allow(clippy::too_many_arguments)]
pub(super) fn search_interintra<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  mode: PredictionMode, refs: [RefType; 2], mvs: [MotionVector; 2],
  filters: [FilterMode; 2], me: Option<&CompoundMe<'_, T>>, ref_best_rd: f64,
  st: &mut BlockSearch,
) -> Option<(InterBlend, [MotionVector; 2])> {
  debug_assert!(interintra_allowed(bsize) && !mode.is_compound());
  let (w, h) = (bsize.width(), bsize.height());
  let tile_rect = ts.tile_rect();
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let po = tile_bo.plane_offset(ts.rec.planes[0].plane_cfg);
  let zero = ScaledDistortion::zero();
  // libaom: handle_newmv
  let rate_mv = me.map_or(0, |me| me.bit_cost(mvs[0], 0));
  // interintra_mode_cost, wedge_interintra_cost, wedge_idx_cost
  let mode_cost = |cw: &ContextWriter, ii_mode| {
    cw.interintra_mode_rate(bsize, ii_mode)
  };
  let wedge_flag_cost = |cw: &ContextWriter, wedge: bool| {
    symbol_cost_q9(&cw.fc.wedge_interintra_cdf[bsize as usize], usize::from(wedge))
  };
  let idx_cost = |cw: &ContextWriter, index: u8| {
    symbol_cost_q9(&cw.fc.wedge_idx_cdf[bsize as usize], usize::from(index))
  };
  // enable_wedge_interintra_search, disable_interintra_wedge_var_thresh 100
  let try_wedge = wedge_allowed(bsize) && st.source_variance > 100;
  // compute_rd_thresh: INTER_INTRA_RD_THRESH_SHIFT 4,
  // INTER_INTRA_RD_THRESH_SCALE 9
  let rd_thresh = |rate: u32| ref_best_rd / 9. * 16. - rd(fi, rate, zero);

  // reuse_inter_intra_mode 1: a mode already chosen for this reference
  // that cannot pay its own rate ends the search early.
  let reused = st.ii_mode[refs[0] as usize];
  if let Some(ii_mode) = reused {
    let rmode = mode_cost(cw, ii_mode) + wedge_flag_cost(cw, false);
    if ref_best_rd < f64::MAX && rd_thresh(rmode + rate_mv) < 0. {
      return None;
    }
  }

  // Single reference inter prediction
  let predict_single = |ts: &mut TileStateMut<'_, T>, mvs| -> Vec<i32> {
    let mut dst = ts.rec.planes[0].subregion_mut(area);
    mode.predict_inter(
      fi,
      tile_rect,
      0,
      po,
      &mut dst,
      w,
      h,
      refs,
      mvs,
      filters,
      &mut ts.inter_compound_buffers,
      InterBlend::Average,
    );
    (0..h).flat_map(|r| dst[r][..w].iter().map(|&v| i32::cast_from(v))).collect()
  };
  let inter = predict_single(ts, mvs);
  let intra_pred = |ts: &mut TileStateMut<'_, T>, ii_mode| {
    let mut out = ArrayVec::<T, { 32 * 32 }>::new();
    interintra_intra_pred(
      fi,
      &mut ts.rec.planes[0],
      tile_rect,
      tile_bo,
      bsize,
      bsize,
      ii_mode,
      &mut out,
    );
    out
  };
  let model = Model::new(fi, ts, cw, tile_bo, bsize);

  // Writes the blend into the reconstruction.
  let write = |ts: &mut TileStateMut<'_, T>,
               inter: &[i32],
               intra: &[T],
               mask: &dyn Fn(usize, usize) -> u8| {
    let mut dst = ts.rec.planes[0].subregion_mut(area);
    for r in 0..h {
      for c in 0..w {
        dst[r][c] = T::cast_from(inter[r * w + c]);
      }
    }
    interintra_blend(&mut dst, intra, w, h, mask);
  };

  // Smooth: the mode with the best model RD, unless one was chosen for
  // this reference, then an estimate of it.
  // libaom: handle_smooth_inter_intra_mode, compute_best_interintra_mode
  let (smooth_mode, intra) = match reused {
    Some(ii_mode) => (ii_mode, intra_pred(ts, ii_mode)),
    None => {
      let mut best_mode = (i64::MAX, II_MODES[0], ArrayVec::new());
      for &ii_mode in &II_MODES {
        let intra = intra_pred(ts, ii_mode);
        write(ts, &inter, &intra, &|r, c| {
          smooth_interintra_weight(ii_mode, r, c, w, h)
        });
        let (sse, n) = visible_sse(fi, ts, tile_bo, bsize);
        let cost = model.cost(sse, n, mode_cost(cw, ii_mode));
        if cost < best_mode.0 {
          best_mode = (cost, ii_mode, intra);
        }
      }
      st.ii_mode[refs[0] as usize] = Some(best_mode.1);
      (best_mode.1, best_mode.2)
    }
  };
  let smooth = InterBlend::InterIntra { mode: smooth_mode, wedge: None };
  write(ts, &inter, &intra, &|r, c| {
    smooth_interintra_weight(smooth_mode, r, c, w, h)
  });
  let rmode = mode_cost(cw, smooth_mode) + wedge_flag_cost(cw, false);
  let total_mode_rate = rmode + rate_mv;
  let (r, d) = estimate_luma(
    fi,
    ts,
    cw,
    bsize,
    tile_bo,
    mode,
    rd_thresh(total_mode_rate),
  )?;
  let smooth_rd = rd(fi, total_mode_rate + r, d);
  // push_smooth_interintra_rd, prune_interintra_using_smooth_rd at
  // skip_interintra_using_top_smooth_rd_lvl 2 (one candidate)
  let top = &mut st.top_smooth;
  if smooth_rd < top[0] {
    top[1] = top[0];
    top[0] = smooth_rd;
  } else if smooth_rd < top[1] {
    top[1] = smooth_rd;
  }
  if top[0] != f64::MAX && smooth_rd > top[0] {
    return None;
  }
  if ref_best_rd < f64::MAX && smooth_rd / 16. * 9. > ref_best_rd {
    return None;
  }
  if !try_wedge {
    return Some((smooth, mvs));
  }

  // Wedge: the best sign-0 wedge for the smooth mode by model RD, then its
  // cost, a refinement of a new motion vector, and an estimate.
  // libaom: handle_wedge_inter_intra_mode (fast_interintra_wedge_search 1),
  // pick_interintra_wedge, pick_wedge_fixed_sign
  let bit_depth = fi.sequence.bit_depth;
  let src = source_luma(ts, tile_bo, w, h);
  let residual1: Vec<i16> =
    src.iter().zip(&inter).map(|(&s, &p)| (s - p) as i16).collect();
  let diff10: Vec<i16> = inter
    .iter()
    .zip(&intra)
    .map(|(&a, &b)| (a - i32::cast_from(b)) as i16)
    .collect();
  let mut pick = (i64::MAX, 0u8);
  for index in 0..16u8 {
    let mask = wedge_mask(bsize, false, index.into());
    let sse = round_sse(
      wedge_sse_from_residuals(&residual1, &diff10, mask),
      bit_depth,
    );
    let cost = model.cost(sse, w * h, idx_cost(cw, index));
    if cost < pick.0 {
      pick = (cost, index);
    }
  }
  let index = pick.1;
  let mut best_rd = pick.0 - model.rdcost(idx_cost(cw, index), 0);
  let wedge = InterBlend::InterIntra { mode: smooth_mode, wedge: Some(index) };
  let mask = wedge_mask(bsize, false, index.into());
  let rate_overhead = mode_cost(cw, smooth_mode)
    + idx_cost(cw, index)
    + wedge_flag_cost(cw, true);
  best_rd += model.rdcost(rate_overhead + rate_mv, 0);
  let mut wedge_mvs = mvs;
  let mut tmp_rate_mv = rate_mv;
  let mut refined = None;
  // Refine the new motion vector against the intra prediction, the inter
  // prediction weighted by the negative of the mask.
  // libaom: av1_compound_single_motion_search
  if let Some(me) = me {
    let second: Vec<i32> = intra.iter().map(|&v| i32::cast_from(v)).collect();
    let neg = wedge_mask(bsize, true, index.into());
    let (mv, mv_rate) = me.single(0, mvs[0], &second, Some(neg));
    if mv != mvs[0] {
      let mut tmp = mvs;
      tmp[0] = mv;
      let inter = predict_single(ts, tmp);
      write(ts, &inter, &intra, &|r, c| mask[r * w + c]);
      let (sse, n) = visible_sse(fi, ts, tile_bo, bsize);
      if model.cost(sse, n, mv_rate + rate_overhead) < best_rd {
        wedge_mvs = tmp;
        tmp_rate_mv = mv_rate;
        refined = Some(inter);
      }
    }
  }
  write(ts, refined.as_deref().unwrap_or(&inter), &intra, &|r, c| {
    mask[r * w + c]
  });
  let mode_rd = rd(fi, rate_overhead + tmp_rate_mv, zero);
  let wedge_rd =
    estimate_luma(fi, ts, cw, bsize, tile_bo, mode, smooth_rd - mode_rd)
      .map(|(r, d)| rd(fi, rate_overhead + tmp_rate_mv + r, d));
  match wedge_rd {
    Some(wedge_rd) if wedge_rd < smooth_rd => Some((wedge, wedge_mvs)),
    _ => Some((smooth, mvs)),
  }
}

// TEMP-R3 measurement only
#[allow(clippy::all)]
pub(super) fn search_compound_type_a3<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cand: &CompoundCandidate, me: Option<&CompoundMe<'_, T>>,
  ref_best_rd: f64, header_rate: u32, skip_wedge: bool,
  wedge_reuse: &mut Option<(u8, bool)>,
) -> CompoundChoice {
  let tools = CompoundTools::of(&fi.sequence);
  let CompoundCandidate { mode, refs, mvs: cur_mv, filters } = *cand;
  // libaom: handle_newmv
  let rate_mv = me.map_or(0, |me| me.rate_mv(mode, cur_mv));
  // rd_stats->rate
  let mode_rate = header_rate + rate_mv;
  let equal = ref_distance(fi, refs[0]) == ref_distance(fi, refs[1]);
  // The type with its mask, as get_interinter_compound_mask_rate adds it
  let rate = |cw: &ContextWriter, blend| {
    cw.compound_type_rate(tile_bo, bsize, blend, tools, equal)
  };
  // libaom: get_interinter_compound_mask_rate
  let mask_rate = |cw: &ContextWriter, blend| match blend {
    InterBlend::Wedge { index, .. } => {
      symbol_cost_q9(&cw.fc.wedge_idx_cdf[bsize as usize], usize::from(index))
        + 512
    }
    InterBlend::DiffWtd { .. } => 512,
    _ => 0,
  };
  let (w, h) = (bsize.width(), bsize.height());
  let tile_rect = ts.tile_rect();
  let po = tile_bo.plane_offset(ts.rec.planes[0].plane_cfg);
  let predict = |ts: &mut TileStateMut<'_, T>, blend, mvs| {
    let mut dst =
      ts.rec.planes[0].subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
    mode.predict_inter(
      fi,
      tile_rect,
      0,
      po,
      &mut dst,
      w,
      h,
      refs,
      mvs,
      filters,
      &mut ts.inter_compound_buffers,
      blend,
    );
  };

  // get_rd_thresh_from_best_rd with COMP_TYPE_RD_THRESH_SHIFT 4,
  // COMP_TYPE_RD_THRESH_SCALE 11
  let rd_thresh = ref_best_rd / 11. * 16.;
  let mut types = ArrayVec::<InterBlend, 4>::new();
  types.push(InterBlend::Average);
  if tools.jnt {
    types.push(InterBlend::Distance);
  }
  if tools.masked {
    if wedge_allowed(bsize) && !skip_wedge {
      types.push(InterBlend::Wedge { index: 0, sign: false });
    }
    types.push(InterBlend::DiffWtd { inverse: false });
  }

  let mut best: Option<(InterBlend, f64, [MotionVector; 2])> = None;
  let mut ref_best = ref_best_rd;
  // The two predictions as intermediates, for the masked types.
  let mut intermediates: Option<(Vec<i16>, Vec<i16>)> = None;
  for blend in types {
    let best_rd = best.map_or(f64::MAX, |(_, rd, _)| rd);
    ref_best = ref_best.min(best_rd);
    // masked_type_cost
    let type_rate = rate(cw, blend) - mask_rate(cw, blend);
    if rd(fi, type_rate + mode_rate, ScaledDistortion::zero()) >= ref_best {
      continue;
    }
    let found = match blend {
      InterBlend::Average | InterBlend::Distance => {
        let (mvs, tmp_rate_mv) = match me {
          Some(me) => {
            let weight;
            let mask = if blend == InterBlend::Distance {
              weight = vec![
                4 * crate::compound::distance_weight(fi, refs);
                w * h
              ];
              Some(&weight[..])
            } else {
              None
            };
            me.interinter(mode, cur_mv, mask)
          }
          None => (cur_mv, rate_mv),
        };
        predict(ts, blend, mvs);
        estimate_luma(fi, ts, cw, bsize, tile_bo, mode, f64::MAX)
          .map(|(r, d)| (blend, rd(fi, type_rate + tmp_rate_mv + r, d), mvs))
      }
      InterBlend::Wedge { .. } => {
        // wedge_newmv_search: disable_interinter_wedge_newmv_search is 0
        let refine = |blend| match (me, blend) {
          (Some(me), InterBlend::Wedge { index, sign }) => me.interinter(
            mode,
            cur_mv,
            Some(wedge_mask(bsize, sign, index.into())),
          ),
          _ => (cur_mv, rate_mv),
        };
        let mut found: Option<(InterBlend, f64, [MotionVector; 2])> = None;
        match *wedge_reuse {
          None => {
            let preds = if me.is_none() {
              Some(&*intermediates.get_or_insert_with(|| {
                predict(ts, InterBlend::Average, cur_mv);
                let (t1, t2, _) = ts.inter_compound_buffers.split_mut();
                (t1[..w * h].to_vec(), t2[..w * h].to_vec())
              }))
            } else {
              None
            };
            let mut best_mask = (0u8, false);
            for index in 0..16u8 {
              for sign in [false, true] {
                let blend = InterBlend::Wedge { index, sign };
                let rs2 = rate(cw, blend);
                let mode_rd = rd(fi, rs2 + mode_rate, ScaledDistortion::zero());
                if mode_rd >= ref_best / 2. {
                  continue;
                }
                let (mvs, tmp_rate_mv) = refine(blend);
                match preds {
                  Some((t1, t2)) => {
                    let mask = wedge_mask(bsize, sign, index.into());
                    blend_luma(fi, ts, tile_bo, bsize, t1, t2, mask);
                  }
                  None => predict(ts, blend, mvs),
                }
                let limit =
                  found.map_or(f64::MAX, |(_, rd, _)| rd).min(ref_best);
                let Some((r, d)) =
                  estimate_luma(fi, ts, cw, bsize, tile_bo, mode, limit)
                else {
                  continue;
                };
                let this_rd = rd(fi, rs2 + tmp_rate_mv + r, d);
                if found.map_or(true, |(_, rd, _)| this_rd < rd) {
                  found = Some((blend, this_rd, mvs));
                  best_mask = (index, sign);
                }
              }
            }
            // libaom: save_mask_search_results at reuse_mask_search_results 0
            if mode == PredictionMode::NEW_NEWMV {
              *wedge_reuse = Some(best_mask);
            }
          }
          Some((index, sign)) => {
            let blend = InterBlend::Wedge { index, sign };
            let rs2 = rate(cw, blend);
            let (mvs, tmp_rate_mv) = refine(blend);
            predict(ts, blend, mvs);
            found = estimate_luma(fi, ts, cw, bsize, tile_bo, mode, f64::MAX)
              .map(|(r, d)| (blend, rd(fi, rs2 + tmp_rate_mv + r, d), mvs));
          }
        }
        found
      }
      InterBlend::DiffWtd { .. } => {
        // comp_type_rd_threshold_mul / div at prune_comp_type_by_comp_avg 0
        if best_rd < f64::MAX && best_rd / 3. >= ref_best {
          continue;
        }
        // libaom: masked_compound_type_rd
        let thresh = best_rd.min(rd_thresh);
        let rs2 = rate(cw, blend);
        if rd(fi, rs2 + mode_rate, ScaledDistortion::zero()) > thresh {
          continue;
        }
        let (t1, t2) = intermediates.get_or_insert_with(|| {
          predict(ts, InterBlend::Average, cur_mv);
          let (t1, t2, _) = ts.inter_compound_buffers.split_mut();
          (t1[..w * h].to_vec(), t2[..w * h].to_vec())
        });
        let p0: Vec<i32> = t1.iter().map(|&t| intermediate_to_pixel(t, fi.sequence.bit_depth)).collect();
        let p1: Vec<i32> = t2.iter().map(|&t| intermediate_to_pixel(t, fi.sequence.bit_depth)).collect();
        let inverse = pick_interinter_seg(fi, ts, cw, tile_bo, bsize, &p0, &p1);
        let blend = InterBlend::DiffWtd { inverse };
        let rs2 = rate(cw, blend);
        if rd(fi, rs2 + mode_rate, ScaledDistortion::zero()) > thresh {
          continue;
        }
        predict(ts, blend, cur_mv);
        let tmp_mode_rd = rd(fi, rs2 + rate_mv, ScaledDistortion::zero());
        estimate_luma(fi, ts, cw, bsize, tile_bo, mode, thresh - tmp_mode_rd)
          .map(|(r, d)| (blend, rd(fi, rs2 + rate_mv + r, d), cur_mv))
      }
      InterBlend::InterIntra { .. } => unreachable!(),
    };
    if let Some((blend, this_rd, mvs)) = found {
      if this_rd < best_rd {
        best = Some((blend, this_rd, mvs));
      }
    }
  }

  let accept = match best {
    Some((_, best_rd, _)) => {
      ref_best_rd == f64::MAX || best_rd / 16. * 11. <= ref_best_rd
    }
    None => ref_best_rd == f64::MAX,
  };
  let (blend, mvs) =
    best.map_or((InterBlend::Average, cur_mv), |(blend, _, mvs)| (blend, mvs));
  CompoundChoice { blend, mvs, accept }
}


// TEMP-R3 measurement only
#[allow(clippy::all)]
pub(super) fn search_interintra_a3<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  mode: PredictionMode, refs: [RefType; 2], mvs: [MotionVector; 2],
  filters: [FilterMode; 2], me: Option<&CompoundMe<'_, T>>, ref_best_rd: f64,
) -> Option<(InterBlend, [MotionVector; 2])> {
  debug_assert!(interintra_allowed(bsize) && !mode.is_compound());
  let (w, h) = (bsize.width(), bsize.height());
  let tile_rect = ts.tile_rect();
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let po = tile_bo.plane_offset(ts.rec.planes[0].plane_cfg);
  let zero = ScaledDistortion::zero();
  // libaom: handle_newmv
  let rate_mv = me.map_or(0, |me| me.bit_cost(mvs[0], 0));
  // interintra_mode_cost, wedge_interintra_cost, wedge_idx_cost
  let mode_cost = |cw: &ContextWriter, ii_mode| {
    cw.interintra_mode_rate(bsize, ii_mode)
  };
  let wedge_flag_cost = |cw: &ContextWriter, wedge: bool| {
    symbol_cost_q9(&cw.fc.wedge_interintra_cdf[bsize as usize], usize::from(wedge))
  };
  let idx_cost = |cw: &ContextWriter, index: u8| {
    symbol_cost_q9(&cw.fc.wedge_idx_cdf[bsize as usize], usize::from(index))
  };

  // Single reference inter prediction
  let predict_single = |ts: &mut TileStateMut<'_, T>, mvs| -> Vec<i32> {
    let mut dst = ts.rec.planes[0].subregion_mut(area);
    mode.predict_inter(
      fi,
      tile_rect,
      0,
      po,
      &mut dst,
      w,
      h,
      refs,
      mvs,
      filters,
      &mut ts.inter_compound_buffers,
      InterBlend::Average,
    );
    (0..h).flat_map(|r| dst[r][..w].iter().map(|&v| i32::cast_from(v))).collect()
  };
  let inter = predict_single(ts, mvs);
  let mut intra = [(); 4].map(|_| ArrayVec::<T, { 32 * 32 }>::new());
  for (out, &ii_mode) in intra.iter_mut().zip(&II_MODES) {
    interintra_intra_pred(
      fi,
      &mut ts.rec.planes[0],
      tile_rect,
      tile_bo,
      bsize,
      bsize,
      ii_mode,
      out,
    );
  }
  let src = source_luma(ts, tile_bo, w, h);
  let model = Model::new(fi, ts, cw, tile_bo, bsize);

  // Writes the blend into the reconstruction.
  let write = |ts: &mut TileStateMut<'_, T>,
               inter: &[i32],
               intra: &[T],
               mask: &dyn Fn(usize, usize) -> u8| {
    let mut dst = ts.rec.planes[0].subregion_mut(area);
    for r in 0..h {
      for c in 0..w {
        dst[r][c] = T::cast_from(inter[r * w + c]);
      }
    }
    interintra_blend(&mut dst, intra, w, h, mask);
  };

  // Smooth: the mode with the best model RD, then an estimate of it.
  // libaom: handle_smooth_inter_intra_mode, compute_best_interintra_mode
  let mut best_mode = (i64::MAX, 0);
  for (k, &ii_mode) in II_MODES.iter().enumerate() {
    write(ts, &inter, &intra[k], &|r, c| {
      smooth_interintra_weight(ii_mode, r, c, w, h)
    });
    let (sse, n) = visible_sse(fi, ts, tile_bo, bsize);
    let cost = model.cost(sse, n, mode_cost(cw, ii_mode));
    if cost < best_mode.0 {
      best_mode = (cost, k);
    }
  }
  let smooth_mode = II_MODES[best_mode.1];
  let smooth = InterBlend::InterIntra { mode: smooth_mode, wedge: None };
  write(ts, &inter, &intra[best_mode.1], &|r, c| {
    smooth_interintra_weight(smooth_mode, r, c, w, h)
  });
  let rmode = mode_cost(cw, smooth_mode) + wedge_flag_cost(cw, false);
  let total_mode_rate = rmode + rate_mv;
  // compute_rd_thresh: INTER_INTRA_RD_THRESH_SHIFT 4,
  // INTER_INTRA_RD_THRESH_SCALE 9
  let thresh = ref_best_rd / 9. * 16. - rd(fi, total_mode_rate, zero);
  let (r, d) = estimate_luma(fi, ts, cw, bsize, tile_bo, mode, thresh)?;
  let smooth_rd = rd(fi, total_mode_rate + r, d);
  if ref_best_rd < f64::MAX && smooth_rd / 16. * 9. > ref_best_rd {
    return None;
  }

  // Wedge: for every mode its best sign-0 wedge by model RD, then the best
  // mode with its wedge cost, a refinement of a new motion vector, and an
  // estimate.
  // libaom: handle_wedge_inter_intra_mode, compute_best_wedge_interintra,
  // pick_interintra_wedge, pick_wedge_fixed_sign
  let bit_depth = fi.sequence.bit_depth;
  let residual1: Vec<i16> =
    src.iter().zip(&inter).map(|(&s, &p)| (s - p) as i16).collect();
  let mut best_total = i64::MAX;
  let mut best_wedge = (i64::MAX, 0, 0u8);
  for (k, &ii_mode) in II_MODES.iter().enumerate() {
    let diff10: Vec<i16> = inter
      .iter()
      .zip(&intra[k])
      .map(|(&a, &b)| (a - i32::cast_from(b)) as i16)
      .collect();
    let mut pick = (i64::MAX, 0u8);
    for index in 0..16u8 {
      let mask = wedge_mask(bsize, false, index.into());
      let sse = round_sse(
        wedge_sse_from_residuals(&residual1, &diff10, mask),
        bit_depth,
      );
      let cost = model.cost(sse, w * h, idx_cost(cw, index));
      if cost < pick.0 {
        pick = (cost, index);
      }
    }
    let index = pick.1;
    let wedge_rd = pick.0 - model.rdcost(idx_cost(cw, index), 0);
    let total = wedge_rd
      + model.rdcost(mode_cost(cw, ii_mode) + idx_cost(cw, index), 0);
    if total < best_total {
      best_total = total;
      best_wedge = (wedge_rd, k, index);
    }
  }
  let (mut best_rd, k, index) = best_wedge;
  let wedge = InterBlend::InterIntra { mode: II_MODES[k], wedge: Some(index) };
  let mask = wedge_mask(bsize, false, index.into());
  let rate_overhead = mode_cost(cw, II_MODES[k])
    + idx_cost(cw, index)
    + wedge_flag_cost(cw, true);
  best_rd += model.rdcost(rate_overhead + rate_mv, 0);
  let mut wedge_mvs = mvs;
  let mut tmp_rate_mv = rate_mv;
  let mut refined = None;
  // Refine the new motion vector against the intra prediction, the inter
  // prediction weighted by the negative of the mask.
  // libaom: av1_compound_single_motion_search
  if let Some(me) = me {
    let second: Vec<i32> = intra[k].iter().map(|&v| i32::cast_from(v)).collect();
    let neg = wedge_mask(bsize, true, index.into());
    let (mv, mv_rate) = me.single(0, mvs[0], &second, Some(neg));
    if mv != mvs[0] {
      let mut tmp = mvs;
      tmp[0] = mv;
      let inter = predict_single(ts, tmp);
      write(ts, &inter, &intra[k], &|r, c| mask[r * w + c]);
      let (sse, n) = visible_sse(fi, ts, tile_bo, bsize);
      if model.cost(sse, n, mv_rate + rate_overhead) < best_rd {
        wedge_mvs = tmp;
        tmp_rate_mv = mv_rate;
        refined = Some(inter);
      }
    }
  }
  write(ts, refined.as_deref().unwrap_or(&inter), &intra[k], &|r, c| {
    mask[r * w + c]
  });
  let mode_rd = rd(fi, rate_overhead + tmp_rate_mv, zero);
  let wedge_rd =
    estimate_luma(fi, ts, cw, bsize, tile_bo, mode, smooth_rd - mode_rd)
      .map(|(r, d)| rd(fi, rate_overhead + tmp_rate_mv + r, d));
  match wedge_rd {
    Some(wedge_rd) if wedge_rd < smooth_rd => Some((wedge, wedge_mvs)),
    _ => Some((smooth, mvs)),
  }
}
