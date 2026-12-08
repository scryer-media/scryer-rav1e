// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Transform type and size search for `EncoderConfig::tx_search`.
//!
//! The search space and pruning follow the preset-2 transform controls of
//! SVT-AV1-HDR. Rates come from the entropy coder itself, so the transform
//! type, transform size and `txfm_split` costs use the live CDFs and
//! contexts, as libaom's `av1_tx_type_cost` and `tx_size_cost` do.

use std::mem::MaybeUninit;

use arrayvec::ArrayVec;

use crate::compound::InterBlend;
use crate::context::*;
use crate::ec::{Writer, WriterCounter};
use crate::encoder::{encode_tx_block, encode_tx_block_from};
use crate::encoder::{get_qidx, motion_compensate};
use crate::encoder::{pixel_diff, FrameInvariants};
use crate::mc::{FilterMode, MotionVector};
use crate::palette::PaletteInfo;
use crate::partition::*;
use crate::predict::{
  FilterIntraMode, IntraParam, MotionMode, PredictionMode,
};
use crate::rdo::ScaledDistortion;
use crate::rdo::{compute_distortion, compute_rd_cost, RDOType};
use crate::tiling::*;
use crate::transform::*;
use crate::util::*;

/// Most transform blocks one coded block holds: a 64x64 block at depth 2.
pub const MAX_TXB: usize = 16;

/// Luma transform types of one coded block, one per transform block in
/// raster order.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TxTypes([TxType; MAX_TXB]);

impl TxTypes {
  /// The same type for every transform block.
  pub const fn uniform(tx_type: TxType) -> Self {
    Self([tx_type; MAX_TXB])
  }

  /// Type of transform block `idx` in raster order.
  pub fn get(&self, idx: usize) -> TxType {
    debug_assert!(idx < MAX_TXB || self.0.iter().all(|&t| t == self.0[0]));
    self.0[if idx < MAX_TXB { idx } else { 0 }]
  }

  pub const fn first(&self) -> TxType {
    self.0[0]
  }

  fn set(&mut self, idx: usize, tx_type: TxType) {
    self.0[idx] = tx_type;
  }
}

/// Transform type of an inter chroma transform block.
///
/// AV1 `compute_tx_type`: the type of the luma transform block at the
/// chroma block's top-left luma position, `DCT_DCT` when that luma block
/// has no coefficients, and `DCT_DCT` when the chroma set does not hold it.
pub fn uv_inter_tx_type(
  types: &TxTypes, coded: u16, bsize: BlockSize, tx_size: TxSize,
  uv_tx_size: TxSize, luma_x4: usize, luma_y4: usize,
) -> TxType {
  if uv_tx_size.sqr_up() > TxSize::TX_32X32 {
    return TxType::DCT_DCT;
  }
  let bw = (bsize.width_mi() / tx_size.width_mi()).max(1);
  let bh = (bsize.height_mi() / tx_size.height_mi()).max(1);
  let col = (luma_x4 / tx_size.width_mi()).min(bw - 1);
  let row = (luma_y4 / tx_size.height_mi()).min(bh - 1);
  let idx = row * bw + col;
  let coded = if idx < MAX_TXB { coded >> idx & 1 != 0 } else { coded != 0 };
  if coded {
    types.get(idx).uv_inter(uv_tx_size)
  } else {
    TxType::DCT_DCT
  }
}

/// Luma transform blocks of an inter block in coding order, as column and
/// row in units of `tx_size`.
///
/// AV1 `transform_tree` codes them depth first through the `txfm_split`
/// tree that `write_tx_size_inter` writes, so two splits of a square
/// transform visit each quadrant in full before the next one, not raster
/// order.
// libaom: pack_txb_tokens
pub fn inter_txb_order(
  bsize: BlockSize, tx_size: TxSize,
) -> ArrayVec<(usize, usize), MAX_TXB> {
  fn visit(
    node: TxSize, x: usize, y: usize, leaf: TxSize,
    out: &mut ArrayVec<(usize, usize), MAX_TXB>,
  ) {
    if node == leaf {
      out.push((x / leaf.width_mi(), y / leaf.height_mi()));
      return;
    }
    let split = sub_tx_size_map[node as usize];
    debug_assert_ne!(split, node);
    for by in 0..node.height_mi() / split.height_mi() {
      for bx in 0..node.width_mi() / split.width_mi() {
        let (cx, cy) = (x + bx * split.width_mi(), y + by * split.height_mi());
        visit(split, cx, cy, leaf, out);
      }
    }
  }
  let mut out = ArrayVec::new();
  visit(max_txsize_rect_lookup[bsize as usize], 0, 0, tx_size, &mut out);
  out
}

// SAH: tx_type_group
const TX_TYPE_GROUPS: [&[TxType]; 6] = {
  use TxType::*;
  [
    &[DCT_DCT],
    &[V_DCT, H_DCT],
    &[ADST_ADST],
    &[ADST_DCT, DCT_ADST],
    &[FLIPADST_FLIPADST, IDTX],
    &[
      FLIPADST_DCT,
      DCT_FLIPADST,
      ADST_FLIPADST,
      FLIPADST_ADST,
      V_ADST,
      H_ADST,
      V_FLIPADST,
      H_FLIPADST,
    ],
  ]
};

/// Per-frame transform controls.
struct Controls {
  // SAH: svt_aom_set_txt_controls
  satd_th_intra: u32,
  satd_th_inter: u32,
  rate_cost_th: u32,
  // SAH: set_txs_controls
  intra_max_depth_sq: usize,
  intra_max_depth_nsq: usize,
  inter_max_depth_sq: usize,
  inter_max_depth_nsq: usize,
  depth_group_offset: usize,
}

// SAH: svt_aom_get_qp_based_th_scaling_factors
fn qp_th_scale(qp: u32) -> (u32, u32) {
  if qp >= 46 {
    let ex = -(f64::from(qp.max(40)) - 35.) / 10.;
    (((1.05 - ex.exp()) * 10000.) as u32, 10000)
  } else {
    (qp.max(10), 63)
  }
}

impl Controls {
  fn new<T: Pixel>(fi: &FrameInvariants<T>) -> Self {
    // SAH: the 0..63 qp maps to qindex 4 * qp, with 63 at 255.
    let qp = (crate::seq_qp::sequence_quantizer(&fi.config) as u32)
      .div_ceil(4)
      .min(63);
    let is_base = fi.pyramid_level == 0;
    let is_last_layer = fi.pyramid_level >= 2;

    // SAH: svt_aom_sig_deriv_mode_decision_config_default, txt_level at M2
    let (satd_th_intra, satd_th_inter, rate_cost_th) =
      if is_base { (20, 20, 250) } else { (10, 5, 100) };
    // SAH: svt_aom_get_tx_type_search_ctrls, satd_th_q_weight
    let (w, d) = qp_th_scale(qp);
    let scale = |th: u32| (th * w + d / 2) / d;

    // SAH: svt_aom_sig_deriv_mode_decision_config_default, txs_level at M2
    // with QP banding for seq_qp_mod 2
    let mut txs_level = if is_last_layer { 3 } else { 2 };
    if qp > 58 {
      txs_level -= 1;
    }
    let (intra_sq, intra_nsq, inter_sq, inter_nsq, offset) = match txs_level {
      1 => (2, 2, 2, 2, 0),
      2 => (2, 2, 1, 1, 0),
      _ => (1, 0, 1, 0, 3),
    };
    Controls {
      satd_th_intra: scale(satd_th_intra),
      satd_th_inter: scale(satd_th_inter),
      rate_cost_th,
      intra_max_depth_sq: intra_sq,
      intra_max_depth_nsq: intra_nsq,
      inter_max_depth_sq: inter_sq,
      inter_max_depth_nsq: inter_nsq,
      depth_group_offset: offset,
    }
  }

  // SAH: get_start_end_tx_depth
  fn end_depth<T: Pixel>(
    &self, fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
    bsize: BlockSize, tile_bo: TileBlockOffset, is_inter: bool,
  ) -> usize {
    let frame_bo = ts.to_frame_block_offset(tile_bo);
    let x = frame_bo.0.x << MI_SIZE_LOG2;
    let y = frame_bo.0.y << MI_SIZE_LOG2;
    let aligned_w = fi.width.align_power_of_two(3);
    let aligned_h = fi.height.align_power_of_two(3);
    if x + bsize.width() > aligned_w || y + bsize.height() > aligned_h {
      return 0;
    }
    // SAH: get_end_tx_depth
    let end = match bsize {
      BlockSize::BLOCK_4X4 | BlockSize::BLOCK_4X8 | BlockSize::BLOCK_8X4 => 0,
      BlockSize::BLOCK_8X8 => 1,
      BlockSize::BLOCK_64X128
      | BlockSize::BLOCK_128X64
      | BlockSize::BLOCK_128X128 => 0,
      _ => 2,
    };
    let class_max = match (is_inter, bsize.is_sqr()) {
      (false, true) => self.intra_max_depth_sq,
      (false, false) => self.intra_max_depth_nsq,
      (true, true) => self.inter_max_depth_sq,
      (true, false) => self.inter_max_depth_nsq,
    };
    end.min(class_max)
  }

  // SAH: get_tx_type_group
  fn groups(&self, depth: usize) -> usize {
    let groups = TX_TYPE_GROUPS.len();
    if depth == 0 {
      groups
    } else {
      groups.saturating_sub(self.depth_group_offset).max(1)
    }
  }
}

/// Search the transform size and per-block transform types of one block.
///
/// Called only for blocks that are not skipped. Leaves the context writer
/// rolled back to its state on entry. Returns `None` when every depth costs
/// more than `budget`, the luma RD cost the block may spend.
// SAH: perform_tx_partitioning
// libaom: av1_txfm_search, rd_thresh for the luma search
pub fn search<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  mode: PredictionMode, filter_intra: Option<FilterIntraMode>,
  palette: PaletteInfo, ref_frames: [RefType; 2], mvs: [MotionVector; 2],
  filters: [FilterMode; 2], blend: InterBlend, budget: f64,
) -> Option<(TxSize, TxTypes)> {
  let is_inter = !mode.is_intra();
  let controls = Controls::new(fi);
  let end_depth = controls.end_depth(fi, ts, bsize, tile_bo, is_inter);
  let checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);

  // The size syntax reads the mode of the block being coded.
  cw.bc.blocks.set_mode(tile_bo, bsize, mode, filter_intra, palette);
  cw.bc.blocks.set_ref_frames(tile_bo, bsize, ref_frames);

  let mut tx_size = max_txsize_rect_lookup[bsize as usize];
  let mut best = (tx_size, TxTypes::uniform(TxType::DCT_DCT), f64::MAX);
  let mut best_coded = true;

  for depth in 0..=end_depth {
    if depth > 0 {
      // SAH: perform_tx_partitioning, prev_depth_coeff_exit_th = 1
      if !best_coded {
        break;
      }
      let next = sub_tx_size_map[tx_size as usize];
      if next == tx_size {
        break;
      }
      tx_size = next;
    }
    if is_inter {
      // Transform choices use the translational prediction, as the
      // existing decision does; the motion mode search follows them.
      motion_compensate(
        fi,
        ts,
        cw,
        mode,
        ref_frames,
        mvs,
        filters,
        MotionMode::SIMPLE_TRANSLATION,
        bsize,
        tile_bo,
        true,
        blend,
      );
    }
    let result = search_depth(
      fi,
      ts,
      cw,
      &controls,
      bsize,
      tile_bo,
      mode,
      filter_intra,
      palette,
      tx_size,
      depth,
      end_depth > 0,
      best.2.min(budget),
    );
    cw.rollback(&checkpoint);
    if let Some((types, rd, coded)) = result {
      if rd < best.2 {
        best = (tx_size, types, rd);
        best_coded = coded;
      }
    }
  }

  (best.2 < f64::MAX).then_some((best.0, best.1))
}

/// Code one depth with the best type per transform block.
///
/// Returns the types, the RD cost including the size syntax, and whether
/// any transform block has coefficients; `None` once the depth costs more
/// than `best_rd`.
#[allow(clippy::too_many_arguments)]
fn search_depth<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, controls: &Controls, bsize: BlockSize,
  tile_bo: TileBlockOffset, mode: PredictionMode,
  filter_intra: Option<FilterIntraMode>, palette: PaletteInfo,
  tx_size: TxSize, depth: usize, code_size: bool, best_rd: f64,
) -> Option<(TxTypes, f64, bool)> {
  let is_inter = !mode.is_intra();
  let bw = bsize.width_mi() / tx_size.width_mi();
  let bh = bsize.height_mi() / tx_size.height_mi();
  debug_assert!(bw * bh <= MAX_TXB);
  let qidx = get_qidx(fi, ts, cw, tile_bo);
  ts.qc.update(
    qidx,
    tx_size,
    mode.is_intra(),
    fi.sequence.bit_depth,
    fi.dc_delta_q[0],
    0,
  );

  let mut wr = WriterCounter::new();
  let tell = wr.tell_frac();
  let mut dist = ScaledDistortion::zero();
  let mut types = TxTypes::uniform(TxType::DCT_DCT);
  let mut coded = 0u16;

  // Inter transform blocks are coded in the order of the split tree,
  // intra ones in raster order.
  let order = if is_inter {
    inter_txb_order(bsize, tx_size)
  } else {
    (0..bh).flat_map(|by| (0..bw).map(move |bx| (bx, by))).collect()
  };
  for (bx, by) in order {
    let tx_bo = TileBlockOffset(BlockOffset {
      x: tile_bo.0.x + bx * tx_size.width_mi(),
      y: tile_bo.0.y + by * tx_size.height_mi(),
    });
    if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
      continue;
    }
    let txb = Txb { tile_bo, bsize, bx, by, tx_bo, tx_size, qidx };
    let (tx_type, has_coeff, txb_dist) = search_txb(
      fi,
      ts,
      cw,
      &mut wr,
      controls,
      &txb,
      mode,
      filter_intra,
      palette,
      depth,
    );
    types.set(by * bw + bx, tx_type);
    coded |= u16::from(has_coeff) << (by * bw + bx);
    dist += txb_dist;
    // SAH: perform_tx_partitioning, stop a depth that already costs more
    let rd = compute_rd_cost(fi, wr.tell_frac() - tell, dist);
    if rd > best_rd {
      return None;
    }
  }

  // SAH: svt_aom_get_tx_size_bits, no size syntax for a skipped inter block
  if code_size && bsize > BlockSize::BLOCK_4X4 && (!is_inter || coded != 0) {
    if is_inter {
      let max_tx_size = max_txsize_rect_lookup[bsize as usize];
      cw.write_tx_size_inter(
        &mut wr,
        tile_bo,
        bsize,
        tile_bo,
        max_tx_size,
        tx_size,
        0,
      );
    } else {
      cw.write_tx_size_intra(&mut wr, tile_bo, bsize, tx_size);
    }
  }

  let rd = compute_rd_cost(fi, wr.tell_frac() - tell, dist);
  Some((types, rd, coded != 0))
}

struct Txb {
  tile_bo: TileBlockOffset,
  bsize: BlockSize,
  bx: usize,
  by: usize,
  tx_bo: TileBlockOffset,
  tx_size: TxSize,
  qidx: u8,
}

/// Choose the type of one transform block and code it with that type.
// SAH: tx_type_search
#[allow(clippy::too_many_arguments)]
fn search_txb<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, controls: &Controls, txb: &Txb,
  mode: PredictionMode, filter_intra: Option<FilterIntraMode>,
  palette: PaletteInfo, depth: usize,
) -> (TxType, bool, ScaledDistortion) {
  let is_inter = !mode.is_intra();
  let intra_param = if palette.size[0] > 0 {
    IntraParam::Palette(palette)
  } else {
    filter_intra.map_or(IntraParam::AngleDelta(0), IntraParam::Filter)
  };
  // libaom: av1_get_tx_type, fimode_to_intradir
  let type_mode = filter_intra.map_or(mode, FilterIntraMode::intra_direction);
  let tx_size = txb.tx_size;
  let po = txb.tx_bo.plane_offset(&ts.input.planes[0].cfg);
  let rdo_type = if fi.use_tx_domain_distortion {
    RDOType::TxDistRealRate
  } else {
    RDOType::PixelDistRealRate
  };
  let area = Area::BlockRect {
    bo: txb.tx_bo.0,
    width: tx_size.width(),
    height: tx_size.height(),
  };

  // The prediction is the same for every type: intra predicts from the
  // reconstruction of the previous transform blocks, inter from the block's
  // motion compensation.
  let mut pred = Aligned::<[MaybeUninit<T>; 64 * 64]>::uninit_array();
  encode_tx_block(
    fi,
    ts,
    cw,
    &mut WriterCounter::new(),
    0,
    txb.tile_bo,
    txb.bx,
    txb.by,
    txb.tx_bo,
    mode,
    tx_size,
    TxType::DCT_DCT,
    txb.bsize,
    po,
    true,
    txb.qidx,
    &[],
    intra_param,
    rdo_type,
    true,
  );
  let pred_w;
  let pred_h;
  {
    let region = ts.rec.planes[0].subregion(area);
    pred_w = region.rect().width;
    pred_h = region.rect().height;
    for (dst, src) in
      pred.data.chunks_exact_mut(pred_w).zip(region.rows_iter())
    {
      for (d, &s) in dst.iter_mut().zip(src) {
        d.write(s);
      }
    }
  }
  // SAFETY: the loop above initialized pred_w * pred_h values.
  let pred = unsafe {
    std::slice::from_raw_parts(pred.data.as_ptr() as *const T, pred_w * pred_h)
  };
  let restore = |ts: &mut TileStateMut<'_, T>| {
    let mut region = ts.rec.planes[0].subregion_mut(area);
    for (dst, src) in region.rows_iter_mut().zip(pred.chunks_exact(pred_w)) {
      dst[..pred_w].copy_from_slice(src);
    }
  };

  let tx_set = get_tx_set(tx_size, is_inter, fi.use_reduced_tx_set);
  // SAH: search_dct_dct_only
  let only_dct = tx_set == TxSet::TX_SET_DCTONLY;
  let groups = if only_dct { 1 } else { controls.groups(depth) };
  let satd_th = if only_dct {
    0
  } else if is_inter {
    controls.satd_th_inter
  } else {
    controls.satd_th_intra
  };

  // SAH: tx_type_search, the residual is the same for every type and each
  // type's transform serves both the satd estimate and the coding.
  let mut residual = Aligned::<[MaybeUninit<i16>; 64 * 64]>::uninit_array();
  let residual = txb_residual(fi, ts, txb.tx_bo, tx_size, area, &mut residual);
  let mut current =
    Aligned::<[MaybeUninit<T::Coeff>; 64 * 64]>::uninit_array();
  let mut kept = Aligned::<[MaybeUninit<T::Coeff>; 64 * 64]>::uninit_array();
  let kept = init_slice_repeat_mut(
    &mut kept.data[..tx_size.area()],
    T::Coeff::cast_from(0),
  );

  let txb_checkpoint = cw.checkpoint(&txb.tx_bo, fi.sequence.chroma_sampling);
  let mut best_type = TxType::DCT_DCT;
  let mut best_rd = f64::MAX;
  let mut dct_rd = f64::MAX;
  let mut best_satd = u64::MAX;

  for &tx_type in TX_TYPE_GROUPS[..groups].iter().flat_map(|g| g.iter()) {
    if tx_type != TxType::DCT_DCT {
      if av1_tx_used[tx_set as usize][tx_type as usize] == 0 {
        continue;
      }
      // SAH: av1_txt_rate_est, txt_rate_cost_th
      if controls.rate_cost_th != 0 && dct_rd < f64::MAX {
        let mut wc = WriterCounter::new();
        let start = wc.tell_frac();
        cw.write_tx_type(
          &mut wc,
          tx_size,
          tx_type,
          type_mode,
          is_inter,
          fi.use_reduced_tx_set,
        );
        let rate = wc.tell_frac() - start;
        cw.rollback(&txb_checkpoint);
        let rate_rd = compute_rd_cost(fi, rate, ScaledDistortion::zero());
        if rate_rd * 1000. > dct_rd * f64::from(controls.rate_cost_th) {
          continue;
        }
      }
    }

    let coeffs = &mut current.data[..tx_size.area()];
    forward_transform(
      residual,
      coeffs,
      tx_size.width(),
      tx_size,
      tx_type,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    );
    // SAFETY: forward_transform initialized coeffs.
    let coeffs = unsafe { slice_assume_init_mut(coeffs) };
    if satd_th != 0 {
      // SAH: tx_type_search, satd_early_exit_th
      let satd: u64 =
        coeffs.iter().map(|&c| i32::cast_from(c).unsigned_abs() as u64).sum();
      if satd < best_satd {
        best_satd = satd;
      } else if (satd - best_satd) * 100 > best_satd * u64::from(satd_th) {
        continue;
      }
    }

    restore(ts);
    let mut wc = WriterCounter::new();
    let start = wc.tell_frac();
    let (has_coeff, tx_dist) = encode_tx_block_from(
      fi,
      ts,
      cw,
      &mut wc,
      0,
      txb.tile_bo,
      txb.bx,
      txb.by,
      txb.tx_bo,
      mode,
      tx_size,
      tx_type,
      txb.bsize,
      po,
      false,
      txb.qidx,
      &[],
      intra_param,
      rdo_type,
      true,
      Some(coeffs),
    );
    let rate = wc.tell_frac() - start;
    cw.rollback(&txb_checkpoint);
    // SAH: tx_type_search, a type other than DCT_DCT needs coefficients
    if !has_coeff && tx_type != TxType::DCT_DCT {
      continue;
    }
    let dist = txb_distortion(fi, ts, txb.tx_bo, tx_size, tx_dist);
    let rd = compute_rd_cost(fi, rate, dist);
    if rd < best_rd {
      best_rd = rd;
      best_type = tx_type;
      kept.copy_from_slice(coeffs);
      if tx_type == TxType::DCT_DCT {
        dct_rd = rd;
      }
    }
  }

  restore(ts);
  let (has_coeff, tx_dist) = encode_tx_block_from(
    fi,
    ts,
    cw,
    w,
    0,
    txb.tile_bo,
    txb.bx,
    txb.by,
    txb.tx_bo,
    mode,
    tx_size,
    best_type,
    txb.bsize,
    po,
    false,
    txb.qidx,
    &[],
    intra_param,
    rdo_type,
    true,
    Some(kept),
  );
  let dist = txb_distortion(fi, ts, txb.tx_bo, tx_size, tx_dist);
  (best_type, has_coeff, dist)
}

fn txb_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, tx_bo: TileBlockOffset,
  tx_size: TxSize, tx_dist: ScaledDistortion,
) -> ScaledDistortion {
  if fi.use_tx_domain_distortion {
    tx_dist
  } else {
    compute_distortion(
      fi,
      ts,
      tx_size.block_size(),
      false,
      tx_bo,
      true,
      tx_size,
    )
  }
}

/// Luma residual of one transform block against the prediction now in the
/// reconstruction, as `encode_tx_block` forms it.
fn txb_residual<'a, T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, tx_bo: TileBlockOffset,
  tx_size: TxSize, area: Area,
  buf: &'a mut Aligned<[MaybeUninit<i16>; 64 * 64]>,
) -> &'a [i16] {
  let frame_bo = ts.to_frame_block_offset(tx_bo);
  let (visible_w, visible_h) = crate::rdo::clip_visible_bsize(
    fi.width,
    fi.height,
    tx_size.block_size(),
    frame_bo.0.x << MI_SIZE_LOG2,
    frame_bo.0.y << MI_SIZE_LOG2,
  );
  let residual = &mut buf.data[..tx_size.area()];
  if visible_w != 0 && visible_h != 0 {
    pixel_diff(
      residual,
      &ts.input_tile.planes[0].subregion(area),
      &ts.rec.planes[0].subregion(area),
    );
  } else {
    residual.fill(MaybeUninit::new(0));
  }
  // SAFETY: pixel_diff or fill initialized every value.
  unsafe { slice_assume_init_mut(residual) }
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn inter_transform_blocks_follow_the_split_tree() {
    // Two splits of a square transform code each quadrant in full first.
    let order = inter_txb_order(BlockSize::BLOCK_64X64, TxSize::TX_16X16);
    let expected = [
      (0, 0),
      (1, 0),
      (0, 1),
      (1, 1),
      (2, 0),
      (3, 0),
      (2, 1),
      (3, 1),
      (0, 2),
      (1, 2),
      (0, 3),
      (1, 3),
      (2, 2),
      (3, 2),
      (2, 3),
      (3, 3),
    ];
    assert_eq!(order.as_slice(), expected);
    let order = inter_txb_order(BlockSize::BLOCK_64X32, TxSize::TX_16X16);
    let expected =
      [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (3, 0), (2, 1), (3, 1)];
    assert_eq!(order.as_slice(), expected);
    // One split, or splits along one axis, keep raster order.
    let order = inter_txb_order(BlockSize::BLOCK_32X32, TxSize::TX_16X16);
    assert_eq!(order.as_slice(), [(0, 0), (1, 0), (0, 1), (1, 1)]);
    let order = inter_txb_order(BlockSize::BLOCK_16X64, TxSize::TX_16X16);
    assert_eq!(order.as_slice(), [(0, 0), (0, 1), (0, 2), (0, 3)]);
  }
}
