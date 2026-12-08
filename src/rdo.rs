// Copyright (c) 2001-2016, Alliance for Open Media. All rights reserved
// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(non_camel_case_types)]

use std::fmt;
use std::mem::MaybeUninit;

use arrayvec::*;
use itertools::izip;

use crate::api::*;
use crate::cdef::*;
use crate::compound::InterBlend;
use crate::context::*;
use crate::cpu_features::CpuFeatureLevel;
use crate::deblock::*;
use crate::dist::*;
use crate::ec::{Writer, WriterCounter, OD_BITRES};
use crate::encode_block_with_modes;
use crate::encoder::{
  CDEFSearchMethod, FrameInvariants, IMPORTANCE_BLOCK_SIZE,
};
use crate::frame::*;
use crate::global_motion::{global_mvs, global_warp};
use crate::header::ReferenceMode;
use crate::lrf::*;
use crate::mc::{FilterMode, MotionVector};
use crate::me::estimate_motion;
use crate::me::MVSamplingMode;
use crate::me::{MotionPredictors, MotionSearchResult};
use crate::motion_compensate;
use crate::palette::{self, allow_palette, PaletteInfo};
use crate::partition::PartitionType::*;
use crate::partition::RefType::*;
use crate::partition::*;
use crate::predict::MotionMode;
use crate::predict::{
  luma_ac, AngleDelta, FilterIntraMode, IntraEdgeFilterParameters, IntraParam,
  PredictionMode, RAV1E_INTER_COMPOUND_MODES, RAV1E_INTER_MODES_MINIMAL,
  RAV1E_INTRA_MODES,
};
use crate::rdo_tables::*;
use crate::tiling::*;
use crate::transform::{TxSet, TxSize, TxType, RAV1E_TX_TYPES};
use crate::tx_search::TxTypes;
use crate::util::{init_slice_repeat_mut, Aligned, Pixel};
use crate::warp::{warp_plane, WarpModel};
use crate::write_tx_blocks;
use crate::write_tx_tree;
use crate::Tune;
use crate::{encode_block_post_cdef, encode_block_pre_cdef};

#[derive(Copy, Clone, PartialEq, Eq)]
pub enum RDOType {
  Encode,
  PixelDistRealRate,
  TxDistRealRate,
  QmTxDistRealRate,
  TxDistEstRate,
}

impl RDOType {
  const fn real_rate(self) -> Self {
    if self.needs_tx_dist() {
      Self::TxDistRealRate
    } else {
      Self::PixelDistRealRate
    }
  }

  #[inline]
  pub const fn needs_tx_dist(self) -> bool {
    match self {
      // Pixel-domain distortion and exact ec rate
      RDOType::Encode | RDOType::PixelDistRealRate => false,
      // Tx-domain distortion and exact ec rate
      RDOType::TxDistRealRate | RDOType::QmTxDistRealRate => true,
      // Tx-domain distortion and txdist-based rate
      RDOType::TxDistEstRate => true,
    }
  }
  #[inline]
  pub const fn needs_coeff_rate(self) -> bool {
    match self {
      RDOType::Encode | RDOType::PixelDistRealRate => true,
      RDOType::TxDistRealRate | RDOType::QmTxDistRealRate => true,
      RDOType::TxDistEstRate => false,
    }
  }
}

#[derive(Clone)]
pub struct PartitionGroupParameters {
  pub rd_cost: f64,
  pub part_type: PartitionType,
  pub part_modes: ArrayVec<PartitionParameters, 4>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockSkip {
  None,
  Residual,
  Mode,
}

impl From<bool> for BlockSkip {
  fn from(skip: bool) -> Self {
    if skip {
      Self::Residual
    } else {
      Self::None
    }
  }
}

#[derive(Clone, Debug)]
pub struct PartitionParameters {
  pub rd_cost: f64,
  pub bo: TileBlockOffset,
  pub bsize: BlockSize,
  pub pred_mode_luma: PredictionMode,
  pub filter_intra: Option<FilterIntraMode>,
  pub palette: PaletteInfo,
  pub pred_mode_chroma: PredictionMode,
  pub pred_cfl_params: CFLParams,
  pub angle_delta: AngleDelta,
  pub ref_frames: [RefType; 2],
  pub mvs: [MotionVector; 2],
  pub interp_filters: [FilterMode; 2],
  pub motion_mode: MotionMode,
  pub blend: InterBlend,
  pub skip: BlockSkip,
  pub has_coeff: bool,
  pub tx_size: TxSize,
  pub tx_type: TxTypes,
  pub sidx: u8,
}

impl Default for PartitionParameters {
  fn default() -> Self {
    PartitionParameters {
      rd_cost: f64::MAX,
      bo: TileBlockOffset::default(),
      bsize: BlockSize::BLOCK_32X32,
      pred_mode_luma: PredictionMode::default(),
      filter_intra: None,
      palette: PaletteInfo::default(),
      pred_mode_chroma: PredictionMode::default(),
      pred_cfl_params: CFLParams::default(),
      angle_delta: AngleDelta::default(),
      ref_frames: [RefType::INTRA_FRAME, RefType::NONE_FRAME],
      mvs: [MotionVector::default(); 2],
      interp_filters: [FilterMode::REGULAR; 2],
      motion_mode: MotionMode::SIMPLE_TRANSLATION,
      blend: InterBlend::Average,
      skip: BlockSkip::None,
      has_coeff: true,
      tx_size: TxSize::TX_4X4,
      tx_type: TxTypes::uniform(TxType::DCT_DCT),
      sidx: 0,
    }
  }
}

pub fn estimate_rate(qindex: u8, ts: TxSize, fast_distortion: u64) -> u64 {
  let bs_index = ts as usize;
  let q_bin_idx = (qindex as usize) / RDO_QUANT_DIV;
  let bin_idx_down =
    ((fast_distortion) / RATE_EST_BIN_SIZE).min((RDO_NUM_BINS - 2) as u64);
  let bin_idx_up = (bin_idx_down + 1).min((RDO_NUM_BINS - 1) as u64);
  let x0 = (bin_idx_down * RATE_EST_BIN_SIZE) as i64;
  let x1 = (bin_idx_up * RATE_EST_BIN_SIZE) as i64;
  let y0 = RDO_RATE_TABLE[q_bin_idx][bs_index][bin_idx_down as usize] as i64;
  let y1 = RDO_RATE_TABLE[q_bin_idx][bs_index][bin_idx_up as usize] as i64;
  let slope = ((y1 - y0) << 8) / (x1 - x0);
  let delta = (fast_distortion as i64 - x0).wrapping_mul(slope);
  (y0 + (delta >> 8)).max(0) as u64
}

#[allow(unused)]
pub fn cdef_dist_wxh<T: Pixel, F: Fn(Area, BlockSize) -> DistortionScale>(
  src1: &PlaneRegion<'_, T>, src2: &PlaneRegion<'_, T>, w: usize, h: usize,
  bit_depth: usize, compute_bias: F, cpu: CpuFeatureLevel,
) -> Distortion {
  debug_assert!(src1.plane_cfg.xdec == 0);
  debug_assert!(src1.plane_cfg.ydec == 0);
  debug_assert!(src2.plane_cfg.xdec == 0);
  debug_assert!(src2.plane_cfg.ydec == 0);

  let mut sum = Distortion::zero();
  for y in (0..h).step_by(8) {
    for x in (0..w).step_by(8) {
      let kernel_h = (h - y).min(8);
      let kernel_w = (w - x).min(8);
      let area = Area::StartingAt { x: x as isize, y: y as isize };

      let value = RawDistortion(cdef_dist_kernel(
        &src1.subregion(area),
        &src2.subregion(area),
        kernel_w,
        kernel_h,
        bit_depth,
        cpu,
      ) as u64);

      // cdef is always called on non-subsampled planes, so BLOCK_8X8 is
      // correct here.
      sum += value * compute_bias(area, BlockSize::BLOCK_8X8);
    }
  }
  sum
}

/// Sum of Squared Error for a wxh block
/// Currently limited to w and h of valid blocks
pub fn sse_wxh<T: Pixel, F: Fn(Area, BlockSize) -> DistortionScale>(
  src1: &PlaneRegion<'_, T>, src2: &PlaneRegion<'_, T>, w: usize, h: usize,
  compute_bias: F, bit_depth: usize, cpu: CpuFeatureLevel,
) -> Distortion {
  // See get_weighted_sse in src/dist.rs.
  // Provide a scale to get_weighted_sse for each square region of this size.
  const CHUNK_SIZE: usize = IMPORTANCE_BLOCK_SIZE >> 1;

  // To bias the distortion correctly, compute it in blocks up to the size
  // importance block size in a non-subsampled plane.
  let imp_block_w = CHUNK_SIZE << src1.plane_cfg.xdec;
  let imp_block_h = CHUNK_SIZE << src1.plane_cfg.ydec;

  let imp_bsize = BlockSize::from_width_and_height(imp_block_w, imp_block_h);

  let n_imp_blocks_w = w.div_ceil(CHUNK_SIZE);
  let n_imp_blocks_h = h.div_ceil(CHUNK_SIZE);

  // TODO: Copying biases into a buffer is slow. It would be best if biases were
  // passed directly. To do this, we would need different versions of the
  // weighted sse function for decimated/subsampled data. Also requires
  // eliminating use of unbiased sse.
  // It should also be noted that the current copy code does not auto-vectorize.

  // Copy biases into a buffer.
  let mut buf_storage = Aligned::new(
    [MaybeUninit::<u32>::uninit(); 128 / CHUNK_SIZE * 128 / CHUNK_SIZE],
  );
  let buf_stride = n_imp_blocks_w.next_power_of_two();
  let buf = init_slice_repeat_mut(
    &mut buf_storage.data[..buf_stride * n_imp_blocks_h],
    0,
  );

  for block_y in 0..n_imp_blocks_h {
    for block_x in 0..n_imp_blocks_w {
      let block = Area::StartingAt {
        x: (block_x * CHUNK_SIZE) as isize,
        y: (block_y * CHUNK_SIZE) as isize,
      };
      buf[block_y * buf_stride + block_x] = compute_bias(block, imp_bsize).0;
    }
  }

  Distortion(get_weighted_sse(
    src1, src2, buf, buf_stride, w, h, bit_depth, cpu,
  ))
}

// TODO consider saturating_sub later
#[allow(clippy::implicit_saturating_sub)]
pub const fn clip_visible_bsize(
  frame_w: usize, frame_h: usize, bsize: BlockSize, x: usize, y: usize,
) -> (usize, usize) {
  let blk_w = bsize.width();
  let blk_h = bsize.height();

  let visible_w: usize = if x + blk_w <= frame_w {
    blk_w
  } else if x >= frame_w {
    0
  } else {
    frame_w - x
  };

  let visible_h: usize = if y + blk_h <= frame_h {
    blk_h
  } else if y >= frame_h {
    0
  } else {
    frame_h - y
  };

  (visible_w, visible_h)
}

// Compute the pixel-domain distortion for an encode
pub(crate) fn compute_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  is_chroma_block: bool, tile_bo: TileBlockOffset, luma_only: bool,
  tx_size: TxSize,
) -> ScaledDistortion {
  compute_distortion_with_luma(
    fi,
    ts,
    bsize,
    is_chroma_block,
    tile_bo,
    luma_only,
    tx_size,
    None,
  )
}

fn compute_distortion_with_luma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  is_chroma_block: bool, tile_bo: TileBlockOffset, luma_only: bool,
  tx_size: TxSize, luma: Option<ScaledDistortion>,
) -> ScaledDistortion {
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let input_region = ts.input_tile.planes[0].subregion(area);
  let rec_region = ts.rec.planes[0].subregion(area);

  // clip a block to have visible pixles only
  let frame_bo = ts.to_frame_block_offset(tile_bo);
  let (visible_w, visible_h) = clip_visible_bsize(
    fi.width,
    fi.height,
    bsize,
    frame_bo.0.x << MI_SIZE_LOG2,
    frame_bo.0.y << MI_SIZE_LOG2,
  );

  if visible_w == 0 || visible_h == 0 {
    return ScaledDistortion::zero();
  }
  let cb_scale = coding_block_scale(fi, frame_bo, bsize);

  let mut distortion = luma.unwrap_or_else(|| match fi.config.tune {
    Tune::Psychovisual => cdef_dist_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      fi.sequence.bit_depth,
      |bias_area, bsize| {
        cb_scale.unwrap_or_else(|| {
          distortion_scale(
            fi,
            input_region.subregion(bias_area).frame_block_offset(),
            bsize,
          )
        })
      },
      fi.cpu_feature_level,
    ),
    Tune::Psnr => sse_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      |bias_area, bsize| {
        cb_scale.unwrap_or_else(|| {
          distortion_scale(
            fi,
            input_region.subregion(bias_area).frame_block_offset(),
            bsize,
          )
        })
      },
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    ),
  } * fi.dist_scale[0]);

  if fi.config.psy_rd {
    distortion += psy_rd_distortion(
      fi,
      0,
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      tx_size.width(),
      tx_size.height(),
      cb_scale,
    ) * fi.dist_scale[0];
  }

  if is_chroma_block
    && !luma_only
    && fi.sequence.chroma_sampling != ChromaSampling::Cs400
  {
    let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
    let chroma_w = if bsize.width() >= 8 || xdec == 0 {
      (visible_w + xdec) >> xdec
    } else {
      (4 + visible_w + xdec) >> xdec
    };
    let chroma_h = if bsize.height() >= 8 || ydec == 0 {
      (visible_h + ydec) >> ydec
    } else {
      (4 + visible_h + ydec) >> ydec
    };
    let uv_tx_size = bsize.largest_chroma_tx_size(xdec, ydec);

    for p in 1..3 {
      let input_region = ts.input_tile.planes[p].subregion(area);
      let rec_region = ts.rec.planes[p].subregion(area);
      distortion += sse_wxh(
        &input_region,
        &rec_region,
        chroma_w,
        chroma_h,
        |bias_area, bsize| {
          cb_scale.unwrap_or_else(|| {
            distortion_scale(
              fi,
              input_region.subregion(bias_area).frame_block_offset(),
              bsize,
            )
          })
        },
        fi.sequence.bit_depth,
        fi.cpu_feature_level,
      ) * fi.dist_scale[p];
      if fi.config.psy_rd {
        distortion += psy_rd_distortion(
          fi,
          p,
          &input_region,
          &rec_region,
          chroma_w,
          chroma_h,
          uv_tx_size.width(),
          uv_tx_size.height(),
          cb_scale,
        ) * fi.dist_scale[p];
      }
    }
  }
  distortion
}

/// The luma psychovisual term of a coding block, zero without psy-rd.
fn psy_luma_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  tile_bo: TileBlockOffset, tx_size: TxSize,
) -> ScaledDistortion {
  if !fi.config.psy_rd {
    return ScaledDistortion::zero();
  }
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let frame_bo = ts.to_frame_block_offset(tile_bo);
  let (visible_w, visible_h) = clip_visible_bsize(
    fi.width,
    fi.height,
    bsize,
    frame_bo.0.x << MI_SIZE_LOG2,
    frame_bo.0.y << MI_SIZE_LOG2,
  );
  if visible_w == 0 || visible_h == 0 {
    return ScaledDistortion::zero();
  }
  psy_rd_distortion(
    fi,
    0,
    &ts.input_tile.planes[0].subregion(area),
    &ts.rec.planes[0].subregion(area),
    visible_w,
    visible_h,
    tx_size.width(),
    tx_size.height(),
    coding_block_scale(fi, frame_bo, bsize),
  ) * fi.dist_scale[0]
}

fn qm_mode_rdo_type<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
  tile_bo: TileBlockOffset, ordinary: RDOType,
) -> RDOType {
  // SAH: svt_use_qmpsnr. Only an all-intra sequence uses QM error for the
  // outer mode decision. An intra frame in a reordered sequence is ordinary.
  if fi.config.coeff_opt
    && fi.qm_levels[0] < 15
    && (fi.sequence.still_picture || fi.config.max_key_frame_interval == 1)
    && crate::encoder::get_qidx(fi, ts, cw, tile_bo) != 0
  {
    RDOType::QmTxDistRealRate
  } else {
    ordinary
  }
}

fn qm_mode_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  is_chroma_block: bool, tile_bo: TileBlockOffset, tx_size: TxSize,
  tx_dist: ScaledDistortion,
) -> ScaledDistortion {
  // SAH: svt_use_qmpsnr. U and V share a level in this encoder. If they
  // are flat, add their usual pixel error to the weighted luma transform error.
  if is_chroma_block && fi.qm_levels[1] == 15 {
    compute_distortion_with_luma(
      fi,
      ts,
      bsize,
      true,
      tile_bo,
      false,
      tx_size,
      Some(tx_dist),
    )
  } else {
    tx_dist
  }
}

/// The psychovisual ("AC bias") distortion term of a `w`x`h` area coded
/// with `tx_w`x`tx_h` transform blocks, in the units of a squared error and
/// with the same per-area bias as the squared error.
///
/// The term is computed and rounded for each transform block, at its
/// visible size.
// SAH: full_loop_core, tx_type_search, svt_aom_full_loop_uv
fn psy_rd_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, plane: usize, src: &PlaneRegion<'_, T>,
  rec: &PlaneRegion<'_, T>, w: usize, h: usize, tx_w: usize, tx_h: usize,
  uniform_scale: Option<DistortionScale>,
) -> Distortion {
  use crate::ac_bias::{effective_ac_bias, psy_distortion, psy_energy_gap};

  let ac_bias =
    effective_ac_bias(!fi.frame_type.has_inter(), fi.pyramid_level);
  let bit_depth = fi.sequence.bit_depth;
  let src_energy = fi.psy_source.as_deref().map(|e| &e.planes[plane]);
  let cpu = fi.cpu_feature_level;
  let bias_at = |x: usize, y: usize| {
    distortion_scale(
      fi,
      src
        .subregion(Area::StartingAt { x: x as isize, y: y as isize })
        .frame_block_offset(),
      BlockSize::BLOCK_8X8,
    )
  };

  let mut sum = Distortion::zero();
  for ty in (0..h).step_by(tx_h) {
    for tx in (0..w).step_by(tx_w) {
      let (bw, bh) = ((w - tx).min(tx_w), (h - ty).min(tx_h));
      if uniform_scale.is_some() || !fi.config.temporal_rdo() {
        // The coding block has one bias.
        let gap =
          psy_energy_gap(src, rec, tx, ty, bw, bh, bit_depth, src_energy, cpu);
        let scale = uniform_scale.unwrap_or_else(|| bias_at(0, 0));
        sum += RawDistortion(psy_distortion(gap, ac_bias)) * scale;
        continue;
      }
      // The bias varies by 8x8 area: weigh each area's share of the energy
      // gap by its bias. A transform block narrower or shorter than 8 uses
      // 4x4 energies, which tile it the same way at any area size.
      let mut gap = 0u64;
      let mut weighted = 0u64;
      for y in (0..bh).step_by(8) {
        for x in (0..bw).step_by(8) {
          let g = psy_energy_gap(
            src,
            rec,
            tx + x,
            ty + y,
            (bw - x).min(8),
            (bh - y).min(8),
            bit_depth,
            src_energy,
            cpu,
          );
          gap += g;
          weighted += g * u64::from(bias_at(tx + x, ty + y).0);
        }
      }
      if gap > 0 {
        let scale = DistortionScale(((weighted + gap / 2) / gap) as u32);
        sum += RawDistortion(psy_distortion(gap, ac_bias)) * scale;
      }
    }
  }
  sum
}

// Compute the transform-domain distortion for an encode
fn compute_tx_distortion<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, bsize: BlockSize,
  is_chroma_block: bool, tile_bo: TileBlockOffset, tx_dist: ScaledDistortion,
  skip: bool, luma_only: bool,
) -> ScaledDistortion {
  assert!(fi.config.tune == Tune::Psnr);
  let area = Area::BlockStartingAt { bo: tile_bo.0 };
  let input_region = ts.input_tile.planes[0].subregion(area);
  let rec_region = ts.rec.planes[0].subregion(area);

  let (visible_w, visible_h) = if !skip {
    (bsize.width(), bsize.height())
  } else {
    let frame_bo = ts.to_frame_block_offset(tile_bo);
    clip_visible_bsize(
      fi.width,
      fi.height,
      bsize,
      frame_bo.0.x << MI_SIZE_LOG2,
      frame_bo.0.y << MI_SIZE_LOG2,
    )
  };

  if visible_w == 0 || visible_h == 0 {
    return ScaledDistortion::zero();
  }
  let cb_scale =
    coding_block_scale(fi, ts.to_frame_block_offset(tile_bo), bsize);

  let mut distortion = if skip {
    sse_wxh(
      &input_region,
      &rec_region,
      visible_w,
      visible_h,
      |bias_area, bsize| {
        cb_scale.unwrap_or_else(|| {
          distortion_scale(
            fi,
            input_region.subregion(bias_area).frame_block_offset(),
            bsize,
          )
        })
      },
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    ) * fi.dist_scale[0]
  } else {
    tx_dist
  };

  if is_chroma_block
    && !luma_only
    && skip
    && fi.sequence.chroma_sampling != ChromaSampling::Cs400
  {
    let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
    let chroma_w = if bsize.width() >= 8 || xdec == 0 {
      (visible_w + xdec) >> xdec
    } else {
      (4 + visible_w + xdec) >> xdec
    };
    let chroma_h = if bsize.height() >= 8 || ydec == 0 {
      (visible_h + ydec) >> ydec
    } else {
      (4 + visible_h + ydec) >> ydec
    };

    for p in 1..3 {
      let input_region = ts.input_tile.planes[p].subregion(area);
      let rec_region = ts.rec.planes[p].subregion(area);
      distortion += sse_wxh(
        &input_region,
        &rec_region,
        chroma_w,
        chroma_h,
        |bias_area, bsize| {
          cb_scale.unwrap_or_else(|| {
            distortion_scale(
              fi,
              input_region.subregion(bias_area).frame_block_offset(),
              bsize,
            )
          })
        },
        fi.sequence.bit_depth,
        fi.cpu_feature_level,
      ) * fi.dist_scale[p];
    }
  }
  distortion
}

/// With per-superblock quantizers, the distortion scale of a whole coding
/// block: it follows the rate-distortion multiplier of the superblock's
/// quantizer and, where propagation statistics tune the block lambdas, of
/// the 16x16 blocks the coding block covers. `None` without variance boost
/// or per-superblock quantizers.
// SAH: av1_lambda_assign_md, svt_aom_set_tuned_blk_lambda
pub fn quantizer_block_scale<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, bsize: BlockSize,
) -> Option<DistortionScale> {
  let Some(sbq) = fi.sb_quantizers.as_deref() else {
    return fi.config.variance_boost.then(DistortionScale::default);
  };
  let sb = sbq.dist_scale[fi.sb_index(frame_bo)];
  let x = frame_bo.0.x >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
  let y = frame_bo.0.y >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
  let w = (bsize.width() >> 3).max(1);
  let h = (bsize.height() >> 3).max(1);
  Some(sbq.coding_block_scale(x, y, w, h).map_or(sb, |block| sb * block))
}

/// The mode decision distortion scale of a whole coding block: the
/// quantizer scale of [`quantizer_block_scale`] and the motion search
/// factor of its 64x64 block. `None` without variance boost or per-superblock
/// quantizers.
pub fn coding_block_scale<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, bsize: BlockSize,
) -> Option<DistortionScale> {
  let scale = quantizer_block_scale(fi, frame_bo, bsize)?;
  Some(with_me_lambda_scale(fi, frame_bo, scale))
}

/// The mode decision lambda of a coding block, for searches that rank raw
/// distortion: the frame lambda divided by the scale mode decision applies
/// to the block's distortion. It is the frame lambda without variance boost
/// and `sah_tune`.
// SAH: av1_lambda_assign_md, svt_aom_mode_decision_configure_sb,
// svt_aom_set_tuned_blk_lambda (full_lambda_md)
pub fn block_lambda<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, bsize: BlockSize,
) -> f64 {
  coding_block_scale(fi, frame_bo, bsize)
    .or_else(|| crate::encoder::me_lambda_scale(fi, frame_bo))
    .map_or(fi.lambda, |scale| fi.lambda / f64::from(scale))
}

/// The motion search lambda of a coding block in mode decision: the frame's
/// motion search lambda times the frame-level factors of `sah_tune` and the
/// block's ratio of [`block_lambda`] to the frame lambda. It is
/// `fi.me_lambda` without variance boost and `sah_tune`. The lookahead and
/// tile motion searches keep the frame's lambda.
// SAH: av1_lambda_assign_md, svt_aom_set_tuned_blk_lambda (fast_lambda_md
// and full_lambda_md take the same factors), md_full_pel_search,
// md_sub_pel_search, svt_init_mv_cost_params
pub fn md_me_lambda<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, bsize: BlockSize,
) -> f64 {
  fi.me_lambda
    * crate::encoder::md_me_lambda_factor(fi)
    * (block_lambda(fi, frame_bo, bsize) / fi.lambda)
}

/// `scale` with the motion search factor of the 64x64 block at `frame_bo`.
fn with_me_lambda_scale<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, scale: DistortionScale,
) -> DistortionScale {
  crate::encoder::me_lambda_scale(fi, frame_bo).map_or(scale, |me| scale * me)
}

/// Compute a scaling factor to multiply the distortion of a block by in
/// mode decision. It is the frame's scale from [`frame_distortion_scale`]
/// with the motion search factor of the block's 64x64 block.
///
/// # Panics
///
/// - If called with `bsize` of 8x8 or smaller
/// - If the coded frame data doesn't exist on the `FrameInvariants`
pub fn distortion_scale<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, bsize: BlockSize,
) -> DistortionScale {
  // Variance boost replaces the temporal scales.
  if let Some(scale) = coding_block_scale(fi, frame_bo, bsize) {
    return scale;
  }
  with_me_lambda_scale(
    fi,
    frame_bo,
    frame_distortion_scale(fi, frame_bo, bsize),
  )
}

/// The temporal RDO scale of a block, without the per-block lambda
/// modulation of mode decision.
///
/// # Panics
///
/// - If called with `bsize` of 8x8 or smaller
/// - If the coded frame data doesn't exist on the `FrameInvariants`
pub fn frame_distortion_scale<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, bsize: BlockSize,
) -> DistortionScale {
  let x = frame_bo.0.x >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
  let y = frame_bo.0.y >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;

  if !fi.config.temporal_rdo() {
    return DistortionScale::default();
  }
  // EncoderConfig::temporal_rdo() should always return false in situations
  // where distortion is computed on > 8x8 blocks, so we should never hit this
  // assert.
  assert!(bsize <= BlockSize::BLOCK_8X8);

  let coded_data = fi.coded_frame_data.as_ref().unwrap();
  coded_data.distortion_scales[y * coded_data.w_in_imp_b + x]
}

/// # Panics
///
/// - If the coded frame data doesn't exist on the `FrameInvariants`
pub fn spatiotemporal_scale<T: Pixel>(
  fi: &FrameInvariants<T>, frame_bo: PlaneBlockOffset, bsize: BlockSize,
) -> DistortionScale {
  if !fi.config.temporal_rdo() && fi.config.tune != Tune::Psychovisual {
    return DistortionScale::default();
  }

  let coded_data = fi.coded_frame_data.as_ref().unwrap();

  let x0 = frame_bo.0.x >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
  let y0 = frame_bo.0.y >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
  let x1 = (x0 + bsize.width_imp_b()).min(coded_data.w_in_imp_b);
  let y1 = (y0 + bsize.height_imp_b()).min(coded_data.h_in_imp_b);
  let den = (((x1 - x0) * (y1 - y0)) as u64) << DistortionScale::SHIFT;

  // calling this on each slice individually improves autovectorization
  // compared to using `Iterator::take`
  #[inline(always)]
  fn take_slice<T>(slice: &[T], n: usize) -> &[T] {
    slice.get(..n).unwrap_or(slice)
  }

  let mut sum = 0;
  if fi.config.tpl_recon {
    // The model's per-block scales are lambda scales only; delta-q from the
    // model is a separate hook, so segments follow activity alone.
    for y in y0..y1 {
      sum += take_slice(
        &coded_data.activity_scales[y * coded_data.w_in_imp_b..][x0..x1],
        MAX_SB_IN_IMP_B,
      )
      .iter()
      .map(|a| (a.0 as u64) << DistortionScale::SHIFT)
      .sum::<u64>();
    }
    return DistortionScale(((sum + (den >> 1)) / den) as u32);
  }
  for y in y0..y1 {
    sum += take_slice(
      &coded_data.distortion_scales[y * coded_data.w_in_imp_b..][x0..x1],
      MAX_SB_IN_IMP_B,
    )
    .iter()
    .zip(
      take_slice(
        &coded_data.activity_scales[y * coded_data.w_in_imp_b..][x0..x1],
        MAX_SB_IN_IMP_B,
      )
      .iter(),
    )
    .map(|(d, a)| d.0 as u64 * a.0 as u64)
    .sum::<u64>();
  }
  DistortionScale(((sum + (den >> 1)) / den) as u32)
}

pub fn distortion_scale_for(
  propagate_cost: f64, intra_cost: f64,
) -> DistortionScale {
  // The mbtree paper \cite{mbtree} uses the following formula:
  //
  //     QP_delta = -strength * log2(1 + (propagate_cost / intra_cost))
  //
  // Since this is H.264, this corresponds to the following quantizer:
  //
  //     Q' = Q * 2^(QP_delta/6)
  //
  // Since lambda is proportial to Q^2, this means we want to minimize:
  //
  //     D + lambda' * R
  //   = D + 2^(QP_delta / 3) * lambda * R
  //
  // If we want to keep lambda fixed, we can instead scale distortion and
  // minimize:
  //
  //     D * scale + lambda * R
  //
  // where:
  //
  //     scale = 2^(QP_delta / -3)
  //           = (1 + (propagate_cost / intra_cost))^(strength / 3)
  //
  //  The original paper empirically chooses strength = 2.0, but strength = 1.0
  //  seems to work best in rav1e currently, this may have something to do with
  //  the fact that they use 16x16 blocks whereas our "importance blocks" are
  //  8x8, but everything should be scale invariant here so that's weird.
  //
  // @article{mbtree,
  //   title={A novel macroblock-tree algorithm for high-performance
  //    optimization of dependent video coding in H.264/AVC},
  //   author={Garrett-Glaser, Jason},
  //   journal={Tech. Rep.},
  //   year={2009},
  //   url={https://pdfs.semanticscholar.org/032f/1ab7d9db385780a02eb2d579af8303b266d2.pdf}
  // }

  if intra_cost == 0. {
    return DistortionScale::default(); // no scaling
  }

  let strength = 1.0; // empirical, see comment above
  let frac = (intra_cost + propagate_cost) / intra_cost;
  frac.powf(strength / 3.0).into()
}

/// Fixed point arithmetic version of distortion scale
#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct DistortionScale(pub u32);

#[repr(transparent)]
pub struct RawDistortion(u64);

#[repr(transparent)]
pub struct Distortion(pub u64);

#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct ScaledDistortion(u64);

impl DistortionScale {
  /// Bits past the radix point
  const SHIFT: u32 = 14;
  /// Number of bits used. Determines the max value.
  /// 28 bits is quite excessive.
  const BITS: u32 = 28;
  /// Maximum internal value
  const MAX: u64 = (1 << Self::BITS) - 1;

  #[inline]
  pub const fn new(num: u64, den: u64) -> Self {
    let raw = (num << Self::SHIFT).saturating_add(den / 2) / den;
    let mask = (raw <= Self::MAX) as u64;
    Self((mask * raw + (1 - mask) * Self::MAX) as u32)
  }

  pub fn inv_mean(slice: &[Self]) -> Self {
    use crate::util::{bexp64, blog32_q11};
    let sum = slice.iter().map(|&s| blog32_q11(s.0) as i64).sum::<i64>();
    let log_inv_mean_q11 =
      (Self::SHIFT << 11) as i64 - sum / slice.len() as i64;
    Self(
      bexp64((log_inv_mean_q11 + (Self::SHIFT << 11) as i64) << (57 - 11))
        .clamp(1, (1 << Self::BITS) - 1) as u32,
    )
  }

  /// Binary logarithm in Q11
  #[inline]
  pub const fn blog16(self) -> i16 {
    use crate::util::blog32_q11;
    (blog32_q11(self.0) - ((Self::SHIFT as i32) << 11)) as i16
  }

  /// Binary logarithm in Q57
  #[inline]
  pub const fn blog64(self) -> i64 {
    use crate::util::{blog64, q57};
    blog64(self.0 as i64) - q57(Self::SHIFT as i32)
  }

  /// Multiply, round and shift
  /// Internal implementation, so don't use multiply trait.
  #[inline]
  pub const fn mul_u64(self, dist: u64) -> u64 {
    // Legacy 12-bit transform scores can exceed the fixed-point product range.
    (self.0 as u64).wrapping_mul(dist).wrapping_add(1 << (Self::SHIFT - 1))
      >> Self::SHIFT
  }
}

impl std::ops::Mul for DistortionScale {
  type Output = Self;

  /// Multiply, round and shift
  #[inline]
  fn mul(self, rhs: Self) -> Self {
    Self(
      (((self.0 as u64 * rhs.0 as u64) + (1 << (Self::SHIFT - 1)))
        >> Self::SHIFT)
        .clamp(1, (1 << Self::BITS) - 1) as u32,
    )
  }
}

impl std::ops::MulAssign for DistortionScale {
  fn mul_assign(&mut self, rhs: Self) {
    *self = *self * rhs;
  }
}

// Default value for DistortionScale is a fixed point 1
impl Default for DistortionScale {
  #[inline]
  fn default() -> Self {
    Self(1 << Self::SHIFT)
  }
}

impl fmt::Debug for DistortionScale {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "{}", f64::from(*self))
  }
}

impl From<f64> for DistortionScale {
  #[inline]
  fn from(scale: f64) -> Self {
    let den = 1 << (Self::SHIFT + 1);
    Self::new((scale * den as f64) as u64, den)
  }
}

impl From<DistortionScale> for f64 {
  #[inline]
  fn from(scale: DistortionScale) -> Self {
    scale.0 as f64 / (1 << DistortionScale::SHIFT) as f64
  }
}

impl RawDistortion {
  #[inline]
  pub const fn new(dist: u64) -> Self {
    Self(dist)
  }
}

impl std::ops::Mul<DistortionScale> for RawDistortion {
  type Output = Distortion;
  #[inline]
  fn mul(self, rhs: DistortionScale) -> Distortion {
    Distortion(rhs.mul_u64(self.0))
  }
}

impl Distortion {
  #[inline]
  pub const fn zero() -> Self {
    Self(0)
  }
}

impl std::ops::Mul<DistortionScale> for Distortion {
  type Output = ScaledDistortion;
  #[inline]
  fn mul(self, rhs: DistortionScale) -> ScaledDistortion {
    ScaledDistortion(rhs.mul_u64(self.0))
  }
}

impl std::ops::AddAssign for Distortion {
  #[inline]
  fn add_assign(&mut self, other: Self) {
    self.0 += other.0;
  }
}

impl ScaledDistortion {
  #[inline]
  pub const fn zero() -> Self {
    Self(0)
  }
}

impl std::ops::AddAssign for ScaledDistortion {
  #[inline]
  fn add_assign(&mut self, other: Self) {
    self.0 += other.0;
  }
}

pub fn compute_rd_cost<T: Pixel>(
  fi: &FrameInvariants<T>, rate: u32, distortion: ScaledDistortion,
) -> f64 {
  let rate_in_bits = (rate as f64) / ((1 << OD_BITRES) as f64);
  fi.lambda.mul_add(rate_in_bits, distortion.0 as f64)
}

pub fn rdo_tx_size_type<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  luma_mode: PredictionMode, filter_intra: Option<FilterIntraMode>,
  palette: PaletteInfo, ref_frames: [RefType; 2], mvs: [MotionVector; 2],
  filters: [FilterMode; 2], blend: InterBlend, skip: impl Into<BlockSkip>,
) -> (TxSize, TxTypes) {
  let skip = skip.into() != BlockSkip::None;
  let is_inter = !luma_mode.is_intra();
  if fi.config.tx_search && !skip {
    return crate::tx_search::search(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      luma_mode,
      filter_intra,
      palette,
      ref_frames,
      mvs,
      filters,
      blend,
      f64::MAX,
    )
    .expect("an unbounded search always chooses");
  }
  let mut tx_size = max_txsize_rect_lookup[bsize as usize];

  if fi.enable_inter_txfm_split && is_inter && !skip {
    tx_size = sub_tx_size_map[tx_size as usize]; // Always choose one level split size
  }

  let mut best_tx_type = TxType::DCT_DCT;
  let mut best_tx_size = tx_size;
  let mut best_rd = f64::MAX;

  let do_rdo_tx_size = fi.tx_mode_select
    && fi.config.speed_settings.transform.rdo_tx_decision
    && !is_inter;
  let rdo_tx_depth = if do_rdo_tx_size { 2 } else { 0 };
  let mut cw_checkpoint: Option<ContextWriterCheckpoint> = None;

  for _ in 0..=rdo_tx_depth {
    let tx_set = get_tx_set(tx_size, is_inter, fi.use_reduced_tx_set);

    let do_rdo_tx_type = tx_set > TxSet::TX_SET_DCTONLY
      && fi.config.speed_settings.transform.rdo_tx_decision
      && !is_inter
      && !skip;

    if !do_rdo_tx_size && !do_rdo_tx_type {
      return (best_tx_size, TxTypes::uniform(best_tx_type));
    };

    let tx_types =
      if do_rdo_tx_type { RAV1E_TX_TYPES } else { &[TxType::DCT_DCT] };

    // Luma plane transform type decision
    let (tx_type, rd_cost) = rdo_tx_type_decision(
      fi,
      ts,
      cw,
      &mut cw_checkpoint,
      luma_mode,
      filter_intra,
      palette,
      ref_frames,
      mvs,
      filters,
      bsize,
      tile_bo,
      tx_size,
      tx_set,
      tx_types,
      best_rd,
    );

    if rd_cost < best_rd {
      best_tx_size = tx_size;
      best_tx_type = tx_type;
      best_rd = rd_cost;
    }

    debug_assert!(tx_size.width_log2() <= bsize.width_log2());
    debug_assert!(tx_size.height_log2() <= bsize.height_log2());
    debug_assert!(
      tx_size.sqr() <= TxSize::TX_32X32 || tx_type == TxType::DCT_DCT
    );

    let next_tx_size = sub_tx_size_map[tx_size as usize];

    if next_tx_size == tx_size {
      break;
    } else {
      tx_size = next_tx_size;
    };
  }

  (best_tx_size, TxTypes::uniform(best_tx_type))
}

#[inline]
const fn dmv_in_range(mv: MotionVector, ref_mv: MotionVector) -> bool {
  let diff_row = mv.row as i32 - ref_mv.row as i32;
  let diff_col = mv.col as i32 - ref_mv.col as i32;
  diff_row >= MV_LOW
    && diff_row <= MV_UPP
    && diff_col >= MV_LOW
    && diff_col <= MV_UPP
}

/// Inputs of one transform search. The search predicts an inter block by
/// simple translation and an intra block with no angle delta, so the motion
/// modes and angle deltas of one prediction share its result.
#[derive(Copy, Clone, PartialEq, Eq)]
struct TxKey {
  mode: PredictionMode,
  filter_intra: Option<FilterIntraMode>,
  palette: PaletteInfo,
  ref_frames: [RefType; 2],
  mvs: [MotionVector; 2],
  filters: [FilterMode; 2],
  blend: InterBlend,
  sidx: u8,
}

/// Transform searches done during the mode decision of one block.
#[derive(Default)]
pub(crate) struct TxChoices(ArrayVec<(TxKey, (TxSize, TxTypes)), 64>);

impl TxChoices {
  fn get(&self, key: &TxKey) -> Option<(TxSize, TxTypes)> {
    self.0.iter().find(|(k, _)| k == key).map(|&(_, choice)| choice)
  }

  fn insert(&mut self, key: TxKey, choice: (TxSize, TxTypes)) {
    let _ = self.0.try_push((key, choice));
  }
}

/// Which codings of a candidate `luma_chroma_mode_rdo` tries.
#[derive(Copy, Clone, PartialEq, Eq)]
enum Passes {
  /// The skipped block, then the coded block unless skipping is lossless.
  Both,
  /// The skipped block only.
  Skip,
  /// The coded block only.
  Coded,
}

/// The cheapest coding of each kind one candidate tried.
#[derive(Copy, Clone, Default)]
struct Trial {
  /// Rate and distortion of the skipped block.
  skip: Option<(u32, ScaledDistortion)>,
  /// Rate, distortion and whether any coefficient is coded.
  coded: Option<(u32, ScaledDistortion, bool)>,
  /// The chroma mode of `coded`.
  coded_chroma: PredictionMode,
  /// Skipping already reconstructs the source.
  zero_distortion: bool,
}

impl Trial {
  /// The lowest RD cost of the codings tried.
  fn rd<T: Pixel>(&self, fi: &FrameInvariants<T>) -> f64 {
    let skip = self.skip.map_or(f64::MAX, |(r, d)| compute_rd_cost(fi, r, d));
    let coded =
      self.coded.map_or(f64::MAX, |(r, d, _)| compute_rd_cost(fi, r, d));
    skip.min(coded)
  }
}

enum LumaCandidate {
  Mode(PredictionMode),
  Filter(FilterIntraMode),
  Palette(PaletteInfo),
}

impl From<PredictionMode> for LumaCandidate {
  fn from(mode: PredictionMode) -> Self {
    Self::Mode(mode)
  }
}

#[inline]
#[profiling::function]
fn luma_chroma_mode_rdo<T: Pixel>(
  candidate: impl Into<LumaCandidate>, fi: &FrameInvariants<T>,
  bsize: BlockSize, tile_bo: TileBlockOffset, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, rdo_type: RDOType,
  cw_checkpoint: &ContextWriterCheckpoint, best: &mut PartitionParameters,
  mvs: [MotionVector; 2], ref_frames: [RefType; 2], filters: [FilterMode; 2],
  motion_mode: MotionMode, blend: InterBlend,
  mode_set_chroma: &[PredictionMode], luma_mode_is_intra: bool,
  mode_context: usize, mv_stack: &ArrayVec<CandidateMV, 9>,
  angle_delta: AngleDelta, tx_choices: &mut TxChoices, passes: Passes,
  skip_rate: Option<u32>,
) -> Trial {
  let (luma_mode, filter_intra, palette) = match candidate.into() {
    LumaCandidate::Mode(mode) => (mode, None, PaletteInfo::default()),
    LumaCandidate::Filter(filter) => {
      (PredictionMode::DC_PRED, Some(filter), PaletteInfo::default())
    }
    LumaCandidate::Palette(palette) => {
      (PredictionMode::DC_PRED, None, palette)
    }
  };
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;

  let is_chroma_block =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  if !luma_mode_is_intra {
    let ref_mvs = if mv_stack.is_empty() {
      global_mvs(fi, ref_frames, bsize, ts.to_frame_block_offset(tile_bo).0)
    } else {
      [mv_stack[0].this_mv, mv_stack[0].comp_mv]
    };

    if (luma_mode == PredictionMode::NEWMV
      || luma_mode == PredictionMode::NEW_NEWMV
      || luma_mode == PredictionMode::NEW_NEARESTMV)
      && !dmv_in_range(mvs[0], ref_mvs[0])
    {
      return Trial::default();
    }

    if (luma_mode == PredictionMode::NEW_NEWMV
      || luma_mode == PredictionMode::NEAREST_NEWMV)
      && !dmv_in_range(mvs[1], ref_mvs[1])
    {
      return Trial::default();
    }
  }

  // Find the best chroma prediction mode for the current luma prediction mode
  let mut trial = Trial::default();
  let mut chroma_rdo = |skip: bool| -> bool {
    use crate::segmentation::select_segment;

    let mut zero_distortion = false;
    // libaom: av1_txfm_search, rd_thresh = ref_best_rd - mode_rd
    let budget = if fi.config.tx_search && !skip {
      let mode_rate = skip_rate.or(trial.skip.map(|(rate, _)| rate));
      best.rd_cost
        - compute_rd_cost(fi, mode_rate.unwrap_or(0), ScaledDistortion::zero())
    } else {
      f64::MAX
    };

    for sidx in select_segment(fi, ts, tile_bo, bsize, skip) {
      cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, sidx);
      let rdo_type = qm_mode_rdo_type(fi, ts, cw, tile_bo, rdo_type);

      let key = TxKey {
        mode: luma_mode,
        filter_intra,
        palette,
        ref_frames,
        mvs,
        filters,
        blend,
        sidx,
      };
      let known =
        (fi.config.tx_search && !skip).then(|| tx_choices.get(&key)).flatten();
      let choice = known.or_else(|| {
        if !fi.config.tx_search || skip {
          return Some(rdo_tx_size_type(
            fi,
            ts,
            cw,
            bsize,
            tile_bo,
            luma_mode,
            filter_intra,
            palette,
            ref_frames,
            mvs,
            filters,
            blend,
            skip,
          ));
        }
        let choice = crate::tx_search::search(
          fi,
          ts,
          cw,
          bsize,
          tile_bo,
          luma_mode,
          filter_intra,
          palette,
          ref_frames,
          mvs,
          filters,
          blend,
          budget,
        );
        if let Some(choice) = choice {
          tx_choices.insert(key, choice);
        }
        choice
      });
      // libaom: av1_txfm_search, the luma search alone exceeds the best RD
      let Some((tx_size, tx_type)) = choice else {
        continue;
      };
      for &chroma_mode in mode_set_chroma.iter() {
        let wr = &mut WriterCounter::new();
        let tell = wr.tell_frac();

        if bsize >= BlockSize::BLOCK_8X8 && bsize.is_sqr() {
          cw.write_partition(
            wr,
            tile_bo,
            PartitionType::PARTITION_NONE,
            bsize,
          );
        }

        // TODO(yushin): luma and chroma would have different decision based on chroma format
        let need_recon_pixel =
          luma_mode_is_intra && tx_size.block_size() != bsize;

        encode_block_pre_cdef(&fi.sequence, ts, cw, wr, bsize, tile_bo, skip);
        let (has_coeff, tx_dist) = encode_block_post_cdef(
          fi,
          ts,
          cw,
          wr,
          luma_mode,
          chroma_mode,
          angle_delta,
          filter_intra,
          palette,
          ref_frames,
          mvs,
          filters,
          motion_mode,
          blend,
          bsize,
          tile_bo,
          skip,
          CFLParams::default(),
          tx_size,
          tx_type,
          mode_context,
          mv_stack,
          rdo_type,
          need_recon_pixel,
          None,
        );

        let rate = wr.tell_frac() - tell;
        let distortion = if rdo_type == RDOType::QmTxDistRealRate {
          qm_mode_distortion(
            fi,
            ts,
            bsize,
            is_chroma_block,
            tile_bo,
            tx_size,
            tx_dist,
          )
        } else if fi.use_tx_domain_distortion && !need_recon_pixel {
          compute_tx_distortion(
            fi,
            ts,
            bsize,
            is_chroma_block,
            tile_bo,
            tx_dist,
            skip,
            false,
          )
        } else {
          compute_distortion(
            fi,
            ts,
            bsize,
            is_chroma_block,
            tile_bo,
            false,
            tx_size,
          )
        };
        let is_zero_dist = distortion.0 == 0;
        let rd = compute_rd_cost(fi, rate, distortion);
        let kept = if skip {
          trial.skip.map(|(r, d)| compute_rd_cost(fi, r, d))
        } else {
          trial.coded.map(|(r, d, _)| compute_rd_cost(fi, r, d))
        };
        if kept.map_or(true, |kept| rd < kept) {
          if skip {
            trial.skip = Some((rate, distortion));
          } else {
            trial.coded = Some((rate, distortion, has_coeff));
            trial.coded_chroma = chroma_mode;
          }
        }
        if rd < best.rd_cost {
          //if rd < best.rd_cost || luma_mode == PredictionMode::NEW_NEWMV {
          best.rd_cost = rd;
          best.pred_mode_luma = luma_mode;
          best.filter_intra = filter_intra;
          best.palette = palette;
          best.pred_mode_chroma = chroma_mode;
          best.angle_delta = angle_delta;
          best.ref_frames = ref_frames;
          best.mvs = mvs;
          best.interp_filters = filters;
          best.motion_mode = motion_mode;
          best.blend = blend;
          best.skip = skip.into();
          best.has_coeff = has_coeff;
          best.tx_size = tx_size;
          best.tx_type = tx_type;
          best.sidx = sidx;
          zero_distortion = is_zero_dist;
        }

        cw.rollback(cw_checkpoint);
      }
    }

    zero_distortion
  };

  // Don't skip when using intra modes
  let zero_distortion =
    !luma_mode_is_intra && passes != Passes::Coded && chroma_rdo(true);
  // early skip
  if !zero_distortion && passes != Passes::Skip {
    chroma_rdo(false);
  }
  drop(chroma_rdo);
  trial.zero_distortion = zero_distortion;
  trial
}

/// RDO-based mode decision
///
/// # Panics
///
/// - If the best RD found is negative.
///   This should never happen and indicates a development error.
#[profiling::function]
pub fn rdo_mode_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  inter_cfg: &InterConfig,
) -> PartitionParameters {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);

  let rdo_type = if fi.use_tx_domain_rate {
    RDOType::TxDistEstRate
  } else if fi.use_tx_domain_distortion {
    RDOType::TxDistRealRate
  } else {
    RDOType::PixelDistRealRate
  };

  let mut tx_choices = TxChoices::default();
  let mut best = if fi.frame_type.has_inter() {
    assert!(fi.frame_type != FrameType::KEY);

    inter_frame_rdo_mode_decision(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      inter_cfg,
      &cw_checkpoint,
      rdo_type,
      &mut tx_choices,
    )
  } else {
    PartitionParameters::default()
  };

  let is_chroma_block =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  if best.skip == BlockSkip::None {
    best = intra_frame_rdo_mode_decision(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      &cw_checkpoint,
      rdo_type,
      best,
      is_chroma_block,
      &mut tx_choices,
    );
  }

  // libaom: av1_rd_pick_intra_sbuv_mode evaluates CfL with the selected luma reconstruction.
  if best.pred_mode_luma.is_intra() && is_chroma_block && bsize.cfl_allowed() {
    let rdo_type = if best.filter_intra.is_some() || best.palette.size[0] > 0 {
      rdo_type.real_rate()
    } else {
      rdo_type
    };
    cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, best.sidx);
    let rdo_type = qm_mode_rdo_type(fi, ts, cw, tile_bo, rdo_type);

    let chroma_mode = PredictionMode::UV_CFL_PRED;
    let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
    let mut wr = WriterCounter::new();
    let angle_delta = AngleDelta { y: best.angle_delta.y, uv: 0 };

    write_tx_blocks(
      fi,
      ts,
      cw,
      &mut wr,
      best.pred_mode_luma,
      best.pred_mode_luma,
      angle_delta,
      best.filter_intra,
      best.palette,
      tile_bo,
      bsize,
      best.tx_size,
      best.tx_type,
      false,
      CFLParams::default(),
      true,
      rdo_type,
      true,
    );
    cw.rollback(&cw_checkpoint);
    if fi.sequence.chroma_sampling != ChromaSampling::Cs400 {
      if let Some(cfl) = rdo_cfl_alpha(ts, tile_bo, bsize, best.tx_size, fi) {
        let mut wr = WriterCounter::new();
        let tell = wr.tell_frac();

        encode_block_pre_cdef(
          &fi.sequence,
          ts,
          cw,
          &mut wr,
          bsize,
          tile_bo,
          best.skip,
        );
        let (has_coeff, tx_dist) = encode_block_post_cdef(
          fi,
          ts,
          cw,
          &mut wr,
          best.pred_mode_luma,
          chroma_mode,
          angle_delta,
          best.filter_intra,
          best.palette,
          best.ref_frames,
          best.mvs,
          best.interp_filters,
          MotionMode::SIMPLE_TRANSLATION,
          best.blend,
          bsize,
          tile_bo,
          best.skip,
          cfl,
          best.tx_size,
          best.tx_type,
          0,
          &[],
          rdo_type,
          true, // For CFL, luma should be always reconstructed.
          None,
        );

        let rate = wr.tell_frac() - tell;

        // For CFL, tx-domain distortion is not an option.
        let distortion = if rdo_type == RDOType::QmTxDistRealRate {
          qm_mode_distortion(
            fi,
            ts,
            bsize,
            is_chroma_block,
            tile_bo,
            best.tx_size,
            tx_dist,
          )
        } else {
          compute_distortion(
            fi,
            ts,
            bsize,
            is_chroma_block,
            tile_bo,
            false,
            best.tx_size,
          )
        };
        let rd = compute_rd_cost(fi, rate, distortion);
        if rd < best.rd_cost {
          best.rd_cost = rd;
          best.pred_mode_chroma = chroma_mode;
          best.angle_delta = angle_delta;
          best.has_coeff = has_coeff;
          best.pred_cfl_params = cfl;
        }

        cw.rollback(&cw_checkpoint);
      }
    }
  }

  // libaom: av1_rd_pick_intra_sbuv_mode tries the chroma palette after the
  // other chroma modes.
  if fi.config.palette
    && best.pred_mode_luma.is_intra()
    && is_chroma_block
    && fi.sequence.chroma_sampling != ChromaSampling::Cs400
    && allow_palette(fi.allow_screen_content_tools > 0, bsize)
  {
    let rdo_type = if best.filter_intra.is_some() || best.palette.size[0] > 0 {
      rdo_type.real_rate()
    } else {
      rdo_type
    };
    cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, best.sidx);
    let rdo_type = qm_mode_rdo_type(fi, ts, cw, tile_bo, rdo_type);
    search_palette_chroma(fi, ts, cw, bsize, tile_bo, rdo_type, &mut best);
  }

  cw.bc.blocks.set_mode(
    tile_bo,
    bsize,
    best.pred_mode_luma,
    best.filter_intra,
    best.palette,
  );
  cw.bc.blocks.set_ref_frames(tile_bo, bsize, best.ref_frames);
  cw.bc.blocks.set_motion_vectors(tile_bo, bsize, best.mvs);
  cw.bc.blocks.set_interp_filters(tile_bo, bsize, best.interp_filters);
  cw.bc.blocks.set_blend(tile_bo, bsize, best.blend);

  assert!(best.rd_cost >= 0_f64);

  PartitionParameters {
    bo: tile_bo,
    bsize,
    pred_mode_luma: best.pred_mode_luma,
    filter_intra: best.filter_intra,
    palette: best.palette,
    pred_mode_chroma: best.pred_mode_chroma,
    pred_cfl_params: best.pred_cfl_params,
    angle_delta: best.angle_delta,
    ref_frames: best.ref_frames,
    mvs: best.mvs,
    interp_filters: best.interp_filters,
    motion_mode: best.motion_mode,
    blend: best.blend,
    rd_cost: best.rd_cost,
    skip: best.skip,
    has_coeff: best.has_coeff,
    tx_size: best.tx_size,
    tx_type: best.tx_type,
    sidx: best.sidx,
  }
}

mod compound_me;
mod compound_search;
mod curvfit;
mod inter_model;
mod interp_model;
mod motion_mode_search;
pub(crate) use inter_model::InterModeRdModels;
use motion_mode_search::MotionModeSearch;

/// Rank distinct predictions, retaining the cheapest syntax for equivalent pairs.
fn rank_interp_filters<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>, cw: &ContextWriter,
  bsize: BlockSize, tile_bo: TileBlockOffset, mode: PredictionMode,
  ref_frames: [RefType; 2], mvs: [MotionVector; 2], blend: InterBlend,
  scratch: &mut Plane<T>,
) -> ArrayVec<[FilterMode; 2], 4> {
  if !mode.needs_interp_filter(
    bsize,
    ref_frames,
    &fi.globalmv_transformation_type,
  ) {
    return std::iter::once([FilterMode::REGULAR; 2]).collect();
  }
  let refs = if mode.is_compound() { 2 } else { 1 };
  // SAH: interpolation_filter_search ranks luma predictions in filter_sets order.
  let vertical = mvs[..refs].iter().any(|mv| mv.row & 7 != 0);
  let horizontal = mvs[..refs].iter().any(|mv| mv.col & 7 != 0);
  let modes = [FilterMode::REGULAR, FilterMode::SMOOTH, FilterMode::SHARP];
  let mut choices = [[None; 3]; 3];
  for (y, &v) in modes.iter().enumerate() {
    for (x, &h) in modes.iter().enumerate() {
      let pair = [v, h];
      let rate = cw.interp_filter_rate(tile_bo, ref_frames, pair);
      let choice = &mut choices[if vertical { y } else { 0 }]
        [if horizontal { x } else { 0 }];
      if choice.map_or(true, |(_, best_rate)| rate < best_rate) {
        *choice = Some((pair, rate));
      }
    }
  }

  let plane = &ts.input_tile.planes[0];
  let po = tile_bo.plane_offset(plane.plane_cfg);
  let source = plane.subregion(Area::StartingAt { x: po.x, y: po.y });
  let depth = fi.sequence.bit_depth;
  let norm = 1u64 << (2 * (depth - 8));
  let width = bsize.width();
  let height = bsize.height();
  // The model uses the frame quantizer; the lambda is the coding block's,
  // with its superblock quantizer and motion search factor.
  // SAH: model_rd_for_sb, interpolation_filter_search, update_lambda
  let frame_lambda =
    block_lambda(fi, ts.to_frame_block_offset(tile_bo), bsize);
  let qstep = u64::from(crate::quantize::ac_q(fi.base_q_idx, 0, depth).get())
    >> (depth - 5);
  let psy = fi.config.psy_rd.then(|| {
    (
      crate::ac_bias::effective_ac_bias(
        !fi.frame_type.has_inter(),
        fi.pyramid_level,
      ),
      fi.psy_source.as_deref().map(|e| &e.planes[0]),
    )
  });
  // SAH: RDCOST uses distortion in Q4, scaled by 2^7, and rates in Q9.
  let lambda = (frame_lambda * f64::from(16 * 128)).round() as u64 / norm;
  let tile_rect = ts.tile_rect();
  let mut prediction = scratch.as_region_mut();
  let mut scores = ArrayVec::<_, 9>::new();
  for (pair, signalling) in choices.into_iter().flatten().flatten() {
    if !vertical && !horizontal {
      return std::iter::once(pair).collect();
    }
    crate::encoder::predict_inter_plane(
      fi,
      tile_rect,
      0,
      po,
      &mut prediction,
      width,
      height,
      width,
      height,
      mode,
      ref_frames,
      mvs,
      pair,
      &cw.bc.blocks.as_const(),
      tile_bo,
      &mut ts.inter_compound_buffers,
      blend,
    );
    // SAH: model_rd_for_sb normalizes luma prediction SSE to eight-bit units.
    let mut sse: u64 = source
      .rows_iter()
      .zip(prediction.rows_iter())
      .take(height)
      .flat_map(|(src, dst)| src[..width].iter().zip(&dst[..width]))
      .map(|(&a, &b)| {
        u64::from(Into::<i32>::into(a).abs_diff(b.into())).pow(2)
      })
      .sum();
    if let Some((ac_bias, src_energy)) = psy {
      use crate::ac_bias::{psy_distortion, psy_energy_gap};
      let gap = psy_energy_gap(
        &source,
        &prediction.as_const(),
        0,
        0,
        width,
        height,
        depth,
        src_energy,
        fi.cpu_feature_level,
      );
      sse += psy_distortion(gap, ac_bias);
    }
    let (rate, dist) = interp_model::model_rd(
      (sse + norm / 2) / norm,
      bsize.width_log2() + bsize.height_log2(),
      qstep,
    );
    let rate = rate + u64::from(signalling);
    let cost = ((rate * lambda + 256) >> 9) + (dist << 7);
    scores.push((pair, cost));
  }
  scores.sort_by_key(|&(_, cost)| cost);
  scores.into_iter().take(4).map(|(pair, _)| pair).collect()
}

#[profiling::function]
fn inter_frame_rdo_mode_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  inter_cfg: &InterConfig, cw_checkpoint: &ContextWriterCheckpoint,
  rdo_type: RDOType, tx_choices: &mut TxChoices,
) -> PartitionParameters {
  let mut best = PartitionParameters::default();

  // Up to 7 single references (one per distinct slot), then the compound
  //  pairs of a forward and a backward reference: one pair for the default
  //  structure, every pair (at most 4 * 3) for deep groups.
  const MAX_REF_SETS: usize = INTER_REFS_PER_FRAME + 4 * 3;
  // Single-reference modes: NEARESTMV, NEAR0MV, GLOBALMV, NEAR1MV, NEAR2MV
  //  and NEWMV; compound modes: RAV1E_INTER_COMPOUND_MODES.
  const MAX_INTER_MODES: usize = INTER_REFS_PER_FRAME * 6 + 4 * 3 * 8;
  let mut ref_frames_set = ArrayVec::<_, MAX_REF_SETS>::new();
  // max of 7 ref slots
  let mut ref_slot_set = ArrayVec::<_, 7>::new();
  let mut mvs_from_me = ArrayVec::<_, MAX_REF_SETS>::new();
  let mut fwdrefs = ArrayVec::<usize, 4>::new();
  let mut bwdrefs = ArrayVec::<usize, 3>::new();

  for i in inter_cfg.allowed_ref_frames().iter().copied() {
    // The default structure uses LAST3 only for probs.
    // Deep groups list a real reference there.
    if i == LAST3_FRAME && !inter_cfg.deep {
      continue;
    }

    if !ref_slot_set.contains(&fi.ref_frames[i.to_index()]) {
      if i.is_fwd_ref() {
        fwdrefs.push(ref_frames_set.len());
      }
      if i.is_bwd_ref() {
        bwdrefs.push(ref_frames_set.len());
      }
      ref_frames_set.push([i, NONE_FRAME]);
      let slot_idx = fi.ref_frames[i.to_index()];
      ref_slot_set.push(slot_idx);
    }
  }
  assert!(!ref_frames_set.is_empty());

  // The translation candidates, then the warped motion candidates made from
  // them: at most one for each single-reference candidate.
  const MAX_MODE_CANDIDATES: usize =
    MAX_INTER_MODES + INTER_REFS_PER_FRAME * 6;
  let mut inter_mode_set =
    ArrayVec::<(PredictionMode, usize), MAX_MODE_CANDIDATES>::new();
  let mut mvs_set = ArrayVec::<[MotionVector; 2], MAX_MODE_CANDIDATES>::new();
  let mut satds = ArrayVec::<u32, MAX_MODE_CANDIDATES>::new();
  let mut mv_stacks = ArrayVec::<_, MAX_REF_SETS>::new();
  let mut mode_contexts = ArrayVec::<_, MAX_REF_SETS>::new();

  let mut me_sads = ArrayVec::<u32, INTER_REFS_PER_FRAME>::new();
  let mv_costs = fi.config.eighth_pel.then(|| {
    crate::context::MvCosts::new(&cw.fc.nmv_context, fi.mv_precision())
  });
  for &ref_frames in ref_frames_set.iter() {
    let mut mv_stack = ArrayVec::<CandidateMV, 9>::new();
    mode_contexts.push(cw.find_mvrefs(
      tile_bo,
      ref_frames,
      &mut mv_stack,
      bsize,
      fi,
      false,
    ));

    let mut pmv = [MotionVector::default(); 2];
    if !mv_stack.is_empty() {
      pmv[0] = mv_stack[0].this_mv;
    }
    if mv_stack.len() > 1 {
      pmv[1] = mv_stack[1].this_mv;
    }

    // SAH: md_full_pel_search, md_sub_pel_search
    let me_lambda = md_me_lambda(fi, ts.to_frame_block_offset(tile_bo), bsize);
    let res = estimate_motion(
      fi,
      ts,
      bsize.width(),
      bsize.height(),
      tile_bo,
      ref_frames[0],
      Some(MotionPredictors { vectors: pmv, costs: mv_costs.as_ref() }),
      MVSamplingMode::CORNER { right: true, bottom: true },
      false,
      0,
      Some((me_lambda * 256.0 * 0.5) as u32),
    )
    .unwrap_or_else(MotionSearchResult::empty);

    mvs_from_me.push([res.mv, MotionVector::default()]);
    me_sads.push(res.rd.sad);
    mv_stacks.push(mv_stack);
  }

  // Which references keep candidates built from their own search (NEWMV and
  //  the NEW halves of compound modes). Every reference does by default.
  let me_kept = if inter_cfg.deep {
    deep_me_kept_refs(
      fi,
      ts,
      tile_bo,
      &ref_frames_set,
      &fwdrefs,
      &bwdrefs,
      &me_sads,
    )
  } else {
    [true; INTER_REFS_PER_FRAME]
  };

  for i in 0..ref_frames_set.len() {
    let mv_stack = &mv_stacks[i];
    for &x in RAV1E_INTER_MODES_MINIMAL {
      inter_mode_set.push((x, i));
    }
    if !mv_stack.is_empty() {
      inter_mode_set.push((PredictionMode::NEAR0MV, i));
    }
    // libaom: GLOBALMV is searched whenever the reference has a model.
    if mv_stack.len() >= 2
      || fi.global_motion[ref_frames_set[i][0].to_index()].wmtype
        != GlobalMVMode::IDENTITY
    {
      inter_mode_set.push((PredictionMode::GLOBALMV, i));
    }
    let include_near_mvs = fi.config.speed_settings.motion.include_near_mvs;
    if include_near_mvs {
      if mv_stack.len() >= 3 {
        inter_mode_set.push((PredictionMode::NEAR1MV, i));
      }
      if mv_stack.len() >= 4 {
        inter_mode_set.push((PredictionMode::NEAR2MV, i));
      }
    }
    let same_row_col = |x: &CandidateMV| {
      x.this_mv.row == mvs_from_me[i][0].row
        && x.this_mv.col == mvs_from_me[i][0].col
    };
    if !mv_stack
      .iter()
      .take(if include_near_mvs { 4 } else { 2 })
      .any(same_row_col)
      && (mvs_from_me[i][0].row != 0 || mvs_from_me[i][0].col != 0)
      && me_kept[i]
    {
      inter_mode_set.push((PredictionMode::NEWMV, i));
    }
  }

  let sz = bsize.width_mi().min(bsize.height_mi());

  // To use non single reference modes, block width and height must be greater than 4.
  if fi.reference_mode != ReferenceMode::SINGLE && sz >= 2 {
    // Adding compound candidates: the first forward and backward references,
    //  or every pair of them in deep groups. Only bidirectional pairs are
    //  supported by the reference syntax writer.
    let npairs =
      if inter_cfg.deep { fwdrefs.len() * bwdrefs.len() } else { 1 };
    let pairs = fwdrefs
      .iter()
      .flat_map(|&r0| bwdrefs.iter().map(move |&r1| (r0, r1)))
      .take(npairs)
      .collect::<ArrayVec<_, 12>>();
    for (pair_idx, (r0, r1)) in pairs.into_iter().enumerate() {
      {
        // SAH: construct_me_candidate_array (only_l_bwd)
        // Both vectors come from the search only for the nearest forward and
        //  backward pair; a NEW half needs its own reference kept.
        let new_allowed = |x: PredictionMode| match x {
          PredictionMode::NEW_NEWMV => {
            pair_idx == 0 && me_kept[r0] && me_kept[r1]
          }
          PredictionMode::NEW_NEARESTMV => me_kept[r0],
          PredictionMode::NEAREST_NEWMV => me_kept[r1],
          _ => true,
        };
        let ref_frames = [ref_frames_set[r0][0], ref_frames_set[r1][0]];
        ref_frames_set.push(ref_frames);
        let mv0 = mvs_from_me[r0][0];
        let mv1 = mvs_from_me[r1][0];
        mvs_from_me.push([mv0, mv1]);
        let mut mv_stack = ArrayVec::<CandidateMV, 9>::new();
        mode_contexts.push(cw.find_mvrefs(
          tile_bo,
          ref_frames,
          &mut mv_stack,
          bsize,
          fi,
          true,
        ));
        for &x in RAV1E_INTER_COMPOUND_MODES {
          // exclude any NEAR mode based on speed setting
          if (fi.config.speed_settings.motion.include_near_mvs
            || !x.has_nearmv())
            && new_allowed(x)
          {
            let mv_stack_idx = ref_frames_set.len() - 1;
            // exclude NEAR modes if the mv_stack is too short, and a global
            // pair whose models are not both the identity: compound
            // prediction does not warp.
            let global_warps = x == PredictionMode::GLOBAL_GLOBALMV
              && ref_frames.iter().any(|r| {
                fi.global_motion[r.to_index()].wmtype != GlobalMVMode::IDENTITY
              });
            if !(x.has_nearmv() && x.ref_mv_idx() >= mv_stack.len())
              && !global_warps
            {
              inter_mode_set.push((x, mv_stack_idx));
            }
          }
        }
        mv_stacks.push(mv_stack);
      }
    }
  }

  let frame_bo = ts.to_frame_block_offset(tile_bo).0;
  inter_mode_set.iter().for_each(|&(luma_mode, i)| {
    // libaom: setup_ref_mv_list pads the stack with gm_mv_candidates
    let tgmv = global_mvs(fi, ref_frames_set[i], bsize, frame_bo);
    let mvs = match luma_mode {
      PredictionMode::NEWMV | PredictionMode::NEW_NEWMV => mvs_from_me[i],
      PredictionMode::NEARESTMV | PredictionMode::NEAREST_NEARESTMV => {
        if !mv_stacks[i].is_empty() {
          [mv_stacks[i][0].this_mv, mv_stacks[i][0].comp_mv]
        } else {
          tgmv
        }
      }
      PredictionMode::NEAR0MV | PredictionMode::NEAR_NEAR0MV => {
        if mv_stacks[i].len() > 1 {
          [mv_stacks[i][1].this_mv, mv_stacks[i][1].comp_mv]
        } else {
          tgmv
        }
      }
      PredictionMode::NEAR1MV
      | PredictionMode::NEAR2MV
      | PredictionMode::NEAR_NEAR1MV
      | PredictionMode::NEAR_NEAR2MV => [
        mv_stacks[i][luma_mode.ref_mv_idx()].this_mv,
        mv_stacks[i][luma_mode.ref_mv_idx()].comp_mv,
      ],
      PredictionMode::NEAREST_NEWMV => {
        [mv_stacks[i][0].this_mv, mvs_from_me[i][1]]
      }
      PredictionMode::NEW_NEARESTMV => {
        [mvs_from_me[i][0], mv_stacks[i][0].comp_mv]
      }
      PredictionMode::GLOBALMV | PredictionMode::GLOBAL_GLOBALMV => tgmv,
      _ => {
        unimplemented!();
      }
    };
    mvs_set.push(mvs);
  });

  let mut motion_modes = MotionModeSearch::new(fi, ts, cw, bsize, tile_bo);
  let mut motion_mode_set = inter_mode_set
    .iter()
    .map(|_| MotionMode::SIMPLE_TRANSLATION)
    .collect::<ArrayVec<_, MAX_MODE_CANDIDATES>>();
  let mut warp_models = inter_mode_set
    .iter()
    .map(|_| None::<WarpModel>)
    .collect::<ArrayVec<_, MAX_MODE_CANDIDATES>>();
  // SAH: inj_non_simple_modes injects a warped motion candidate after each
  // translation candidate; here they follow all of them.
  for k in 0..inter_mode_set.len() {
    let (mode, i) = inter_mode_set[k];
    if let Some((mvs, model)) = motion_modes.inject_warp(
      fi,
      ts,
      cw,
      mode,
      ref_frames_set[i],
      mvs_set[k],
      &mv_stacks[i],
    ) {
      inter_mode_set.push((mode, i));
      mvs_set.push(mvs);
      motion_mode_set.push(MotionMode::WARPED_CAUSAL);
      warp_models.push(Some(model));
    }
  }
  let num_modes_rdo = if fi.config.speed_settings.prediction.prediction_modes
    >= PredictionModesSetting::ComplexAll
  {
    inter_mode_set.len()
  } else {
    9 // This number is determined by AWCY test
  };

  for k in 0..inter_mode_set.len() {
    let (luma_mode, i) = inter_mode_set[k];
    let mvs = mvs_set[k];
    // Calculate SATD for each mode
    if num_modes_rdo != inter_mode_set.len() {
      let tile_rect = ts.tile_rect();
      let rec = &mut ts.rec.planes[0];
      let po = tile_bo.plane_offset(rec.plane_cfg);
      let mut rec_region =
        rec.subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });

      if let Some(model) = warp_models[k] {
        warp_plane(
          fi,
          0,
          ref_frames_set[i][0],
          &model,
          (frame_bo.x * MI_SIZE, frame_bo.y * MI_SIZE),
          &mut rec_region,
          bsize.width(),
          bsize.height(),
        );
      } else if let Some(model) =
        global_warp(fi, luma_mode, ref_frames_set[i][0], bsize)
      {
        warp_plane(
          fi,
          0,
          ref_frames_set[i][0],
          &model,
          (frame_bo.x * MI_SIZE, frame_bo.y * MI_SIZE),
          &mut rec_region,
          bsize.width(),
          bsize.height(),
        );
      } else {
        luma_mode.predict_inter(
          fi,
          tile_rect,
          0,
          po,
          &mut rec_region,
          bsize.width(),
          bsize.height(),
          ref_frames_set[i],
          mvs,
          [fi.default_filter; 2],
          &mut ts.inter_compound_buffers,
          InterBlend::Average,
        );
      }

      let plane_org = ts.input_tile.planes[0]
        .subregion(Area::BlockStartingAt { bo: tile_bo.0 });
      let plane_ref = rec_region.as_const();

      let satd = get_satd(
        &plane_org,
        &plane_ref,
        bsize.width(),
        bsize.height(),
        fi.sequence.bit_depth,
        fi.cpu_feature_level,
      );
      satds.push(satd);
    } else {
      satds.push(0);
    }
  }

  let mut sorted = izip!(inter_mode_set, mvs_set, satds, motion_mode_set)
    .collect::<ArrayVec<_, MAX_MODE_CANDIDATES>>();
  if num_modes_rdo != sorted.len() {
    sorted.sort_by_key(|((_mode, _i), _mvs, satd, _)| *satd);
  }

  let evaluate = |ts: &mut TileStateMut<'_, T>,
                  cw: &mut ContextWriter,
                  best: &mut PartitionParameters,
                  luma_mode,
                  i: usize,
                  mvs,
                  filters,
                  motion_mode,
                  blend| {
    let previous_best = best.rd_cost;
    let rd = luma_chroma_mode_rdo(
      luma_mode,
      fi,
      bsize,
      tile_bo,
      ts,
      cw,
      rdo_type,
      cw_checkpoint,
      best,
      mvs,
      ref_frames_set[i],
      filters,
      motion_mode,
      blend,
      &[luma_mode],
      false,
      mode_contexts[i],
      &mv_stacks[i],
      AngleDelta::default(),
      &mut TxChoices::default(),
      Passes::Both,
      None,
    )
    .rd(fi);
    (best.rd_cost < previous_best, rd)
  };

  let tools = crate::compound::CompoundTools::of(&fi.sequence);
  let interintra =
    tools.interintra && crate::compound::interintra_allowed(bsize);
  let mut block_search =
    (tools.jnt || tools.masked || interintra).then(|| {
      compound_search::BlockSearch::new(
        fi,
        ts,
        cw,
        tile_bo,
        bsize,
        inter_cfg.pyramid_depth,
      )
    });
  // libaom: motion_mode_rd keeps ref_skip_rd for the best mode so far.
  let track = |ts: &mut TileStateMut<'_, T>,
               cw: &mut ContextWriter,
               st: &mut Option<compound_search::BlockSearch>,
               mode,
               i: usize,
               mvs,
               filters,
               blend| {
    if let Some(st) = st.as_mut().filter(|st| st.tracks_best_mode()) {
      let (rate, sse) = compound_search::inter_mode_skip_rd(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        mode,
        ref_frames_set[i],
        mode_contexts[i],
        &mv_stacks[i],
        mvs,
        filters,
        blend,
      );
      st.set_best_mode(rate, sse);
    }
  };
  let mut scratch = fi
    .is_filter_switchable
    .then(|| Plane::new(bsize.width(), bsize.height(), 0, 0, 0, 0));
  // libaom: motion_mode_rd evaluates each allowed motion mode of a candidate
  // with the candidate's interpolation filters.
  // libaom: a warped block takes the frame's unswitchable filter.
  let warp_filters = [if fi.is_filter_switchable {
    FilterMode::REGULAR
  } else {
    fi.default_filter
  }; 2];
  let winners_cap = crate::motion_stats::motion_mode_winners(fi);
  if fi.config.tx_search {
    let lists = InterLists {
      ref_frames: &ref_frames_set,
      mode_contexts: &mode_contexts,
      mv_stacks: &mv_stacks,
    };
    staged_inter_search(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      cw_checkpoint,
      rdo_type,
      tx_choices,
      &mut best,
      &lists,
      sorted
        .iter()
        .take(num_modes_rdo)
        .map(|&((mode, i), mvs, _, motion_mode)| (mode, i, mvs, motion_mode)),
      scratch.as_mut(),
      &mut motion_modes,
      &mut block_search,
    );
  } else {
    let mut evaluate_modes =
      |ts: &mut TileStateMut<'_, T>,
       cw: &mut ContextWriter,
       best: &mut PartitionParameters,
       mode: PredictionMode,
       i: usize,
       mvs: [MotionVector; 2],
       filters,
       motion_mode: MotionMode| {
        let refs = ref_frames_set[i];
        let mut won = None;
        match motion_mode {
          // SAH: a warped candidate keeps the motion mode it was injected with.
          MotionMode::WARPED_CAUSAL => {
            let mvs = motion_modes.staged_warp_mvs(
              fi,
              ts,
              cw,
              mode,
              refs,
              mvs,
              &mv_stacks[i],
            );
            if evaluate(
              ts,
              cw,
              best,
              mode,
              i,
              mvs,
              warp_filters,
              motion_mode,
              InterBlend::Average,
            )
            .0
            {
              won = Some((motion_mode, mvs));
            }
            (won, f64::MAX)
          }
          MotionMode::OBMC_CAUSAL => {
            if let Some(mvs) =
              motion_modes.obmc_mvs(fi, ts, cw, mode, refs, mvs, &mv_stacks[i])
            {
              if evaluate(
                ts,
                cw,
                best,
                mode,
                i,
                mvs,
                filters,
                motion_mode,
                InterBlend::Average,
              )
              .0
              {
                won = Some((motion_mode, mvs));
              }
            }
            (won, f64::MAX)
          }
          _ => {
            let (better, rd) = evaluate(
              ts,
              cw,
              best,
              mode,
              i,
              mvs,
              filters,
              motion_mode,
              InterBlend::Average,
            );
            if better {
              won = Some((motion_mode, mvs));
            }
            if winners_cap.is_none() {
              if let Some(mvs) = motion_modes.obmc_mvs(
                fi,
                ts,
                cw,
                mode,
                refs,
                mvs,
                &mv_stacks[i],
              ) {
                if evaluate(
                  ts,
                  cw,
                  best,
                  mode,
                  i,
                  mvs,
                  filters,
                  MotionMode::OBMC_CAUSAL,
                  InterBlend::Average,
                )
                .0
                {
                  won = Some((MotionMode::OBMC_CAUSAL, mvs));
                }
              }
            }
            (won, rd)
          }
        }
      };
    let mut refine = None;
    // libaom: handle_winner_cand keeps the best translation candidates, by RD,
    // for evaluate_motion_mode_for_winner_candidates.
    let mut winners = ArrayVec::<
      (
        f64,
        PredictionMode,
        usize,
        [MotionVector; 2],
        Option<ArrayVec<[FilterMode; 2], 4>>,
      ),
      10,
    >::new();
    let mut add_winner = |rd: f64,
                          entry: (
      PredictionMode,
      usize,
      [MotionVector; 2],
      Option<ArrayVec<[FilterMode; 2], 4>>,
    )| {
      let Some(cap) = winners_cap else { return };
      let at = winners.iter().position(|w| rd < w.0).unwrap_or(winners.len());
      if at < cap {
        if winners.len() == cap {
          winners.pop();
        }
        winners.insert(at, (rd, entry.0, entry.1, entry.2, entry.3));
      }
    };
    // libaom: set_default_interp_filters
    let default_filters = warp_filters;
    for &((mode, i), mvs, _, motion_mode) in sorted.iter().take(num_modes_rdo)
    {
      if motion_mode == MotionMode::WARPED_CAUSAL {
        // libaom: warped motion has no interpolation filter to refine.
        if evaluate_modes(
          ts,
          cw,
          &mut best,
          mode,
          i,
          mvs,
          warp_filters,
          motion_mode,
        )
        .0
        .is_some()
        {
          refine = None;
        }
        continue;
      }
      // libaom: compound types and inter-intra apply to translation only.
      let translation = motion_mode == MotionMode::SIMPLE_TRANSLATION;
      let ref_best_rd = best.rd_cost;
      // The writer codes new motion vectors against the first stack entry.
      let me = (translation
        && mode.has_newmv()
        && (mode.is_compound() && (tools.jnt || tools.masked) || interintra))
        .then(|| {
          let ref_mvs = mv_stacks[i]
            .first()
            .map_or([MotionVector::default(); 2], |c| [c.this_mv, c.comp_mv]);
          compound_me::CompoundMe::new(
            fi,
            ts,
            cw,
            bsize,
            tile_bo,
            ref_frames_set[i],
            ref_mvs,
          )
        })
        .flatten();
      if translation && mode.is_compound() && (tools.jnt || tools.masked) {
        // libaom: process_compound_inter_mode searches the compound type with
        // the default filters, then av1_interpolation_filter_search runs on it.
        let refs = ref_frames_set[i];
        let cand = compound_search::CompoundCandidate {
          mode,
          refs,
          mvs,
          filters: default_filters,
        };
        let header_rate = compound_search::header_rate(
          fi,
          cw,
          bsize,
          tile_bo,
          mode,
          refs,
          mode_contexts[i],
          &mv_stacks[i],
        );
        let st = block_search.as_mut().unwrap();
        let found = compound_search::search_compound_type(
          fi,
          ts,
          cw,
          bsize,
          tile_bo,
          &cand,
          me.as_ref(),
          ref_best_rd,
          header_rate,
          st,
        );
        if mode == PredictionMode::NEW_NEWMV {
          st.set_cmp_mode(refs, found.blend);
        }
        if found.accept {
          let (blend, mvs) = (found.blend, found.mvs);
          let ranked = if let Some(scratch) = &mut scratch {
            rank_interp_filters(
              fi, ts, cw, bsize, tile_bo, mode, refs, mvs, blend, scratch,
            )
          } else {
            std::iter::once([fi.default_filter; 2]).collect()
          };
          let (better, rd) = evaluate(
            ts,
            cw,
            &mut best,
            mode,
            i,
            mvs,
            ranked[0],
            motion_mode,
            blend,
          );
          add_winner(
            rd,
            (mode, i, mvs, scratch.is_some().then(|| ranked.clone())),
          );
          if better {
            track(ts, cw, &mut block_search, mode, i, mvs, ranked[0], blend);
            refine =
              Some((mode, i, (motion_mode, mvs), ranked, blend, (mvs, rd)));
          }
        }
        continue;
      }
      let ranked: ArrayVec<[FilterMode; 2], 4> =
        if let Some(scratch) = &mut scratch {
          let ranked = rank_interp_filters(
            fi,
            ts,
            cw,
            bsize,
            tile_bo,
            mode,
            ref_frames_set[i],
            mvs,
            InterBlend::Average,
            scratch,
          );
          let (won, rd) = evaluate_modes(
            ts,
            cw,
            &mut best,
            mode,
            i,
            mvs,
            ranked[0],
            motion_mode,
          );
          add_winner(rd, (mode, i, mvs, Some(ranked.clone())));
          if let Some(won) = won {
            if won.0 == MotionMode::SIMPLE_TRANSLATION {
              track(
                ts,
                cw,
                &mut block_search,
                mode,
                i,
                won.1,
                ranked[0],
                InterBlend::Average,
              );
            }
            refine = Some((
              mode,
              i,
              won,
              ranked.clone(),
              InterBlend::Average,
              (mvs, rd),
            ));
          }
          ranked
        } else {
          let filters = [fi.default_filter; 2];
          let (won, rd) = evaluate_modes(
            ts,
            cw,
            &mut best,
            mode,
            i,
            mvs,
            filters,
            motion_mode,
          );
          add_winner(rd, (mode, i, mvs, None));
          if let Some(won) =
            won.filter(|w| w.0 == MotionMode::SIMPLE_TRANSLATION)
          {
            track(
              ts,
              cw,
              &mut block_search,
              mode,
              i,
              won.1,
              filters,
              InterBlend::Average,
            );
          }
          std::iter::once(filters).collect()
        };
      if interintra && translation && !mode.is_compound() {
        if let Some((blend, mvs)) = compound_search::search_interintra(
          fi,
          ts,
          cw,
          bsize,
          tile_bo,
          mode,
          ref_frames_set[i],
          mvs,
          ranked[0],
          me.as_ref(),
          ref_best_rd,
          block_search.as_ref().unwrap(),
        ) {
          let (better, rd) = evaluate(
            ts,
            cw,
            &mut best,
            mode,
            i,
            mvs,
            ranked[0],
            motion_mode,
            blend,
          );
          if better {
            track(ts, cw, &mut block_search, mode, i, mvs, ranked[0], blend);
            refine =
              Some((mode, i, (motion_mode, mvs), ranked, blend, (mvs, rd)));
          }
        }
      }
    }
    drop(add_winner);
    // libaom: evaluate_motion_mode_for_winner_candidates
    for (rd, mode, i, mvs, ranked) in winners {
      let filters = ranked.as_ref().map_or([fi.default_filter; 2], |r| r[0]);
      let (won, _) = evaluate_modes(
        ts,
        cw,
        &mut best,
        mode,
        i,
        mvs,
        filters,
        MotionMode::OBMC_CAUSAL,
      );
      if let (Some(won), Some(ranked)) = (won, ranked) {
        refine = Some((mode, i, won, ranked, InterBlend::Average, (mvs, rd)));
      }
    }
    drop(evaluate_modes);
    // libaom: warped motion has no interpolation filter to refine.
    if let Some((
      mode,
      i,
      (motion_mode, mvs),
      ranked,
      blend,
      (cand_mvs, cand_rd),
    )) = refine.filter(|r| r.2 .0 != MotionMode::WARPED_CAUSAL)
    {
      if motion_mode == MotionMode::OBMC_CAUSAL {
        // libaom: motion_mode_rd predicts OBMC with the filters that
        // interp_filter_search chose for the translation candidate.
        let filters = translation_filters(&ranked, cand_rd, |pair| {
          evaluate(
            ts,
            cw,
            &mut best,
            mode,
            i,
            cand_mvs,
            pair,
            MotionMode::SIMPLE_TRANSLATION,
            InterBlend::Average,
          )
          .1
        });
        if filters != ranked[0] {
          evaluate(
            ts,
            cw,
            &mut best,
            mode,
            i,
            mvs,
            filters,
            motion_mode,
            InterBlend::Average,
          );
        }
      } else {
        for &pair in &ranked[1..] {
          if evaluate(
            ts,
            cw,
            &mut best,
            mode,
            i,
            mvs,
            pair,
            motion_mode,
            blend,
          )
          .0 && motion_mode == MotionMode::SIMPLE_TRANSLATION
          {
            track(ts, cw, &mut block_search, mode, i, mvs, pair, blend);
          }
        }
      }
    }
  }

  search_skip_mode(fi, ts, cw, bsize, tile_bo, cw_checkpoint, &mut best);
  best
}

/// Reference frames, mode contexts and MV stacks of the inter candidates,
/// indexed by a candidate's reference set.
struct InterLists<'a> {
  ref_frames: &'a [[RefType; 2]],
  mode_contexts: &'a [usize],
  mv_stacks: &'a [ArrayVec<CandidateMV, 9>],
}

/// One motion mode of one inter candidate.
#[derive(Copy, Clone)]
struct Staged {
  mode: PredictionMode,
  i: usize,
  mvs: [MotionVector; 2],
  filters: [FilterMode; 2],
  motion_mode: MotionMode,
  blend: InterBlend,
  /// Index of the candidate's ranked filters.
  base: usize,
  /// Index of the translation entry the motion mode was derived from.
  parent: usize,
  /// Rate of the skipped block: the mode and skip-flag syntax.
  skip_rate: u32,
  /// Distortion of the skipped block, the prediction error.
  sse: u64,
  skip_rd: f64,
  /// `skip_rd` in libaom units, for the transform gate.
  skip_rdi: i64,
  est_rd: f64,
  /// The lowest RD known for the entry.
  rd: f64,
  /// Whether `rd` comes from the coded block rather than an estimate.
  searched: bool,
}

impl Staged {
  #[allow(clippy::too_many_arguments)]
  const fn new(
    mode: PredictionMode, i: usize, mvs: [MotionVector; 2],
    filters: [FilterMode; 2], motion_mode: MotionMode, blend: InterBlend,
    base: usize, parent: usize,
  ) -> Self {
    Self {
      mode,
      i,
      mvs,
      filters,
      motion_mode,
      blend,
      base,
      parent,
      skip_rate: 0,
      sse: 0,
      skip_rd: f64::MAX,
      skip_rdi: i64::MAX,
      est_rd: f64::MAX,
      rd: f64::MAX,
      searched: false,
    }
  }
}

/// The entries of a staged search and what it has learned so far.
struct StagedState {
  tried: Vec<Staged>,
  rankings: Vec<ArrayVec<[FilterMode; 2], 4>>,
  /// Entries whose coded search waits for the estimate ranking.
  queue: Vec<usize>,
  /// The entry that holds the best mode.
  owner: Option<usize>,
  /// The skip cost of the best mode, in libaom units.
  best_skip_rd: i64,
  best_est_rd: f64,
}

/// Transform search over the inter candidates, staged by estimated cost.
///
/// Each motion mode of each candidate is first tried skipped. Once the
/// tile's model for the block size is ready, the skipped error predicts the
/// coded cost and only the best candidates are transform searched; until
/// then every candidate is, and its result trains the model. Compound types,
/// inter-intra and the motion modes are searched in the same order as
/// without the transform search.
// libaom: handle_inter_mode, motion_mode_rd, tx_search_best_inter_candidates
#[allow(clippy::too_many_arguments)]
fn staged_inter_search<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cw_checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType,
  tx_choices: &mut TxChoices, best: &mut PartitionParameters,
  lists: &InterLists<'_>,
  candidates: impl Iterator<
    Item = (PredictionMode, usize, [MotionVector; 2], MotionMode),
  >,
  mut scratch: Option<&mut Plane<T>>, motion_modes: &mut MotionModeSearch<T>,
  block_search: &mut Option<compound_search::BlockSearch>,
) {
  let run = |ts: &mut TileStateMut<'_, T>,
             cw: &mut ContextWriter,
             best: &mut PartitionParameters,
             tx_choices: &mut TxChoices,
             c: &Staged,
             passes: Passes,
             skip_rate: Option<u32>| {
    luma_chroma_mode_rdo(
      c.mode,
      fi,
      bsize,
      tile_bo,
      ts,
      cw,
      rdo_type,
      cw_checkpoint,
      best,
      c.mvs,
      lists.ref_frames[c.i],
      c.filters,
      c.motion_mode,
      c.blend,
      &[c.mode],
      false,
      lists.mode_contexts[c.i],
      &lists.mv_stacks[c.i],
      AngleDelta::default(),
      tx_choices,
      passes,
      skip_rate,
    )
  };

  // libaom: txfm_rd_gate_level and inter_mode_txfm_breakout are off on
  // boosted frames; limit_inter_mode_cands applies to leaf frames.
  let boosted = fi.pyramid_level == 0;
  let gate_level = usize::from(!boosted);
  let leaf = !fi.intra_only && fi.pyramid_level != 0 && fi.show_frame;
  let qindex = crate::encoder::get_qidx(fi, ts, cw, tile_bo);
  let source_variance =
    compound_search::source_variance(fi, ts, tile_bo, bsize);
  let ready = ts.inter_mode_rd_models.ready(bsize);
  // libaom: motion_mode_rd and tx_search_best_inter_candidates,
  // check_txfm_eval with is_luma_only 0
  let txfm_gate = |best_skip_rd: i64, skip_rd: i64| {
    gate_level == 0
      || compound_search::check_txfm_eval(
        bsize,
        source_variance,
        qindex,
        best_skip_rd,
        skip_rd,
        gate_level,
        false,
      )
  };

  // libaom: inter_mode_data_push; the residual cost is the coded rate over
  // the skipped one.
  let push = |ts: &mut TileStateMut<'_, T>, c: &Staged, trial: &Trial| {
    if let Some((rate, dist, true)) = trial.coded {
      if compute_rd_cost(fi, rate, dist) < c.skip_rd {
        let sse = trial.skip.map_or(0, |(_, d)| d.0);
        let residue = rate.saturating_sub(c.skip_rate);
        ts.inter_mode_rd_models.push(bsize, sse, dist.0, residue);
      }
    }
  };

  // Tries entry `k` skipped, then estimates or searches its coded block.
  // Returns whether the entry became the best mode.
  let process = |ts: &mut TileStateMut<'_, T>,
                 cw: &mut ContextWriter,
                 best: &mut PartitionParameters,
                 tx_choices: &mut TxChoices,
                 s: &mut StagedState,
                 k: usize|
   -> bool {
    let previous = best.rd_cost;
    let mut trial =
      run(ts, cw, best, tx_choices, &s.tried[k], Passes::Skip, None);
    let Some((skip_rate, sse)) = trial.skip else {
      return false;
    };
    let mut better = best.rd_cost < previous;
    if better {
      s.owner = Some(k);
    }
    let c = &mut s.tried[k];
    c.skip_rate = skip_rate;
    c.sse = sse.0;
    c.skip_rd = compute_rd_cost(fi, skip_rate, sse);
    c.skip_rdi = compound_search::skip_rdcost(fi, skip_rate << 6, sse.0);
    c.rd = c.skip_rd;
    if trial.zero_distortion {
      c.searched = true;
      return better;
    }
    if ready {
      // libaom: motion_mode_rd, the estimate with do_tx_search = 0
      let (rate, dist) =
        ts.inter_mode_rd_models.estimate(bsize, sse.0, fi.sequence.bit_depth);
      let est_rd = compute_rd_cost(
        fi,
        skip_rate.saturating_add(rate),
        ScaledDistortion(dist),
      );
      if est_rd * 0.80 > s.best_est_rd {
        return better;
      }
      s.best_est_rd = s.best_est_rd.min(est_rd);
      c.est_rd = est_rd;
      c.rd = c.rd.min(est_rd);
      s.queue.push(k);
      return better;
    }
    // libaom: motion_mode_rd, the full search with do_tx_search = 1
    if !txfm_gate(s.best_skip_rd, c.skip_rdi) {
      return better;
    }
    let c = *c;
    let previous = best.rd_cost;
    trial.coded =
      run(ts, cw, best, tx_choices, &c, Passes::Coded, Some(skip_rate)).coded;
    push(ts, &c, &trial);
    if best.rd_cost < previous {
      s.owner = Some(k);
      better = true;
    }
    if s.owner == Some(k) {
      s.best_skip_rd = c.skip_rdi;
    }
    s.tried[k].rd = trial.rd(fi);
    s.tried[k].searched = true;
    better
  };

  // libaom: motion_mode_rd keeps ref_skip_rd for the best mode so far.
  let track = |ts: &mut TileStateMut<'_, T>,
               cw: &mut ContextWriter,
               block_search: &mut Option<compound_search::BlockSearch>,
               c: &Staged| {
    if let Some(st) = block_search.as_mut().filter(|st| st.tracks_best_mode())
    {
      let (rate, sse) = compound_search::inter_mode_skip_rd(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        c.mode,
        lists.ref_frames[c.i],
        lists.mode_contexts[c.i],
        &lists.mv_stacks[c.i],
        c.mvs,
        c.filters,
        c.blend,
      );
      st.set_best_mode(rate, sse);
    }
  };

  let tools = crate::compound::CompoundTools::of(&fi.sequence);
  let interintra =
    tools.interintra && crate::compound::interintra_allowed(bsize);
  // libaom: a warped block takes the frame's unswitchable filter.
  let warp_filters = [if fi.is_filter_switchable {
    FilterMode::REGULAR
  } else {
    fi.default_filter
  }; 2];
  // libaom: set_default_interp_filters
  let default_filters = warp_filters;
  let winners_cap = crate::motion_stats::motion_mode_winners(fi);
  // libaom: handle_winner_cand keeps the best translation candidates, by RD,
  // for evaluate_motion_mode_for_winner_candidates.
  let mut winners = ArrayVec::<(f64, usize), 10>::new();
  let mut add_winner = |rd: f64, k: usize| {
    let Some(cap) = winners_cap else { return };
    let at = winners.iter().position(|w| rd < w.0).unwrap_or(winners.len());
    if at < cap {
      if winners.len() == cap {
        winners.pop();
      }
      winners.insert(at, (rd, k));
    }
  };

  let mut s = StagedState {
    tried: Vec::new(),
    rankings: Vec::new(),
    queue: Vec::new(),
    owner: None,
    best_skip_rd: i64::MAX,
    best_est_rd: f64::MAX,
  };
  for (mode, i, mvs, motion_mode) in candidates {
    let refs = lists.ref_frames[i];
    let k = s.tried.len();
    let base = s.rankings.len();
    if motion_mode == MotionMode::WARPED_CAUSAL {
      // SAH: a warped candidate keeps the motion mode it was injected with.
      let mvs = motion_modes.staged_warp_mvs(
        fi,
        ts,
        cw,
        mode,
        refs,
        mvs,
        &lists.mv_stacks[i],
      );
      s.rankings.push(std::iter::once(warp_filters).collect());
      s.tried.push(Staged::new(
        mode,
        i,
        mvs,
        warp_filters,
        motion_mode,
        InterBlend::Average,
        base,
        k,
      ));
      process(ts, cw, best, tx_choices, &mut s, k);
      continue;
    }
    // libaom: compound types and inter-intra apply to translation only.
    debug_assert!(motion_mode == MotionMode::SIMPLE_TRANSLATION);
    let ref_best_rd = best.rd_cost;
    // The writer codes new motion vectors against the first stack entry.
    let me = (mode.has_newmv()
      && (mode.is_compound() && (tools.jnt || tools.masked) || interintra))
      .then(|| {
        let ref_mvs = lists.mv_stacks[i]
          .first()
          .map_or([MotionVector::default(); 2], |c| [c.this_mv, c.comp_mv]);
        compound_me::CompoundMe::new(fi, ts, cw, bsize, tile_bo, refs, ref_mvs)
      })
      .flatten();
    if mode.is_compound() && (tools.jnt || tools.masked) {
      // libaom: process_compound_inter_mode searches the compound type with
      // the default filters, then av1_interpolation_filter_search runs on it.
      let cand = compound_search::CompoundCandidate {
        mode,
        refs,
        mvs,
        filters: default_filters,
      };
      let header_rate = compound_search::header_rate(
        fi,
        cw,
        bsize,
        tile_bo,
        mode,
        refs,
        lists.mode_contexts[i],
        &lists.mv_stacks[i],
      );
      let st = block_search.as_mut().unwrap();
      let found = compound_search::search_compound_type(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        &cand,
        me.as_ref(),
        ref_best_rd,
        header_rate,
        st,
      );
      if mode == PredictionMode::NEW_NEWMV {
        st.set_cmp_mode(refs, found.blend);
      }
      if found.accept {
        let (blend, mvs) = (found.blend, found.mvs);
        let ranked = match scratch.as_deref_mut() {
          Some(scratch) => rank_interp_filters(
            fi, ts, cw, bsize, tile_bo, mode, refs, mvs, blend, scratch,
          ),
          None => std::iter::once([fi.default_filter; 2]).collect(),
        };
        let filters = ranked[0];
        s.rankings.push(ranked);
        s.tried.push(Staged::new(
          mode,
          i,
          mvs,
          filters,
          motion_mode,
          blend,
          base,
          k,
        ));
        if process(ts, cw, best, tx_choices, &mut s, k) {
          track(ts, cw, block_search, &s.tried[k]);
        }
        add_winner(s.tried[k].rd, k);
      }
      continue;
    }
    let ranked = match scratch.as_deref_mut() {
      Some(scratch) => rank_interp_filters(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        mode,
        refs,
        mvs,
        InterBlend::Average,
        scratch,
      ),
      None => std::iter::once([fi.default_filter; 2]).collect(),
    };
    let filters = ranked[0];
    s.rankings.push(ranked);
    s.tried.push(Staged::new(
      mode,
      i,
      mvs,
      filters,
      motion_mode,
      InterBlend::Average,
      base,
      k,
    ));
    let mut translation_won = process(ts, cw, best, tx_choices, &mut s, k);
    // libaom: motion_mode_rd evaluates each allowed motion mode of a
    // candidate with the candidate's interpolation filters.
    if winners_cap.is_none() {
      if let Some(mvs) =
        motion_modes.obmc_mvs(fi, ts, cw, mode, refs, mvs, &lists.mv_stacks[i])
      {
        let j = s.tried.len();
        s.tried.push(Staged::new(
          mode,
          i,
          mvs,
          filters,
          MotionMode::OBMC_CAUSAL,
          InterBlend::Average,
          base,
          k,
        ));
        if process(ts, cw, best, tx_choices, &mut s, j) {
          translation_won = false;
        }
      }
    }
    add_winner(s.tried[k].rd, k);
    if translation_won {
      track(ts, cw, block_search, &s.tried[k]);
    }
    if interintra && !mode.is_compound() {
      if let Some((blend, mvs)) = compound_search::search_interintra(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        mode,
        refs,
        mvs,
        filters,
        me.as_ref(),
        ref_best_rd,
        block_search.as_ref().unwrap(),
      ) {
        let j = s.tried.len();
        s.tried.push(Staged::new(
          mode,
          i,
          mvs,
          filters,
          motion_mode,
          blend,
          base,
          j,
        ));
        if process(ts, cw, best, tx_choices, &mut s, j) {
          track(ts, cw, block_search, &s.tried[j]);
        }
      }
    }
  }
  drop(add_winner);
  // libaom: evaluate_motion_mode_for_winner_candidates
  for (_, k) in winners {
    let p = s.tried[k];
    if let Some(mvs) = motion_modes.obmc_mvs(
      fi,
      ts,
      cw,
      p.mode,
      lists.ref_frames[p.i],
      p.mvs,
      &lists.mv_stacks[p.i],
    ) {
      let j = s.tried.len();
      s.tried.push(Staged::new(
        p.mode,
        p.i,
        mvs,
        p.filters,
        MotionMode::OBMC_CAUSAL,
        InterBlend::Average,
        p.base,
        k,
      ));
      process(ts, cw, best, tx_choices, &mut s, j);
    }
  }

  if ready {
    let StagedState { tried, queue, owner, best_skip_rd, .. } = &mut s;
    // libaom: tx_search_best_inter_candidates
    queue.sort_by(|&a, &b| tried[a].est_rd.total_cmp(&tried[b].est_rd));
    let top_est_rd = queue.first().map_or(f64::MAX, |&k| tried[k].est_rd);
    let max_allowed = if leaf { 9 } else { usize::MAX };
    let mut count = queue.len();
    let mut searched = 0;
    let mut newmv_searched = false;
    let mut j = 0;
    while j < count {
      let k = queue[j];
      let c = tried[k];
      j += 1;
      if c.est_rd * 0.80 > top_est_rd {
        break;
      }
      if !txfm_gate(*best_skip_rd, c.skip_rdi) {
        continue;
      }
      searched += 1;
      newmv_searched |= c.mode.has_newmv();
      let previous = best.rd_cost;
      let coded =
        run(ts, cw, best, tx_choices, &c, Passes::Coded, Some(c.skip_rate))
          .coded;
      let trial = Trial {
        skip: Some((c.skip_rate, ScaledDistortion(c.sse))),
        coded,
        ..Trial::default()
      };
      push(ts, &c, &trial);
      tried[k].rd = trial.rd(fi);
      tried[k].searched = true;
      if best.rd_cost < previous {
        *owner = Some(k);
      }
      if *owner == Some(k) {
        *best_skip_rd = c.skip_rdi;
        // libaom: inter_mode_txfm_breakout
        if !boosted && j == 1 {
          if best.skip != BlockSkip::None || !best.has_coeff {
            const CAP: [usize; 5] = [2, 3, 5, 7, 9];
            count = count.min(CAP[(5 * usize::from(qindex)) >> 8]);
          } else if best.ref_frames[1] != NONE_FRAME {
            const CAP: [usize; 4] = [10, 7, 5, 4];
            count = count.min(CAP[(4 * usize::from(qindex)) >> 8]);
          }
        }
      }
      // libaom: limit_inter_mode_cands
      if searched > max_allowed && newmv_searched {
        break;
      }
    }
  }

  // libaom: warped motion has no interpolation filter to refine.
  let Some(k) = s.owner else { return };
  let c = s.tried[k];
  let ranked = &s.rankings[c.base];
  match c.motion_mode {
    MotionMode::WARPED_CAUSAL => {}
    MotionMode::OBMC_CAUSAL => {
      // libaom: motion_mode_rd predicts OBMC with the filters that
      // interp_filter_search chose for the translation candidate.
      let p = s.tried[c.parent];
      let first_rd = if p.searched {
        p.rd
      } else {
        run(ts, cw, best, tx_choices, &p, Passes::Both, None).rd(fi)
      };
      let filters = translation_filters(ranked, first_rd, |filters| {
        let p = Staged { filters, ..p };
        run(ts, cw, best, tx_choices, &p, Passes::Both, None).rd(fi)
      });
      if filters != ranked[0] {
        let c = Staged { filters, ..c };
        run(ts, cw, best, tx_choices, &c, Passes::Both, None);
      }
    }
    _ => {
      for &filters in &ranked[1..] {
        let c = Staged { filters, ..c };
        run(ts, cw, best, tx_choices, &c, Passes::Both, None);
      }
    }
  }
}

/// The filters of a translation candidate, from its filter pairs ranked best
/// first and the RD of the first: each later pair is tried by full RD and the
/// lowest RD keeps its pair, the first on a tie.
///
/// libaom: interp_filter_search (the filters motion_mode_rd keeps for OBMC)
fn translation_filters(
  ranked: &[[FilterMode; 2]], first_rd: f64,
  mut rd_of: impl FnMut([FilterMode; 2]) -> f64,
) -> [FilterMode; 2] {
  let mut best = (ranked[0], first_rd);
  for &pair in &ranked[1..] {
    let rd = rd_of(pair);
    if rd < best.1 {
      best = (pair, rd);
    }
  }
  best.0
}

// SAH: svt_aom_set_me_hme_ref_prune_ctrls (prune_ref_if_me_sad_dev_bigger_than_th,
//  level 5 above the base layer; level 1 on the base layer leaves it off)
const ME_PRUNE_REF_TH: u64 = 60;
// SAH: svt_aom_sig_deriv_me (prune_me_candidates_th)
const PRUNE_ME_CANDIDATES_TH: u64 = 65;

/// Sum of the finest tile-search distortions over the 64x64 block that holds
///  `tile_bo`, for one reference.
// SAH: me_prune_ref (the block's distortion is the sum of its sub-block
//  search distortions; the tile search here stops at 16x16)
fn sb_me_distortion<T: Pixel>(
  ts: &TileStateMut<'_, T>, ref_frame: RefType, tile_bo: TileBlockOffset,
) -> u64 {
  // 16x16 blocks, in units of 4x4.
  const STEP: usize = 4;
  let x0 = tile_bo.0.x & !(MIB_SIZE - 1);
  let y0 = tile_bo.0.y & !(MIB_SIZE - 1);
  let stats = &ts.me_stats[ref_frame.to_index()];
  let mut sum = 0;
  for y in (y0..(y0 + MIB_SIZE).min(ts.mi_height)).step_by(STEP) {
    let h = (ts.height - y * MI_SIZE).min(STEP * MI_SIZE);
    for x in (x0..(x0 + MIB_SIZE).min(ts.mi_width)).step_by(STEP) {
      let w = (ts.width - x * MI_SIZE).min(STEP * MI_SIZE);
      // The stored distortion is normalized to a 128x128 block.
      sum += (u64::from(stats[y][x].normalized_sad) * (w * h) as u64)
        >> (2 * MAX_SB_SIZE_LOG2);
    }
  }
  sum
}

/// Which single references, by index into `ref_frames_set`, keep candidates
///  built from their own motion search in a deep group.
// SAH: me_prune_ref, construct_me_candidate_array
fn deep_me_kept_refs<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, tile_bo: TileBlockOffset,
  ref_frames_set: &[[RefType; 2]], fwdrefs: &[usize], bwdrefs: &[usize],
  me_sads: &[u32],
) -> [bool; INTER_REFS_PER_FRAME] {
  let n = me_sads.len();
  // The 64x64 pruning applies above the base layer only.
  let sb = (fi.pyramid_level > 0).then(|| {
    ref_frames_set[..n]
      .iter()
      .map(|r| sb_me_distortion(ts, r[0], tile_bo))
      .collect::<ArrayVec<u64, INTER_REFS_PER_FRAME>>()
  });
  me_kept_refs(sb.as_deref(), fwdrefs, bwdrefs, me_sads)
}

/// `sb`: per reference, the 64x64 block's search distortion, when the
///  64x64 pruning applies; `me_sads`: per reference, this block's.
fn me_kept_refs(
  sb: Option<&[u64]>, fwdrefs: &[usize], bwdrefs: &[usize], me_sads: &[u32],
) -> [bool; INTER_REFS_PER_FRAME] {
  let mut kept = [true; INTER_REFS_PER_FRAME];
  let n = me_sads.len();
  if let Some(sb) = sb {
    // SAH: me_prune_ref
    // The nearest reference of each list is always kept.
    let best = sb.iter().copied().min().unwrap_or(0);
    for list in [fwdrefs, bwdrefs] {
      for &i in list.iter().skip(1) {
        if (sb[i] - best) * 100 > ME_PRUNE_REF_TH * best {
          kept[i] = false;
        }
      }
    }
  }
  // SAH: construct_me_candidate_array (prune_me_candidates_th)
  let best = (0..n).filter(|&i| kept[i]).map(|i| u64::from(me_sads[i])).min();
  if let Some(best) = best {
    for i in 0..n {
      if kept[i]
        && (u64::from(me_sads[i]) - best) * 100 > PRUNE_ME_CANDIDATES_TH * best
      {
        kept[i] = false;
      }
    }
  }
  kept
}

// libaom: rd_pick_skip_mode compares the eligible pair with the current mode.
fn search_skip_mode<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, bo: TileBlockOffset,
  checkpoint: &ContextWriterCheckpoint, best: &mut PartitionParameters,
) {
  let Some(refs) = fi.skip_mode_refs else {
    return;
  };
  if !ts
    .segmentation
    .permits_skip_mode(cw.bc.blocks[bo].segmentation_idx, bsize)
  {
    return;
  }
  // SAH: inject_mvp_candidates_ii excludes lossless segments from skip-mode search.
  if crate::encoder::get_qidx(fi, ts, cw, bo) == 0
    && fi.dc_delta_q == [0; 3]
    && fi.ac_delta_q == [0; 3]
  {
    return;
  }
  let mut stack = ArrayVec::new();
  let context = cw.find_mvrefs(bo, refs, &mut stack, bsize, fi, true);
  let mvs = [stack[0].this_mv, stack[0].comp_mv];
  let mode = PredictionMode::NEAREST_NEARESTMV;
  let skip = BlockSkip::Mode;
  // AV1: skip mode uses the regular filter unless the frame fixes another.
  let filters = [if fi.is_filter_switchable {
    FilterMode::REGULAR
  } else {
    fi.default_filter
  }; 2];
  let (tx_size, tx_type) = rdo_tx_size_type(
    fi,
    ts,
    cw,
    bsize,
    bo,
    mode,
    None,
    PaletteInfo::default(),
    refs,
    mvs,
    filters,
    InterBlend::Average,
    skip,
  );
  let mut w = WriterCounter::new();
  let start = w.tell_frac();
  if bsize.is_sqr() {
    cw.write_partition(&mut w, bo, PartitionType::PARTITION_NONE, bsize);
  }
  encode_block_pre_cdef(&fi.sequence, ts, cw, &mut w, bsize, bo, skip);
  encode_block_post_cdef(
    fi,
    ts,
    cw,
    &mut w,
    mode,
    mode,
    AngleDelta::default(),
    None,
    PaletteInfo::default(),
    refs,
    mvs,
    filters,
    MotionMode::SIMPLE_TRANSLATION,
    InterBlend::Average,
    bsize,
    bo,
    skip,
    CFLParams::default(),
    tx_size,
    tx_type,
    context,
    &stack,
    RDOType::PixelDistRealRate,
    true,
    None,
  );
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let chroma = has_chroma(bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);
  let distortion =
    compute_distortion(fi, ts, bsize, chroma, bo, false, tx_size);
  let rd = compute_rd_cost(fi, w.tell_frac() - start, distortion);
  // SAH: svt_aom_full_cost selects skip mode on an equal cost.
  if rd <= best.rd_cost {
    *best = PartitionParameters {
      bo,
      bsize,
      rd_cost: rd,
      pred_mode_luma: mode,
      pred_mode_chroma: mode,
      ref_frames: refs,
      mvs,
      interp_filters: filters,
      skip,
      has_coeff: false,
      tx_size,
      tx_type,
      sidx: cw.bc.blocks[bo].segmentation_idx,
      ..Default::default()
    };
  }
  cw.rollback(checkpoint);
}

/// Whether an intra mode's estimated cost rules out its transform search.
/// The estimate is the SATD of the prediction error; `top` keeps the four
/// lowest estimates so far.
// libaom: prune_intra_y_mode, top_intra_model_count_allowed = 4
fn prune_intra_y_mode(
  model_rd: u32, best: &mut u32, top: &mut [u32; 4],
) -> bool {
  if let Some(i) = top.iter().position(|&t| model_rd < t) {
    top.copy_within(i..3, i + 1);
    top[i] = model_rd;
  }
  if model_rd > top[3] {
    return true;
  }
  if *best != u32::MAX && model_rd > *best + (*best >> 1) {
    return true;
  }
  *best = (*best).min(model_rd);
  false
}

#[cfg(test)]
mod intra_prune_test {
  use super::prune_intra_y_mode;

  #[test]
  fn prune_intra_y_mode_keeps_top_four() {
    let mut best = u32::MAX;
    let mut top = [u32::MAX; 4];
    // Within 1.5 times the best, the first four always pass.
    for rd in [100, 120, 140, 145] {
      assert!(!prune_intra_y_mode(rd, &mut best, &mut top));
    }
    assert_eq!(top, [100, 120, 140, 145]);
    // Worse than the fourth best.
    assert!(prune_intra_y_mode(146, &mut best, &mut top));
    // Among the four best.
    assert!(!prune_intra_y_mode(110, &mut best, &mut top));
    assert_eq!(top, [100, 110, 120, 140]);
    // More than 1.5 times the best.
    let mut best = 100;
    let mut top = [100, u32::MAX, u32::MAX, u32::MAX];
    assert!(prune_intra_y_mode(151, &mut best, &mut top));
    assert!(!prune_intra_y_mode(150, &mut best, &mut top));
  }
}

#[cfg(test)]
mod psy_rd_test {
  use super::*;
  use crate::encoder::{FrameState, Sequence};
  use std::sync::Arc;

  #[test]
  fn psy_rd_adds_the_luma_term_once() {
    let (w, h) = (64, 64);
    let invariants = |psy_rd: bool| {
      let config = EncoderConfig {
        width: w,
        height: h,
        chroma_sampling: ChromaSampling::Cs400,
        psy_rd,
        ..EncoderConfig::with_speed_preset(2)
      };
      let seq = Arc::new(Sequence::new(&config));
      FrameInvariants::<u8>::new_key_frame(
        Arc::new(config),
        seq,
        0,
        Box::new([]),
      )
    };
    let (fi, fi_psy) = (invariants(false), invariants(true));

    // A textured source against a flat reconstruction has an energy gap.
    let mut input = Frame::<u8>::new(w, h, ChromaSampling::Cs400);
    let stride = input.planes[0].cfg.stride;
    for y in 0..h {
      for x in 0..w {
        input.planes[0].data_origin_mut()[y * stride + x] =
          (100 + ((x * 7 + y * 13) % 41)) as u8;
      }
    }
    let mut fs = FrameState::new_with_frame(&fi_psy, Arc::new(input));
    let (bsize, tx_size) = (BlockSize::BLOCK_16X16, TxSize::TX_16X16);
    let tile_bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    let (plain, with_psy, psy) = fs.apply_tile_state_mut(|ts| {
      (
        compute_distortion(&fi, ts, bsize, false, tile_bo, true, tx_size).0,
        compute_distortion(&fi_psy, ts, bsize, false, tile_bo, true, tx_size)
          .0,
        psy_luma_distortion(&fi_psy, ts, bsize, tile_bo, tx_size).0,
      )
    });
    assert!(psy > 0);
    assert_eq!(with_psy, plain + psy);
  }
}

#[cfg(test)]
mod intra_tx_cache_test {
  use super::*;
  use crate::encoder::{FrameState, Sequence};
  use std::sync::Arc;

  #[test]
  fn filter_intra_does_not_reuse_the_dc_search() {
    let (w, h) = (64, 64);
    let config = EncoderConfig {
      width: w,
      height: h,
      chroma_sampling: ChromaSampling::Cs400,
      ..EncoderConfig::with_speed_preset(2)
    };
    let seq = Arc::new(Sequence::new(&config));
    let fi = FrameInvariants::<u8>::new_key_frame(
      Arc::new(config),
      seq,
      0,
      Box::new([]),
    );
    let mut input = Frame::<u8>::new(w, h, ChromaSampling::Cs400);
    let stride = input.planes[0].cfg.stride;
    for y in 0..h {
      for x in 0..w {
        input.planes[0].data_origin_mut()[y * stride + x] =
          (100 + ((x * 7 + y * 13) % 41)) as u8;
      }
    }
    let mut fs = FrameState::new_with_frame(&fi, Arc::new(input));
    let mut frame_blocks = FrameBlocks::new(fi.w_in_b, fi.h_in_b);
    let mut blocks = frame_blocks.as_tile_blocks_mut();
    let mut fc = CDFContext::new(fi.base_q_idx);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    cw.bc.partition_already_coded = true;

    let (bsize, tx_size) = (BlockSize::BLOCK_8X8, TxSize::TX_8X8);
    let tile_bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    let tx_set = get_tx_set(tx_size, false, fi.use_reduced_tx_set);
    let len = fs.apply_tile_state_mut(|ts| {
      for filter_intra in [None, Some(FilterIntraMode::FILTER_PAETH_PRED)] {
        rdo_tx_type_decision(
          &fi,
          ts,
          &mut cw,
          &mut None,
          PredictionMode::DC_PRED,
          filter_intra,
          crate::palette::PaletteInfo::default(),
          [INTRA_FRAME, NONE_FRAME],
          [MotionVector::default(); 2],
          [fi.default_filter; 2],
          bsize,
          tile_bo,
          tx_size,
          tx_set,
          RAV1E_TX_TYPES,
          f64::MAX,
        );
      }
      ts.intra_tx_results.len()
    });
    // The filtered prediction differs from DC_PRED, so it is searched anew.
    assert_eq!(len, 2);
  }
}

#[cfg(test)]
mod block_lambda_test {
  use super::compound_me::block_rdmult;
  use super::*;
  use crate::encoder::{FrameState, Sequence};
  use std::sync::Arc;

  fn frame(sah_tune: bool, variance_boost: bool) -> FrameInvariants<u8> {
    let config = EncoderConfig {
      width: 192,
      height: 64,
      chroma_sampling: ChromaSampling::Cs400,
      sah_tune,
      variance_boost,
      ..EncoderConfig::with_speed_preset(2)
    };
    let seq = Arc::new(Sequence::new(&config));
    let mut fi =
      FrameInvariants::new_key_frame(Arc::new(config), seq, 0, Box::new([]));
    // RDCOST's rate multiplier at this lambda is 2.0 * 2048 = 4096.
    fi.lambda = 2.0;
    fi.coded_frame_data.as_mut().unwrap().sb_lambda_factors =
      Box::new([128, 150, 100]);
    fi
  }

  /// The rate multipliers of the three 64x64 blocks of `fi`.
  fn rdmults(fi: &FrameInvariants<u8>) -> [u64; 3] {
    let mut fs = FrameState::new(fi);
    fs.apply_tile_state_mut(|ts| {
      [0, 16, 32].map(|x| {
        let bo = TileBlockOffset(BlockOffset { x, y: 0 });
        block_rdmult(fi, ts, bo, BlockSize::BLOCK_64X64)
      })
    })
  }

  #[test]
  fn compound_searches_take_the_block_lambda() {
    // SAH: update_lambda scales full_lambda_md by factor / 128:
    // 4096 * 150 >> 7 = 4800 and 4096 * 100 >> 7 = 3200. The distortion
    // scales 13981 and 20972 give 2.0 * 16384 / 13981 * 2048 = 4800.005 and
    // 2.0 * 16384 / 20972 * 2048 = 3199.93, which round to the same.
    assert_eq!(rdmults(&frame(true, false)), [4096, 4800, 3200]);
    // With variance boost and no superblock quantizers the block scale is
    // neutral, and the motion search factor still applies.
    assert_eq!(rdmults(&frame(true, true)), [4096, 4800, 3200]);
    // Without sah_tune the factor does not apply: the frame lambda.
    assert_eq!(rdmults(&frame(false, false)), [4096; 3]);
    assert_eq!(rdmults(&frame(false, true)), [4096; 3]);
    // A frame that signals delta-q keys lambda to its superblock quantizers.
    let mut fi = frame(true, false);
    fi.delta_q_present = true;
    assert_eq!(rdmults(&fi), [4096; 3]);
  }

  #[test]
  fn block_lambda_is_the_frame_lambda_without_the_options() {
    let fi = frame(false, false);
    let bo = |x| PlaneBlockOffset(BlockOffset { x, y: 0 });
    for x in [0, 16, 32] {
      assert_eq!(block_lambda(&fi, bo(x), BlockSize::BLOCK_64X64), fi.lambda);
    }
  }

  /// The mode decision search's SAD lambda of the three 64x64 blocks of
  /// `fi`, as the NEWMV search takes it.
  fn md_sad_lambdas(fi: &FrameInvariants<u8>) -> [u32; 3] {
    [0, 16, 32].map(|x| {
      let bo = PlaneBlockOffset(BlockOffset { x, y: 0 });
      (md_me_lambda(fi, bo, BlockSize::BLOCK_64X64) * 256.0 * 0.5) as u32
    })
  }

  #[test]
  fn md_motion_search_takes_the_block_lambda() {
    // SAH: update_lambda scales fast_lambda_md by factor / 128 as it does
    // full_lambda_md. At a motion search lambda of 4.0 the frame's SAD
    // lambda is 4.0 * 256 * 0.5 = 512; the distortion scales 13981 and 20972
    // give 512 * 16384 / 13981 = 600.0005 and 512 * 16384 / 20972 = 399.99,
    // truncated to 600 and 399 (SAH: 512 * 150 >> 7 = 600, 512 * 100 >> 7 =
    // 400). Picture qp 0 has no lambda weight.
    let mut fi = frame(true, false);
    fi.me_lambda = 4.0;
    fi.base_q_idx = 0;
    assert_eq!(md_sad_lambdas(&fi), [512, 600, 399]);
    // Without sah_tune the factor does not apply: the frame's lambda.
    let mut fi = frame(false, false);
    fi.me_lambda = 4.0;
    assert_eq!(md_sad_lambdas(&fi), [512; 3]);
    let bo = |x| PlaneBlockOffset(BlockOffset { x, y: 0 });
    for x in [0, 16, 32] {
      assert_eq!(md_me_lambda(&fi, bo(x), BlockSize::BLOCK_64X64), 4.0);
    }
  }

  #[test]
  fn md_motion_search_takes_the_frame_factors() {
    // SAH: av1_lambda_assign_md weighs fast_lambda_md by 138 / 128 on
    // frames that reference intra lambdas and by the lambda weight, 150 / 128
    // at picture qp 25: 512 * 20700 / 16384 = 646.875, truncated to 646
    // (SAH: (512 * 138 >> 7) * 150 >> 7 = 646). The block factors then give
    // 646.875 * 16384 / 13981 = 758.06 and 646.875 * 16384 / 20972 = 505.36
    // (SAH truncates first: 646 * 150 >> 7 = 757, 646 * 100 >> 7 = 504).
    let with_frame_factors = |sah_tune| {
      let mut fi = frame(sah_tune, false);
      fi.me_lambda = 4.0;
      fi.base_q_idx = 100;
      fi.coded_frame_data.as_mut().unwrap().ref_intra_lambda = true;
      fi
    };
    assert_eq!(md_sad_lambdas(&with_frame_factors(true)), [646, 758, 505]);
    // Without sah_tune neither the frame nor the block factors apply.
    assert_eq!(md_sad_lambdas(&with_frame_factors(false)), [512; 3]);
    // Tuned block lambdas start from the picture lambda, without the frame
    // factors.
    let mut fi = with_frame_factors(true);
    fi.sb_quantizers = Some(Arc::new(crate::variance_boost::SbQuantizers {
      block_scale: Some(Vec::new()),
      ..Default::default()
    }));
    assert_eq!(crate::encoder::md_me_lambda_factor(&fi), 1.0);
  }
}

#[profiling::function]
fn intra_frame_rdo_mode_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  cw_checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType,
  mut best: PartitionParameters, is_chroma_block: bool,
  tx_choices: &mut TxChoices,
) -> PartitionParameters {
  let mut modes = ArrayVec::<_, INTRA_MODES>::new();

  // Reduce number of prediction modes at higher speed levels
  let num_modes_rdo = if (fi.frame_type == FrameType::KEY
    && fi.config.speed_settings.prediction.prediction_modes
      >= PredictionModesSetting::ComplexKeyframes)
    || (fi.frame_type.has_inter()
      && fi.config.speed_settings.prediction.prediction_modes
        >= PredictionModesSetting::ComplexAll)
  {
    7
  } else {
    3
  };

  let intra_mode_set = RAV1E_INTRA_MODES;

  // Find mode with lowest rate cost
  {
    use crate::ec::cdf_to_pdf;

    let probs_all = cdf_to_pdf(if fi.frame_type.has_inter() {
      cw.get_cdf_intra_mode(bsize)
    } else {
      cw.get_cdf_intra_mode_kf(tile_bo)
    });

    modes.try_extend_from_slice(intra_mode_set).unwrap();
    modes.sort_by_key(|&a| !probs_all[a as usize]);
  }

  // If tx partition (i.e. fi.tx_mode_select) is enabled, the below intra prediction screening
  // may be improved by emulating prediction for each tx block.
  let satds = {
    let satds = {
      // FIXME: If tx partition is used, this whole sads block should be fixed
      let tx_size = bsize.tx_size();
      let mut edge_buf = Aligned::uninit_array();
      let edge_buf = {
        let rec = &ts.rec.planes[0].as_const();
        let po = tile_bo.plane_offset(rec.plane_cfg);
        // FIXME: If tx partition is used, get_intra_edges() should be called for each tx block
        get_intra_edges(
          &mut edge_buf,
          rec,
          tile_bo,
          0,
          0,
          bsize,
          po,
          tx_size,
          fi.sequence.bit_depth,
          None,
          fi.sequence.enable_intra_edge_filter,
          IntraParam::None,
        )
      };

      let ief_params = if fi.sequence.enable_intra_edge_filter {
        let above_block_info = ts.above_block_info(tile_bo, 0, 0);
        let left_block_info = ts.left_block_info(tile_bo, 0, 0);
        Some(IntraEdgeFilterParameters::new(
          0,
          above_block_info,
          left_block_info,
        ))
      } else {
        None
      };

      let mut satds_all = [0; INTRA_MODES];
      // The transform search prunes every candidate by its estimate.
      let first = if fi.config.tx_search { 0 } else { num_modes_rdo / 2 };
      for &luma_mode in modes.iter().skip(first) {
        let tile_rect = ts.tile_rect();
        let rec = &mut ts.rec.planes[0];
        let mut rec_region =
          rec.subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
        // FIXME: If tx partition is used, luma_mode.predict_intra() should be called for each tx block
        luma_mode.predict_intra(
          tile_rect,
          &mut rec_region,
          tx_size,
          fi.sequence.bit_depth,
          &[0i16; 2],
          IntraParam::None,
          if luma_mode.is_directional() { ief_params } else { None },
          &edge_buf,
          fi.cpu_feature_level,
        );

        let plane_org = ts.input_tile.planes[0]
          .subregion(Area::BlockStartingAt { bo: tile_bo.0 });
        let plane_ref = rec_region.as_const();

        satds_all[luma_mode as usize] = get_satd(
          &plane_org,
          &plane_ref,
          tx_size.width(),
          tx_size.height(),
          fi.sequence.bit_depth,
          fi.cpu_feature_level,
        );
      }
      satds_all
    };

    modes[num_modes_rdo / 2..].sort_by_key(|&a| satds[a as usize]);
    satds
  };

  debug_assert!(num_modes_rdo >= 1);

  // SAH: generate_md_stage_0_cand gates filter candidates by intra eligibility and size.
  let search_filters =
    fi.sequence.enable_filter_intra && FilterIntraMode::allowed(bsize);
  let mut chroma_for_luma = [None; INTRA_MODES];
  let mut top_model_rd = [u32::MAX; 4];
  let mut best_model_rd = u32::MAX;
  modes.iter().take(num_modes_rdo).for_each(|&luma_mode| {
    if fi.config.tx_search
      && prune_intra_y_mode(
        satds[luma_mode as usize],
        &mut best_model_rd,
        &mut top_model_rd,
      )
    {
      return;
    }
    let mvs = [MotionVector::default(); 2];
    let ref_frames = [INTRA_FRAME, NONE_FRAME];
    let mut mode_set_chroma = ArrayVec::<_, 2>::new();
    mode_set_chroma.push(luma_mode);
    if is_chroma_block && luma_mode != PredictionMode::DC_PRED {
      mode_set_chroma.push(PredictionMode::DC_PRED);
    }
    let trial = luma_chroma_mode_rdo(
      luma_mode,
      fi,
      bsize,
      tile_bo,
      ts,
      cw,
      rdo_type,
      cw_checkpoint,
      &mut best,
      mvs,
      ref_frames,
      [fi.default_filter; 2],
      MotionMode::SIMPLE_TRANSLATION,
      InterBlend::Average,
      &mode_set_chroma,
      true,
      0,
      &ArrayVec::<CandidateMV, 9>::new(),
      AngleDelta::default(),
      tx_choices,
      Passes::Both,
      None,
    );
    // SAH: search_best_independent_uv_mode records the UV winner for each luma mode.
    chroma_for_luma[luma_mode as usize] =
      trial.coded.map(|_| trial.coded_chroma);
  });

  if fi.config.speed_settings.prediction.fine_directional_intra
    && bsize >= BlockSize::BLOCK_8X8
  {
    // Find the best angle delta for the current best prediction mode
    let luma_deltas = best.pred_mode_luma.angle_delta_count();
    let chroma_deltas = best.pred_mode_chroma.angle_delta_count();

    let mvs = [MotionVector::default(); 2];
    let ref_frames = [INTRA_FRAME, NONE_FRAME];
    let mode_set_chroma = [best.pred_mode_chroma];
    let mv_stack = ArrayVec::<_, 9>::new();
    let mut best_angle_delta = best.angle_delta;
    let mut angle_delta_rdo = |y, uv| -> AngleDelta {
      if best.angle_delta.y != y || best.angle_delta.uv != uv {
        luma_chroma_mode_rdo(
          best.pred_mode_luma,
          fi,
          bsize,
          tile_bo,
          ts,
          cw,
          rdo_type,
          cw_checkpoint,
          &mut best,
          mvs,
          ref_frames,
          [fi.default_filter; 2],
          MotionMode::SIMPLE_TRANSLATION,
          InterBlend::Average,
          &mode_set_chroma,
          true,
          0,
          &mv_stack,
          AngleDelta { y, uv },
          tx_choices,
          Passes::Both,
          None,
        );
      }
      best.angle_delta
    };

    for i in 0..luma_deltas {
      let angle_delta_y =
        if luma_deltas == 1 { 0 } else { i - MAX_ANGLE_DELTA as i8 };
      best_angle_delta = angle_delta_rdo(angle_delta_y, best_angle_delta.uv);
    }
    for j in 0..chroma_deltas {
      let angle_delta_uv =
        if chroma_deltas == 1 { 0 } else { j - MAX_ANGLE_DELTA as i8 };
      best_angle_delta = angle_delta_rdo(best_angle_delta.y, angle_delta_uv);
    }
  }

  // libaom: av1_rd_pick_intra_sby_mode searches the palette after the regular
  // modes; av1_search_palette_mode only when the best mode is intra.
  if fi.config.palette
    && allow_palette(fi.allow_screen_content_tools > 0, bsize)
    && best.pred_mode_luma.is_intra()
  {
    search_palette_luma(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      cw_checkpoint,
      rdo_type,
      &chroma_for_luma,
      is_chroma_block,
      &mut best,
    );
  }

  // libaom: av1_rd_pick_intra_sby_mode decides the regular modes and their
  // angle deltas before rd_pick_filter_intra_sby.
  if search_filters {
    search_filter_luma_and_chroma(
      fi,
      ts,
      cw,
      bsize,
      tile_bo,
      cw_checkpoint,
      rdo_type,
      &chroma_for_luma,
      is_chroma_block,
      &mut best,
    );
  }

  best
}

fn search_filter_luma_and_chroma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, bo: TileBlockOffset,
  checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType,
  chroma_for_luma: &[Option<PredictionMode>; INTRA_MODES], chroma: bool,
  best: &mut PartitionParameters,
) {
  let mvs = [MotionVector::default(); 2];
  let refs = [INTRA_FRAME, NONE_FRAME];
  let stack = ArrayVec::new();
  let real_rate = rdo_type.real_rate();
  // Estimated rates are not comparable with the exact ones the filters use,
  // so then the incumbent is remeasured after the search.
  let estimated = rdo_type == RDOType::TxDistEstRate;
  let mut filtered = PartitionParameters {
    rd_cost: if estimated { f64::MAX } else { best.rd_cost },
    ..PartitionParameters::default()
  };
  let mut tx_choices = TxChoices::default();
  // SAH: inject_filter_intra_candidates, filter_intra_ctrls. The most thorough
  // level gives each of the five modes a full RD evaluation with exact rates.
  for filter in FilterIntraMode::ALL {
    // SAH: inject_filter_intra_candidates pairs each filter with its mapped UV winner or predictor.
    let mapped = filter.chroma_direction();
    let uv = chroma_for_luma[mapped as usize].unwrap_or(mapped);
    // libaom: rd_pick_intra_sbuv_mode keeps the refined UV angle of that mode.
    let uv_delta =
      if uv == best.pred_mode_chroma { best.angle_delta.uv } else { 0 };
    luma_chroma_mode_rdo(
      LumaCandidate::Filter(filter),
      fi,
      bsize,
      bo,
      ts,
      cw,
      real_rate,
      checkpoint,
      &mut filtered,
      mvs,
      refs,
      [fi.default_filter; 2],
      MotionMode::SIMPLE_TRANSLATION,
      InterBlend::Average,
      &[uv],
      true,
      0,
      &stack,
      AngleDelta { y: 0, uv: uv_delta },
      &mut tx_choices,
      Passes::Both,
      None,
    );
  }
  let incumbent_cost = if estimated {
    measure_incumbent(
      fi, ts, cw, bsize, bo, checkpoint, best, chroma, real_rate,
    )
  } else {
    best.rd_cost
  };
  if filtered.rd_cost < incumbent_cost {
    *best = filtered;
  }
}

/// Searches luma palettes against the incumbent intra decision.
// libaom: av1_rd_pick_palette_intra_sby
fn search_palette_luma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, bo: TileBlockOffset,
  checkpoint: &ContextWriterCheckpoint, rdo_type: RDOType,
  chroma_for_luma: &[Option<PredictionMode>; INTRA_MODES], chroma: bool,
  best: &mut PartitionParameters,
) {
  let bit_depth = fi.sequence.bit_depth;
  let dims = palette::block_dims(
    bsize,
    0,
    0,
    0,
    ts.to_frame_block_offset(bo),
    fi.w_in_b,
    fi.h_in_b,
  );
  let origin = bo.plane_offset(&ts.input.planes[0].cfg);
  let mut data = Vec::with_capacity(dims.rows * dims.cols);
  palette::gather(
    &[&ts.input_tile.planes[0]],
    origin.x as usize,
    origin.y as usize,
    dims,
    &mut data,
  );
  let mut counts = [0u32; 1 << 12];
  let (colors, threshold) =
    palette::count_colors(data.iter().copied(), bit_depth, &mut counts);
  if !palette::search_allowed(threshold) {
    return;
  }
  let cache = cw.palette_cache(bo, 0);

  let real_rate = rdo_type.real_rate();
  let incumbent_cost = if rdo_type == RDOType::TxDistEstRate {
    measure_incumbent(
      fi, ts, cw, bsize, bo, checkpoint, best, chroma, real_rate,
    )
  } else {
    best.rd_cost
  };
  let mut found =
    PartitionParameters { rd_cost: incumbent_cost, ..Default::default() };
  // The chroma mode of the DC luma winner, as for the filter-intra modes.
  let uv = chroma_for_luma[PredictionMode::DC_PRED as usize]
    .unwrap_or(PredictionMode::DC_PRED);
  let uv_delta =
    if uv == best.pred_mode_chroma { best.angle_delta.uv } else { 0 };
  let mvs = [MotionVector::default(); 2];
  let refs = [INTRA_FRAME, NONE_FRAME];
  let stack = ArrayVec::new();
  let mut tx_choices = TxChoices::default();
  palette::search_luma(&data, &counts, colors, bit_depth, &cache, |y| {
    let mut info = PaletteInfo::default();
    info.size[0] = y.len() as u8;
    info.colors[0][..y.len()].copy_from_slice(y);
    let before = found.rd_cost;
    luma_chroma_mode_rdo(
      LumaCandidate::Palette(info),
      fi,
      bsize,
      bo,
      ts,
      cw,
      real_rate,
      checkpoint,
      &mut found,
      mvs,
      refs,
      [fi.default_filter; 2],
      MotionMode::SIMPLE_TRANSLATION,
      InterBlend::Average,
      &[uv],
      true,
      0,
      &stack,
      AngleDelta { y: 0, uv: uv_delta },
      &mut tx_choices,
      Passes::Both,
      None,
    );
    found.rd_cost < before
  });
  if found.rd_cost < incumbent_cost {
    *best = found;
  }
}

/// Searches chroma palettes for an intra block after its other chroma modes.
// libaom: av1_rd_pick_palette_intra_sbuv
fn search_palette_chroma<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, bo: TileBlockOffset,
  rdo_type: RDOType, best: &mut PartitionParameters,
) {
  let bit_depth = fi.sequence.bit_depth;
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let dims = palette::block_dims(
    bsize,
    1,
    xdec,
    ydec,
    ts.to_frame_block_offset(bo),
    fi.w_in_b,
    fi.h_in_b,
  );
  let origin = bo.plane_offset(&ts.input.planes[1].cfg);
  let mut data = Vec::with_capacity(2 * dims.rows * dims.cols);
  palette::gather(
    &[&ts.input_tile.planes[1], &ts.input_tile.planes[2]],
    origin.x as usize,
    origin.y as usize,
    dims,
    &mut data,
  );
  let mut counts = [0u32; 1 << 12];
  let (colors_u, threshold_u) = palette::count_colors(
    data.iter().copied().step_by(2),
    bit_depth,
    &mut counts,
  );
  let (colors_v, threshold_v) = palette::count_colors(
    data.iter().copied().skip(1).step_by(2),
    bit_depth,
    &mut counts,
  );
  if !palette::search_allowed(threshold_u.max(threshold_v)) {
    return;
  }
  let cache = cw.palette_cache(bo, 1);

  let checkpoint = cw.checkpoint(&bo, fi.sequence.chroma_sampling);
  let chroma_mode = PredictionMode::DC_PRED;
  let angle_delta = AngleDelta { y: best.angle_delta.y, uv: 0 };
  let mut found = None;
  let mut best_rd = best.rd_cost;
  palette::search_chroma(
    &data,
    colors_u.max(colors_v),
    bit_depth,
    &cache,
    |u, v| {
      let n = u.len();
      let mut info = best.palette;
      info.size[1] = n as u8;
      info.colors[1][..n].copy_from_slice(u);
      info.colors[2][..n].copy_from_slice(v);
      let mut wr = WriterCounter::new();
      let tell = wr.tell_frac();
      encode_block_pre_cdef(
        &fi.sequence,
        ts,
        cw,
        &mut wr,
        bsize,
        bo,
        best.skip,
      );
      let (has_coeff, tx_dist) = encode_block_post_cdef(
        fi,
        ts,
        cw,
        &mut wr,
        best.pred_mode_luma,
        chroma_mode,
        angle_delta,
        best.filter_intra,
        info,
        best.ref_frames,
        best.mvs,
        best.interp_filters,
        MotionMode::SIMPLE_TRANSLATION,
        best.blend,
        bsize,
        bo,
        best.skip,
        CFLParams::default(),
        best.tx_size,
        best.tx_type,
        0,
        &[],
        rdo_type,
        true,
        None,
      );
      let rate = wr.tell_frac() - tell;
      let distortion = if rdo_type == RDOType::QmTxDistRealRate {
        qm_mode_distortion(fi, ts, bsize, true, bo, best.tx_size, tx_dist)
      } else {
        compute_distortion(fi, ts, bsize, true, bo, false, best.tx_size)
      };
      let rd = compute_rd_cost(fi, rate, distortion);
      if rd < best_rd {
        best_rd = rd;
        found = Some((info, has_coeff));
      }
      cw.rollback(&checkpoint);
    },
  );
  if let Some((info, has_coeff)) = found {
    best.rd_cost = best_rd;
    best.pred_mode_chroma = chroma_mode;
    best.angle_delta = angle_delta;
    best.has_coeff = has_coeff;
    best.palette = info;
    best.pred_cfl_params = CFLParams::default();
  }
}

// Only the direct competitor needs an exact remeasurement when the normal
// search used estimated coefficient rates. Keep its decisions fixed.
fn measure_incumbent<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, bo: TileBlockOffset,
  checkpoint: &ContextWriterCheckpoint, p: &PartitionParameters, chroma: bool,
  rdo_type: RDOType,
) -> f64 {
  let mut stack = ArrayVec::new();
  let mode_context = cw.find_mvrefs(
    bo,
    p.ref_frames,
    &mut stack,
    bsize,
    fi,
    p.ref_frames[1] != NONE_FRAME,
  );
  let mut w = WriterCounter::new();
  let start = w.tell_frac();
  cw.bc.blocks.set_segmentation_idx(bo, bsize, p.sidx);
  if bsize >= BlockSize::BLOCK_8X8 && bsize.is_sqr() {
    cw.write_partition(&mut w, bo, PartitionType::PARTITION_NONE, bsize);
  }
  let need_recon =
    p.pred_mode_luma.is_intra() && p.tx_size.block_size() != bsize;
  let rdo_type = qm_mode_rdo_type(fi, ts, cw, bo, rdo_type);
  encode_block_pre_cdef(&fi.sequence, ts, cw, &mut w, bsize, bo, p.skip);
  let (_, tx_dist) = encode_block_post_cdef(
    fi,
    ts,
    cw,
    &mut w,
    p.pred_mode_luma,
    p.pred_mode_chroma,
    p.angle_delta,
    p.filter_intra,
    p.palette,
    p.ref_frames,
    p.mvs,
    p.interp_filters,
    p.motion_mode,
    p.blend,
    bsize,
    bo,
    p.skip,
    p.pred_cfl_params,
    p.tx_size,
    p.tx_type,
    mode_context,
    &stack,
    rdo_type,
    need_recon,
    None,
  );
  let skip = p.skip != BlockSkip::None;
  let dist = if rdo_type == RDOType::QmTxDistRealRate {
    qm_mode_distortion(fi, ts, bsize, chroma, bo, p.tx_size, tx_dist)
  } else if fi.use_tx_domain_distortion && !need_recon {
    compute_tx_distortion(fi, ts, bsize, chroma, bo, tx_dist, skip, false)
  } else {
    compute_distortion(fi, ts, bsize, chroma, bo, false, p.tx_size)
  };
  let rd = compute_rd_cost(fi, w.tell_frac() - start, dist);
  cw.rollback(checkpoint);
  rd
}

/// # Panics
///
/// - If the block size is invalid for subsampling.
#[profiling::function]
pub fn rdo_cfl_alpha<T: Pixel>(
  ts: &mut TileStateMut<'_, T>, tile_bo: TileBlockOffset, bsize: BlockSize,
  luma_tx_size: TxSize, fi: &FrameInvariants<T>,
) -> Option<CFLParams> {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let uv_tx_size = bsize.largest_chroma_tx_size(xdec, ydec);
  debug_assert!(
    bsize.subsampled_size(xdec, ydec).unwrap() == uv_tx_size.block_size()
  );

  let frame_bo = ts.to_frame_block_offset(tile_bo);
  let (visible_tx_w, visible_tx_h) = clip_visible_bsize(
    (fi.width + xdec) >> xdec,
    (fi.height + ydec) >> ydec,
    uv_tx_size.block_size(),
    (frame_bo.0.x << MI_SIZE_LOG2) >> xdec,
    (frame_bo.0.y << MI_SIZE_LOG2) >> ydec,
  );

  if visible_tx_w == 0 || visible_tx_h == 0 {
    return None;
  };
  let mut ac = Aligned::<[MaybeUninit<i16>; 32 * 32]>::uninit_array();
  let ac = luma_ac(&mut ac.data, ts, tile_bo, bsize, luma_tx_size, fi);
  let best_alpha: ArrayVec<i16, 2> = (1..3)
    .map(|p| {
      let &PlaneConfig { xdec, ydec, .. } = ts.rec.planes[p].plane_cfg;
      let tile_rect = ts.tile_rect().decimated(xdec, ydec);
      let rec = &mut ts.rec.planes[p];
      let input = &ts.input_tile.planes[p];
      let po = tile_bo.plane_offset(rec.plane_cfg);
      let mut edge_buf = Aligned::uninit_array();
      let edge_buf = get_intra_edges(
        &mut edge_buf,
        &rec.as_const(),
        tile_bo,
        0,
        0,
        bsize,
        po,
        uv_tx_size,
        fi.sequence.bit_depth,
        Some(PredictionMode::UV_CFL_PRED),
        fi.sequence.enable_intra_edge_filter,
        IntraParam::None,
      );
      let mut alpha_cost = |alpha: i16| -> u64 {
        let mut rec_region =
          rec.subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
        PredictionMode::UV_CFL_PRED.predict_intra(
          tile_rect,
          &mut rec_region,
          uv_tx_size,
          fi.sequence.bit_depth,
          ac,
          IntraParam::Alpha(alpha),
          None,
          &edge_buf,
          fi.cpu_feature_level,
        );
        sse_wxh(
          &input.subregion(Area::BlockStartingAt { bo: tile_bo.0 }),
          &rec_region.as_const(),
          visible_tx_w,
          visible_tx_h,
          |_, _| DistortionScale::default(), // We're not doing RDO here.
          fi.sequence.bit_depth,
          fi.cpu_feature_level,
        )
        .0
      };
      let mut best = (alpha_cost(0), 0);
      let mut count = 2;
      for alpha in 1i16..=16i16 {
        let cost = (alpha_cost(alpha), alpha_cost(-alpha));
        if cost.0 < best.0 {
          best = (cost.0, alpha);
          count += 2;
        }
        if cost.1 < best.0 {
          best = (cost.1, -alpha);
          count += 2;
        }
        if count < alpha {
          break;
        }
      }
      best.1
    })
    .collect();

  if best_alpha[0] == 0 && best_alpha[1] == 0 {
    None
  } else {
    Some(CFLParams::from_alpha(best_alpha[0], best_alpha[1]))
  }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct IntraTxSearch {
  mode: PredictionMode,
  palette: PaletteInfo,
  size: TxSize,
  segment: u8,
  set: usize,
  types: &'static [TxType],
  bound: f64,
  filter_intra: Option<FilterIntraMode>,
}

#[derive(Debug)]
pub(crate) struct IntraTxResult {
  search: IntraTxSearch,
  result: (TxType, f64),
}

/// RDO-based transform type decision
/// If `cw_checkpoint` is `None`, a checkpoint for cw's (`ContextWriter`) current
/// state is created and stored for later use.
///
/// # Panics
///
/// - If a writer checkpoint is never created before or within the function.
///   This should never happen and indicates a development error.
/// - If the best RD found is negative.
///   This should never happen and indicates a development error.
pub fn rdo_tx_type_decision<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, cw_checkpoint: &mut Option<ContextWriterCheckpoint>,
  mode: PredictionMode, filter_intra: Option<FilterIntraMode>,
  palette: PaletteInfo, ref_frames: [RefType; 2], mvs: [MotionVector; 2],
  filters: [FilterMode; 2], bsize: BlockSize, tile_bo: TileBlockOffset,
  tx_size: TxSize, tx_set: TxSet, tx_types: &[TxType], cur_best_rd: f64,
) -> (TxType, f64) {
  let mut best_type = TxType::DCT_DCT;
  let mut best_rd = f64::MAX;

  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let is_chroma_block =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  let is_inter = !mode.is_intra();

  if cw_checkpoint.is_none() {
    // Only run the first call
    // Prevents creating multiple checkpoints for own version of cw
    *cw_checkpoint =
      Some(cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling));
  }

  // libaom: find_mb_rd_info reuses a transform search at the same RD bound.
  // Here one leaf owns the records: geometry, external predictors and
  // initial entropy contexts are fixed. This luma search always uses angle
  // zero, even when a later mode trial changes the luma or chroma angle.
  let search = if !is_inter && cw.bc.partition_already_coded {
    let types: Option<&'static [TxType]> = match tx_types {
      [TxType::DCT_DCT] => Some(&[TxType::DCT_DCT]),
      types if types == RAV1E_TX_TYPES => Some(RAV1E_TX_TYPES),
      _ => None,
    };
    types.map(|types| IntraTxSearch {
      mode,
      palette,
      size: tx_size,
      segment: cw.bc.blocks[tile_bo].segmentation_idx,
      set: tx_set as usize,
      types,
      bound: cur_best_rd,
      filter_intra,
    })
  } else {
    None
  };
  if let Some(search) = search {
    if let Some(entry) =
      ts.intra_tx_results.iter().find(|entry| entry.search == search)
    {
      return entry.result;
    }
  }

  // SAH: svt_use_qmpsnr. All transform candidates share the coefficient
  // domain when their plane uses a matrix and the segment is lossy.
  let rdo_type = if fi.config.coeff_opt
    && fi.qm_levels[0] < 15
    && crate::encoder::get_qidx(fi, ts, cw, tile_bo) != 0
  {
    RDOType::QmTxDistRealRate
  } else if fi.use_tx_domain_distortion {
    RDOType::TxDistRealRate
  } else {
    RDOType::PixelDistRealRate
  };
  let need_recon_pixel = tx_size.block_size() != bsize && !is_inter;

  let mut first_iteration = true;
  for &tx_type in tx_types {
    // Skip unsupported transform types
    if av1_tx_used[tx_set as usize][tx_type as usize] == 0 {
      continue;
    }

    if is_inter {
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
        InterBlend::Average,
      );
    }

    let mut wr = WriterCounter::new();
    let tell = wr.tell_frac();
    let (_, tx_dist) = if is_inter {
      write_tx_tree(
        fi,
        ts,
        cw,
        &mut wr,
        mode,
        0,
        tile_bo,
        bsize,
        tx_size,
        TxTypes::uniform(tx_type),
        false,
        true,
        rdo_type,
        need_recon_pixel,
      )
    } else {
      write_tx_blocks(
        fi,
        ts,
        cw,
        &mut wr,
        mode,
        mode,
        AngleDelta::default(),
        filter_intra,
        palette,
        tile_bo,
        bsize,
        tx_size,
        TxTypes::uniform(tx_type),
        false,
        CFLParams::default(), // Unused.
        true,
        rdo_type,
        need_recon_pixel,
      )
    };

    let rate = wr.tell_frac() - tell;
    let distortion = if rdo_type == RDOType::QmTxDistRealRate {
      // SAH: tx_type_search adds the spatial psychovisual term to the
      // weighted coefficient error.
      let mut d = tx_dist;
      d += psy_luma_distortion(fi, ts, bsize, tile_bo, tx_size);
      d
    } else if fi.use_tx_domain_distortion {
      compute_tx_distortion(
        fi,
        ts,
        bsize,
        is_chroma_block,
        tile_bo,
        tx_dist,
        false,
        true,
      )
    } else {
      compute_distortion(
        fi,
        ts,
        bsize,
        is_chroma_block,
        tile_bo,
        true,
        tx_size,
      )
    };
    cw.rollback(cw_checkpoint.as_ref().unwrap());

    let rd = compute_rd_cost(fi, rate, distortion);

    if first_iteration {
      // We use an optimization to early exit after testing the first
      // transform type if the cost is higher than the existing best.
      // The idea is that if this transform size is not better than he
      // previous size, it is not worth testing remaining modes for this size.
      if rd > cur_best_rd {
        break;
      }
      first_iteration = false;
    }

    if rd < best_rd {
      best_rd = rd;
      best_type = tx_type;
    }
  }

  assert!(best_rd >= 0_f64);

  if let Some(search) = search {
    ts.intra_tx_results
      .push(IntraTxResult { search, result: (best_type, best_rd) });
  }
  (best_type, best_rd)
}

pub fn get_sub_partitions(
  four_partitions: &[TileBlockOffset; 4], partition: PartitionType,
) -> ArrayVec<TileBlockOffset, 4> {
  let mut partition_offsets = ArrayVec::<TileBlockOffset, 4>::new();

  partition_offsets.push(four_partitions[0]);

  if partition == PARTITION_NONE {
    return partition_offsets;
  }
  if partition == PARTITION_VERT || partition == PARTITION_SPLIT {
    partition_offsets.push(four_partitions[1]);
  };
  if partition == PARTITION_HORZ || partition == PARTITION_SPLIT {
    partition_offsets.push(four_partitions[2]);
  };
  if partition == PARTITION_SPLIT {
    partition_offsets.push(four_partitions[3]);
  };

  partition_offsets
}

#[inline(always)]
fn rdo_partition_none<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, bsize: BlockSize, tile_bo: TileBlockOffset,
  inter_cfg: &InterConfig, child_modes: &mut ArrayVec<PartitionParameters, 4>,
) -> f64 {
  debug_assert!(tile_bo.0.x < ts.mi_width && tile_bo.0.y < ts.mi_height);

  let mode = rdo_mode_decision(fi, ts, cw, bsize, tile_bo, inter_cfg);
  let cost = mode.rd_cost;

  child_modes.push(mode);

  cost
}

// VERTICAL, HORIZONTAL or simple SPLIT
#[inline(always)]
fn rdo_partition_simple<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, inter_cfg: &InterConfig,
  partition: PartitionType, rdo_type: RDOType, best_rd: f64,
  child_modes: &mut ArrayVec<PartitionParameters, 4>,
) -> Option<f64> {
  debug_assert!(tile_bo.0.x < ts.mi_width && tile_bo.0.y < ts.mi_height);
  let subsize = bsize.subsize(partition).unwrap();

  let cost = if bsize >= BlockSize::BLOCK_8X8 {
    let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
    let tell = w.tell_frac();
    cw.write_partition(w, tile_bo, partition, bsize);
    compute_rd_cost(fi, w.tell_frac() - tell, ScaledDistortion::zero())
  } else {
    0.0
  };

  let hbsw = subsize.width_mi(); // Half the block size width in blocks
  let hbsh = subsize.height_mi(); // Half the block size height in blocks
  let four_partitions = [
    tile_bo,
    TileBlockOffset(BlockOffset { x: tile_bo.0.x + hbsw, y: tile_bo.0.y }),
    TileBlockOffset(BlockOffset { x: tile_bo.0.x, y: tile_bo.0.y + hbsh }),
    TileBlockOffset(BlockOffset {
      x: tile_bo.0.x + hbsw,
      y: tile_bo.0.y + hbsh,
    }),
  ];

  let partitions = get_sub_partitions(&four_partitions, partition);

  let mut rd_cost_sum = 0.0;

  for offset in partitions {
    let hbs = subsize.width_mi() >> 1;
    let has_cols = offset.0.x + hbs < ts.mi_width;
    let has_rows = offset.0.y + hbs < ts.mi_height;

    if has_cols && has_rows {
      let mode_decision =
        rdo_mode_decision(fi, ts, cw, subsize, offset, inter_cfg);

      rd_cost_sum += mode_decision.rd_cost;

      if fi.enable_early_exit && rd_cost_sum > best_rd {
        return None;
      }
      if subsize >= BlockSize::BLOCK_8X8 && subsize.is_sqr() {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        cw.write_partition(w, offset, PartitionType::PARTITION_NONE, subsize);
      }
      encode_block_with_modes(
        fi,
        ts,
        cw,
        w_pre_cdef,
        w_post_cdef,
        subsize,
        offset,
        &mode_decision,
        rdo_type,
        None,
      );
      child_modes.push(mode_decision);
    } else {
      //rd_cost_sum += f64::MAX;
      return None;
    }
  }

  Some(cost + rd_cost_sum)
}

/// RDO-based single level partitioning decision
///
/// # Panics
///
/// - If the best RD found is negative.
///   This should never happen, and indicates a development error.
#[profiling::function]
pub fn rdo_partition_decision<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset,
  cached_block: &PartitionGroupParameters, partition_types: &[PartitionType],
  rdo_type: RDOType, inter_cfg: &InterConfig,
) -> PartitionGroupParameters {
  let mut best_partition = cached_block.part_type;
  let mut best_rd = cached_block.rd_cost;
  let mut best_pred_modes = cached_block.part_modes.clone();

  let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  let w_pre_checkpoint = w_pre_cdef.checkpoint();
  let w_post_checkpoint = w_post_cdef.checkpoint();

  for &partition in partition_types {
    // Do not re-encode results we already have
    if partition == cached_block.part_type {
      continue;
    }

    let mut child_modes = ArrayVec::<_, 4>::new();

    let cost = match partition {
      PARTITION_NONE if bsize <= BlockSize::BLOCK_64X64 => {
        Some(rdo_partition_none(
          fi,
          ts,
          cw,
          bsize,
          tile_bo,
          inter_cfg,
          &mut child_modes,
        ))
      }
      PARTITION_SPLIT | PARTITION_HORZ | PARTITION_VERT => {
        rdo_partition_simple(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          bsize,
          tile_bo,
          inter_cfg,
          partition,
          rdo_type,
          best_rd,
          &mut child_modes,
        )
      }
      _ => {
        unreachable!();
      }
    };

    if let Some(rd) = cost {
      if rd < best_rd {
        best_rd = rd;
        best_partition = partition;
        best_pred_modes.clone_from(&child_modes);
      }
    }
    cw.rollback(&cw_checkpoint);
    w_pre_cdef.rollback(&w_pre_checkpoint);
    w_post_cdef.rollback(&w_post_checkpoint);
  }

  assert!(best_rd >= 0_f64);

  PartitionGroupParameters {
    rd_cost: best_rd,
    part_type: best_partition,
    part_modes: best_pred_modes,
  }
}

#[profiling::function]
fn rdo_loop_plane_error<T: Pixel>(
  base_sbo: TileSuperBlockOffset, offset_sbo: TileSuperBlockOffset,
  sb_w: usize, sb_h: usize, fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>,
  blocks: &TileBlocks<'_>, test: &Frame<T>, src: &Tile<'_, T>, pli: usize,
) -> ScaledDistortion {
  let base = ts.to_frame_block_offset(base_sbo.block_offset(0, 0));
  ScaledDistortion(frame_loop_plane_error(
    base, offset_sbo, sb_w, sb_h, fi, blocks, test, src, pli,
  ))
}

pub(crate) fn frame_loop_plane_error<T: Pixel>(
  base: PlaneBlockOffset, offset_sbo: TileSuperBlockOffset, sb_w: usize,
  sb_h: usize, fi: &FrameInvariants<T>, blocks: &TileBlocks<'_>,
  test: &Frame<T>, src: &Tile<'_, T>, pli: usize,
) -> u64 {
  let sb_w_blocks =
    if fi.sequence.use_128x128_superblock { 16 } else { 8 } * sb_w;
  let sb_h_blocks =
    if fi.sequence.use_128x128_superblock { 16 } else { 8 } * sb_h;
  // Each direction block is 8x8 in y, potentially smaller if subsampled in chroma
  // accumulating in-frame and unpadded
  let mut err = Distortion::zero();
  for by in 0..sb_h_blocks {
    for bx in 0..sb_w_blocks {
      let loop_bo = offset_sbo.block_offset(bx << 1, by << 1);
      if loop_bo.0.x < blocks.cols() && loop_bo.0.y < blocks.rows() {
        let src_plane = &src.planes[pli];
        let test_plane = &test.planes[pli];
        let PlaneConfig { xdec, ydec, .. } = *src_plane.plane_cfg;
        debug_assert_eq!(xdec, test_plane.cfg.xdec);
        debug_assert_eq!(ydec, test_plane.cfg.ydec);

        // Unfortunately, our distortion biases are only available via
        // Frame-absolute addressing, so we need a block offset
        // relative to the full frame origin (not the tile or analysis
        // area)
        let frame_bo =
          base.with_offset(loop_bo.0.x as isize, loop_bo.0.y as isize);
        // The reference searches loop filters with the frame lambda, without
        // the superblock and motion search lambdas of mode decision.
        // SAH: svt_aom_lambda_assign
        let bias = if fi.config.variance_boost {
          DistortionScale::default()
        } else {
          frame_distortion_scale(fi, frame_bo, BlockSize::BLOCK_8X8)
        };

        let src_region =
          src_plane.subregion(Area::BlockStartingAt { bo: loop_bo.0 });
        let test_region =
          test_plane.region(Area::BlockStartingAt { bo: loop_bo.0 });

        err += if pli == 0 {
          // For loop filters, We intentionally use cdef_dist even with
          // `--tune Psnr`. Using SSE instead gives no PSNR gain but has a
          // significant negative impact on other metrics and visual quality.
          RawDistortion(cdef_dist_kernel(
            &src_region,
            &test_region,
            8,
            8,
            fi.sequence.bit_depth,
            fi.cpu_feature_level,
          ) as u64)
            * bias
        } else {
          sse_wxh(
            &src_region,
            &test_region,
            8 >> xdec,
            8 >> ydec,
            |_, _| bias,
            fi.sequence.bit_depth,
            fi.cpu_feature_level,
          )
        };
      }
    }
  }
  (err * fi.dist_scale[pli]).0
}

/// Passed in a superblock offset representing the upper left corner of
/// the LRU area we're optimizing.  This area covers the largest LRU in
/// any of the present planes, but may consist of a number of
/// superblocks and full, smaller LRUs in the other planes
///
/// # Panics
///
/// - If both CDEF and LRF are disabled.
#[profiling::function]
pub fn rdo_loop_decision<T: Pixel, W: Writer>(
  base_sbo: TileSuperBlockOffset, fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>, cw: &mut ContextWriter, w: &mut W,
  deblock_p: bool, search_lrf: bool,
) {
  let planes = if fi.sequence.chroma_sampling == ChromaSampling::Cs400 {
    1
  } else {
    MAX_PLANES
  };
  assert!(fi.sequence.enable_cdef || fi.sequence.enable_restoration);
  // Determine area of optimization: Which plane has the largest LRUs?
  // How many LRUs for each?
  let mut sb_w = 1; // how many superblocks wide the largest LRU
                    // is/how many SBs we're processing (same thing)
  let mut sb_h = 1; // how many superblocks wide the largest LRU
                    // is/how many SBs we're processing (same thing)
  let mut lru_w = [0; MAX_PLANES]; // how many LRUs we're processing
  let mut lru_h = [0; MAX_PLANES]; // how many LRUs we're processing
  for pli in 0..planes {
    let sb_h_shift = ts.restoration.planes[pli].rp_cfg.sb_h_shift;
    let sb_v_shift = ts.restoration.planes[pli].rp_cfg.sb_v_shift;
    if sb_w < (1 << sb_h_shift) {
      sb_w = 1 << sb_h_shift;
    }
    if sb_h < (1 << sb_v_shift) {
      sb_h = 1 << sb_v_shift;
    }
  }
  for pli in 0..planes {
    let sb_h_shift = ts.restoration.planes[pli].rp_cfg.sb_h_shift;
    let sb_v_shift = ts.restoration.planes[pli].rp_cfg.sb_v_shift;
    lru_w[pli] = sb_w / (1 << sb_h_shift);
    lru_h[pli] = sb_h / (1 << sb_v_shift);
  }

  // The superblock width/height determinations may be calling for us
  // to compute over superblocks that do not actually exist in the
  // frame (off the right or lower edge).  Trim sb width/height down
  // to actual superblocks.  Note that these last superblocks on the
  // right/bottom may themselves still span the edge of the frame, but
  // they do hold at least some visible pixels.
  sb_w = sb_w.min(ts.sb_width - base_sbo.0.x);
  sb_h = sb_h.min(ts.sb_height - base_sbo.0.y);

  // We have need to know the Y visible pixel limits as well (the
  // sb_w/sb_h figures above can be used to determine how many
  // allocated pixels, possibly beyond the visible frame, exist).
  let crop_w =
    fi.width - ((ts.sbo.0.x + base_sbo.0.x) << SUPERBLOCK_TO_PLANE_SHIFT);
  let crop_h =
    fi.height - ((ts.sbo.0.y + base_sbo.0.y) << SUPERBLOCK_TO_PLANE_SHIFT);
  let pixel_w = crop_w.min(sb_w << SUPERBLOCK_TO_PLANE_SHIFT);
  let pixel_h = crop_h.min(sb_h << SUPERBLOCK_TO_PLANE_SHIFT);

  // Based on `RestorationState::new`
  const MAX_SB_SHIFT: usize = 4;
  const MAX_SB_SIZE: usize = 1 << MAX_SB_SHIFT;
  const MAX_LRU_SIZE: usize = MAX_SB_SIZE;

  // Static allocation relies on the "minimal LRU area for all N planes" invariant.
  let mut best_index = [-1; MAX_SB_SIZE * MAX_SB_SIZE];
  let mut best_lrf =
    [[RestorationFilter::None; MAX_PLANES]; MAX_LRU_SIZE * MAX_LRU_SIZE];

  // due to imprecision in the reconstruction parameter solver, we
  // need to make sure we don't fall into a limit cycle.  Track our
  // best cost at LRF so that we can break if we get a solution that doesn't
  // improve at the reconstruction stage.
  let mut best_lrf_cost = [[-1.0; MAX_PLANES]; MAX_LRU_SIZE * MAX_LRU_SIZE];

  // sub-setted region of the TileBlocks for our working frame area.
  // Note that the size of this subset is what signals CDEF as to the
  // actual coded size.
  let mut tileblocks_subset = cw.bc.blocks.subregion_mut(
    base_sbo.block_offset(0, 0).0.x,
    base_sbo.block_offset(0, 0).0.y,
    sb_w << SUPERBLOCK_TO_BLOCK_SHIFT,
    sb_h << SUPERBLOCK_TO_BLOCK_SHIFT,
  );

  // cdef doesn't run on superblocks that are completely skipped.
  // Determine which super blocks are marked as skipped so we can avoid running
  // them. If all blocks are skipped, we can avoid some of the overhead related
  // to setting up for cdef.
  let mut cdef_skip = [true; MAX_SB_SIZE * MAX_SB_SIZE];
  let mut cdef_skip_all = true;
  if fi.sequence.enable_cdef
    && fi.cdef_search_method != CDEFSearchMethod::FullSearch
  {
    for sby in 0..sb_h {
      for sbx in 0..sb_w {
        let blocks = tileblocks_subset.subregion(16 * sbx, 16 * sby, 16, 16);
        let mut skip = true;
        for y in 0..blocks.rows() {
          for block in blocks[y].iter() {
            skip &= block.skip;
          }
        }
        cdef_skip[sby * MAX_SB_SIZE + sbx] = skip;
        cdef_skip_all &= skip;
      }
    }
  }

  // Unlike cdef, loop restoration will run regardless of whether blocks are
  // skipped or not. At the same time, the most significant improvement will
  // generally be from un-skipped blocks, so lru is only performed if there are
  // un-skipped blocks.
  // This should be the same as `cdef_skip_all`, except when cdef is disabled.
  let mut lru_skip_all = true;
  let mut lru_skip = [[true; MAX_PLANES]; MAX_LRU_SIZE * MAX_LRU_SIZE];
  if fi.sequence.enable_restoration && search_lrf {
    if fi.config.speed_settings.lru_on_skip {
      lru_skip_all = false;
      lru_skip = [[false; MAX_PLANES]; MAX_LRU_SIZE * MAX_LRU_SIZE];
    } else {
      for pli in 0..planes {
        // width, in sb, of an LRU in this plane
        let lru_sb_w = 1 << ts.restoration.planes[pli].rp_cfg.sb_h_shift;
        // height, in sb, of an LRU in this plane
        let lru_sb_h = 1 << ts.restoration.planes[pli].rp_cfg.sb_v_shift;
        for lru_y in 0..lru_h[pli] {
          // number of LRUs vertically
          for lru_x in 0..lru_w[pli] {
            // number of LRUs horizontally

            let loop_sbo = TileSuperBlockOffset(SuperBlockOffset {
              x: lru_x * lru_sb_w,
              y: lru_y * lru_sb_h,
            });

            if !ts.restoration.has_restoration_unit(
              base_sbo + loop_sbo,
              pli,
              false,
            ) {
              continue;
            }

            let start = loop_sbo.block_offset(0, 0).0;
            let size = TileSuperBlockOffset(SuperBlockOffset {
              x: lru_sb_w,
              y: lru_sb_h,
            })
            .block_offset(0, 0)
            .0;

            let blocks =
              tileblocks_subset.subregion(start.x, start.y, size.x, size.y);
            let mut skip = true;
            for y in 0..blocks.rows() {
              for block in blocks[y].iter() {
                skip &= block.skip;
              }
            }
            lru_skip[lru_y * MAX_LRU_SIZE + lru_x][pli] = skip;
            lru_skip_all &= skip;
          }
        }
      }
    }
  }

  // Return early if all blocks are skipped for lru and cdef.
  if lru_skip_all && cdef_skip_all {
    return;
  }

  // Loop filter RDO is an iterative process and we need temporary
  // scratch data to hold the results of deblocking, cdef, and the
  // loop reconstruction filter so that each can be partially updated
  // without recomputing the entire stack.  Construct
  // largest-LRU-sized frames for each, accounting for padding
  // required by deblocking, cdef and [optionally] LR.
  let mut rec_subset = ts
    .rec
    .subregion(Area::BlockRect {
      bo: base_sbo.block_offset(0, 0).0,
      width: (pixel_w + 7) >> 3 << 3,
      height: (pixel_h + 7) >> 3 << 3,
    })
    .scratch_copy();

  // const, no need to copy, just need the subregion (but do zero the
  // origin to match the other copies/new backing frames).
  let src_subset = ts
    .input_tile
    .subregion(Area::BlockRect {
      bo: base_sbo.block_offset(0, 0).0,
      width: (pixel_w + 7) >> 3 << 3,
      height: (pixel_h + 7) >> 3 << 3,
    })
    .home();

  if deblock_p {
    // Find a good deblocking filter solution for the passed in area.
    // This is not RDO of deblocking itself, merely a solution to get
    // better results from CDEF/LRF RDO.
    let deblock_levels = deblock_filter_optimize(
      fi,
      &rec_subset.as_tile(),
      &src_subset,
      &tileblocks_subset.as_const(),
      crop_w,
      crop_h,
    );

    // Deblock the contents of our reconstruction copy.
    if deblock_levels[0] != 0 || deblock_levels[1] != 0 {
      // copy ts.deblock because we need to set some of our own values here
      let mut deblock_copy = *ts.deblock;
      deblock_copy.levels = deblock_levels;

      // finally, deblock the temp frame
      deblock_filter_frame(
        &deblock_copy,
        &mut rec_subset.as_tile_mut(),
        &tileblocks_subset.as_const(),
        crop_w,
        crop_h,
        fi.sequence.bit_depth,
        planes,
      );
    }
  }

  let mut cdef_work =
    if !cdef_skip_all { Some(rec_subset.clone()) } else { None };
  let mut lrf_work = if !lru_skip_all {
    Some(Frame {
      planes: {
        let new_plane = |pli: usize| {
          let PlaneConfig { xdec, ydec, width, height, .. } =
            rec_subset.planes[pli].cfg;
          Plane::new(width, height, xdec, ydec, 0, 0)
        };
        [new_plane(0), new_plane(1), new_plane(2)]
      },
    })
  } else {
    None
  };

  // Precompute directional analysis for CDEF
  let cdef_data = {
    if cdef_work.is_some() {
      Some((
        &rec_subset,
        cdef_analyze_superblock_range(
          fi,
          &rec_subset,
          &tileblocks_subset.as_const(),
          sb_w,
          sb_h,
        ),
      ))
    } else {
      None
    }
  };

  // CDEF/LRF decision iteration
  // Start with a default of CDEF 0 and RestorationFilter::None
  // Try all CDEF options for each sb with current LRF; if new CDEF+LRF choice is better, select it.
  // Then try all LRF options with current CDEFs; if new CDEFs+LRF choice is better, select it.
  // If LRF choice changed for any plane, repeat until no changes
  // Limit iterations and where we break based on speed setting (in the TODO list ;-)
  let mut cdef_change = true;
  let mut lrf_change = true;
  while cdef_change || lrf_change {
    // search for improved cdef indices, superblock by superblock, if cdef is enabled.
    if let (Some((rec_copy, cdef_dirs)), Some(cdef_ref)) =
      (&cdef_data, &mut cdef_work.as_mut())
    {
      for sby in 0..sb_h {
        for sbx in 0..sb_w {
          // determine whether this superblock can be skipped
          if cdef_skip[sby * MAX_SB_SIZE + sbx] {
            continue;
          }

          let prev_best_index = best_index[sby * sb_w + sbx];
          let mut best_cost = -1.;
          let mut best_new_index = -1i8;

          /* offset of the superblock we're currently testing within the larger
          analysis area */
          let loop_sbo =
            TileSuperBlockOffset(SuperBlockOffset { x: sbx, y: sby });

          /* cdef index testing loop */
          for cdef_index in 0..(1 << fi.cdef_bits) {
            let mut err = ScaledDistortion::zero();
            let mut rate = 0;

            cdef_filter_superblock(
              fi,
              &rec_subset,
              &mut cdef_ref.as_tile_mut(),
              &tileblocks_subset.as_const(),
              loop_sbo,
              cdef_index,
              &cdef_dirs[sby * sb_w + sbx],
            );
            // apply LRF if any
            for pli in 0..planes {
              // We need the cropped-to-visible-frame area of this SB
              let wh =
                if fi.sequence.use_128x128_superblock { 128 } else { 64 };
              let PlaneConfig { xdec, ydec, .. } = cdef_ref.planes[pli].cfg;
              let vis_width = (wh >> xdec).min(
                (crop_w >> xdec)
                  - loop_sbo.plane_offset(&cdef_ref.planes[pli].cfg).x
                    as usize,
              );
              let vis_height = (wh >> ydec).min(
                (crop_h >> ydec)
                  - loop_sbo.plane_offset(&cdef_ref.planes[pli].cfg).y
                    as usize,
              );
              // which LRU are we currently testing against?
              if let (Some((lru_x, lru_y)), Some(lrf_ref)) = {
                let rp = &ts.restoration.planes[pli];
                (
                  rp.restoration_unit_offset(base_sbo, loop_sbo, false),
                  &mut lrf_work,
                )
              } {
                // We have a valid LRU, apply LRF, compute error
                match best_lrf[lru_y * lru_w[pli] + lru_x][pli] {
                  RestorationFilter::None => {
                    err += rdo_loop_plane_error(
                      base_sbo,
                      loop_sbo,
                      1,
                      1,
                      fi,
                      ts,
                      &tileblocks_subset.as_const(),
                      cdef_ref,
                      &src_subset,
                      pli,
                    );
                    rate += if fi.sequence.enable_restoration {
                      cw.fc.count_lrf_switchable(
                        w,
                        &ts.restoration.as_const(),
                        best_lrf[lru_y * lru_w[pli] + lru_x][pli],
                        pli,
                      )
                    } else {
                      0 // no relative cost differeneces to different
                        // CDEF params.  If cdef is on, it's a wash.
                    };
                  }
                  RestorationFilter::Sgrproj { set, xqd } => {
                    // only run on this single superblock
                    let loop_po =
                      loop_sbo.plane_offset(&cdef_ref.planes[pli].cfg);
                    // todo: experiment with borrowing border pixels
                    // rather than edge-extending. Right now this is
                    // hard-clipping to the superblock boundary.
                    let unit = LrUnit {
                      x: loop_po.x as usize,
                      y: loop_po.y as usize,
                      w: vis_width,
                      h: vis_height,
                      crop_w: loop_po.x as usize + vis_width,
                      crop_h: loop_po.y as usize + vis_height,
                    };
                    if sgrproj_unit_kernels(fi, &unit) {
                      sgrproj_unit_filter(
                        set,
                        xqd,
                        fi,
                        &cdef_ref.planes[pli],
                        &cdef_ref.planes[pli],
                        &unit,
                        &mut ts.lr_scratch,
                        &mut lrf_ref.planes[pli].region_mut(Area::Rect {
                          x: loop_po.x,
                          y: loop_po.y,
                          width: vis_width,
                          height: vis_height,
                        }),
                      );
                    } else {
                      setup_integral_image(
                        &mut ts.integral_buffer,
                        SOLVE_IMAGE_STRIDE,
                        vis_width,
                        vis_height,
                        vis_width,
                        vis_height,
                        &cdef_ref.planes[pli].slice(loop_po),
                        &cdef_ref.planes[pli].slice(loop_po),
                      );
                      sgrproj_stripe_filter(
                        set,
                        xqd,
                        fi,
                        &ts.integral_buffer,
                        SOLVE_IMAGE_STRIDE,
                        &cdef_ref.planes[pli].slice(loop_po),
                        &mut lrf_ref.planes[pli].region_mut(Area::Rect {
                          x: loop_po.x,
                          y: loop_po.y,
                          width: vis_width,
                          height: vis_height,
                        }),
                      );
                    }
                    err += rdo_loop_plane_error(
                      base_sbo,
                      loop_sbo,
                      1,
                      1,
                      fi,
                      ts,
                      &tileblocks_subset.as_const(),
                      lrf_ref,
                      &src_subset,
                      pli,
                    );
                    rate += cw.fc.count_lrf_switchable(
                      w,
                      &ts.restoration.as_const(),
                      best_lrf[lru_y * lru_w[pli] + lru_x][pli],
                      pli,
                    );
                  }
                  RestorationFilter::Wiener { .. } => unreachable!(), // coming soon
                }
              } else {
                // No actual LRU here, compute error directly from CDEF output.
                err += rdo_loop_plane_error(
                  base_sbo,
                  loop_sbo,
                  1,
                  1,
                  fi,
                  ts,
                  &tileblocks_subset.as_const(),
                  cdef_ref,
                  &src_subset,
                  pli,
                );
                // no relative cost differeneces to different
                // CDEF params.  If cdef is on, it's a wash.
                // rate += 0;
              }
            }

            let cost = compute_rd_cost(fi, rate, err);
            if best_cost < 0. || cost < best_cost {
              best_cost = cost;
              best_new_index = cdef_index as i8;
            }
          }

          // Did we change any preexisting choices?
          if best_new_index != prev_best_index {
            cdef_change = true;
            best_index[sby * sb_w + sbx] = best_new_index;
            tileblocks_subset.set_cdef(loop_sbo, best_new_index as u8);
          }

          let mut cdef_ref_tm = TileMut::new(
            cdef_ref,
            TileRect {
              x: 0,
              y: 0,
              width: cdef_ref.planes[0].cfg.width,
              height: cdef_ref.planes[0].cfg.height,
            },
          );

          // Keep cdef output up to date; we need it for restoration
          // both below and above (padding)
          cdef_filter_superblock(
            fi,
            rec_copy,
            &mut cdef_ref_tm,
            &tileblocks_subset.as_const(),
            loop_sbo,
            best_index[sby * sb_w + sbx] as u8,
            &cdef_dirs[sby * sb_w + sbx],
          );
        }
      }
    }

    if !cdef_change {
      break;
    }
    cdef_change = false;
    lrf_change = false;

    // search for improved restoration filter parameters if restoration is enabled
    if let Some(lrf_ref) = &mut lrf_work.as_mut() {
      let lrf_input = if cdef_work.is_some() {
        // When CDEF is enabled, we pull from the CDEF output
        cdef_work.as_ref().unwrap()
      } else {
        // When CDEF is disabled, we pull from the [optionally
        // deblocked] reconstruction
        &rec_subset
      };
      for pli in 0..planes {
        // Nominal size of LRU in pixels before clipping to visible frame
        let unit_size = ts.restoration.planes[pli].rp_cfg.unit_size;
        // width, in sb, of an LRU in this plane
        let lru_sb_w = 1 << ts.restoration.planes[pli].rp_cfg.sb_h_shift;
        // height, in sb, of an LRU in this plane
        let lru_sb_h = 1 << ts.restoration.planes[pli].rp_cfg.sb_v_shift;
        let PlaneConfig { xdec, ydec, .. } = lrf_ref.planes[pli].cfg;
        for lru_y in 0..lru_h[pli] {
          // number of LRUs vertically
          for lru_x in 0..lru_w[pli] {
            // number of LRUs horizontally

            // determine whether this lru should be skipped
            if lru_skip[lru_y * MAX_LRU_SIZE + lru_x][pli] {
              continue;
            }

            let loop_sbo = TileSuperBlockOffset(SuperBlockOffset {
              x: lru_x * lru_sb_w,
              y: lru_y * lru_sb_h,
            });
            if ts.restoration.has_restoration_unit(
              base_sbo + loop_sbo,
              pli,
              false,
            ) {
              let src_plane = &src_subset.planes[pli]; // uncompressed input for reference
              let lrf_in_plane = &lrf_input.planes[pli];
              let lrf_po = loop_sbo.plane_offset(src_plane.plane_cfg);
              let mut best_new_lrf = best_lrf[lru_y * lru_w[pli] + lru_x][pli];
              let mut best_cost =
                best_lrf_cost[lru_y * lru_w[pli] + lru_x][pli];

              // Check the no filter option
              {
                let err = rdo_loop_plane_error(
                  base_sbo,
                  loop_sbo,
                  lru_sb_w,
                  lru_sb_h,
                  fi,
                  ts,
                  &tileblocks_subset.as_const(),
                  lrf_input,
                  &src_subset,
                  pli,
                );
                let rate = cw.fc.count_lrf_switchable(
                  w,
                  &ts.restoration.as_const(),
                  best_new_lrf,
                  pli,
                );

                let cost = compute_rd_cost(fi, rate, err);
                // Was this choice actually an improvement?
                if best_cost < 0. || cost < best_cost {
                  best_cost = cost;
                  best_lrf_cost[lru_y * lru_w[pli] + lru_x][pli] = cost;
                  best_new_lrf = RestorationFilter::None;
                }
              }

              // Look for a self guided filter
              // We need the cropped-to-visible-frame computation area of this LRU
              let vis_width = unit_size.min(
                (crop_w >> xdec)
                  - loop_sbo.plane_offset(&lrf_ref.planes[pli].cfg).x as usize,
              );
              let vis_height = unit_size.min(
                (crop_h >> ydec)
                  - loop_sbo.plane_offset(&lrf_ref.planes[pli].cfg).y as usize,
              );

              // todo: experiment with borrowing border pixels
              // rather than edge-extending. Right now this is
              // hard-clipping to the superblock boundary.
              let unit = LrUnit {
                x: lrf_po.x as usize,
                y: lrf_po.y as usize,
                w: vis_width,
                h: vis_height,
                crop_w: lrf_po.x as usize + vis_width,
                crop_h: lrf_po.y as usize + vis_height,
              };
              let kernels = sgrproj_unit_kernels(fi, &unit);
              if kernels {
                sgrproj_unit_search_load(
                  fi,
                  lrf_in_plane,
                  &unit,
                  &mut ts.lr_scratch,
                );
              } else {
                setup_integral_image(
                  &mut ts.integral_buffer,
                  SOLVE_IMAGE_STRIDE,
                  vis_width,
                  vis_height,
                  vis_width,
                  vis_height,
                  &lrf_in_plane.slice(lrf_po),
                  &lrf_in_plane.slice(lrf_po),
                );
              }

              for &set in get_sgr_sets(fi.config.speed_settings.sgr_complexity)
              {
                let input = src_plane
                  .subregion(Area::StartingAt { x: lrf_po.x, y: lrf_po.y });
                let mut out = lrf_ref.planes[pli].region_mut(Area::Rect {
                  x: lrf_po.x,
                  y: lrf_po.y,
                  width: vis_width,
                  height: vis_height,
                });
                let xqd = if kernels {
                  // One pass: the filter is applied from the outputs the
                  // solve saved.
                  let (xqd0, xqd1) = sgrproj_unit_search(
                    set,
                    fi,
                    &input,
                    &unit,
                    &mut ts.lr_scratch,
                    &mut out,
                  );
                  [xqd0, xqd1]
                } else {
                  let (xqd0, xqd1) = sgrproj_solve(
                    set,
                    fi,
                    &ts.integral_buffer,
                    &input,
                    &lrf_in_plane.slice(lrf_po),
                    vis_width,
                    vis_height,
                  );
                  sgrproj_stripe_filter(
                    set,
                    [xqd0, xqd1],
                    fi,
                    &ts.integral_buffer,
                    SOLVE_IMAGE_STRIDE,
                    &lrf_in_plane.slice(lrf_po),
                    &mut out,
                  );
                  [xqd0, xqd1]
                };
                drop(out);
                let current_lrf = RestorationFilter::Sgrproj { set, xqd };
                let err = rdo_loop_plane_error(
                  base_sbo,
                  loop_sbo,
                  lru_sb_w,
                  lru_sb_h,
                  fi,
                  ts,
                  &tileblocks_subset.as_const(),
                  lrf_ref,
                  &src_subset,
                  pli,
                );
                let rate = cw.fc.count_lrf_switchable(
                  w,
                  &ts.restoration.as_const(),
                  current_lrf,
                  pli,
                );
                let cost = compute_rd_cost(fi, rate, err);
                if cost < best_cost {
                  best_cost = cost;
                  best_lrf_cost[lru_y * lru_w[pli] + lru_x][pli] = cost;
                  best_new_lrf = current_lrf;
                }
              }

              if best_lrf[lru_y * lru_w[pli] + lru_x][pli]
                .notequal(best_new_lrf)
              {
                best_lrf[lru_y * lru_w[pli] + lru_x][pli] = best_new_lrf;
                lrf_change = true;
                if let Some(ru) = ts.restoration.planes[pli]
                  .restoration_unit_mut(base_sbo + loop_sbo)
                {
                  ru.filter = best_new_lrf;
                }
              }
            }
          }
        }
      }
    }
  }
}

#[test]
fn estimate_rate_test() {
  assert_eq!(estimate_rate(0, TxSize::TX_4X4, 0), RDO_RATE_TABLE[0][0][0]);
}

#[test]
fn me_kept_refs_follows_the_pruning_thresholds() {
  // References 0..4 forward (0 nearest), 4..7 backward (4 nearest).
  let fwd = [0, 1, 2, 3];
  let bwd = [4, 5, 6];
  let kept = |sb: Option<&[u64]>, sads: &[u32]| {
    me_kept_refs(sb, &fwd, &bwd, sads)[..sads.len()].to_vec()
  };

  // Block distortions: best 100; 165 is the last one kept (65%).
  let sads = [100, 165, 166, 200, 120, 400, 165];
  assert_eq!(kept(None, &sads), [true, true, false, false, true, false, true]);

  // The 64x64 pruning drops a non-nearest reference past 60% of the best,
  //  never the nearest of a list, and the block pruning then measures
  //  against the best kept reference.
  let sb = [1000, 1600, 1601, 9000, 5000, 1000, 1700];
  let sads = [100, 100, 10, 100, 150, 160, 10];
  assert_eq!(
    kept(Some(&sb), &sads),
    [true, true, false, false, true, true, false]
  );

  // A zero best keeps only references that also have zero distortion.
  assert_eq!(kept(None, &[0, 0, 1]), [true, true, false]);
}

#[test]
fn obmc_keeps_the_translation_filters() {
  use FilterMode::{REGULAR, SHARP, SMOOTH};
  let ranked = [[REGULAR; 2], [SMOOTH; 2], [SHARP; 2]];
  let rd = |rds: [f64; 2]| {
    move |pair: [FilterMode; 2]| match pair[0] {
      SMOOTH => rds[0],
      _ => rds[1],
    }
  };
  // A later pair with a lower translation RD replaces the first.
  assert_eq!(translation_filters(&ranked, 10.0, rd([9.0, 11.0])), [SMOOTH; 2]);
  assert_eq!(translation_filters(&ranked, 10.0, rd([9.0, 8.0])), [SHARP; 2]);
  // A tie keeps the earlier pair; nothing better keeps the first.
  assert_eq!(
    translation_filters(&ranked, 10.0, rd([10.0, 12.0])),
    [REGULAR; 2]
  );
  // A single pair is never re-evaluated.
  let mut calls = 0;
  let one = translation_filters(&ranked[..1], 10.0, |_| {
    calls += 1;
    0.0
  });
  assert_eq!((one, calls), ([REGULAR; 2], 0));
}
