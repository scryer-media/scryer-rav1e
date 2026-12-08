// Copyright (c) 2018-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use std::collections::VecDeque;
use std::io::Write;
use std::mem::MaybeUninit;
use std::sync::Arc;
use std::{fmt, io, mem};

use arg_enum_proc_macro::ArgEnum;
use arrayvec::*;
use bitstream_io::{BigEndian, BitWrite, BitWriter};
use rayon::iter::*;

use crate::activity::*;
use crate::api::*;
use crate::cdef::*;
use crate::compound::{
  interintra_allowed, interintra_blend, interintra_pred_mode, ref_distance,
  smooth_interintra_weight, subsampled_mask, wedge_mask, CompoundTools,
  InterBlend,
};
use crate::context::*;
use crate::deblock::*;
use crate::ec::*;
use crate::frame::*;
use crate::global_motion::{global_warp, GlobalMotion};
use crate::header::*;
use crate::lrf::*;
use crate::mc::{FilterMode, MotionVector};
use crate::me::*;
use crate::palette::{allow_palette, PaletteInfo};
use crate::partition::PartitionType::*;
use crate::partition::RefType::*;
use crate::partition::*;
use crate::predict::MotionMode;
use crate::predict::{
  luma_ac, AngleDelta, FilterIntraMode, InterCompoundBuffers,
  IntraEdgeFilterParameters, IntraParam, PredictionMode,
};
use crate::quantize::*;
use crate::rate::{
  QuantizerParameters, FRAME_SUBTYPE_I, FRAME_SUBTYPE_P, QSCALE,
};
use crate::rdo::*;
use crate::segmentation::*;
use crate::serialize::{Deserialize, Serialize};
use crate::stats::EncoderStats;
use crate::tiling::*;
use crate::transform::*;
use crate::tx_search::{inter_txb_order, uv_inter_tx_type, TxTypes, MAX_TXB};
use crate::util::*;
use crate::warp::{
  find_samples, local_warp_model, warp_plane, warps_chroma, WarpModel,
};
use crate::wasm_bindgen::*;

mod partition_search;

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CDEFSearchMethod {
  PickFromQ,
  FastSearch,
  FullSearch,
}

#[inline(always)]
fn poly2(q: f32, a: f32, b: f32, c: f32, max: i32) -> i32 {
  clamp((q * q).mul_add(a, q.mul_add(b, c)).round() as i32, 0, max)
}

pub static TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0x00];

const MAX_NUM_TEMPORAL_LAYERS: usize = 8;
const MAX_NUM_SPATIAL_LAYERS: usize = 4;
const MAX_NUM_OPERATING_POINTS: usize =
  MAX_NUM_TEMPORAL_LAYERS * MAX_NUM_SPATIAL_LAYERS;

/// Size of blocks for the importance computation, in pixels.
pub const IMPORTANCE_BLOCK_SIZE: usize =
  1 << (IMPORTANCE_BLOCK_TO_BLOCK_SHIFT + BLOCK_TO_PLANE_SHIFT);

#[derive(Debug, Clone)]
pub struct ReferenceFrame<T: Pixel> {
  pub order_hint: u32,
  pub width: u32,
  pub height: u32,
  pub render_width: u32,
  pub render_height: u32,
  pub frame: Arc<Frame<T>>,
  pub input_hres: Arc<Plane<T>>,
  pub input_qres: Arc<Plane<T>>,
  pub cdfs: CDFContext,
  pub frame_me_stats: RefMEStats,
  pub(crate) saved_field: Option<Arc<crate::temporal_mv::SavedField>>,
  #[cfg(test)]
  pub(crate) temporal_counts: [usize; 3],
  pub output_frameno: u64,
  pub segmentation: SegmentationState,
  /// Percentage of an inter frame's area coded intra, when coefficient
  /// optimisation measured it.
  pub(crate) intra_coded_area: Option<u8>,
  /// The estimated film grain the decoder holds for this reference.
  pub(crate) film_grain: Option<Arc<GrainTableSegment>>,
  pub global_motion: [GlobalMotion; INTER_REFS_PER_FRAME],
  pub pyramid_level: u64,
}

#[derive(Debug, Clone, Default)]
pub struct ReferenceFramesSet<T: Pixel> {
  pub frames: [Option<Arc<ReferenceFrame<T>>>; REF_FRAMES],
  pub deblock: [DeblockState; REF_FRAMES],
}

impl<T: Pixel> ReferenceFramesSet<T> {
  pub fn new() -> Self {
    Self { frames: Default::default(), deblock: Default::default() }
  }
}

#[wasm_bindgen]
#[derive(
  ArgEnum, Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize, Default,
)]
#[repr(C)]
pub enum Tune {
  Psnr,
  #[default]
  Psychovisual,
}

/// The shape of the loop restoration search.
#[derive(
  ArgEnum, Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize,
)]
#[repr(C)]
pub enum RestorationSearch {
  /// Every unit size, all self-guided sets, refined Wiener filters.
  Aom,
  /// One unit size, a reduced self-guided set and no Wiener filter on the
  /// top pyramid level.
  Sah,
}

const FRAME_ID_LENGTH: u32 = 15;
const DELTA_FRAME_ID_LENGTH: u32 = 14;

#[derive(Copy, Clone, Debug)]
pub struct Sequence {
  /// OBU Sequence header of AV1
  pub profile: u8,
  pub num_bits_width: u32,
  pub num_bits_height: u32,
  pub bit_depth: usize,
  pub chroma_sampling: ChromaSampling,
  pub chroma_sample_position: ChromaSamplePosition,
  pub pixel_range: PixelRange,
  pub color_description: Option<ColorDescription>,
  pub mastering_display: Option<MasteringDisplay>,
  pub content_light: Option<ContentLight>,
  pub max_frame_width: u32,
  pub max_frame_height: u32,
  pub frame_id_numbers_present_flag: bool,
  pub frame_id_length: u32,
  pub delta_frame_id_length: u32,
  pub use_128x128_superblock: bool,
  pub order_hint_bits_minus_1: u32,
  /// 0 - force off
  /// 1 - force on
  /// 2 - adaptive
  pub force_screen_content_tools: u32,
  /// 0 - Not to force. MV can be in 1/4 or 1/8
  /// 1 - force to integer
  /// 2 - adaptive
  pub force_integer_mv: u32,
  /// Video is a single frame still picture
  pub still_picture: bool,
  /// Use reduced header for still picture
  pub reduced_still_picture_hdr: bool,
  /// enables/disables `filter_intra`
  pub enable_filter_intra: bool,
  /// enables/disables corner/edge filtering and upsampling
  pub enable_intra_edge_filter: bool,
  /// enables/disables `interintra_compound`
  pub enable_interintra_compound: bool,
  /// enables/disables masked compound
  pub enable_masked_compound: bool,
  /// 0 - disable dual interpolation filter
  /// 1 - enable vert/horiz filter selection
  pub enable_dual_filter: bool,
  /// 0 - disable order hint, and related tools
  /// `jnt_comp`, `ref_frame_mvs`, `frame_sign_bias`
  /// if 0, `enable_jnt_comp` and
  /// `enable_ref_frame_mvs` must be set zs 0.
  pub enable_order_hint: bool,
  /// 0 - disable joint compound modes
  /// 1 - enable it
  pub enable_jnt_comp: bool,
  /// 0 - disable ref frame mvs
  /// 1 - enable it
  pub enable_ref_frame_mvs: bool,
  /// 0 - disable warped motion for sequence
  /// 1 - enable it for the sequence
  pub enable_warped_motion: bool,
  /// 0 - Disable superres for the sequence, and disable
  ///     transmitting per-frame superres enabled flag.
  /// 1 - Enable superres for the sequence, and also
  ///     enable per-frame flag to denote if superres is
  ///     enabled for that frame.
  pub enable_superres: bool,
  /// To turn on/off CDEF
  pub enable_cdef: bool,
  /// To turn on/off loop restoration
  pub enable_restoration: bool,
  /// To turn on/off larger-than-superblock loop restoration units
  pub enable_large_lru: bool,
  /// allow encoder to delay loop filter RDO/coding until after frame reconstruciton is complete
  pub enable_delayed_loopfilter_rdo: bool,
  pub operating_points_cnt_minus_1: usize,
  pub operating_point_idc: [u16; MAX_NUM_OPERATING_POINTS],
  pub display_model_info_present_flag: bool,
  pub decoder_model_info_present_flag: bool,
  pub level_idx: [u8; MAX_NUM_OPERATING_POINTS],
  /// `seq_tier` in the spec. One bit: 0 or 1.
  pub tier: [usize; MAX_NUM_OPERATING_POINTS],
  pub film_grain_params_present: bool,
  pub timing_info_present: bool,
  pub tiling: TilingInfo,
  pub time_base: Rational,
}

impl Sequence {
  /// # Panics
  ///
  /// Panics if the resulting tile sizes would be too large.
  pub fn new(config: &EncoderConfig) -> Sequence {
    let width_bits = 32 - (config.width as u32).leading_zeros();
    let height_bits = 32 - (config.height as u32).leading_zeros();
    assert!(width_bits <= 16);
    assert!(height_bits <= 16);

    let profile = if config.bit_depth == 12
      || config.chroma_sampling == ChromaSampling::Cs422
    {
      2
    } else {
      u8::from(config.chroma_sampling == ChromaSampling::Cs444)
    };

    let operating_point_idc: [u16; MAX_NUM_OPERATING_POINTS] =
      [0; MAX_NUM_OPERATING_POINTS];
    let level_idx: [u8; MAX_NUM_OPERATING_POINTS] =
      if let Some(level_idx) = config.level_idx {
        [level_idx; MAX_NUM_OPERATING_POINTS]
      } else {
        [31; MAX_NUM_OPERATING_POINTS]
      };
    let tier: [usize; MAX_NUM_OPERATING_POINTS] =
      [0; MAX_NUM_OPERATING_POINTS];

    // Restoration filters are not useful for very small frame sizes,
    // so disable them in that case.
    let enable_restoration_filters = config.width >= 32 && config.height >= 32;
    let use_128x128_superblock = false;

    let frame_rate = config.frame_rate();
    let sb_size_log2 = Self::sb_size_log2(use_128x128_superblock);

    let mut tiling = TilingInfo::from_target_tiles(
      sb_size_log2,
      config.width,
      config.height,
      frame_rate,
      TilingInfo::tile_log2(1, config.tile_cols).unwrap(),
      TilingInfo::tile_log2(1, config.tile_rows).unwrap(),
      config.chroma_sampling == ChromaSampling::Cs422,
    );

    if config.tiles > 0 {
      let mut tile_rows_log2 = 0;
      let mut tile_cols_log2 = 0;
      while (tile_rows_log2 < tiling.max_tile_rows_log2)
        || (tile_cols_log2 < tiling.max_tile_cols_log2)
      {
        tiling = TilingInfo::from_target_tiles(
          sb_size_log2,
          config.width,
          config.height,
          frame_rate,
          tile_cols_log2,
          tile_rows_log2,
          config.chroma_sampling == ChromaSampling::Cs422,
        );

        if tiling.rows * tiling.cols >= config.tiles {
          break;
        };

        if ((tiling.tile_height_sb >= tiling.tile_width_sb)
          && (tiling.tile_rows_log2 < tiling.max_tile_rows_log2))
          || (tile_cols_log2 >= tiling.max_tile_cols_log2)
        {
          tile_rows_log2 += 1;
        } else {
          tile_cols_log2 += 1;
        }
      }
    }

    Sequence {
      tiling,
      profile,
      num_bits_width: width_bits,
      num_bits_height: height_bits,
      bit_depth: config.bit_depth,
      chroma_sampling: config.chroma_sampling,
      chroma_sample_position: config.chroma_sample_position,
      pixel_range: config.pixel_range,
      color_description: config.color_description,
      mastering_display: config.mastering_display,
      content_light: config.content_light,
      max_frame_width: config.width as u32,
      max_frame_height: config.height as u32,
      frame_id_numbers_present_flag: false,
      frame_id_length: FRAME_ID_LENGTH,
      delta_frame_id_length: DELTA_FRAME_ID_LENGTH,
      use_128x128_superblock,
      // Deep groups reference frames up to 127 frames away (see
      //  `api::deep`), so they use the maximum of 8 order hint bits.
      order_hint_bits_minus_1: if config.deep_pyramids && !config.low_latency {
        7
      } else {
        5
      },
      force_screen_content_tools: if config.still_picture {
        2
      } else {
        u32::from(config.palette)
      },
      force_integer_mv: 2,
      still_picture: config.still_picture,
      reduced_still_picture_hdr: config.still_picture,
      enable_filter_intra: config.filter_intra,
      enable_intra_edge_filter: true,
      enable_interintra_compound: config.compound_modes
        && !config.still_picture,
      enable_masked_compound: config.compound_modes && !config.still_picture,
      enable_dual_filter: config.switchable_filters && !config.still_picture,
      enable_order_hint: !config.still_picture,
      enable_jnt_comp: config.compound_modes && !config.still_picture,
      enable_ref_frame_mvs: config.temporal_mv && !config.still_picture,
      enable_warped_motion: config.motion_modes && !config.still_picture,
      enable_superres: false,
      enable_cdef: config.speed_settings.cdef && enable_restoration_filters,
      enable_restoration: config.speed_settings.lrf
        && enable_restoration_filters,
      enable_large_lru: true,
      enable_delayed_loopfilter_rdo: true,
      operating_points_cnt_minus_1: 0,
      operating_point_idc,
      display_model_info_present_flag: false,
      decoder_model_info_present_flag: false,
      level_idx,
      tier,
      film_grain_params_present: config.film_grain > 0
        || config
          .film_grain_params
          .as_ref()
          .map(|entries| !entries.is_empty())
          .unwrap_or(false),
      timing_info_present: config.enable_timing_info,
      time_base: config.time_base,
    }
  }

  pub const fn get_relative_dist(&self, a: u32, b: u32) -> i32 {
    let diff = a as i32 - b as i32;
    let m = 1 << self.order_hint_bits_minus_1;
    (diff & (m - 1)) - (diff & m)
  }

  #[inline(always)]
  const fn sb_size_log2(use_128x128_superblock: bool) -> usize {
    6 + (use_128x128_superblock as usize)
  }
}

#[derive(Debug, Clone)]
pub struct FrameState<T: Pixel> {
  pub sb_size_log2: usize,
  pub input: Arc<Frame<T>>,
  // The packet uses this source after its coded reconstruction is complete.
  pub(crate) unfiltered_input: Option<Arc<Frame<T>>>,
  pub input_hres: Arc<Plane<T>>, // half-resolution version of input luma
  pub input_qres: Arc<Plane<T>>, // quarter-resolution version of input luma
  pub rec: Arc<Frame<T>>,
  pub cdfs: CDFContext,
  pub context_update_tile_id: usize, // tile id used for the CDFontext
  pub max_tile_size_bytes: u32,
  pub deblock: DeblockState,
  pub segmentation: SegmentationState,
  pub restoration: RestorationState,
  // Because we only reference these within a tile context,
  // these are stored per-tile for easier access.
  pub frame_me_stats: RefMEStats,
  pub(crate) saved_field: Option<Arc<crate::temporal_mv::SavedField>>,
  pub enc_stats: EncoderStats,
  pub(crate) intra_coded_area: Option<u8>,
  /// For each block size, the final blocks that could use OBMC, by whether
  /// they do. libaom: rd_counts.obmc_used
  pub(crate) obmc_used: [[u32; 2]; BlockSize::BLOCK_SIZES_ALL],
}

impl<T: Pixel> FrameState<T> {
  pub fn new(fi: &FrameInvariants<T>) -> Self {
    // TODO(negge): Use fi.cfg.chroma_sampling when we store VideoDetails in FrameInvariants
    FrameState::new_with_frame(
      fi,
      Arc::new(Frame::new(fi.width, fi.height, fi.sequence.chroma_sampling)),
    )
  }

  /// Similar to [`FrameState::new_with_frame`], but takes an `me_stats`
  /// and `rec` to enable reusing the same underlying allocations to create
  /// a `FrameState`
  ///
  /// This function primarily exists for [`estimate_inter_costs`], and so
  /// it does not create hres or qres versions of `frame` as downscaling is
  /// somewhat expensive and are not needed for [`estimate_inter_costs`].
  pub fn new_with_frame_and_me_stats_and_rec(
    fi: &FrameInvariants<T>, frame: Arc<Frame<T>>, me_stats: RefMEStats,
    rec: Arc<Frame<T>>,
  ) -> Self {
    let rs = RestorationState::new(fi, &frame);

    let hres = Plane::new(0, 0, 0, 0, 0, 0);
    let qres = Plane::new(0, 0, 0, 0, 0, 0);

    Self {
      sb_size_log2: fi.sb_size_log2(),
      input: frame,
      unfiltered_input: None,
      input_hres: Arc::new(hres),
      input_qres: Arc::new(qres),
      rec,
      cdfs: CDFContext::new(0),
      context_update_tile_id: 0,
      max_tile_size_bytes: 0,
      deblock: DeblockState {
        sharpness: crate::sah_tune::deblock_sharpness(&fi.config),
        ..Default::default()
      },
      segmentation: Default::default(),
      restoration: rs,
      frame_me_stats: me_stats,
      enc_stats: Default::default(),
      obmc_used: [[0; 2]; BlockSize::BLOCK_SIZES_ALL],
      saved_field: Default::default(),
      intra_coded_area: None,
    }
  }

  pub fn new_with_frame(
    fi: &FrameInvariants<T>, frame: Arc<Frame<T>>,
  ) -> Self {
    let rs = RestorationState::new(fi, &frame);
    let luma_width = frame.planes[0].cfg.width;
    let luma_height = frame.planes[0].cfg.height;

    // Only motion search reads the downscaled luma, and a still picture
    // has none.
    let (hres, qres) = if fi.sequence.still_picture {
      (Plane::new(0, 0, 0, 0, 0, 0), Plane::new(0, 0, 0, 0, 0, 0))
    } else {
      let hres = frame.planes[0].downsampled(fi.width, fi.height);
      let qres = hres.downsampled(fi.width, fi.height);
      (hres, qres)
    };

    Self {
      sb_size_log2: fi.sb_size_log2(),
      input: frame,
      unfiltered_input: None,
      input_hres: Arc::new(hres),
      input_qres: Arc::new(qres),
      rec: Arc::new(Frame::new(
        luma_width,
        luma_height,
        fi.sequence.chroma_sampling,
      )),
      cdfs: CDFContext::new(0),
      context_update_tile_id: 0,
      max_tile_size_bytes: 0,
      deblock: DeblockState {
        sharpness: crate::sah_tune::deblock_sharpness(&fi.config),
        ..Default::default()
      },
      segmentation: Default::default(),
      restoration: rs,
      // A still picture is one key frame: no block is inter coded and no
      // later frame reads these stats, so they stay empty.
      frame_me_stats: if fi.sequence.still_picture {
        FrameMEStats::new_arc_array(0, 0)
      } else {
        FrameMEStats::new_arc_array(fi.w_in_b, fi.h_in_b)
      },
      enc_stats: Default::default(),
      obmc_used: [[0; 2]; BlockSize::BLOCK_SIZES_ALL],
      saved_field: Default::default(),
      intra_coded_area: None,
    }
  }

  pub fn apply_tile_state_mut<F, R>(&mut self, f: F) -> R
  where
    F: FnOnce(&mut TileStateMut<'_, T>) -> R,
  {
    let PlaneConfig { width, height, .. } = self.rec.planes[0].cfg;
    let sbo_0 = PlaneSuperBlockOffset(SuperBlockOffset { x: 0, y: 0 });
    let frame_me_stats = self.frame_me_stats.clone();
    let frame_me_stats = &mut *frame_me_stats.write().expect("poisoned lock");
    let ts = &mut TileStateMut::new(
      self,
      sbo_0,
      self.sb_size_log2,
      width,
      height,
      &mut frame_me_stats[..],
    );

    f(ts)
  }
}

#[derive(Copy, Clone, Debug)]
pub struct DeblockState {
  pub levels: [u8; MAX_PLANES + 1], // Y vertical edges, Y horizontal, U, V
  pub sharpness: u8,
  pub deltas_enabled: bool,
  pub delta_updates_enabled: bool,
  pub ref_deltas: [i8; REF_FRAMES],
  pub mode_deltas: [i8; 2],
  pub block_deltas_enabled: bool,
  pub block_delta_shift: u8,
  pub block_delta_multi: bool,
}

impl Default for DeblockState {
  fn default() -> Self {
    DeblockState {
      levels: [8, 8, 4, 4],
      sharpness: 0,
      deltas_enabled: false, // requires delta_q_enabled
      delta_updates_enabled: false,
      ref_deltas: [1, 0, 0, 0, 0, -1, -1, -1],
      mode_deltas: [0, 0],
      block_deltas_enabled: false,
      block_delta_shift: 0,
      block_delta_multi: false,
    }
  }
}

#[derive(Copy, Clone, Debug, Default)]
pub struct SegmentationState {
  pub enabled: bool,
  pub update_data: bool,
  pub update_map: bool,
  pub preskip: bool,
  pub last_active_segid: u8,
  pub features: [[bool; SegLvl::SEG_LVL_MAX as usize]; 8],
  pub data: [[i16; SegLvl::SEG_LVL_MAX as usize]; 8],
  pub threshold: [DistortionScale; 7],
  pub min_segment: u8,
  pub max_segment: u8,
}

impl SegmentationState {
  // libaom: write_skip_mode checks block dimensions and preskip segment features.
  pub(crate) fn permits_skip_mode(
    &self, segment: u8, bsize: BlockSize,
  ) -> bool {
    let features = &self.features[segment as usize];
    bsize.width_mi().min(bsize.height_mi()) >= 2
      && (!self.enabled
        || !(features[SegLvl::SEG_LVL_SKIP as usize]
          || features[SegLvl::SEG_LVL_REF_FRAME as usize]
          || features[SegLvl::SEG_LVL_GLOBALMV as usize]))
  }

  #[profiling::function]
  pub fn update_threshold(&mut self, base_q_idx: u8, bd: usize) {
    let base_ac_q = ac_q(base_q_idx, 0, bd).get() as u64;
    let real_ac_q = ArrayVec::<_, MAX_SEGMENTS>::from_iter(
      self.data[..=self.max_segment as usize].iter().map(|data| {
        ac_q(base_q_idx, data[SegLvl::SEG_LVL_ALT_Q as usize] as i8, bd).get()
          as u64
      }),
    );
    self.threshold.fill(DistortionScale(0));
    for ((q1, q2), threshold) in
      real_ac_q.iter().skip(1).zip(&real_ac_q).zip(&mut self.threshold)
    {
      *threshold = DistortionScale::new(base_ac_q.pow(2), q1 * q2);
    }
  }

  #[cfg(feature = "dump_lookahead_data")]
  pub fn dump_threshold(
    &self, data_location: std::path::PathBuf, input_frameno: u64,
  ) {
    use byteorder::{NativeEndian, WriteBytesExt};
    let file_name = format!("{:010}-thresholds", input_frameno);
    let max_segment = self.max_segment;
    // dynamic allocation: debugging only
    let mut buf = vec![];
    buf.write_u64::<NativeEndian>(max_segment as u64).unwrap();
    for &v in &self.threshold[..max_segment as usize] {
      buf.write_u32::<NativeEndian>(v.0).unwrap();
    }
    ::std::fs::write(data_location.join(file_name).with_extension("bin"), buf)
      .unwrap();
  }
}

// Frame Invariants are invariant inside a frame
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct FrameInvariants<T: Pixel> {
  pub sequence: Arc<Sequence>,
  pub config: Arc<EncoderConfig>,
  pub width: usize,
  pub height: usize,
  pub render_width: u32,
  pub render_height: u32,
  pub frame_size_override_flag: bool,
  pub render_and_frame_size_different: bool,
  pub sb_width: usize,
  pub sb_height: usize,
  pub w_in_b: usize,
  pub h_in_b: usize,
  pub input_frameno: u64,
  pub order_hint: u32,
  pub show_frame: bool,
  pub showable_frame: bool,
  pub error_resilient: bool,
  pub intra_only: bool,
  pub allow_high_precision_mv: bool,
  pub frame_type: FrameType,
  pub frame_to_show_map_idx: u32,
  pub use_reduced_tx_set: bool,
  pub reference_mode: ReferenceMode,
  pub use_prev_frame_mvs: bool,
  pub partition_range: PartitionRange,
  pub globalmv_transformation_type: [GlobalMVMode; INTER_REFS_PER_FRAME],
  pub global_motion: [GlobalMotion; INTER_REFS_PER_FRAME],
  pub num_tg: usize,
  pub large_scale_tile: bool,
  pub disable_cdf_update: bool,
  pub allow_screen_content_tools: u32,
  pub force_integer_mv: u32,
  pub primary_ref_frame: u32,
  pub refresh_frame_flags: u32, // a bitmask that specifies which
  // reference frame slots will be updated with the current frame
  // after it is decoded.
  pub allow_intrabc: bool,
  pub use_ref_frame_mvs: bool,
  pub(crate) projected_field: Option<Arc<crate::temporal_mv::ProjectedField>>,
  pub(crate) skip_mode_refs: Option<[RefType; 2]>,
  pub is_filter_switchable: bool,
  pub is_motion_mode_switchable: bool,
  pub disable_frame_end_update_cdf: bool,
  pub allow_warped_motion: bool,
  pub cdef_search_method: CDEFSearchMethod,
  pub cdef_damping: u8,
  pub cdef_bits: u8,
  pub cdef_y_strengths: [u8; 8],
  pub cdef_uv_strengths: [u8; 8],
  pub delta_q_present: bool,
  /// Per-superblock quantizers when variance boost codes delta-q.
  pub sb_quantizers: Option<Arc<crate::variance_boost::SbQuantizers>>,
  /// Source AC energies for the psychovisual distortion term.
  pub psy_source: Option<Arc<crate::ac_bias::SourceEnergy>>,
  /// Superblock results of the temporal dependency model, for frames whose
  /// superblock quantizers and lambdas follow it.
  pub tpl_model: Option<Arc<crate::variance_boost::TplSbModel>>,
  pub ref_frames: [u8; INTER_REFS_PER_FRAME],
  pub ref_frame_sign_bias: [bool; INTER_REFS_PER_FRAME],
  pub rec_buffer: ReferenceFramesSet<T>,
  pub base_q_idx: u8,
  pub(crate) qm_levels: [u8; 3],
  pub dc_delta_q: [i8; 3],
  pub ac_delta_q: [i8; 3],
  pub lambda: f64,
  pub me_lambda: f64,
  pub dist_scale: [DistortionScale; 3],
  pub me_range_scale: u8,
  pub use_tx_domain_distortion: bool,
  pub use_tx_domain_rate: bool,
  pub idx_in_group_output: u64,
  pub pyramid_level: u64,
  /// The level of the default 4-frame pyramid that selects the frame's
  ///  sub-type for quantizer selection and rate control; the pyramid level,
  ///  except in deep groups (see `api::deep::rc_level`).
  pub(crate) rc_level: u64,
  /// The length of the deep group holding the frame and the frame's
  ///  position in it, for frames of deep groups.
  pub(crate) deep_group: Option<(u64, u64)>,
  pub enable_early_exit: bool,
  pub tx_mode_select: bool,
  pub enable_inter_txfm_split: bool,
  pub default_filter: FilterMode,
  pub enable_segmentation: bool,
  pub t35_metadata: Box<[T35]>,
  pub(crate) source_grain: Option<Arc<GrainTableSegment>>,
  /// Target CPU feature level.
  pub cpu_feature_level: crate::cpu_features::CpuFeatureLevel,
  /// Statistics of earlier frames that prune this frame's search.
  pub motion_stats: crate::motion_stats::FrameMotionStats,

  // These will be set if this is a coded (non-SEF) frame.
  // We do not need them for SEFs.
  pub coded_frame_data: Option<CodedFrameData<T>>,
}

/// These frame invariants are only used on coded frames, i.e. non-SEFs.
/// They are stored separately to avoid useless allocations
/// when we do not need them.
///
/// Currently this consists only of lookahaed data.
/// This may change in the future.
#[derive(Debug, Clone)]
pub struct CodedFrameData<T: Pixel> {
  /// The lookahead version of `rec_buffer`, used for storing and propagating
  /// the original reference frames (rather than reconstructed ones). The
  /// lookahead uses both `rec_buffer` and `lookahead_rec_buffer`, where
  /// `rec_buffer` contains the current frame's reference frames and
  /// `lookahead_rec_buffer` contains the next frame's reference frames.
  pub lookahead_rec_buffer: ReferenceFramesSet<T>,
  /// Frame width in importance blocks.
  pub w_in_imp_b: usize,
  /// Frame height in importance blocks.
  pub h_in_imp_b: usize,
  /// Intra prediction cost estimations for each importance block.
  pub lookahead_intra_costs: Box<[u32]>,
  /// Future importance values for each importance block. That is, a value
  /// indicating how much future frames depend on the block (for example, via
  /// inter-prediction).
  pub block_importances: Box<[f32]>,
  /// Pre-computed `distortion_scale`.
  pub distortion_scales: Box<[DistortionScale]>,
  /// Pre-computed `activity_scale`.
  pub activity_scales: Box<[DistortionScale]>,
  pub activity_mask: ActivityMask,
  /// Combined metric of activity and distortion
  pub spatiotemporal_scores: Box<[DistortionScale]>,
  /// Coefficient optimisation lambda factors (1/128) for each 64x64 block,
  /// or empty for none.
  pub(crate) sb_lambda_factors: Box<[u8]>,
  /// Coefficient optimisation raises lambda when references are mostly inter.
  pub(crate) ref_intra_lambda: bool,
}

impl<T: Pixel> CodedFrameData<T> {
  pub fn new(fi: &FrameInvariants<T>) -> CodedFrameData<T> {
    // Width and height are padded to 8×8 block size.
    let w_in_imp_b = fi.w_in_b / 2;
    let h_in_imp_b = fi.h_in_b / 2;

    CodedFrameData {
      lookahead_rec_buffer: ReferenceFramesSet::new(),
      w_in_imp_b,
      h_in_imp_b,
      // This is never used before it is assigned
      lookahead_intra_costs: Box::new([]),
      // dynamic allocation: once per frame
      block_importances: vec![0.; w_in_imp_b * h_in_imp_b].into_boxed_slice(),
      distortion_scales: vec![
        DistortionScale::default();
        w_in_imp_b * h_in_imp_b
      ]
      .into_boxed_slice(),
      activity_scales: vec![
        DistortionScale::default();
        w_in_imp_b * h_in_imp_b
      ]
      .into_boxed_slice(),
      activity_mask: Default::default(),
      spatiotemporal_scores: Default::default(),
      sb_lambda_factors: Box::new([]),
      ref_intra_lambda: false,
    }
  }

  // Assumes that we have already computed activity scales and distortion scales
  // Returns -0.5 log2(mean(scale))
  #[profiling::function]
  pub fn compute_spatiotemporal_scores(&mut self) -> i64 {
    let mut scores = self
      .distortion_scales
      .iter()
      .zip(self.activity_scales.iter())
      .map(|(&d, &a)| d * a)
      .collect::<Box<_>>();

    let inv_mean = DistortionScale::inv_mean(&scores);

    for score in scores.iter_mut() {
      *score *= inv_mean;
    }

    for scale in self.distortion_scales.iter_mut() {
      *scale *= inv_mean;
    }

    self.spatiotemporal_scores = scores;

    inv_mean.blog64() >> 1
  }

  // Assumes that we have already computed distortion_scales
  // Returns -0.5 log2(mean(scale))
  #[profiling::function]
  pub fn compute_temporal_scores(&mut self) -> i64 {
    let inv_mean = DistortionScale::inv_mean(&self.distortion_scales);
    for scale in self.distortion_scales.iter_mut() {
      *scale *= inv_mean;
    }
    self.spatiotemporal_scores.clone_from(&self.distortion_scales);
    inv_mean.blog64() >> 1
  }

  #[cfg(feature = "dump_lookahead_data")]
  pub fn dump_scales(
    &self, data_location: std::path::PathBuf, scales: Scales,
    input_frameno: u64,
  ) {
    use byteorder::{NativeEndian, WriteBytesExt};
    let file_name = format!(
      "{:010}-{}",
      input_frameno,
      match scales {
        Scales::ActivityScales => "activity_scales",
        Scales::DistortionScales => "distortion_scales",
        Scales::SpatiotemporalScales => "spatiotemporal_scales",
      }
    );
    // dynamic allocation: debugging only
    let mut buf = vec![];
    buf.write_u64::<NativeEndian>(self.w_in_imp_b as u64).unwrap();
    buf.write_u64::<NativeEndian>(self.h_in_imp_b as u64).unwrap();
    for &v in match scales {
      Scales::ActivityScales => &self.activity_scales[..],
      Scales::DistortionScales => &self.distortion_scales[..],
      Scales::SpatiotemporalScales => &self.spatiotemporal_scores[..],
    } {
      buf.write_u32::<NativeEndian>(v.0).unwrap();
    }
    ::std::fs::write(data_location.join(file_name).with_extension("bin"), buf)
      .unwrap();
  }
}

#[cfg(feature = "dump_lookahead_data")]
pub enum Scales {
  ActivityScales,
  DistortionScales,
  SpatiotemporalScales,
}

pub(crate) const fn pos_to_lvl(pos: u64, pyramid_depth: u64) -> u64 {
  // Derive level within pyramid for a frame with a given coding order position
  // For example, with a pyramid of depth 2, the 2 least significant bits of the
  // position determine the level:
  // 00 -> 0
  // 01 -> 2
  // 10 -> 1
  // 11 -> 2
  pyramid_depth - (pos | (1 << pyramid_depth)).trailing_zeros() as u64
}

fn allows_eighth_pel(
  qidx: u8, pixels: u64, reference_areas: impl FnOnce() -> [Option<u8>; 2],
) -> bool {
  // SAH: svt_aom_derive_input_resolution, svt_aom_sig_deriv_mode_decision_config_default.
  const INPUT_SIZE_480P_THRESHOLD: u64 = 0xa1400;
  const HIGH_PRECISION_Q0: u8 = 128;
  const HIGH_PRECISION_Q1: u8 = 196;
  const HIGH_PRECISION_REF_PERCENT: u8 = 50;
  pixels < INPUT_SIZE_480P_THRESHOLD
    && (qidx < HIGH_PRECISION_Q0
      || qidx < HIGH_PRECISION_Q1 && {
        // SAH: get_ref_hp_percentage. Omit intra references from the rounded-down mean.
        let percentage = match reference_areas() {
          [Some(a), Some(b)] => (a + b) / 2,
          [a, b] => a.or(b).unwrap_or(0),
        };
        percentage > HIGH_PRECISION_REF_PERCENT
      })
}

impl<T: Pixel> FrameInvariants<T> {
  #[allow(clippy::erasing_op, clippy::identity_op)]
  /// # Panics
  ///
  /// - If the size of `T` does not match the sequence's bit depth
  pub fn new(config: Arc<EncoderConfig>, sequence: Arc<Sequence>) -> Self {
    assert!(
      sequence.bit_depth <= mem::size_of::<T>() * 8,
      "bit depth cannot fit into u8"
    );

    let (width, height) = (config.width, config.height);
    let frame_size_override_flag = width as u32 != sequence.max_frame_width
      || height as u32 != sequence.max_frame_height;

    let (render_width, render_height) = config.render_size();
    let render_and_frame_size_different =
      render_width != width || render_height != height;

    // libaom: av1_get_ext_tx_set_type with reduced_tx_set_used = 0
    let use_reduced_tx_set =
      config.speed_settings.transform.reduced_tx_set && !config.tx_search;
    // The psychovisual term needs the reconstruction in the pixel domain.
    let use_tx_domain_distortion = config.tune == Tune::Psnr
      && config.speed_settings.transform.tx_domain_distortion
      && !config.psy_rd;
    let use_tx_domain_rate = config.speed_settings.transform.tx_domain_rate;

    let w_in_b = 2 * config.width.align_power_of_two_and_shift(3); // MiCols, ((width+7)/8)<<3 >> MI_SIZE_LOG2
    let h_in_b = 2 * config.height.align_power_of_two_and_shift(3); // MiRows, ((height+7)/8)<<3 >> MI_SIZE_LOG2

    Self {
      width,
      height,
      render_width: render_width as u32,
      render_height: render_height as u32,
      frame_size_override_flag,
      render_and_frame_size_different,
      sb_width: width.align_power_of_two_and_shift(6),
      sb_height: height.align_power_of_two_and_shift(6),
      w_in_b,
      h_in_b,
      input_frameno: 0,
      order_hint: 0,
      show_frame: true,
      showable_frame: !sequence.reduced_still_picture_hdr,
      error_resilient: false,
      intra_only: true,
      allow_high_precision_mv: false,
      frame_type: FrameType::KEY,
      frame_to_show_map_idx: 0,
      use_reduced_tx_set,
      reference_mode: ReferenceMode::SINGLE,
      use_prev_frame_mvs: false,
      partition_range: config.speed_settings.partition.partition_range,
      globalmv_transformation_type: [GlobalMVMode::IDENTITY;
        INTER_REFS_PER_FRAME],
      global_motion: [GlobalMotion::IDENTITY; INTER_REFS_PER_FRAME],
      num_tg: 1,
      large_scale_tile: false,
      disable_cdf_update: false,
      allow_screen_content_tools: sequence.force_screen_content_tools,
      force_integer_mv: 1,
      primary_ref_frame: PRIMARY_REF_NONE,
      refresh_frame_flags: ALL_REF_FRAMES_MASK,
      allow_intrabc: false,
      use_ref_frame_mvs: false,
      projected_field: None,
      skip_mode_refs: None,
      is_filter_switchable: sequence.enable_dual_filter,
      // Lets each inter block signal its motion mode.
      is_motion_mode_switchable: config.motion_modes && !config.still_picture,
      disable_frame_end_update_cdf: sequence.reduced_still_picture_hdr,
      allow_warped_motion: false,
      cdef_search_method: if config.cdef_search && sequence.enable_cdef {
        CDEFSearchMethod::FullSearch
      } else {
        CDEFSearchMethod::PickFromQ
      },
      cdef_damping: 3,
      cdef_bits: 0,
      cdef_y_strengths: [0; 8],
      cdef_uv_strengths: [0; 8],
      delta_q_present: false,
      sb_quantizers: None,
      psy_source: None,
      tpl_model: None,
      ref_frames: [0; INTER_REFS_PER_FRAME],
      ref_frame_sign_bias: [false; INTER_REFS_PER_FRAME],
      rec_buffer: ReferenceFramesSet::new(),
      base_q_idx: config.quantizer as u8,
      qm_levels: quant_matrix_levels(
        config.quantizer as u8,
        [0; 3],
        config.quant_matrices,
      ),
      dc_delta_q: [0; 3],
      ac_delta_q: [0; 3],
      lambda: 0.0,
      dist_scale: Default::default(),
      me_lambda: 0.0,
      me_range_scale: 1,
      use_tx_domain_distortion,
      use_tx_domain_rate,
      idx_in_group_output: 0,
      pyramid_level: 0,
      deep_group: None,
      rc_level: 0,
      enable_early_exit: true,
      tx_mode_select: false,
      default_filter: FilterMode::REGULAR,
      cpu_feature_level: Default::default(),
      motion_stats: Default::default(),
      enable_segmentation: config.speed_settings.segmentation
        != SegmentationLevel::Disabled
        // With variance boost the quantizer follows the reference's
        // per-superblock derivation only.
        && !config.variance_boost,
      enable_inter_txfm_split: config
        .speed_settings
        .transform
        .enable_inter_tx_split,
      t35_metadata: Box::new([]),
      source_grain: None,
      sequence,
      config,
      coded_frame_data: None,
    }
  }

  pub fn new_key_frame(
    config: Arc<EncoderConfig>, sequence: Arc<Sequence>,
    gop_input_frameno_start: u64, t35_metadata: Box<[T35]>,
  ) -> Self {
    let tx_mode_select =
      config.speed_settings.transform.rdo_tx_decision || config.tx_search;
    let mut fi = Self::new(config, sequence);
    fi.input_frameno = gop_input_frameno_start;
    fi.tx_mode_select = tx_mode_select;
    fi.coded_frame_data = Some(CodedFrameData::new(&fi));
    fi.t35_metadata = t35_metadata;
    fi
  }

  /// Returns the created `FrameInvariants`, or `None` if this should be
  /// a placeholder frame.
  pub(crate) fn new_inter_frame(
    previous_coded_fi: &Self, inter_cfg: &InterConfig,
    gop_input_frameno_start: u64, output_frameno_in_gop: u64,
    next_keyframe_input_frameno: u64, error_resilient: bool,
    t35_metadata: Box<[T35]>,
  ) -> Option<Self> {
    let input_frameno = inter_cfg
      .get_input_frameno(output_frameno_in_gop, gop_input_frameno_start);
    if input_frameno >= next_keyframe_input_frameno {
      // This is an invalid frame. We set it as a placeholder in the FI list.
      return None;
    }

    // We have this special thin clone method to avoid cloning the
    // quite large lookahead data for SEFs, when it is not needed.
    let mut fi = previous_coded_fi.clone_without_coded_data();
    fi.intra_only = false;
    fi.force_integer_mv = 0; // note: should be 1 if fi.intra_only is true
    fi.idx_in_group_output =
      inter_cfg.get_idx_in_group_output(output_frameno_in_gop);
    // SAH: svt_aom_sig_deriv_mode_decision_config, TX_MODE_SELECT when
    // txs_level is set
    fi.tx_mode_select = fi.enable_inter_txfm_split || fi.config.tx_search;

    let show_existing_frame =
      inter_cfg.get_show_existing_frame(fi.idx_in_group_output);
    if !show_existing_frame {
      fi.coded_frame_data.clone_from(&previous_coded_fi.coded_frame_data);
    }

    fi.order_hint =
      inter_cfg.get_order_hint(output_frameno_in_gop, fi.idx_in_group_output);

    fi.pyramid_level = inter_cfg.get_level(fi.idx_in_group_output);
    fi.rc_level = fi.pyramid_level;

    fi.frame_type = if (inter_cfg.switch_frame_interval > 0)
      && (output_frameno_in_gop % inter_cfg.switch_frame_interval == 0)
      && (fi.pyramid_level == 0)
    {
      FrameType::SWITCH
    } else {
      FrameType::INTER
    };
    fi.error_resilient =
      if fi.frame_type == FrameType::SWITCH { true } else { error_resilient };

    fi.use_ref_frame_mvs =
      fi.sequence.enable_ref_frame_mvs && !fi.error_resilient;
    // AV1: allow_warped_motion is coded only without error resilience.
    fi.allow_warped_motion =
      fi.sequence.enable_warped_motion && !fi.error_resilient;
    fi.frame_size_override_flag = if fi.frame_type == FrameType::SWITCH {
      true
    } else if fi.sequence.reduced_still_picture_hdr {
      false
    } else if fi.frame_type == FrameType::INTER
      && !fi.error_resilient
      && fi.render_and_frame_size_different
    {
      // force frame_size_with_refs() code path if render size != frame size
      true
    } else {
      fi.width as u32 != fi.sequence.max_frame_width
        || fi.height as u32 != fi.sequence.max_frame_height
    };

    // this is the slot that the current frame is going to be saved into
    let slot_idx = inter_cfg.get_slot_idx(fi.pyramid_level, fi.order_hint);
    fi.show_frame = inter_cfg.get_show_frame(fi.idx_in_group_output);
    fi.t35_metadata = if fi.show_frame { t35_metadata } else { Box::new([]) };
    fi.frame_to_show_map_idx = slot_idx;
    fi.refresh_frame_flags = if fi.frame_type == FrameType::SWITCH {
      ALL_REF_FRAMES_MASK
    } else if fi.is_show_existing_frame() {
      0
    } else {
      1 << slot_idx
    };

    let second_ref_frame =
      if fi.idx_in_group_output == 0 { LAST2_FRAME } else { ALTREF_FRAME };
    let ref_in_previous_group = LAST3_FRAME;

    // reuse probability estimates from previous frames only in top level frames
    fi.primary_ref_frame = if fi.error_resilient || (fi.pyramid_level > 2) {
      PRIMARY_REF_NONE
    } else {
      (ref_in_previous_group.to_index()) as u32
    };

    if fi.pyramid_level == 0 {
      // level 0 has no forward references
      // default to last P frame
      fi.ref_frames = [
        // calculations done relative to the slot_idx for this frame.
        // the last four frames can be found by subtracting from the current slot_idx
        // add 4 to prevent underflow
        // TODO: maybe use order_hint here like in get_slot_idx?
        // this is the previous P frame
        (slot_idx + 4 - 1) as u8 % 4
          ; INTER_REFS_PER_FRAME];
      if inter_cfg.multiref {
        // use the second-previous p frame as a second reference frame
        fi.ref_frames[second_ref_frame.to_index()] =
          (slot_idx + 4 - 2) as u8 % 4;
      }
    } else {
      debug_assert!(inter_cfg.multiref);

      // fill in defaults
      // default to backwards reference in lower level
      fi.ref_frames = [{
        let oh = fi.order_hint
          - (inter_cfg.group_input_len as u32 >> fi.pyramid_level);
        let lvl1 = pos_to_lvl(oh as u64, inter_cfg.pyramid_depth);
        if lvl1 == 0 {
          ((oh >> inter_cfg.pyramid_depth) % 4) as u8
        } else {
          3 + lvl1 as u8
        }
      }; INTER_REFS_PER_FRAME];
      // use forward reference in lower level as a second reference frame
      fi.ref_frames[second_ref_frame.to_index()] = {
        let oh = fi.order_hint
          + (inter_cfg.group_input_len as u32 >> fi.pyramid_level);
        let lvl2 = pos_to_lvl(oh as u64, inter_cfg.pyramid_depth);
        if lvl2 == 0 {
          ((oh >> inter_cfg.pyramid_depth) % 4) as u8
        } else {
          3 + lvl2 as u8
        }
      };
      // use a reference to the previous frame in the same level
      // (horizontally) as a third reference
      fi.ref_frames[ref_in_previous_group.to_index()] = slot_idx as u8;
    }

    fi.set_ref_frame_sign_bias();

    fi.reference_mode = if inter_cfg.multiref && fi.idx_in_group_output != 0 {
      ReferenceMode::SELECT
    } else {
      ReferenceMode::SINGLE
    };
    fi.input_frameno = input_frameno;
    fi.me_range_scale = (inter_cfg.group_input_len >> fi.pyramid_level) as u8;

    if fi.config.film_grain == 0 && (fi.show_frame || fi.showable_frame) {
      let cur_frame_time = fi.frame_timestamp();
      // Increment the film grain seed for the next frame
      if let Some(params) =
        Arc::make_mut(&mut fi.config).get_film_grain_mut_at(cur_frame_time)
      {
        params.random_seed = params.random_seed.wrapping_add(3248);
        if params.random_seed == 0 {
          params.random_seed = DEFAULT_GRAIN_SEED;
        }
      }
    }

    Some(fi)
  }

  /// Creates the `FrameInvariants` of a frame planned in a deep group.
  /// `order_hint` is relative to the start of the keyframe group.
  pub(crate) fn new_deep_inter_frame(
    previous_coded_fi: &Self, frame: &crate::api::deep::DeepFrame,
    order_hint: u32, error_resilient: bool, t35_metadata: Box<[T35]>,
  ) -> Self {
    let mut fi = previous_coded_fi.clone_without_coded_data();
    fi.intra_only = false;
    fi.force_integer_mv = 0; // note: should be 1 if fi.intra_only is true
    fi.idx_in_group_output = frame.idx_in_group_output;
    // SAH: svt_aom_sig_deriv_mode_decision_config, TX_MODE_SELECT when
    // txs_level is set
    fi.tx_mode_select = fi.enable_inter_txfm_split || fi.config.tx_search;
    if !frame.show_existing_frame {
      fi.coded_frame_data.clone_from(&previous_coded_fi.coded_frame_data);
    }
    fi.order_hint = order_hint;
    fi.pyramid_level = frame.level;
    fi.rc_level = frame.rc_level;
    fi.deep_group = Some((frame.group_len, frame.offset));
    fi.frame_type = FrameType::INTER;
    fi.error_resilient = error_resilient;
    // As for the default pyramid: the clone carries the key frame's values.
    fi.use_ref_frame_mvs =
      fi.sequence.enable_ref_frame_mvs && !fi.error_resilient;
    // AV1: allow_warped_motion is coded only without error resilience.
    fi.allow_warped_motion =
      fi.sequence.enable_warped_motion && !fi.error_resilient;

    fi.frame_size_override_flag = if fi.sequence.reduced_still_picture_hdr {
      false
    } else if !fi.error_resilient && fi.render_and_frame_size_different {
      // force frame_size_with_refs() code path if render size != frame size
      true
    } else {
      fi.width as u32 != fi.sequence.max_frame_width
        || fi.height as u32 != fi.sequence.max_frame_height
    };

    fi.show_frame = frame.show_frame;
    fi.t35_metadata = if fi.show_frame { t35_metadata } else { Box::new([]) };
    fi.frame_to_show_map_idx = frame.frame_to_show_map_idx;
    fi.refresh_frame_flags = frame.refresh_frame_flags;
    fi.ref_frames = frame.ref_frames;
    fi.primary_ref_frame = if fi.error_resilient {
      PRIMARY_REF_NONE
    } else {
      frame.primary_ref_frame
    };
    fi.set_ref_frame_sign_bias();
    fi.reference_mode = if frame.reference_select {
      ReferenceMode::SELECT
    } else {
      ReferenceMode::SINGLE
    };
    fi.input_frameno = frame.input_frameno;
    fi.me_range_scale = frame.me_range_scale;

    if fi.config.film_grain == 0 && (fi.show_frame || fi.showable_frame) {
      let cur_frame_time = fi.frame_timestamp();
      // Increment the film grain seed for the next frame
      if let Some(params) =
        Arc::make_mut(&mut fi.config).get_film_grain_mut_at(cur_frame_time)
      {
        params.random_seed = params.random_seed.wrapping_add(3248);
        if params.random_seed == 0 {
          params.random_seed = DEFAULT_GRAIN_SEED;
        }
      }
    }

    fi
  }

  pub fn is_show_existing_frame(&self) -> bool {
    self.coded_frame_data.is_none()
  }

  // SAH: av1_setup_motion_field builds the field once before tile coding.
  pub(crate) fn prepare_temporal_prediction(&mut self) {
    if self.use_ref_frame_mvs {
      self.projected_field =
        Some(Arc::new(crate::temporal_mv::ProjectedField::build(self)));
    }
    if self.sequence.enable_ref_frame_mvs {
      self.skip_mode_refs = crate::temporal_mv::frame_skip_refs(self);
    }
  }

  pub fn clone_without_coded_data(&self) -> Self {
    Self {
      coded_frame_data: None,

      sequence: self.sequence.clone(),
      config: self.config.clone(),
      width: self.width,
      height: self.height,
      render_width: self.render_width,
      render_height: self.render_height,
      frame_size_override_flag: self.frame_size_override_flag,
      render_and_frame_size_different: self.render_and_frame_size_different,
      sb_width: self.sb_width,
      sb_height: self.sb_height,
      w_in_b: self.w_in_b,
      h_in_b: self.h_in_b,
      input_frameno: self.input_frameno,
      order_hint: self.order_hint,
      show_frame: self.show_frame,
      showable_frame: self.showable_frame,
      error_resilient: self.error_resilient,
      intra_only: self.intra_only,
      allow_high_precision_mv: self.allow_high_precision_mv,
      frame_type: self.frame_type,
      frame_to_show_map_idx: self.frame_to_show_map_idx,
      use_reduced_tx_set: self.use_reduced_tx_set,
      reference_mode: self.reference_mode,
      use_prev_frame_mvs: self.use_prev_frame_mvs,
      partition_range: self.partition_range,
      globalmv_transformation_type: self.globalmv_transformation_type,
      global_motion: self.global_motion,
      num_tg: self.num_tg,
      large_scale_tile: self.large_scale_tile,
      disable_cdf_update: self.disable_cdf_update,
      allow_screen_content_tools: self.allow_screen_content_tools,
      force_integer_mv: self.force_integer_mv,
      primary_ref_frame: self.primary_ref_frame,
      refresh_frame_flags: self.refresh_frame_flags,
      allow_intrabc: self.allow_intrabc,
      use_ref_frame_mvs: self.use_ref_frame_mvs,
      projected_field: None,
      skip_mode_refs: None,
      is_filter_switchable: self.is_filter_switchable,
      is_motion_mode_switchable: self.is_motion_mode_switchable,
      disable_frame_end_update_cdf: self.disable_frame_end_update_cdf,
      allow_warped_motion: self.allow_warped_motion,
      cdef_search_method: self.cdef_search_method,
      cdef_damping: self.cdef_damping,
      cdef_bits: self.cdef_bits,
      cdef_y_strengths: self.cdef_y_strengths,
      cdef_uv_strengths: self.cdef_uv_strengths,
      delta_q_present: self.delta_q_present,
      sb_quantizers: None,
      psy_source: None,
      tpl_model: None,
      ref_frames: self.ref_frames,
      ref_frame_sign_bias: self.ref_frame_sign_bias,
      rec_buffer: self.rec_buffer.clone(),
      base_q_idx: self.base_q_idx,
      qm_levels: self.qm_levels,
      dc_delta_q: self.dc_delta_q,
      ac_delta_q: self.ac_delta_q,
      lambda: self.lambda,
      me_lambda: self.me_lambda,
      dist_scale: self.dist_scale,
      me_range_scale: self.me_range_scale,
      use_tx_domain_distortion: self.use_tx_domain_distortion,
      use_tx_domain_rate: self.use_tx_domain_rate,
      idx_in_group_output: self.idx_in_group_output,
      pyramid_level: self.pyramid_level,
      rc_level: self.rc_level,
      deep_group: self.deep_group,
      enable_early_exit: self.enable_early_exit,
      tx_mode_select: self.tx_mode_select,
      enable_inter_txfm_split: self.enable_inter_txfm_split,
      default_filter: self.default_filter,
      enable_segmentation: self.enable_segmentation,
      t35_metadata: self.t35_metadata.clone(),
      source_grain: self.source_grain.clone(),
      cpu_feature_level: self.cpu_feature_level,
      motion_stats: self.motion_stats,
    }
  }

  /// The reference slot whose film grain this frame can reuse instead of
  /// signalling its own.
  // SAH: write_film_grain_params
  pub(crate) fn film_grain_ref_slot(&self) -> Option<u8> {
    if self.config.film_grain == 0 || self.frame_type != FrameType::INTER {
      return None;
    }
    let grain = self.source_grain.as_deref()?;
    let equal = |slot: u8| {
      self.rec_buffer.frames[slot as usize]
        .as_ref()
        .and_then(|r| r.film_grain.as_deref())
        .is_some_and(|held| film_grain_params_equal(held, grain))
    };
    let last = self.ref_frames[LAST_FRAME.to_index()];
    if equal(last) {
      return Some(last);
    }
    // SAH compares the first backward reference of a B slice and names the
    // ALTREF_FRAME slot; the comparison here uses that slot so that the
    // decoder loads the parameters that were compared.
    let alt = ALTREF_FRAME.to_index();
    let altref = self.ref_frames[alt];
    (self.ref_frame_sign_bias[alt] && equal(altref)).then_some(altref)
  }

  pub fn set_ref_frame_sign_bias(&mut self) {
    for i in 0..INTER_REFS_PER_FRAME {
      self.ref_frame_sign_bias[i] = if !self.sequence.enable_order_hint {
        false
      } else if let Some(ref rec) =
        self.rec_buffer.frames[self.ref_frames[i] as usize]
      {
        let hint = rec.order_hint;
        self.sequence.get_relative_dist(hint, self.order_hint) > 0
      } else {
        false
      };
    }
  }

  pub fn get_frame_subtype(&self) -> usize {
    if self.frame_type == FrameType::KEY {
      FRAME_SUBTYPE_I
    } else {
      FRAME_SUBTYPE_P + (self.rc_level as usize)
    }
  }

  fn pick_strength_from_q(&mut self, qps: &QuantizerParameters) {
    self.cdef_damping = 3 + (self.base_q_idx >> 6);
    let q = bexp64(qps.log_target_q + q57(QSCALE)) as f32;
    /* These coefficients were trained on libaom. */
    let (y_f1, y_f2, uv_f1, uv_f2) = if !self.intra_only {
      (
        poly2(q, -0.0000023593946_f32, 0.0068615186_f32, 0.02709886_f32, 15),
        poly2(q, -0.00000057629734_f32, 0.0013993345_f32, 0.03831067_f32, 3),
        poly2(q, -0.0000007095069_f32, 0.0034628846_f32, 0.00887099_f32, 15),
        poly2(q, 0.00000023874085_f32, 0.00028223585_f32, 0.05576307_f32, 3),
      )
    } else {
      (
        poly2(q, 0.0000033731974_f32, 0.008070594_f32, 0.0187634_f32, 15),
        poly2(q, 0.0000029167343_f32, 0.0027798624_f32, 0.0079405_f32, 3),
        poly2(q, -0.0000130790995_f32, 0.012892405_f32, -0.00748388_f32, 15),
        poly2(q, 0.0000032651783_f32, 0.00035520183_f32, 0.00228092_f32, 3),
      )
    };
    self.cdef_y_strengths[0] = (y_f1 * CDEF_SEC_STRENGTHS as i32 + y_f2) as u8;
    self.cdef_uv_strengths[0] =
      (uv_f1 * CDEF_SEC_STRENGTHS as i32 + uv_f2) as u8;
  }

  /// Raster index of the 64x64 superblock containing a frame block.
  #[inline]
  pub fn sb_index(&self, frame_bo: PlaneBlockOffset) -> usize {
    let x = (frame_bo.0.x >> SUPERBLOCK_TO_BLOCK_SHIFT).min(self.sb_width - 1);
    let y =
      (frame_bo.0.y >> SUPERBLOCK_TO_BLOCK_SHIFT).min(self.sb_height - 1);
    y * self.sb_width + x
  }

  pub(crate) fn mv_precision(&self) -> MvSubpelPrecision {
    if self.force_integer_mv != 0 {
      MvSubpelPrecision::MV_SUBPEL_NONE
    } else if self.allow_high_precision_mv {
      MvSubpelPrecision::MV_SUBPEL_HIGH_PRECISION
    } else {
      MvSubpelPrecision::MV_SUBPEL_LOW_PRECISION
    }
  }

  fn reference_hp_areas(&self) -> [Option<u8>; 2] {
    // SAH: get_ref_hp_percentage. Use the nearest past and future reference pictures.
    let area = |rf: RefType| {
      self.rec_buffer.frames[self.ref_frames[rf.to_index()] as usize]
        .as_ref()
        .and_then(|r| {
          r.frame_me_stats
            .read()
            .expect("poisoned lock")
            .high_precision_area_pct
        })
    };
    [
      area(LAST_FRAME),
      if self.pyramid_level != 0 { area(ALTREF_FRAME) } else { None },
    ]
  }

  pub fn set_quantizers(&mut self, qps: &QuantizerParameters) {
    self.base_q_idx = qps.ac_qi[0];
    let fine = self.config.eighth_pel
      && self.frame_type.has_inter()
      && allows_eighth_pel(
        self.base_q_idx,
        u64::from(self.sequence.max_frame_width)
          * u64::from(self.sequence.max_frame_height),
        || self.reference_hp_areas(),
      );
    #[cfg(test)]
    let fine = self
      .config
      .forced_eighth_pel
      .map_or(fine, |p| p[(self.input_frameno & 1) as usize]);
    self.allow_high_precision_mv = self.config.eighth_pel
      && self.frame_type.has_inter()
      && self.force_integer_mv == 0
      && fine;
    let base_q_idx = self.base_q_idx as i32;
    for pi in 0..3 {
      self.dc_delta_q[pi] = (qps.dc_qi[pi] as i32 - base_q_idx) as i8;
      self.ac_delta_q[pi] = (qps.ac_qi[pi] as i32 - base_q_idx) as i8;
    }
    self.lambda =
      qps.lambda * ((1 << (2 * (self.sequence.bit_depth - 8))) as f64);
    self.me_lambda = self.lambda.sqrt();
    let mut dist_scale = qps.dist_scale;
    if self.config.sah_tune
      && self.sequence.chroma_sampling != ChromaSampling::Cs400
    {
      // SAH: svt_av1_rc_calc_qindex_crf_cqp (chroma qindex block)
      let [u_dc, u_ac, v_dc, v_ac] = crate::sah_tune::chroma_delta_q(
        self.base_q_idx,
        self.config.color_description,
      );
      for (pi, dc, ac) in [(1, u_dc, u_ac), (2, v_dc, v_ac)] {
        self.dc_delta_q[pi] = dc;
        self.ac_delta_q[pi] = ac;
      }
      // SAH: svt_aom_full_cost. Chroma distortion is weighed with the
      // luma lambda, whatever the chroma quantizer.
      dist_scale[1] = dist_scale[0];
      dist_scale[2] = dist_scale[0];
    }
    self.dist_scale = dist_scale.map(DistortionScale::from);
    // libaom: av1_set_quantizer, levels from the final chroma deltas
    self.qm_levels = quant_matrix_levels(
      self.base_q_idx,
      self.ac_delta_q,
      self.config.quant_matrices,
    );

    match self.cdef_search_method {
      CDEFSearchMethod::PickFromQ => {
        self.pick_strength_from_q(qps);
      }
      CDEFSearchMethod::FullSearch => {
        // Recompute after the final block decisions, including on recodes.
        self.cdef_bits = 0;
      }
      CDEFSearchMethod::FastSearch => unreachable!(),
    }
  }

  #[inline(always)]
  pub fn sb_size_log2(&self) -> usize {
    self.sequence.tiling.sb_size_log2
  }

  pub fn film_grain_params(&self) -> Option<&GrainTableSegment> {
    if !(self.show_frame || self.showable_frame) {
      return None;
    }
    if self.config.film_grain > 0 {
      return self.source_grain.as_deref();
    }
    let cur_frame_time = self.frame_timestamp();
    self.config.get_film_grain_at(cur_frame_time)
  }

  pub fn frame_timestamp(&self) -> u64 {
    // I don't know why this is the base unit for a timestamp but it is. 1/10000000 of a second.
    const TIMESTAMP_BASE_UNIT: u64 = 10_000_000;

    self.input_frameno * TIMESTAMP_BASE_UNIT * self.sequence.time_base.num
      / self.sequence.time_base.den
  }
}

impl<T: Pixel> fmt::Display for FrameInvariants<T> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "Input Frame {} - {}", self.input_frameno, self.frame_type)
  }
}

/// # Errors
///
/// - If the frame packet cannot be written to
pub fn write_temporal_delimiter(packet: &mut dyn io::Write) -> io::Result<()> {
  packet.write_all(&TEMPORAL_DELIMITER)?;
  Ok(())
}

fn write_key_frame_obus<T: Pixel>(
  packet: &mut dyn io::Write, fi: &FrameInvariants<T>, obu_extension: u32,
) -> io::Result<()> {
  let mut buf1 = Vec::new();
  let mut buf2 = Vec::new();
  {
    let mut bw2 = BitWriter::endian(&mut buf2, BigEndian);
    bw2.write_sequence_header_obu(fi)?;
    bw2.write_bit(true)?; // trailing bit
    bw2.byte_align()?;
  }

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_obu_header(ObuType::OBU_SEQUENCE_HEADER, obu_extension)?;
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_uleb128(buf2.len() as u64)?;
  }

  packet.write_all(&buf1).unwrap();
  buf1.clear();

  packet.write_all(&buf2).unwrap();
  buf2.clear();

  if fi.sequence.content_light.is_some() {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_sequence_metadata_obu(
      ObuMetaType::OBU_META_HDR_CLL,
      &fi.sequence,
    )?;
    packet.write_all(&buf1).unwrap();
    buf1.clear();
  }

  if fi.sequence.mastering_display.is_some() {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_sequence_metadata_obu(
      ObuMetaType::OBU_META_HDR_MDCV,
      &fi.sequence,
    )?;
    packet.write_all(&buf1).unwrap();
    buf1.clear();
  }

  Ok(())
}

/// Write into `dst` the difference between the blocks at `src1` and `src2`
pub(crate) fn pixel_diff<T: Pixel>(
  dst: &mut [MaybeUninit<i16>], src1: &PlaneRegion<'_, T>,
  src2: &PlaneRegion<'_, T>,
) {
  debug_assert!(dst.len() % src1.rect().width == 0);
  debug_assert_eq!(src1.rows_iter().count(), src1.rect().height);

  let width = src1.rect().width;
  let height = src1.rect().height;

  if width == 0
    || width != src2.rect().width
    || height == 0
    || src1.rows_iter().len() != src2.rows_iter().len()
  {
    debug_assert!(false);
    return;
  }

  for ((l, s1), s2) in
    dst.chunks_exact_mut(width).zip(src1.rows_iter()).zip(src2.rows_iter())
  {
    for ((r, v1), v2) in l.iter_mut().zip(s1).zip(s2) {
      r.write(i16::cast_from(*v1) - i16::cast_from(*v2));
    }
  }
}

pub(crate) fn get_qidx<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &ContextWriter,
  tile_bo: TileBlockOffset,
) -> u8 {
  let mut qidx = match fi.sb_quantizers.as_deref() {
    Some(sbq) => sbq.qidx[fi.sb_index(ts.to_frame_block_offset(tile_bo))],
    None => fi.base_q_idx,
  };
  let sidx = cw.bc.blocks[tile_bo].segmentation_idx as usize;
  if ts.segmentation.features[sidx][SegLvl::SEG_LVL_ALT_Q as usize] {
    let delta = ts.segmentation.data[sidx][SegLvl::SEG_LVL_ALT_Q as usize];
    qidx = clamp((qidx as i16) + delta, 0, 255) as u8;
  }
  qidx
}

/// 4x4 units across a 64x64 block.
const B64_IN_MI: usize = 16;

/// The first forward reference and the nearest backward one.
fn coeff_opt_refs<T: Pixel>(fi: &FrameInvariants<T>) -> [Option<usize>; 2] {
  // SAH: get_ref_intra_percentage reads the first reference of each list.
  let order = |i: usize| {
    fi.rec_buffer.frames[fi.ref_frames[i] as usize]
      .as_ref()
      .map(|r| fi.sequence.get_relative_dist(r.order_hint, fi.order_hint))
  };
  let last = order(0).map(|_| 0);
  let backward = (0..INTER_REFS_PER_FRAME)
    .filter_map(|i| order(i).filter(|&d| d > 0).map(|d| (d, i)))
    .min()
    .map(|(_, i)| i);
  [last, backward]
}

/// Per 64x64 lambda factors from the variance of motion search costs.
// SAH: svt_av1_generate_b64_me_qindex_map, update_lambda.
fn me_lambda_factors(base_q_idx: u8, variances: &[u64]) -> Box<[u8]> {
  if variances.is_empty() {
    return Box::new([]);
  }
  let count = variances.len() as i64;
  let avg = variances.iter().map(|&v| v as i64).sum::<i64>() / count;
  let min = variances.iter().copied().min().unwrap() as i64;
  let max = variances.iter().copied().max().unwrap() as i64;
  let base = i64::from(base_q_idx);
  let (lo, hi) = ((base - 9 * 4 + 1).max(1), (base + 9 * 4 - 1).min(255));
  variances
    .iter()
    .map(|&v| {
      let diff = v as i64 - avg;
      let offset = match diff.signum() {
        -1 => -8 * diff / (min - avg),
        1 => 8 * diff / (max - avg),
        _ => 0,
      };
      let qdiff = (base + offset).clamp(lo, hi) - base;
      match qdiff {
        ..=-4 => 100,
        -3..=-1 => 115,
        1..=4 => 135,
        5.. => 150,
        0 => 128,
      }
    })
    .collect()
}

/// The variance of the finest motion search costs in each 64x64 block.
// SAH: compute_distortion. Each cost is the lower of the first reference of
// each list.
fn me_cost_variances<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &FrameState<T>, refs: [Option<usize>; 2],
) -> Vec<u64> {
  let stats = fs.frame_me_stats.read().expect("poisoned lock");
  // The search stores a physical reference under its first reference type.
  let first_type = |i: usize| {
    (0..=i).find(|&j| fi.ref_frames[j] == fi.ref_frames[i]).unwrap()
  };
  let lists: ArrayVec<&FrameMEStats, 2> =
    refs.iter().flatten().map(|&i| &stats[first_type(i)]).collect();
  // The search ends at 16x16 blocks.
  const STEP: usize = 4;
  let (cols, rows) =
    (fi.w_in_b.div_ceil(B64_IN_MI), fi.h_in_b.div_ceil(B64_IN_MI));
  let mut variances = Vec::with_capacity(cols * rows);
  let mut costs = ArrayVec::<u64, 16>::new();
  for by in 0..rows {
    for bx in 0..cols {
      costs.clear();
      for y in
        (by * B64_IN_MI..((by + 1) * B64_IN_MI).min(fi.h_in_b)).step_by(STEP)
      {
        for x in
          (bx * B64_IN_MI..((bx + 1) * B64_IN_MI).min(fi.w_in_b)).step_by(STEP)
        {
          costs.push(
            lists
              .iter()
              .map(|s| u64::from(s[y][x].normalized_sad))
              .min()
              .unwrap_or(0),
          );
        }
      }
      let n = costs.len() as u64;
      let mean = costs.iter().sum::<u64>() / n;
      variances.push(
        costs
          .iter()
          .map(|&c| (c as i64 - mean as i64).pow(2) as u64)
          .sum::<u64>()
          / n,
      );
    }
  }
  variances
}

/// The percentage of intra area in the nearest references, skipping intra
/// frames.
// SAH: get_ref_intra_percentage.
fn ref_intra_percentage<T: Pixel>(
  fi: &FrameInvariants<T>, refs: [Option<usize>; 2],
) -> u8 {
  if fi.intra_only {
    return 100;
  }
  let areas: ArrayVec<u32, 2> = refs
    .iter()
    .flatten()
    .filter_map(|&i| {
      fi.rec_buffer.frames[fi.ref_frames[i] as usize]
        .as_ref()?
        .intra_coded_area
    })
    .map(u32::from)
    .collect();
  if areas.is_empty() {
    0
  } else {
    (areas.iter().sum::<u32>() / areas.len() as u32) as u8
  }
}

/// Collect the statistics that modulate the mode decision and coefficient
/// optimisation lambdas.
fn prepare_lambda_modulation<T: Pixel>(
  fi: &mut FrameInvariants<T>, fs: &FrameState<T>,
) {
  let refs = coeff_opt_refs(fi);
  // SAH: svt_aom_mode_decision_configure_sb. A base layer frame with temporal
  // statistics keys lambda to its own quantizer, which here is the frame's.
  let me_path =
    !fi.intra_only && !(fi.pyramid_level == 0 && fi.config.temporal_rdo());
  let factors = if me_path {
    me_lambda_factors(fi.base_q_idx, &me_cost_variances(fi, fs, refs))
  } else {
    Box::new([])
  };
  // SAH: av1_lambda_assign_md.
  let ref_intra = fi.pyramid_level > 0 && ref_intra_percentage(fi, refs) < 50;
  let data = fi.coded_frame_data.as_mut().unwrap();
  data.sb_lambda_factors = factors;
  data.ref_intra_lambda = ref_intra;
}

/// The picture's rate-distortion multiplier at its base quantizer, with
/// the frame type factor, in the reference encoder's units.
pub(crate) fn picture_rd_mult<T: Pixel>(fi: &FrameInvariants<T>) -> u64 {
  // SAH: svt_aom_compute_rd_mult_based_on_qindex.
  let depth = fi.sequence.bit_depth;
  // SAH: reset_enc_dec. Segmentation alters quantization but not the picture lambda.
  let q = f64::from(dc_q(fi.base_q_idx, 0, depth).get());
  let base = if fi.intra_only {
    3.3
  } else if fi.pyramid_level == 0 {
    3.25
  } else {
    3.2
  };
  let mut lambda = ((base + 0.0015 * q) * q * q) as u64;
  let shift = 2 * (depth - 8);
  lambda = ((lambda + ((1 << shift) >> 1)) >> shift).clamp(1, i32::MAX as u64);
  // SAH: update_lambda, svt_aom_lambda_assign. Shown leaf pictures use LF_UPDATE.
  let leaf =
    crate::motion_stats::update_type(fi) == crate::motion_stats::LF_UPDATE;
  let factor =
    [[150, 180], [128, 144]][usize::from(depth != 8)][usize::from(leaf)];
  (lambda * factor) >> 7
}

/// Whether lookahead propagation statistics set the block lambdas, which
/// then start from the picture lambda.
// SAH: sb_setup_lambda (blk_lambda_tuning), svt_aom_set_tuned_blk_lambda
fn block_lambda_tuning<T: Pixel>(fi: &FrameInvariants<T>) -> bool {
  fi.sb_quantizers.as_deref().is_some_and(|sbq| sbq.block_scale.is_some())
}

/// With `sah_tune`, the mode decision lambda of the frame at its base
/// quantizer, in squared error per bit.
// SAH: av1_lambda_assign_md, svt_aom_lambda_assign
fn sah_frame_lambda<T: Pixel>(fi: &FrameInvariants<T>) -> f64 {
  let mut lambda = picture_rd_mult(fi);
  for factor in sah_md_lambda_factors(fi) {
    lambda = (lambda * factor) >> 7;
  }
  lambda <<= 2 * (fi.sequence.bit_depth - 8);
  // SAH: RDCOST. Distortion in Q4 is scaled by 2^7 and rate is in Q9.
  lambda as f64 / f64::from(16 * 128)
}

/// The frame-level factors, out of 128, that mode decision applies to its
/// lambdas over the picture lambda: the reference-intra 138 and the lambda
/// weight. None where tuned block lambdas set the lambda.
// SAH: av1_lambda_assign_md
fn sah_md_lambda_factors<T: Pixel>(
  fi: &FrameInvariants<T>,
) -> impl Iterator<Item = u64> {
  let apply = !block_lambda_tuning(fi);
  let ref_intra = apply
    && fi.coded_frame_data.as_ref().is_some_and(|data| data.ref_intra_lambda);
  let weight = apply
    .then(|| crate::sah_tune::lambda_weight(fi.base_q_idx, fi.intra_only))
    .flatten();
  ref_intra.then_some(138).into_iter().chain(weight)
}

/// With `sah_tune`, the factor the mode decision motion search lambda takes
/// over the frame's motion search lambda: the frame-level factors of
/// [`sah_frame_lambda`]. The lookahead and tile motion searches do not take
/// it. 1.0 without `sah_tune`.
// SAH: av1_lambda_assign_md (fast_lambda_md and full_lambda_md take the
// same factors)
pub(crate) fn md_me_lambda_factor<T: Pixel>(fi: &FrameInvariants<T>) -> f64 {
  if !fi.config.sah_tune {
    return 1.0;
  }
  sah_md_lambda_factors(fi).map(|factor| factor as f64 / 128.0).product()
}

/// The motion search lambda factor of the 64x64 block at `bo`, out of 128.
// SAH: update_lambda
fn me_lambda_factor<T: Pixel>(
  fi: &FrameInvariants<T>, bo: PlaneBlockOffset,
) -> Option<u8> {
  let factors = &fi.coded_frame_data.as_ref()?.sb_lambda_factors;
  if factors.is_empty() {
    return None;
  }
  let cols = fi.w_in_b.div_ceil(B64_IN_MI);
  Some(factors[(bo.0.y / B64_IN_MI) * cols + bo.0.x / B64_IN_MI])
}

/// With `sah_tune`, the mode decision distortion scale of the 64x64 block at
/// `bo` from its motion search factor, on frames whose lambda follows
/// neither superblock quantizers nor tuned block lambdas. `None` where the
/// factor does not apply or is neutral.
// SAH: update_lambda, svt_aom_mode_decision_configure_sb, av1_lambda_assign_md
pub(crate) fn me_lambda_scale<T: Pixel>(
  fi: &FrameInvariants<T>, bo: PlaneBlockOffset,
) -> Option<DistortionScale> {
  if !fi.config.sah_tune || fi.delta_q_present || block_lambda_tuning(fi) {
    return None;
  }
  // The lambda scales by factor / 128; the distortion by its inverse.
  me_lambda_factor(fi, bo)
    .filter(|&factor| factor != 128)
    .map(|factor| DistortionScale::new(128, u64::from(factor)))
}

fn coeff_opt_lambda<T: Pixel>(
  fi: &FrameInvariants<T>, bo: PlaneBlockOffset, width: usize, height: usize,
  plane: usize, block_scale: Option<DistortionScale>,
) -> u64 {
  let depth = fi.sequence.bit_depth;
  let mut lambda = picture_rd_mult(fi);
  // SAH: svt_aom_set_tuned_blk_lambda. Tuned block lambdas start from the
  // picture lambda.
  let tuned = fi.config.sah_tune && block_lambda_tuning(fi);
  if let Some(data) = fi.coded_frame_data.as_ref() {
    // SAH: update_lambda. Each 64x64 block's motion search statistics. A
    // frame that signals delta-q keys the factor to the superblock's
    // quantizer instead, which the block scale carries. `block_scale` does
    // not carry the motion search factor, so it applies here once.
    let me_factors = !(fi.config.sah_tune && (fi.delta_q_present || tuned));
    if let Some(factor) = me_lambda_factor(fi, bo).filter(|_| me_factors) {
      lambda = (lambda * u64::from(factor)) >> 7;
    }
    // SAH: av1_lambda_assign_md.
    if data.ref_intra_lambda && !tuned {
      lambda = (lambda * 138) >> 7;
    }
  }
  // SAH: av1_lambda_assign_md (lambda_weight)
  if fi.config.sah_tune && !tuned {
    if let Some(weight) =
      crate::sah_tune::lambda_weight(fi.base_q_idx, fi.intra_only)
    {
      lambda = (lambda * weight) >> 7;
    }
  }
  if depth == 10 {
    lambda *= 16;
  }
  // SAH: svt_aom_mode_decision_configure_sb, svt_aom_set_tuned_blk_lambda.
  // With variance boost the coding block's lambda follows its superblock's
  // quantizer and the lookahead block factors, in place of the temporal scales.
  if let Some(scale) = block_scale {
    lambda = (lambda as f64 / f64::from(scale)).round() as u64;
  }
  let temporal_rdo = fi.config.temporal_rdo() && block_scale.is_none();
  let activity_rdo = plane == 0 && fi.config.tune == Tune::Psychovisual;
  if (temporal_rdo || activity_rdo) && width != 0 && height != 0 {
    // SAH: svt_aom_set_tuned_blk_lambda, aom_av1_set_ssim_rdmult.
    // Use the native 8x8 distortion factors covered by this transform.
    // Their reciprocals scale lambda. The chroma pixel metric uses SSE.
    let data = fi.coded_frame_data.as_ref().unwrap();
    let x0 = bo.0.x >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
    let y0 = bo.0.y >> IMPORTANCE_BLOCK_TO_BLOCK_SHIFT;
    let x1 = ((bo.0.x << MI_SIZE_LOG2) + width)
      .div_ceil(IMPORTANCE_BLOCK_SIZE)
      .min(data.w_in_imp_b);
    let y1 = ((bo.0.y << MI_SIZE_LOG2) + height)
      .div_ceil(IMPORTANCE_BLOCK_SIZE)
      .min(data.h_in_imp_b);
    let count = (x1 - x0) * (y1 - y0);
    if count != 0 {
      let mut temporal = 0.0;
      let mut activity = 0.0;
      for y in y0..y1 {
        for x in x0..x1 {
          let index = y * data.w_in_imp_b + x;
          if temporal_rdo {
            temporal -= f64::from(data.distortion_scales[index]).ln();
          }
          if activity_rdo {
            activity -= f64::from(data.activity_scales[index]).ln();
          }
        }
      }
      lambda =
        (lambda as f64 * (temporal / count as f64).exp()).round() as u64;
      lambda =
        (lambda as f64 * (activity / count as f64).exp()).round() as u64;
    }
  }
  lambda
}

fn tx_coefficient_distortion<T: Coefficient, const WIDE: bool>(
  coeffs: &[T], reconstructed: &[T], scale_bits: usize,
) -> u64 {
  let square_error = |a: i32, b: i32| {
    if WIDE {
      u64::from(a.abs_diff(b)).pow(2)
    } else {
      // Preserve the signed 32-bit products used in existing bitstreams.
      let difference = a.wrapping_sub(b);
      difference.wrapping_mul(difference) as u64
    }
  };
  let coded = coeffs
    .iter()
    .zip(reconstructed)
    .map(|(&a, &b)| square_error(i32::cast_from(a), i32::cast_from(b)));
  // The transform packs the coded rectangle first. Any remaining original
  // coefficients lie outside the coded extent and reconstruct as zero.
  let tail = coeffs[reconstructed.len()..]
    .iter()
    .map(|&a| square_error(i32::cast_from(a), 0));
  let rounding = 1 << (scale_bits - 1);
  coded.chain(tail).fold(rounding, u64::wrapping_add) >> scale_bits
}

fn qm_tx_distortion<T: Coefficient>(
  coeffs: &[T], reconstructed: &[T], matrix: Option<&[u8]>, tx_size: TxSize,
  scale_bits: usize,
) -> u64 {
  // SAH: svt_av1_init_qmpsnr_weights. The outer metric indexes the DCT scan
  // by column-major coefficient position, including rectangular transforms.
  let scan = crate::scan_order::av1_scan_orders[tx_size as usize]
    [TxType::DCT_DCT as usize]
    .scan;
  let mut distortion = 0;
  for (pos, (&c, &r)) in coeffs.iter().zip(reconstructed).enumerate() {
    let error = i64::from(i32::cast_from(c)) - i64::from(i32::cast_from(r));
    let weight = i64::from(forward_weight(matrix, usize::from(scan[pos])));
    // SAH: svt_qm_full_distortion_c. Round each weighted squared error.
    distortion += ((error * weight).unsigned_abs().pow(2) + 512) >> 10;
  }
  // SAH: tx_type_search. Uncoded quadrants contribute their energy.
  for &c in &coeffs[reconstructed.len()..] {
    distortion += i64::from(i32::cast_from(c)).unsigned_abs().pow(2);
  }
  distortion >> scale_bits
}

/// For a transform block,
/// predict, transform, quantize, write coefficients to a bitstream,
/// dequantize, inverse-transform.
///
/// # Panics
///
/// - If the block size is invalid for subsampling
/// - If a tx type other than DCT is used for 64x64 blocks
pub fn encode_tx_block<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, p: usize,
  tile_partition_bo: TileBlockOffset, bx: usize, by: usize,
  tx_bo: TileBlockOffset, mode: PredictionMode, tx_size: TxSize,
  tx_type: TxType, bsize: BlockSize, po: PlaneOffset, skip: bool, qidx: u8,
  ac: &[i16], pred_intra_param: IntraParam, rdo_type: RDOType,
  need_recon_pixel: bool,
) -> (bool, ScaledDistortion) {
  encode_tx_block_from(
    fi,
    ts,
    cw,
    w,
    p,
    tile_partition_bo,
    bx,
    by,
    tx_bo,
    mode,
    tx_size,
    tx_type,
    bsize,
    po,
    skip,
    qidx,
    ac,
    pred_intra_param,
    rdo_type,
    need_recon_pixel,
    None,
  )
}

/// `encode_tx_block` with the forward transform of the residual against the
/// prediction already in the reconstruction, when `transformed` is given.
// SAH: tx_type_search quantizes the transform kept from the satd estimate.
pub fn encode_tx_block_from<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w: &mut W,
  p: usize,
  // Offset in the luma plane of the partition enclosing this block.
  tile_partition_bo: TileBlockOffset,
  // tx block position within a partition, unit: tx block number
  bx: usize,
  by: usize,
  // Offset in the luma plane where this tx block is colocated. Note that for
  // a chroma block, this offset might be outside of the current partition.
  // For example in 4:2:0, four 4x4 luma partitions share one 4x4 chroma block,
  // this block is part of the last 4x4 partition, but its `tx_bo` offset
  // matches the offset of the first 4x4 partition.
  tx_bo: TileBlockOffset,
  mode: PredictionMode,
  tx_size: TxSize,
  tx_type: TxType,
  bsize: BlockSize,
  po: PlaneOffset,
  skip: bool,
  qidx: u8,
  ac: &[i16],
  pred_intra_param: IntraParam,
  rdo_type: RDOType,
  need_recon_pixel: bool,
  transformed: Option<&[T::Coeff]>,
) -> (bool, ScaledDistortion) {
  encode_tx_block_sse(
    fi,
    ts,
    cw,
    w,
    p,
    tile_partition_bo,
    bx,
    by,
    tx_bo,
    mode,
    tx_size,
    tx_type,
    bsize,
    po,
    skip,
    qidx,
    ac,
    pred_intra_param,
    rdo_type,
    need_recon_pixel,
    transformed,
    None,
  )
}

/// `encode_tx_block_from` that also writes the transform-domain SSE of the
/// coefficients to `tx_sse` when the RDO type measures transform-domain
/// distortion.
// libaom: dist_block_tx_domain (sse)
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_tx_block_sse<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>,
  ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter,
  w: &mut W,
  p: usize,
  // Offset in the luma plane of the partition enclosing this block.
  tile_partition_bo: TileBlockOffset,
  // tx block position within a partition, unit: tx block number
  bx: usize,
  by: usize,
  // Offset in the luma plane where this tx block is colocated. Note that for
  // a chroma block, this offset might be outside of the current partition.
  // For example in 4:2:0, four 4x4 luma partitions share one 4x4 chroma block,
  // this block is part of the last 4x4 partition, but its `tx_bo` offset
  // matches the offset of the first 4x4 partition.
  tx_bo: TileBlockOffset,
  mode: PredictionMode,
  tx_size: TxSize,
  tx_type: TxType,
  bsize: BlockSize,
  po: PlaneOffset,
  skip: bool,
  qidx: u8,
  ac: &[i16],
  pred_intra_param: IntraParam,
  rdo_type: RDOType,
  need_recon_pixel: bool,
  transformed: Option<&[T::Coeff]>,
  tx_sse: Option<&mut ScaledDistortion>,
) -> (bool, ScaledDistortion) {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[p].cfg;
  let tile_rect = ts.tile_rect().decimated(xdec, ydec);
  let area = Area::BlockRect {
    bo: tx_bo.0,
    width: tx_size.width(),
    height: tx_size.height(),
  };

  if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
    return (false, ScaledDistortion::zero());
  }

  debug_assert!(tx_bo.0.x < ts.mi_width);
  debug_assert!(tx_bo.0.y < ts.mi_height);

  debug_assert!(
    tx_size.sqr() <= TxSize::TX_32X32 || tx_type == TxType::DCT_DCT
  );

  let plane_bsize = bsize.subsampled_size(xdec, ydec).unwrap();

  debug_assert!(p != 0 || !mode.is_intra() || tx_size.block_size() == plane_bsize || need_recon_pixel,
    "mode.is_intra()={:#?}, plane={:#?}, tx_size.block_size()={:#?}, plane_bsize={:#?}, need_recon_pixel={:#?}",
    mode.is_intra(), p, tx_size.block_size(), plane_bsize, need_recon_pixel);

  let ief_params = if mode.is_directional()
    && fi.sequence.enable_intra_edge_filter
  {
    let (plane_xdec, plane_ydec) = if p == 0 { (0, 0) } else { (xdec, ydec) };
    let above_block_info =
      ts.above_block_info(tile_partition_bo, plane_xdec, plane_ydec);
    let left_block_info =
      ts.left_block_info(tile_partition_bo, plane_xdec, plane_ydec);
    Some(IntraEdgeFilterParameters::new(p, above_block_info, left_block_info))
  } else {
    None
  };

  let frame_bo = ts.to_frame_block_offset(tx_bo);
  // The coefficient lambda applies the motion search factor itself.
  let block_scale = crate::rdo::quantizer_block_scale(
    fi,
    ts.to_frame_block_offset(tile_partition_bo),
    bsize,
  );
  let palette_dims =
    matches!(pred_intra_param, IntraParam::Palette(_)).then(|| {
      crate::palette::block_dims(
        bsize,
        p,
        xdec,
        ydec,
        ts.to_frame_block_offset(tile_partition_bo),
        fi.w_in_b,
        fi.h_in_b,
      )
    });
  let rec = &mut ts.rec.planes[p];

  if let (IntraParam::Palette(info), Some(dims)) =
    (pred_intra_param, palette_dims)
  {
    let origin = tile_partition_bo.plane_offset(&ts.input.planes[p].cfg);
    let input = &ts.input_tile.planes;
    let planes: &[&PlaneRegion<'_, T>] =
      if p == 0 { &[&input[0]] } else { &[&input[1], &input[2]] };
    crate::palette::predict(
      &mut rec.subregion_mut(area),
      tx_size.width(),
      tx_size.height(),
      planes,
      origin.x as usize,
      origin.y as usize,
      dims,
      &info,
      p,
      (po.x - origin.x) as usize,
      (po.y - origin.y) as usize,
    );
  } else if mode.is_intra() {
    let bit_depth = fi.sequence.bit_depth;
    let mut edge_buf = Aligned::uninit_array();
    let edge_buf = get_intra_edges(
      &mut edge_buf,
      &rec.as_const(),
      tile_partition_bo,
      bx,
      by,
      bsize,
      po,
      tx_size,
      bit_depth,
      Some(mode),
      fi.sequence.enable_intra_edge_filter,
      pred_intra_param,
    );

    mode.predict_intra(
      tile_rect,
      &mut rec.subregion_mut(area),
      tx_size,
      bit_depth,
      ac,
      pred_intra_param,
      ief_params,
      &edge_buf,
      fi.cpu_feature_level,
    );
  }

  if skip {
    return (false, ScaledDistortion::zero());
  }

  let coded_tx_area = av1_get_coded_tx_size(tx_size).area();
  let mut residual = Aligned::<[MaybeUninit<i16>; 64 * 64]>::uninit_array();
  let mut coeffs = Aligned::<[MaybeUninit<T::Coeff>; 64 * 64]>::uninit_array();
  let mut qcoeffs =
    Aligned::<[MaybeUninit<T::Coeff>; 32 * 32]>::uninit_array();
  let mut rcoeffs =
    Aligned::<[MaybeUninit<T::Coeff>; 32 * 32]>::uninit_array();
  let residual = &mut residual.data[..tx_size.area()];
  let coeffs = &mut coeffs.data[..tx_size.area()];
  let qcoeffs = init_slice_repeat_mut(
    &mut qcoeffs.data[..coded_tx_area],
    T::Coeff::cast_from(0),
  );
  let rcoeffs = &mut rcoeffs.data[..coded_tx_area];

  let (visible_tx_w, visible_tx_h) = clip_visible_bsize(
    (fi.width + xdec) >> xdec,
    (fi.height + ydec) >> ydec,
    tx_size.block_size(),
    (frame_bo.0.x << MI_SIZE_LOG2) >> xdec,
    (frame_bo.0.y << MI_SIZE_LOG2) >> ydec,
  );

  if let Some(transformed) = transformed {
    debug_assert_eq!(transformed.len(), coeffs.len());
    for (c, &t) in coeffs.iter_mut().zip(transformed) {
      c.write(t);
    }
  } else {
    if visible_tx_w != 0 && visible_tx_h != 0 {
      pixel_diff(
        residual,
        &ts.input_tile.planes[p].subregion(area),
        &rec.subregion(area),
      );
    } else {
      residual.fill(MaybeUninit::new(0));
    }
    // SAFETY: `diff()` inits `tx_size.area()` elements when it matches size of `subregion(area)`
    let residual = unsafe { slice_assume_init_mut(residual) };

    forward_transform(
      residual,
      coeffs,
      tx_size.width(),
      tx_size,
      tx_type,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    );
  }
  // SAFETY: forward_transform initialized coeffs
  let coeffs = unsafe { slice_assume_init_mut(coeffs) };

  let weighted = fi.qm_levels[p] < 15 && tx_type < TxType::IDTX;
  let matrix = if weighted {
    quant_matrix(fi.qm_levels[p], p != 0, tx_size)
  } else {
    None
  };
  let frame_clipped_txw = (((fi.w_in_b - frame_bo.0.x) << MI_SIZE_LOG2)
    >> xdec)
    .min(tx_size.width());
  let frame_clipped_txh = (((fi.h_in_b - frame_bo.0.y) << MI_SIZE_LOG2)
    >> ydec)
    .min(tx_size.height());
  // libaom: av1_get_tx_type, fimode_to_intradir. A filter-intra block codes
  // its transform type in the context of the mode's intra direction.
  let coeff_mode = match pred_intra_param {
    IntraParam::Filter(filter) => filter.intra_direction(),
    _ => mode,
  };
  let optimize =
    fi.config.coeff_opt && qidx != 0 && tx_type != TxType::WHT_WHT;
  let eob = if optimize {
    let rate = || {
      cw.coeff_rate_model(
        p,
        tx_bo,
        coeff_mode,
        tx_size,
        tx_type,
        plane_bsize,
        xdec,
        ydec,
        fi.use_reduced_tx_set,
        frame_clipped_txw,
        frame_clipped_txh,
      )
    };
    let lambda = coeff_opt_lambda(
      fi,
      frame_bo,
      visible_tx_w << xdec,
      visible_tx_h << ydec,
      p,
      block_scale,
    );
    let encode_pass = rdo_type == RDOType::Encode;
    let forward = if weighted {
      forward_quant_matrix(fi.qm_levels[p], p != 0, tx_size)
    } else {
      None
    };
    let eob = ts.qc.quantize_optimized(
      coeffs,
      qcoeffs,
      tx_size,
      tx_type,
      matrix,
      forward,
      fi.sequence.bit_depth,
      lambda,
      !mode.is_intra(),
      p != 0,
      encode_pass,
      crate::sah_tune::optimize_tune(fi, p),
      fi.cpu_feature_level,
      rate,
    );
    // SAH: svt_aom_quantize_inv_quantize. Noise normalization follows the
    // optimization, on luma in the encode pass.
    if encode_pass
      && p == 0
      && eob != 0
      && tx_type != TxType::IDTX
      && fi.config.sah_tune
    {
      let qc = &ts.qc;
      crate::sah_tune::noise_normalization(
        coeffs,
        qcoeffs,
        eob,
        tx_size,
        tx_type,
        |pos| qc.step_at(pos, matrix),
        fi.config.noise_norm_strength,
      )
    } else {
      eob
    }
  } else if let Some(matrix) = matrix {
    ts.qc.quantize_with_matrix(coeffs, qcoeffs, tx_size, tx_type, Some(matrix))
  } else {
    ts.qc.quantize(coeffs, qcoeffs, tx_size, tx_type)
  };

  let has_coeff = if optimize
    || need_recon_pixel
    || rdo_type.needs_coeff_rate()
  {
    debug_assert!((((fi.w_in_b - frame_bo.0.x) << MI_SIZE_LOG2) >> xdec) >= 4);
    debug_assert!((((fi.h_in_b - frame_bo.0.y) << MI_SIZE_LOG2) >> ydec) >= 4);
    // libaom: av1_cost_coeffs_txb. With coefficient optimization, RDO prices
    // coefficients from the superblock's tables; the coded stream does not
    // change.
    if fi.config.coeff_opt && rdo_type != RDOType::Encode && w.counts_only() {
      cw.count_coeffs_lv_map(
        w,
        p,
        tx_bo,
        qcoeffs,
        eob,
        coeff_mode,
        tx_size,
        tx_type,
        plane_bsize,
        xdec,
        ydec,
        fi.use_reduced_tx_set,
        frame_clipped_txw,
        frame_clipped_txh,
      )
    } else {
      cw.write_coeffs_lv_map(
        w,
        p,
        tx_bo,
        qcoeffs,
        eob,
        coeff_mode,
        tx_size,
        tx_type,
        plane_bsize,
        xdec,
        ydec,
        fi.use_reduced_tx_set,
        frame_clipped_txw,
        frame_clipped_txh,
        fi.cpu_feature_level,
      )
    }
  } else {
    true
  };

  // Reconstruct
  if optimize {
    ts.qc.dequantize_optimized(
      qcoeffs,
      rcoeffs,
      matrix,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    );
  } else if let Some(matrix) = matrix {
    dequantize_with_matrix(
      qidx,
      qcoeffs,
      eob,
      rcoeffs,
      tx_size,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
      fi.cpu_feature_level,
      Some(matrix),
    );
  } else {
    dequantize(
      qidx,
      qcoeffs,
      eob,
      rcoeffs,
      tx_size,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
      fi.cpu_feature_level,
    );
  }
  // SAFETY: dequantize initialized rcoeffs
  let rcoeffs = unsafe { slice_assume_init_mut(rcoeffs) };

  let flat_qm_plane =
    rdo_type == RDOType::QmTxDistRealRate && fi.qm_levels[p] == 15;
  if eob == 0 {
    // All zero coefficients is a no-op
  } else if !fi.use_tx_domain_distortion || need_recon_pixel || flat_qm_plane {
    inverse_transform_add(
      rcoeffs,
      &mut rec.subregion_mut(area),
      eob,
      tx_size,
      tx_type,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    );
  }

  let tx_dist = if rdo_type.needs_tx_dist()
    && !flat_qm_plane
    && visible_tx_w != 0
    && visible_tx_h != 0
  {
    let scale_bits = 2 * (3 - get_log_tx_scale(tx_size));
    let raw_tx_dist = if rdo_type == RDOType::QmTxDistRealRate {
      qm_tx_distortion(coeffs, rcoeffs, matrix, tx_size, scale_bits)
    } else if fi.config.coeff_opt
      || matches!(
        pred_intra_param,
        IntraParam::Filter(_) | IntraParam::Palette(_)
      )
    {
      tx_coefficient_distortion::<_, true>(coeffs, rcoeffs, scale_bits)
    } else {
      tx_coefficient_distortion::<_, false>(coeffs, rcoeffs, scale_bits)
    };

    if rdo_type == RDOType::TxDistEstRate && !optimize {
      // look up rate and distortion in table
      let estimated_rate = estimate_rate(fi.base_q_idx, tx_size, raw_tx_dist);
      w.add_bits_frac(estimated_rate as u32);
    }

    let bias = if rdo_type == RDOType::QmTxDistRealRate {
      let footprint = BlockSize::from_width_and_height(
        tx_size.width() << xdec,
        tx_size.height() << ydec,
      );
      spatiotemporal_scale(fi, frame_bo, footprint)
    } else {
      distortion_scale(fi, frame_bo, bsize)
    };
    if let Some(tx_sse) = tx_sse {
      // libaom: dist_block_tx_domain (sse), the coefficients against zero.
      let raw_sse = tx_coefficient_distortion::<_, true>(
        coeffs,
        &rcoeffs[..0],
        scale_bits,
      );
      *tx_sse = RawDistortion::new(raw_sse) * bias * fi.dist_scale[p];
    }
    RawDistortion::new(raw_tx_dist) * bias * fi.dist_scale[p]
  } else {
    ScaledDistortion::zero()
  };

  (has_coeff, tx_dist)
}

/// # Panics
///
/// - If the block size is invalid for subsampling
#[profiling::function]
pub fn motion_compensate<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, luma_mode: PredictionMode, ref_frames: [RefType; 2],
  mvs: [MotionVector; 2], filters: [FilterMode; 2], motion_mode: MotionMode,
  bsize: BlockSize, tile_bo: TileBlockOffset, luma_only: bool,
  blend: InterBlend,
) {
  debug_assert!(!luma_mode.is_intra());

  let PlaneConfig { xdec: u_xdec, ydec: u_ydec, .. } = ts.input.planes[1].cfg;

  // Inter mode prediction can take place once for a whole partition,
  // instead of each tx-block.
  let num_planes = 1
    + if !luma_only
      && has_chroma(
        tile_bo,
        bsize,
        u_xdec,
        u_ydec,
        fi.sequence.chroma_sampling,
      ) {
      2
    } else {
      0
    };

  // dav1d: derive_warpmv; a block without a valid model uses translation.
  let warp = (motion_mode == MotionMode::WARPED_CAUSAL)
    .then(|| warp_model(ts, cw, bsize, tile_bo, ref_frames[0], mvs[0]))
    .flatten()
    // dav1d: mc (gmv_warp_allowed)
    .or_else(|| global_warp(fi, luma_mode, ref_frames[0], bsize));
  let frame_bo = ts.to_frame_block_offset(tile_bo).0;
  let luma_tile_rect = ts.tile_rect();
  let compound_buffer = &mut ts.inter_compound_buffers;
  for p in 0..num_planes {
    let plane_bsize = if p == 0 {
      bsize
    } else {
      bsize.subsampled_size(u_xdec, u_ydec).unwrap()
    };

    let rec = &mut ts.rec.planes[p];
    let po = tile_bo.plane_offset(rec.plane_cfg);
    let &PlaneConfig { xdec, ydec, .. } = rec.plane_cfg;
    let tile_rect = luma_tile_rect.decimated(xdec, ydec);

    let area = Area::BlockStartingAt { bo: tile_bo.0 };
    let (width, height) = (plane_bsize.width(), plane_bsize.height());

    // Inter-intra: predict the intra part in place first, since its edges
    // come from the reconstruction around the block, then keep a copy.
    // dav1d: recon_tmpl.c mc/interintra; libaom: av1_build_interintra_predictor
    let mut intra = ArrayVec::<T, { 32 * 32 }>::new();
    if let InterBlend::InterIntra { mode, .. } = blend {
      interintra_intra_pred(
        fi,
        rec,
        tile_rect,
        tile_bo,
        bsize,
        plane_bsize,
        mode,
        &mut intra,
      );
    }

    if let Some(model) =
      warp.as_ref().filter(|_| p == 0 || warps_chroma(bsize, xdec, ydec))
    {
      warp_plane(
        fi,
        p,
        ref_frames[0],
        model,
        (frame_bo.x * MI_SIZE, frame_bo.y * MI_SIZE),
        &mut rec.subregion_mut(area),
        plane_bsize.width(),
        plane_bsize.height(),
      );
    } else {
      predict_inter_plane(
        fi,
        tile_rect,
        p,
        po,
        &mut rec.subregion_mut(area),
        width,
        height,
        bsize.width() >> xdec,
        bsize.height() >> ydec,
        luma_mode,
        ref_frames,
        mvs,
        filters,
        &cw.bc.blocks.as_const(),
        tile_bo,
        compound_buffer,
        blend,
      );
    }

    if let InterBlend::InterIntra { mode, wedge } = blend {
      let dst = &mut rec.subregion_mut(area);
      match wedge {
        Some(index) => {
          let mask = wedge_mask(bsize, false, index as usize);
          interintra_blend(dst, &intra, width, height, |r, c| {
            subsampled_mask(mask, bsize.width(), r, c, xdec, ydec)
          });
        }
        None => interintra_blend(dst, &intra, width, height, |r, c| {
          smooth_interintra_weight(mode, r, c, width, height)
        }),
      }
    }
  }
  if motion_mode == MotionMode::OBMC_CAUSAL {
    overlap_neighbours(fi, ts, cw, bsize, tile_bo, num_planes);
  }
}

/// The intra half of an inter-intra prediction of one plane. It is built in
/// place, since its edges come from the reconstruction around the block, and
/// copied out to `out`.
// libaom: av1_build_intra_predictors_for_interintra
pub(crate) fn interintra_intra_pred<T: Pixel>(
  fi: &FrameInvariants<T>, rec: &mut PlaneRegionMut<'_, T>,
  tile_rect: TileRect, tile_bo: TileBlockOffset, bsize: BlockSize,
  plane_bsize: BlockSize, mode: crate::predict::InterIntraMode,
  out: &mut ArrayVec<T, { 32 * 32 }>,
) {
  let bit_depth = fi.sequence.bit_depth;
  let po = tile_bo.plane_offset(rec.plane_cfg);
  let tx_size = max_txsize_rect_lookup[plane_bsize as usize];
  let pred_mode = interintra_pred_mode(mode);
  let mut edge_buf = Aligned::uninit_array();
  let edges = get_intra_edges(
    &mut edge_buf,
    &rec.as_const(),
    tile_bo,
    0,
    0,
    bsize,
    po,
    tx_size,
    bit_depth,
    Some(pred_mode),
    fi.sequence.enable_intra_edge_filter,
    IntraParam::None,
  );
  let mut region = rec.subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
  pred_mode.predict_intra(
    tile_rect,
    &mut region,
    tx_size,
    bit_depth,
    &[],
    IntraParam::None,
    None,
    &edges,
    fi.cpu_feature_level,
  );
  out.clear();
  let (width, height) = (plane_bsize.width(), plane_bsize.height());
  for r in 0..height {
    out.extend(region[r][..width].iter().copied());
  }
}

/// The local warp model of a block from its neighbours as coded so far.
///
/// libaom: av1_findSamples, av1_selectSamples, av1_find_projection
pub(crate) fn warp_model<T: Pixel>(
  ts: &TileStateMut<'_, T>, cw: &ContextWriter, bsize: BlockSize,
  tile_bo: TileBlockOffset, ref_frame: RefType, mv: MotionVector,
) -> Option<WarpModel> {
  let samples =
    find_samples(&cw.bc.blocks.as_const(), tile_bo, bsize, ref_frame);
  local_warp_model(&samples, bsize, mv, ts.to_frame_block_offset(tile_bo).0)
}

/// Blend the above and left neighbours' motion into the block's prediction.
///
/// libaom: av1_build_obmc_inter_predictors_sb; dav1d: obmc
fn overlap_neighbours<T: Pixel>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>, cw: &ContextWriter,
  bsize: BlockSize, tile_bo: TileBlockOffset, num_planes: usize,
) {
  use crate::obmc::{ObmcPreds, Overlaps};
  let overlaps = Overlaps::new(&cw.bc.blocks.as_const(), tile_bo, bsize);
  let preds = ObmcPreds::new(fi, ts, &overlaps, tile_bo, bsize, num_planes);
  for p in 0..num_planes {
    let rec = &mut ts.rec.planes[p];
    let mut dst = rec.subregion_mut(Area::BlockStartingAt { bo: tile_bo.0 });
    preds.blend(p, &mut dst, &overlaps, bsize, fi.cpu_feature_level);
  }
}

/// Predict a plane region, including chroma shared by adjacent 4x4 luma blocks.
/// The earlier blocks contribute their own motion and interpolation filters.
pub(crate) fn predict_inter_plane<T: Pixel>(
  fi: &FrameInvariants<T>, tile_rect: TileRect, p: usize, po: PlaneOffset,
  dst: &mut PlaneRegionMut<'_, T>, width: usize, height: usize,
  part_width: usize, part_height: usize, mode: PredictionMode,
  ref_frames: [RefType; 2], mvs: [MotionVector; 2], filters: [FilterMode; 2],
  blocks: &TileBlocks<'_>, tile_bo: TileBlockOffset,
  compound_buffer: &mut InterCompoundBuffers, blend: InterBlend,
) {
  let cols = (width / part_width) as isize;
  let rows = (height / part_height) as isize;
  let current = (cols - 1, rows - 1);
  if (cols, rows) == (1, 1)
    || (0..rows).any(|y| {
      (0..cols).any(|x| {
        (x, y) != current
          && blocks[tile_bo.with_offset(x - current.0, y - current.1)]
            .mode
            .is_intra()
      })
    })
  {
    mode.predict_inter(
      fi,
      tile_rect,
      p,
      po,
      dst,
      width,
      height,
      ref_frames,
      mvs,
      filters,
      compound_buffer,
      blend,
    );
    return;
  }

  // Blocks smaller than 8x8 are never compound or inter-intra.
  debug_assert_eq!(blend, InterBlend::Average);

  for y in 0..rows {
    for x in 0..cols {
      let (refs, vectors, pair) = if (x, y) == current {
        (ref_frames, mvs, filters)
      } else {
        let block = &blocks[tile_bo.with_offset(x - current.0, y - current.1)];
        (block.ref_frames, block.mv, block.interp_filters)
      };
      let x = x * part_width as isize;
      let y = y * part_height as isize;
      mode.predict_inter(
        fi,
        tile_rect,
        p,
        PlaneOffset { x: po.x + x, y: po.y + y },
        &mut dst.subregion_mut(Area::StartingAt { x, y }),
        part_width,
        part_height,
        refs,
        vectors,
        pair,
        compound_buffer,
        InterBlend::Average,
      );
    }
  }
}

pub fn save_block_motion<T: Pixel>(
  ts: &mut TileStateMut<'_, T>, bsize: BlockSize, tile_bo: TileBlockOffset,
  ref_frame: usize, mv: MotionVector,
) {
  let tile_me_stats = &mut ts.me_stats[ref_frame];
  let tile_bo_x_end = (tile_bo.0.x + bsize.width_mi()).min(ts.mi_width);
  let tile_bo_y_end = (tile_bo.0.y + bsize.height_mi()).min(ts.mi_height);
  for mi_y in tile_bo.0.y..tile_bo_y_end {
    for mi_x in tile_bo.0.x..tile_bo_x_end {
      tile_me_stats[mi_y][mi_x].mv = mv;
    }
  }
}

#[profiling::function]
pub fn encode_block_pre_cdef<T: Pixel, W: Writer>(
  seq: &Sequence, ts: &TileStateMut<'_, T>, cw: &mut ContextWriter, w: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, decision: impl Into<BlockSkip>,
) -> bool {
  let decision = decision.into();
  let skip = decision != BlockSkip::None;
  cw.bc.blocks.set_skip(tile_bo, bsize, skip);
  if ts.segmentation.enabled
    && ts.segmentation.update_map
    && ts.segmentation.preskip
  {
    cw.write_segmentation(
      w,
      tile_bo,
      bsize,
      false,
      ts.segmentation.last_active_segid,
    );
  }
  if ts.skip_mode_present {
    let active = decision == BlockSkip::Mode;
    if ts
      .segmentation
      .permits_skip_mode(cw.bc.blocks[tile_bo].segmentation_idx, bsize)
    {
      cw.write_skip_mode(w, tile_bo, active);
    }
    cw.bc.blocks.set_skip_mode(tile_bo, bsize, active);
  }
  if decision != BlockSkip::Mode {
    cw.write_skip(w, tile_bo, skip);
  }
  if ts.segmentation.enabled
    && ts.segmentation.update_map
    && !ts.segmentation.preskip
  {
    cw.write_segmentation(
      w,
      tile_bo,
      bsize,
      skip,
      ts.segmentation.last_active_segid,
    );
  }
  if !skip && seq.enable_cdef {
    cw.bc.cdef_coded = true;
  }
  cw.bc.cdef_coded
}

/// # Panics
///
/// - If chroma and luma do not match for inter modes
/// - If an invalid motion vector is found
#[profiling::function]
pub fn encode_block_post_cdef<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, luma_mode: PredictionMode,
  chroma_mode: PredictionMode, angle_delta: AngleDelta,
  filter_intra: Option<FilterIntraMode>, palette: PaletteInfo,
  ref_frames: [RefType; 2], mvs: [MotionVector; 2], filters: [FilterMode; 2],
  motion_mode: MotionMode, blend: InterBlend, bsize: BlockSize,
  tile_bo: TileBlockOffset, decision: impl Into<BlockSkip>, cfl: CFLParams,
  tx_size: TxSize, tx_type: TxTypes, mode_context: usize,
  mv_stack: &[CandidateMV], rdo_type: RDOType, need_recon_pixel: bool,
  enc_stats: Option<&mut EncoderStats>,
) -> (bool, ScaledDistortion) {
  let decision = decision.into();
  let skip = decision != BlockSkip::None;
  let skip_mode = decision == BlockSkip::Mode;
  // libaom: rd_pick_skip_mode implies NEAREST_NEARESTMV and zero residual.
  let (luma_mode, chroma_mode, mvs) = if skip_mode {
    let mvs = [mv_stack[0].this_mv, mv_stack[0].comp_mv];
    if enc_stats.is_some() {
      save_block_motion(ts, bsize, tile_bo, ref_frames[0].to_index(), mvs[0]);
    }
    (PredictionMode::NEAREST_NEARESTMV, PredictionMode::NEAREST_NEARESTMV, mvs)
  } else {
    (luma_mode, chroma_mode, mvs)
  };
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
  let is_inter = !luma_mode.is_intra();
  if is_inter {
    assert!(luma_mode == chroma_mode);
  };
  // Skip mode implies an average; intra blocks have no blend.
  let blend = if is_inter && !skip_mode { blend } else { InterBlend::Average };
  debug_assert!(
    !blend.is_interintra()
      || (!luma_mode.is_compound() && interintra_allowed(bsize))
  );
  // AV1: a motion mode is read only where read_motion_mode reads one.
  // AV1: an inter-intra block (RefFrame[1] is INTRA_FRAME) codes none.
  let motion_mode_coded = is_inter
    && !skip_mode
    && !blend.is_interintra()
    && motion_mode_signalled(
      fi,
      &cw.bc.blocks.as_const(),
      tile_bo,
      bsize,
      luma_mode,
      ref_frames,
    );
  let motion_mode = if motion_mode_coded {
    motion_mode
  } else {
    MotionMode::SIMPLE_TRANSLATION
  };
  // libaom: motion_mode_allowed admits warped motion with at least one
  // sample; a model the decoder would reject is coded as translation.
  let warp_allowed = motion_mode_coded
    && fi.allow_warped_motion
    && fi.force_integer_mv == 0
    && !find_samples(&cw.bc.blocks.as_const(), tile_bo, bsize, ref_frames[0])
      .is_empty();
  let motion_mode = if motion_mode == MotionMode::WARPED_CAUSAL
    && (!warp_allowed
      || warp_model(ts, cw, bsize, tile_bo, ref_frames[0], mvs[0]).is_none())
  {
    MotionMode::SIMPLE_TRANSLATION
  } else {
    motion_mode
  };
  // libaom: av1_is_interp_needed is false for warped motion.
  let signal_filters = fi.is_filter_switchable
    && !skip_mode
    && motion_mode != MotionMode::WARPED_CAUSAL
    && luma_mode.needs_interp_filter(
      bsize,
      ref_frames,
      &fi.globalmv_transformation_type,
    );
  let filters = if fi.is_filter_switchable && !signal_filters {
    [FilterMode::REGULAR; 2]
  } else if motion_mode == MotionMode::WARPED_CAUSAL {
    [fi.default_filter; 2]
  } else {
    filters
  };
  let sb_size = if fi.sequence.use_128x128_superblock {
    BlockSize::BLOCK_128X128
  } else {
    BlockSize::BLOCK_64X64
  };
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  if skip {
    cw.bc.reset_skip_context(
      tile_bo,
      bsize,
      xdec,
      ydec,
      fi.sequence.chroma_sampling,
    );
  }
  #[cfg(test)]
  {
    cw.bc.blocks[tile_bo].temporal_candidate =
      is_inter && mode_context & TEMPORAL_CANDIDATE != 0;
  }
  cw.bc.blocks.set_block_size(tile_bo, bsize);
  // AV1: an inter block or a skip-mode block has no palette.
  let palette = if is_inter { PaletteInfo::default() } else { palette };
  debug_assert!(
    palette.size[0] == 0
      || (luma_mode == PredictionMode::DC_PRED && filter_intra.is_none())
  );
  debug_assert!(
    palette.size[1] == 0 || chroma_mode == PredictionMode::DC_PRED
  );
  cw.bc.blocks.set_mode(tile_bo, bsize, luma_mode, filter_intra, palette);
  cw.bc.blocks.set_tx_size(tile_bo, bsize, tx_size);
  cw.bc.blocks.set_ref_frames(tile_bo, bsize, ref_frames);
  cw.bc.blocks.set_motion_vectors(tile_bo, bsize, mvs);
  cw.bc.blocks.set_interp_filters(tile_bo, bsize, filters);
  cw.bc.blocks.set_motion_mode(
    tile_bo,
    bsize,
    motion_mode_coded.then_some(motion_mode),
  );
  cw.bc.blocks.set_blend(tile_bo, bsize, blend);

  if cw.bc.code_deltas && (bsize < sb_size || !skip) {
    if let Some(sbq) = fi.sb_quantizers.as_deref() {
      let sb_q = sbq.qidx[fi.sb_index(ts.to_frame_block_offset(tile_bo))];
      let delta = (sb_q as i32 - cw.bc.current_qidx as i32) >> sbq.res_log2;
      cw.write_delta_qindex(w, delta);
      cw.bc.current_qidx = sb_q;
    }
    if ts.deblock.block_deltas_enabled {
      cw.write_block_deblock_deltas(
        w,
        tile_bo,
        ts.deblock.block_delta_multi,
        planes,
      );
    }
  }
  cw.bc.code_deltas = false;

  if fi.frame_type.has_inter() && !skip_mode {
    cw.write_is_inter(w, tile_bo, is_inter);
    if is_inter {
      cw.fill_neighbours_ref_counts(tile_bo);
      cw.write_ref_frames(w, fi, tile_bo);

      if luma_mode.is_compound() {
        cw.write_compound_mode(w, luma_mode, mode_context);
      } else {
        cw.write_inter_mode(w, luma_mode, mode_context);
      }

      let ref_mv_idx = 0;
      let num_mv_found = mv_stack.len();

      if luma_mode == PredictionMode::NEWMV
        || luma_mode == PredictionMode::NEW_NEWMV
      {
        if luma_mode == PredictionMode::NEW_NEWMV {
          assert!(num_mv_found >= 2);
        }
        for idx in 0..2 {
          if num_mv_found > idx + 1 {
            let drl_mode = ref_mv_idx > idx;
            let ctx: usize = (mv_stack[idx].weight < REF_CAT_LEVEL) as usize
              + (mv_stack[idx + 1].weight < REF_CAT_LEVEL) as usize;
            cw.write_drl_mode(w, drl_mode, ctx);
            if !drl_mode {
              break;
            }
          }
        }
      }

      // libaom: setup_ref_mv_list pads the stack with gm_mv_candidates
      let tgmv = crate::global_motion::global_mvs(
        fi,
        ref_frames,
        bsize,
        ts.to_frame_block_offset(tile_bo).0,
      );
      let ref_mvs = if num_mv_found > 0 {
        [mv_stack[ref_mv_idx].this_mv, mv_stack[ref_mv_idx].comp_mv]
      } else {
        tgmv
      };

      let mv_precision = fi.mv_precision();

      if luma_mode == PredictionMode::NEWMV
        || luma_mode == PredictionMode::NEW_NEWMV
        || luma_mode == PredictionMode::NEW_NEARESTMV
      {
        cw.write_mv(w, mvs[0], ref_mvs[0], mv_precision);
      }
      if luma_mode == PredictionMode::NEW_NEWMV
        || luma_mode == PredictionMode::NEAREST_NEWMV
      {
        cw.write_mv(w, mvs[1], ref_mvs[1], mv_precision);
      }

      if luma_mode.has_nearmv() {
        let ref_mv_idx = luma_mode.ref_mv_idx();
        if luma_mode != PredictionMode::NEAR0MV {
          assert!(num_mv_found > ref_mv_idx);
        }

        for idx in 1..3 {
          if num_mv_found > idx + 1 {
            let drl_mode = ref_mv_idx > idx;
            let ctx: usize = (mv_stack[idx].weight < REF_CAT_LEVEL) as usize
              + (mv_stack[idx + 1].weight < REF_CAT_LEVEL) as usize;

            cw.write_drl_mode(w, drl_mode, ctx);
            if !drl_mode {
              break;
            }
          }
        }
        if mv_stack.len() > 1 {
          assert!(mv_stack[ref_mv_idx].this_mv.row == mvs[0].row);
          assert!(mv_stack[ref_mv_idx].this_mv.col == mvs[0].col);
        } else {
          assert_eq!(mvs[0], tgmv[0]);
        }
      } else if luma_mode == PredictionMode::NEARESTMV {
        if mv_stack.is_empty() {
          assert_eq!(mvs[0], tgmv[0]);
        } else {
          assert_eq!(mvs[0].row, mv_stack[0].this_mv.row);
          assert_eq!(mvs[0].col, mv_stack[0].this_mv.col);
        }
      }
      let tools = CompoundTools::of(&fi.sequence);
      let interintra_coded = !luma_mode.is_compound()
        && tools.interintra
        && interintra_allowed(bsize);
      // AV1 read_inter_block_mode_info: read_interintra_mode, then
      // read_motion_mode, then read_compound_type.
      if interintra_coded {
        cw.write_interintra(w, bsize, blend);
      }
      if motion_mode_coded {
        cw.write_motion_mode(w, bsize, motion_mode, warp_allowed);
      }
      if luma_mode.is_compound() {
        let equal_distance =
          ref_distance(fi, ref_frames[0]) == ref_distance(fi, ref_frames[1]);
        cw.write_compound_type(
          w,
          tile_bo,
          bsize,
          blend,
          tools,
          equal_distance,
        );
      } else if !interintra_coded {
        debug_assert_eq!(blend, InterBlend::Average);
      }
      if signal_filters {
        cw.write_interp_filters(w, tile_bo, ref_frames, filters);
      }
    } else {
      cw.write_intra_mode(w, bsize, luma_mode);
    }
  } else if !is_inter {
    cw.write_intra_mode_kf(w, tile_bo, luma_mode);
  }

  if !is_inter {
    // AV1 includes four-by-sixteen and sixteen-by-four in this size group.
    let at_least_64_samples = bsize.area() >= 64;
    if luma_mode.is_directional() && at_least_64_samples {
      cw.write_angle_delta(w, angle_delta.y, luma_mode);
    }
    if has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling) {
      cw.write_intra_uv_mode(w, chroma_mode, luma_mode, bsize);
      if chroma_mode.is_cfl() {
        assert!(bsize.cfl_allowed());
        cw.write_cfl_alphas(w, cfl);
      }
      if chroma_mode.is_directional() && at_least_64_samples {
        cw.write_angle_delta(w, angle_delta.uv, chroma_mode);
      }
    }

    if allow_palette(fi.allow_screen_content_tools > 0, bsize) {
      cw.write_palette_mode_info(
        w,
        bsize,
        tile_bo,
        luma_mode,
        chroma_mode,
        has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling),
        &palette,
        fi.sequence.bit_depth,
      );
    } else {
      debug_assert_eq!(palette, PaletteInfo::default());
    }

    // AV1: filter_intra_mode_info is read only without a luma palette.
    if fi.sequence.enable_filter_intra
      && luma_mode == PredictionMode::DC_PRED
      && palette.size[0] == 0
      && FilterIntraMode::allowed(bsize)
    {
      cw.write_filter_intra(w, filter_intra, bsize);
    }

    write_palette_tokens(fi, ts, cw, w, bsize, tile_bo, &palette);
  }

  // write tx_size here
  if fi.tx_mode_select {
    if bsize > BlockSize::BLOCK_4X4 && (!is_inter || !skip) {
      if !is_inter {
        cw.write_tx_size_intra(w, tile_bo, bsize, tx_size);
        cw.bc.update_tx_size_context(tile_bo, bsize, tx_size, false);
      } else {
        // write var_tx_size
        // if here, bsize > BLOCK_4X4 && is_inter && !skip && !Lossless
        debug_assert!(fi.tx_mode_select);
        debug_assert!(bsize > BlockSize::BLOCK_4X4);
        debug_assert!(is_inter);
        debug_assert!(!skip);
        let max_tx_size = max_txsize_rect_lookup[bsize as usize];
        debug_assert!(max_tx_size.block_size() <= BlockSize::BLOCK_64X64);

        cw.write_tx_size_inter(
          w,
          tile_bo,
          bsize,
          tile_bo,
          max_tx_size,
          tx_size,
          0,
        );
      }
    } else {
      debug_assert!(bsize == BlockSize::BLOCK_4X4 || (is_inter && skip));
      cw.bc.update_tx_size_context(tile_bo, bsize, tx_size, is_inter && skip);
    }
  }

  if let Some(enc_stats) = enc_stats {
    let pixels = tx_size.area();
    enc_stats.block_size_counts[bsize as usize] += pixels;
    enc_stats.tx_type_counts[tx_type.first() as usize] += pixels;
    enc_stats.luma_pred_mode_counts[luma_mode as usize] += pixels;
    enc_stats.chroma_pred_mode_counts[chroma_mode as usize] += pixels;
    if skip {
      enc_stats.skip_block_count += pixels;
    }
    if is_inter {
      let kind = match blend {
        InterBlend::Average if luma_mode.is_compound() => Some(0),
        InterBlend::Distance => Some(1),
        InterBlend::Wedge { .. } => Some(2),
        InterBlend::DiffWtd { .. } => Some(3),
        InterBlend::Average if interintra_allowed(bsize) => Some(4),
        InterBlend::InterIntra { wedge: None, .. } => Some(5),
        InterBlend::InterIntra { wedge: Some(_), .. } => Some(6),
        InterBlend::Average => None,
      };
      if let Some(kind) = kind {
        enc_stats.compound_blend_counts[kind] += 1;
      }
    }
  }

  if fi.sequence.enable_intra_edge_filter {
    for y in 0..bsize.height_mi() {
      if tile_bo.0.y + y >= ts.mi_height {
        continue;
      }
      for x in 0..bsize.width_mi() {
        if tile_bo.0.x + x >= ts.mi_width {
          continue;
        }
        let bi = &mut ts.coded_block_info[tile_bo.0.y + y][tile_bo.0.x + x];
        bi.luma_mode = luma_mode;
        bi.chroma_mode = chroma_mode;
        bi.reference_types = ref_frames;
      }
    }
  }

  if is_inter {
    motion_compensate(
      fi,
      ts,
      cw,
      luma_mode,
      ref_frames,
      mvs,
      filters,
      motion_mode,
      bsize,
      tile_bo,
      false,
      blend,
    );
    write_tx_tree(
      fi,
      ts,
      cw,
      w,
      luma_mode,
      angle_delta.y,
      tile_bo,
      bsize,
      tx_size,
      tx_type,
      skip,
      false,
      rdo_type,
      need_recon_pixel,
    )
  } else {
    write_tx_blocks(
      fi,
      ts,
      cw,
      w,
      luma_mode,
      chroma_mode,
      angle_delta,
      filter_intra,
      palette,
      tile_bo,
      bsize,
      tx_size,
      tx_type,
      skip,
      cfl,
      false,
      rdo_type,
      need_recon_pixel,
    )
  }
}

/// Writes the colour index maps of the planes with a palette.
// libaom: pack_map_tokens; AV1: palette_tokens
fn write_palette_tokens<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &TileStateMut<'_, T>, cw: &mut ContextWriter,
  w: &mut W, bsize: BlockSize, tile_bo: TileBlockOffset,
  palette: &PaletteInfo,
) {
  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let frame_bo = ts.to_frame_block_offset(tile_bo);
  let input = &ts.input_tile.planes;
  for (plane_type, &n) in palette.size.iter().enumerate() {
    if n == 0 {
      continue;
    }
    let dims = crate::palette::block_dims(
      bsize, plane_type, xdec, ydec, frame_bo, fi.w_in_b, fi.h_in_b,
    );
    let origin = tile_bo.plane_offset(&ts.input.planes[plane_type].cfg);
    let planes: &[&PlaneRegion<'_, T>] =
      if plane_type == 0 { &[&input[0]] } else { &[&input[1], &input[2]] };
    let mut map = [0u8; 64 * 64];
    crate::palette::color_map(
      planes,
      origin.x as usize,
      origin.y as usize,
      dims,
      palette,
      &mut map,
    );
    cw.write_palette_tokens(w, plane_type, n as usize, &map, dims);
  }
}

/// # Panics
///
/// - If attempting to encode a lossless block (not yet supported)
pub fn write_tx_blocks<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, luma_mode: PredictionMode,
  chroma_mode: PredictionMode, angle_delta: AngleDelta,
  filter_intra: Option<FilterIntraMode>, palette: PaletteInfo,
  tile_bo: TileBlockOffset, bsize: BlockSize, tx_size: TxSize,
  tx_type: TxTypes, skip: bool, cfl: CFLParams, luma_only: bool,
  rdo_type: RDOType, need_recon_pixel: bool,
) -> (bool, ScaledDistortion) {
  let bw = bsize.width_mi() / tx_size.width_mi();
  let bh = bsize.height_mi() / tx_size.height_mi();
  let qidx = get_qidx(fi, ts, cw, tile_bo);

  // TODO: Lossless is not yet supported.
  if !skip {
    assert_ne!(qidx, 0);
  }

  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let mut ac = Aligned::<[MaybeUninit<i16>; 32 * 32]>::uninit_array();
  let mut partition_has_coeff: bool = false;
  let mut tx_dist = ScaledDistortion::zero();
  let do_chroma =
    has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling);

  ts.qc.update(
    qidx,
    tx_size,
    luma_mode.is_intra(),
    fi.sequence.bit_depth,
    fi.dc_delta_q[0],
    0,
  );

  for by in 0..bh {
    for bx in 0..bw {
      let tx_bo = TileBlockOffset(BlockOffset {
        x: tile_bo.0.x + bx * tx_size.width_mi(),
        y: tile_bo.0.y + by * tx_size.height_mi(),
      });
      if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
        continue;
      }
      let po = tx_bo.plane_offset(&ts.input.planes[0].cfg);
      let (has_coeff, dist) = encode_tx_block(
        fi,
        ts,
        cw,
        w,
        0,
        tile_bo,
        bx,
        by,
        tx_bo,
        luma_mode,
        tx_size,
        tx_type.get(by * bw + bx),
        bsize,
        po,
        skip,
        qidx,
        &[],
        if palette.size[0] > 0 {
          IntraParam::Palette(palette)
        } else {
          filter_intra
            .map_or(IntraParam::AngleDelta(angle_delta.y), IntraParam::Filter)
        },
        rdo_type,
        need_recon_pixel,
      );
      partition_has_coeff |= has_coeff;
      tx_dist += dist;
    }
  }

  if !do_chroma
    || luma_only
    || fi.sequence.chroma_sampling == ChromaSampling::Cs400
  {
    return (partition_has_coeff, tx_dist);
  };
  debug_assert!(has_chroma(
    tile_bo,
    bsize,
    xdec,
    ydec,
    fi.sequence.chroma_sampling
  ));

  let uv_tx_size = bsize.largest_chroma_tx_size(xdec, ydec);

  let bw_uv =
    ((bw * tx_size.width_mi()) >> xdec).max(1) / uv_tx_size.width_mi();
  let bh_uv =
    ((bh * tx_size.height_mi()) >> ydec).max(1) / uv_tx_size.height_mi();

  let ac_data = if chroma_mode.is_cfl() {
    luma_ac(&mut ac.data, ts, tile_bo, bsize, tx_size, fi)
  } else {
    [].as_slice()
  };

  let uv_tx_type = if uv_tx_size.width() >= 32 || uv_tx_size.height() >= 32 {
    TxType::DCT_DCT
  } else {
    uv_intra_mode_to_tx_type_context(chroma_mode)
  };

  for p in 1..3 {
    ts.qc.update(
      qidx,
      uv_tx_size,
      true,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
    );
    let alpha = cfl.alpha(p - 1);
    for by in 0..bh_uv {
      for bx in 0..bw_uv {
        let tx_bo = TileBlockOffset(BlockOffset {
          x: tile_bo.0.x + ((bx * uv_tx_size.width_mi()) << xdec)
            - ((bw * tx_size.width_mi() == 1) as usize) * xdec,
          y: tile_bo.0.y + ((by * uv_tx_size.height_mi()) << ydec)
            - ((bh * tx_size.height_mi() == 1) as usize) * ydec,
        });

        let mut po = tile_bo.plane_offset(&ts.input.planes[p].cfg);
        po.x += (bx * uv_tx_size.width()) as isize;
        po.y += (by * uv_tx_size.height()) as isize;
        let (has_coeff, dist) = encode_tx_block(
          fi,
          ts,
          cw,
          w,
          p,
          tile_bo,
          bx,
          by,
          tx_bo,
          chroma_mode,
          uv_tx_size,
          uv_tx_type,
          bsize,
          po,
          skip,
          qidx,
          ac_data,
          if chroma_mode.is_cfl() {
            IntraParam::Alpha(alpha)
          } else if palette.size[1] > 0 {
            IntraParam::Palette(palette)
          } else {
            IntraParam::AngleDelta(angle_delta.uv)
          },
          rdo_type,
          need_recon_pixel,
        );
        partition_has_coeff |= has_coeff;
        tx_dist += dist;
      }
    }
  }

  (partition_has_coeff, tx_dist)
}

pub fn write_tx_tree<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, luma_mode: PredictionMode,
  angle_delta_y: i8, tile_bo: TileBlockOffset, bsize: BlockSize,
  tx_size: TxSize, tx_type: TxTypes, skip: bool, luma_only: bool,
  rdo_type: RDOType, need_recon_pixel: bool,
) -> (bool, ScaledDistortion) {
  if skip {
    return (false, ScaledDistortion::zero());
  }
  let bw = bsize.width_mi() / tx_size.width_mi();
  let bh = bsize.height_mi() / tx_size.height_mi();
  let qidx = get_qidx(fi, ts, cw, tile_bo);

  let PlaneConfig { xdec, ydec, .. } = ts.input.planes[1].cfg;
  let ac = &[0i16; 0];
  let mut partition_has_coeff: bool = false;
  let mut tx_dist = ScaledDistortion::zero();

  ts.qc.update(
    qidx,
    tx_size,
    luma_mode.is_intra(),
    fi.sequence.bit_depth,
    fi.dc_delta_q[0],
    0,
  );

  // Transform blocks have one size. They are coded depth first through the
  // split tree `write_tx_size_inter` wrote; `coded` marks the luma transform
  // blocks with coefficients, in raster order.
  // libaom: pack_txb_tokens
  debug_assert!(bw * bh <= MAX_TXB);
  let mut coded = 0u16;
  for (bx, by) in inter_txb_order(bsize, tx_size) {
    let tx_bo = TileBlockOffset(BlockOffset {
      x: tile_bo.0.x + bx * tx_size.width_mi(),
      y: tile_bo.0.y + by * tx_size.height_mi(),
    });
    if tx_bo.0.x >= ts.mi_width || tx_bo.0.y >= ts.mi_height {
      continue;
    }

    let po = tx_bo.plane_offset(&ts.input.planes[0].cfg);
    let (has_coeff, dist) = encode_tx_block(
      fi,
      ts,
      cw,
      w,
      0,
      tile_bo,
      0,
      0,
      tx_bo,
      luma_mode,
      tx_size,
      tx_type.get(by * bw + bx),
      bsize,
      po,
      skip,
      qidx,
      ac,
      IntraParam::AngleDelta(angle_delta_y),
      rdo_type,
      need_recon_pixel,
    );
    partition_has_coeff |= has_coeff;
    coded |= u16::from(has_coeff) << (by * bw + bx);
    tx_dist += dist;
  }

  if !has_chroma(tile_bo, bsize, xdec, ydec, fi.sequence.chroma_sampling)
    || luma_only
    || fi.sequence.chroma_sampling == ChromaSampling::Cs400
  {
    return (partition_has_coeff, tx_dist);
  };
  debug_assert!(has_chroma(
    tile_bo,
    bsize,
    xdec,
    ydec,
    fi.sequence.chroma_sampling
  ));

  let max_tx_size = max_txsize_rect_lookup[bsize as usize];
  debug_assert!(max_tx_size.block_size() <= BlockSize::BLOCK_64X64);
  let uv_tx_size = bsize.largest_chroma_tx_size(xdec, ydec);

  let bw_uv = (max_tx_size.width_mi() >> xdec).max(1) / uv_tx_size.width_mi();
  let bh_uv =
    (max_tx_size.height_mi() >> ydec).max(1) / uv_tx_size.height_mi();

  for p in 1..3 {
    ts.qc.update(
      qidx,
      uv_tx_size,
      false,
      fi.sequence.bit_depth,
      fi.dc_delta_q[p],
      fi.ac_delta_q[p],
    );

    for by in 0..bh_uv {
      for bx in 0..bw_uv {
        let tx_bo = TileBlockOffset(BlockOffset {
          x: tile_bo.0.x + ((bx * uv_tx_size.width_mi()) << xdec)
            - (max_tx_size.width_mi() == 1) as usize * xdec,
          y: tile_bo.0.y + ((by * uv_tx_size.height_mi()) << ydec)
            - (max_tx_size.height_mi() == 1) as usize * ydec,
        });

        let mut po = tile_bo.plane_offset(&ts.input.planes[p].cfg);
        po.x += (bx * uv_tx_size.width()) as isize;
        po.y += (by * uv_tx_size.height()) as isize;
        let uv_tx_type = uv_inter_tx_type(
          &tx_type,
          coded,
          bsize,
          tx_size,
          uv_tx_size,
          (bx * uv_tx_size.width_mi()) << xdec,
          (by * uv_tx_size.height_mi()) << ydec,
        );
        let (has_coeff, dist) = encode_tx_block(
          fi,
          ts,
          cw,
          w,
          p,
          tile_bo,
          bx,
          by,
          tx_bo,
          luma_mode,
          uv_tx_size,
          uv_tx_type,
          bsize,
          po,
          skip,
          qidx,
          ac,
          IntraParam::AngleDelta(angle_delta_y),
          rdo_type,
          need_recon_pixel,
        );
        partition_has_coeff |= has_coeff;
        tx_dist += dist;
      }
    }
  }

  (partition_has_coeff, tx_dist)
}

#[profiling::function]
pub fn encode_block_with_modes<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset,
  mode_decision: &PartitionParameters, rdo_type: RDOType,
  enc_stats: Option<&mut EncoderStats>,
) {
  let (mode_luma, mode_chroma) =
    (mode_decision.pred_mode_luma, mode_decision.pred_mode_chroma);
  let cfl = mode_decision.pred_cfl_params;
  let ref_frames = mode_decision.ref_frames;
  let mvs = mode_decision.mvs;
  let mut skip = mode_decision.skip;
  let mut cdef_coded = cw.bc.cdef_coded;

  // Set correct segmentation ID before encoding and before
  // rdo_tx_size_type().
  cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, mode_decision.sidx);

  let mut mv_stack = ArrayVec::<CandidateMV, 9>::new();
  let is_compound = ref_frames[1] != NONE_FRAME;
  let mode_context =
    cw.find_mvrefs(tile_bo, ref_frames, &mut mv_stack, bsize, fi, is_compound);

  let (tx_size, tx_type) =
    if mode_decision.skip == BlockSkip::None && !mode_decision.has_coeff {
      skip = BlockSkip::Residual;
      rdo_tx_size_type(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        mode_luma,
        mode_decision.filter_intra,
        mode_decision.palette,
        ref_frames,
        mvs,
        mode_decision.interp_filters,
        mode_decision.blend,
        skip,
      )
    } else {
      (mode_decision.tx_size, mode_decision.tx_type)
    };

  cdef_coded = encode_block_pre_cdef(
    &fi.sequence,
    ts,
    cw,
    if cdef_coded { w_post_cdef } else { w_pre_cdef },
    bsize,
    tile_bo,
    skip,
  );
  encode_block_post_cdef(
    fi,
    ts,
    cw,
    if cdef_coded { w_post_cdef } else { w_pre_cdef },
    mode_luma,
    mode_chroma,
    mode_decision.angle_delta,
    mode_decision.filter_intra,
    mode_decision.palette,
    ref_frames,
    mvs,
    mode_decision.interp_filters,
    mode_decision.motion_mode,
    mode_decision.blend,
    bsize,
    tile_bo,
    skip,
    cfl,
    tx_size,
    tx_type,
    mode_context,
    &mv_stack,
    rdo_type,
    true,
    enc_stats,
  );
}

#[profiling::function]
fn encode_partition_bottomup<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset, ref_rd_cost: f64,
  inter_cfg: &InterConfig, enc_stats: &mut EncoderStats,
) -> PartitionGroupParameters {
  if fi.config.ext_partitions {
    return partition_search::encode(
      fi,
      ts,
      cw,
      w_pre_cdef,
      w_post_cdef,
      bsize,
      tile_bo,
      inter_cfg,
      enc_stats,
      true,
    );
  }
  let rdo_type = RDOType::Encode;
  let mut rd_cost = f64::MAX;
  let mut best_rd = f64::MAX;
  let mut rdo_output = PartitionGroupParameters {
    rd_cost,
    part_type: PartitionType::PARTITION_INVALID,
    part_modes: ArrayVec::new(),
  };

  if tile_bo.0.x >= ts.mi_width || tile_bo.0.y >= ts.mi_height {
    return rdo_output;
  }

  let is_square = bsize.is_sqr();
  let hbs = bsize.width_mi() / 2;
  let has_cols = tile_bo.0.x + hbs < ts.mi_width;
  let has_rows = tile_bo.0.y + hbs < ts.mi_height;
  let is_straddle_x = tile_bo.0.x + bsize.width_mi() > ts.mi_width;
  let is_straddle_y = tile_bo.0.y + bsize.height_mi() > ts.mi_height;

  // TODO: Update for 128x128 superblocks
  assert!(fi.partition_range.max <= BlockSize::BLOCK_64X64);

  let must_split =
    is_square && (bsize > fi.partition_range.max || !has_cols || !has_rows);

  let can_split = // FIXME: sub-8x8 inter blocks not supported for non-4:2:0 sampling
    if fi.frame_type.has_inter() &&
      fi.sequence.chroma_sampling != ChromaSampling::Cs420 &&
      bsize <= BlockSize::BLOCK_8X8 {
      false
    } else {
      (bsize > fi.partition_range.min && is_square) || must_split
    };

  assert!(bsize >= BlockSize::BLOCK_8X8 || !can_split);

  let mut best_partition = PartitionType::PARTITION_INVALID;

  let cw_checkpoint = cw.checkpoint(&tile_bo, fi.sequence.chroma_sampling);
  let w_pre_checkpoint = w_pre_cdef.checkpoint();
  let w_post_checkpoint = w_post_cdef.checkpoint();

  // Code the whole block
  if !must_split {
    let cost = if bsize >= BlockSize::BLOCK_8X8 && is_square {
      let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
      let tell = w.tell_frac();
      cw.write_partition(w, tile_bo, PartitionType::PARTITION_NONE, bsize);
      compute_rd_cost(fi, w.tell_frac() - tell, ScaledDistortion::zero())
    } else {
      0.0
    };

    let mode_decision =
      rdo_mode_decision(fi, ts, cw, bsize, tile_bo, inter_cfg);

    if !mode_decision.pred_mode_luma.is_intra() {
      // Fill the saved motion structure
      save_block_motion(
        ts,
        mode_decision.bsize,
        mode_decision.bo,
        mode_decision.ref_frames[0].to_index(),
        mode_decision.mvs[0],
      );
    }

    rd_cost = mode_decision.rd_cost + cost;

    best_partition = PartitionType::PARTITION_NONE;
    best_rd = rd_cost;
    rdo_output.part_modes.push(mode_decision.clone());

    if !can_split {
      encode_block_with_modes(
        fi,
        ts,
        cw,
        w_pre_cdef,
        w_post_cdef,
        bsize,
        tile_bo,
        &mode_decision,
        rdo_type,
        Some(enc_stats),
      );
    }
  } // if !must_split

  let mut early_exit = false;

  // Test all partition types other than PARTITION_NONE by comparing their RD costs
  if can_split {
    debug_assert!(is_square);

    let mut partition_types = ArrayVec::<PartitionType, 3>::new();
    if bsize
      <= fi.config.speed_settings.partition.non_square_partition_max_threshold
      || is_straddle_x
      || is_straddle_y
    {
      if has_cols {
        partition_types.push(PartitionType::PARTITION_HORZ);
      }
      if !(fi.sequence.chroma_sampling == ChromaSampling::Cs422) && has_rows {
        partition_types.push(PartitionType::PARTITION_VERT);
      }
    }
    partition_types.push(PartitionType::PARTITION_SPLIT);

    for partition in partition_types {
      // (!has_rows || !has_cols) --> must_split
      debug_assert!((has_rows && has_cols) || must_split);
      // (!has_rows && has_cols) --> partition != PartitionType::PARTITION_VERT
      debug_assert!(
        has_rows || !has_cols || (partition != PartitionType::PARTITION_VERT)
      );
      // (has_rows && !has_cols) --> partition != PartitionType::PARTITION_HORZ
      debug_assert!(
        !has_rows || has_cols || (partition != PartitionType::PARTITION_HORZ)
      );
      // (!has_rows && !has_cols) --> partition == PartitionType::PARTITION_SPLIT
      debug_assert!(
        has_rows || has_cols || (partition == PartitionType::PARTITION_SPLIT)
      );

      cw.rollback(&cw_checkpoint);
      w_pre_cdef.rollback(&w_pre_checkpoint);
      w_post_cdef.rollback(&w_post_checkpoint);

      let subsize = bsize.subsize(partition).unwrap();
      let hbsw = subsize.width_mi(); // Half the block size width in blocks
      let hbsh = subsize.height_mi(); // Half the block size height in blocks
      let mut child_modes = ArrayVec::<PartitionParameters, 4>::new();
      rd_cost = 0.0;

      if bsize >= BlockSize::BLOCK_8X8 {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        let tell = w.tell_frac();
        cw.write_partition(w, tile_bo, partition, bsize);
        rd_cost =
          compute_rd_cost(fi, w.tell_frac() - tell, ScaledDistortion::zero());
      }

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

      early_exit = false;
      // If either of horz or vert partition types is being tested,
      // two partitioned rectangles, defined in 'partitions', of the current block
      // is passed to encode_partition_bottomup()
      for offset in partitions {
        if offset.0.x >= ts.mi_width || offset.0.y >= ts.mi_height {
          continue;
        }
        let child_rdo_output = encode_partition_bottomup(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          subsize,
          offset,
          best_rd,
          inter_cfg,
          enc_stats,
        );
        let cost = child_rdo_output.rd_cost;
        assert!(cost >= 0.0);

        if cost != f64::MAX {
          rd_cost += cost;
          if !must_split
            && fi.enable_early_exit
            && (rd_cost >= best_rd || rd_cost >= ref_rd_cost)
          {
            assert!(cost != f64::MAX);
            early_exit = true;
            break;
          } else if partition != PartitionType::PARTITION_SPLIT {
            child_modes.push(child_rdo_output.part_modes[0].clone());
          }
        }
      }

      if !early_exit && rd_cost < best_rd {
        best_rd = rd_cost;
        best_partition = partition;
        if partition != PartitionType::PARTITION_SPLIT {
          assert!(!child_modes.is_empty());
          rdo_output.part_modes = child_modes;
        }
      }
    }

    debug_assert!(
      early_exit || best_partition != PartitionType::PARTITION_INVALID
    );

    // If the best partition is not PARTITION_SPLIT, recode it
    if best_partition != PartitionType::PARTITION_SPLIT {
      assert!(!rdo_output.part_modes.is_empty());
      cw.rollback(&cw_checkpoint);
      w_pre_cdef.rollback(&w_pre_checkpoint);
      w_post_cdef.rollback(&w_post_checkpoint);

      assert!(best_partition != PartitionType::PARTITION_NONE || !must_split);
      let subsize = bsize.subsize(best_partition).unwrap();

      if bsize >= BlockSize::BLOCK_8X8 {
        let w: &mut W =
          if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
        cw.write_partition(w, tile_bo, best_partition, bsize);
      }
      for mode in rdo_output.part_modes.clone() {
        assert!(subsize == mode.bsize);

        if !mode.pred_mode_luma.is_intra() {
          save_block_motion(
            ts,
            mode.bsize,
            mode.bo,
            mode.ref_frames[0].to_index(),
            mode.mvs[0],
          );
        }

        // FIXME: redundant block re-encode
        encode_block_with_modes(
          fi,
          ts,
          cw,
          w_pre_cdef,
          w_post_cdef,
          mode.bsize,
          mode.bo,
          &mode,
          rdo_type,
          Some(enc_stats),
        );
      }
    }
  } // if can_split {

  assert!(best_partition != PartitionType::PARTITION_INVALID);

  if is_square
    && bsize >= BlockSize::BLOCK_8X8
    && (bsize == BlockSize::BLOCK_8X8
      || best_partition != PartitionType::PARTITION_SPLIT)
  {
    cw.bc.update_partition_context(
      tile_bo,
      bsize.subsize(best_partition).unwrap(),
      bsize,
    );
  }

  rdo_output.rd_cost = best_rd;
  rdo_output.part_type = best_partition;

  if best_partition != PartitionType::PARTITION_NONE {
    rdo_output.part_modes.clear();
  }
  if bsize == BlockSize::BLOCK_64X64 && fi.is_filter_switchable {
    count_interp_filters(fi, &cw.bc.blocks.as_const(), tile_bo, enc_stats);
  }
  #[cfg(test)]
  if bsize == BlockSize::BLOCK_64X64
    && (fi.sequence.enable_filter_intra || fi.config.palette)
  {
    count_intra_tool_blocks(
      &cw.bc.blocks.as_const(),
      &ts.coded_block_info,
      tile_bo,
      enc_stats,
    );
  }
  rdo_output
}

fn encode_partition_topdown<T: Pixel, W: Writer>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w_pre_cdef: &mut W, w_post_cdef: &mut W,
  bsize: BlockSize, tile_bo: TileBlockOffset,
  block_output: &Option<PartitionGroupParameters>, inter_cfg: &InterConfig,
  enc_stats: &mut EncoderStats,
) {
  if fi.config.ext_partitions {
    partition_search::encode(
      fi,
      ts,
      cw,
      w_pre_cdef,
      w_post_cdef,
      bsize,
      tile_bo,
      inter_cfg,
      enc_stats,
      false,
    );
    return;
  }
  if tile_bo.0.x >= ts.mi_width || tile_bo.0.y >= ts.mi_height {
    return;
  }
  let is_square = bsize.is_sqr();
  let rdo_type = RDOType::PixelDistRealRate;
  let hbs = bsize.width_mi() / 2;
  let has_cols = tile_bo.0.x + hbs < ts.mi_width;
  let has_rows = tile_bo.0.y + hbs < ts.mi_height;

  // TODO: Update for 128x128 superblocks
  debug_assert!(fi.partition_range.max <= BlockSize::BLOCK_64X64);

  let must_split =
    is_square && (bsize > fi.partition_range.max || !has_cols || !has_rows);

  let can_split = // FIXME: sub-8x8 inter blocks not supported for non-4:2:0 sampling
    if fi.frame_type.has_inter() &&
      fi.sequence.chroma_sampling != ChromaSampling::Cs420 &&
      bsize <= BlockSize::BLOCK_8X8 {
      false
    } else {
      (bsize > fi.partition_range.min && is_square) || must_split
    };

  let mut rdo_output =
    block_output.clone().unwrap_or_else(|| PartitionGroupParameters {
      part_type: PartitionType::PARTITION_INVALID,
      rd_cost: f64::MAX,
      part_modes: ArrayVec::new(),
    });

  let partition = if must_split {
    PartitionType::PARTITION_SPLIT
  } else if can_split {
    debug_assert!(bsize.is_sqr());

    // Blocks of sizes within the supported range are subjected to a partitioning decision
    rdo_output = rdo_partition_decision(
      fi,
      ts,
      cw,
      w_pre_cdef,
      w_post_cdef,
      bsize,
      tile_bo,
      &rdo_output,
      &[PartitionType::PARTITION_SPLIT, PartitionType::PARTITION_NONE],
      rdo_type,
      inter_cfg,
    );
    rdo_output.part_type
  } else {
    // Blocks of sizes below the supported range are encoded directly
    PartitionType::PARTITION_NONE
  };

  debug_assert!(partition != PartitionType::PARTITION_INVALID);

  let subsize = bsize.subsize(partition).unwrap();

  if bsize >= BlockSize::BLOCK_8X8 && is_square {
    let w: &mut W = if cw.bc.cdef_coded { w_post_cdef } else { w_pre_cdef };
    cw.write_partition(w, tile_bo, partition, bsize);
  }

  match partition {
    PartitionType::PARTITION_NONE => {
      let rdo_decision;
      let part_decision =
        if let Some(part_mode) = rdo_output.part_modes.first() {
          // The optimal prediction mode is known from a previous iteration
          part_mode
        } else {
          // Make a prediction mode decision for blocks encoded with no rdo_partition_decision call (e.g. edges)
          rdo_decision =
            rdo_mode_decision(fi, ts, cw, bsize, tile_bo, inter_cfg);
          &rdo_decision
        };

      let mut mode_luma = part_decision.pred_mode_luma;
      let mut mode_chroma = part_decision.pred_mode_chroma;

      let cfl = part_decision.pred_cfl_params;
      let skip = part_decision.skip;
      let ref_frames = part_decision.ref_frames;
      let mvs = part_decision.mvs;
      let mut cdef_coded = cw.bc.cdef_coded;

      // Set correct segmentation ID before encoding and before
      // rdo_tx_size_type().
      cw.bc.blocks.set_segmentation_idx(tile_bo, bsize, part_decision.sidx);

      // NOTE: Cannot avoid calling rdo_tx_size_type() here again,
      // because, with top-down partition RDO, the neighboring contexts
      // of current partition can change, i.e. neighboring partitions can split down more.
      let (tx_size, tx_type) = rdo_tx_size_type(
        fi,
        ts,
        cw,
        bsize,
        tile_bo,
        mode_luma,
        part_decision.filter_intra,
        part_decision.palette,
        ref_frames,
        mvs,
        part_decision.interp_filters,
        part_decision.blend,
        skip,
      );

      let mut mv_stack = ArrayVec::<CandidateMV, 9>::new();
      let is_compound = ref_frames[1] != NONE_FRAME;
      let mode_context = cw.find_mvrefs(
        tile_bo,
        ref_frames,
        &mut mv_stack,
        bsize,
        fi,
        is_compound,
      );

      // TODO: proper remap when is_compound is true
      if !mode_luma.is_intra() {
        if is_compound && mode_luma != PredictionMode::GLOBAL_GLOBALMV {
          let match0 = mv_stack[0].this_mv.row == mvs[0].row
            && mv_stack[0].this_mv.col == mvs[0].col;
          let match1 = mv_stack[0].comp_mv.row == mvs[1].row
            && mv_stack[0].comp_mv.col == mvs[1].col;

          let match2 = mv_stack[1].this_mv.row == mvs[0].row
            && mv_stack[1].this_mv.col == mvs[0].col;
          let match3 = mv_stack[1].comp_mv.row == mvs[1].row
            && mv_stack[1].comp_mv.col == mvs[1].col;

          let match4 = mv_stack.len() > 2 && mv_stack[2].this_mv == mvs[0];
          let match5 = mv_stack.len() > 2 && mv_stack[2].comp_mv == mvs[1];

          let match6 = mv_stack.len() > 3 && mv_stack[3].this_mv == mvs[0];
          let match7 = mv_stack.len() > 3 && mv_stack[3].comp_mv == mvs[1];

          mode_luma = if match0 && match1 {
            PredictionMode::NEAREST_NEARESTMV
          } else if match2 && match3 {
            PredictionMode::NEAR_NEAR0MV
          } else if match4 && match5 {
            PredictionMode::NEAR_NEAR1MV
          } else if match6 && match7 {
            PredictionMode::NEAR_NEAR2MV
          } else if match0 {
            PredictionMode::NEAREST_NEWMV
          } else if match1 {
            PredictionMode::NEW_NEARESTMV
          } else {
            PredictionMode::NEW_NEWMV
          };

          if mode_luma != PredictionMode::NEAREST_NEARESTMV
            && mvs[0].row == 0
            && mvs[0].col == 0
            && mvs[1].row == 0
            && mvs[1].col == 0
            && ref_frames.iter().all(|r| {
              fi.global_motion[r.to_index()].wmtype == GlobalMVMode::IDENTITY
            })
          {
            mode_luma = PredictionMode::GLOBAL_GLOBALMV;
          }
          mode_chroma = mode_luma;
        } else if !is_compound
          && mode_luma != PredictionMode::GLOBALMV
          && fi.global_motion[ref_frames[0].to_index()].wmtype
            != GlobalMVMode::IDENTITY
        {
          // A reference with a model: GLOBALMV would change the prediction,
          // so only a stack entry, padded with the global vector as the
          // decoder pads it, can replace NEWMV.
          // libaom: setup_ref_mv_list (gm_mv_candidates padding)
          let tgmv = crate::global_motion::global_mvs(
            fi,
            ref_frames,
            bsize,
            ts.to_frame_block_offset(tile_bo).0,
          );
          mode_luma = PredictionMode::NEWMV;
          for (k, m) in [
            PredictionMode::NEARESTMV,
            PredictionMode::NEAR0MV,
            PredictionMode::NEAR1MV,
            PredictionMode::NEAR2MV,
          ]
          .into_iter()
          .enumerate()
          {
            let cand = if k < mv_stack.len() {
              mv_stack[k].this_mv
            } else if k < 2 {
              tgmv[0]
            } else {
              continue;
            };
            if cand == mvs[0] {
              mode_luma = m;
            }
          }
          mode_chroma = mode_luma;
        } else if !is_compound && mode_luma != PredictionMode::GLOBALMV {
          mode_luma = PredictionMode::NEWMV;
          for (c, m) in mv_stack.iter().take(4).zip(
            [
              PredictionMode::NEARESTMV,
              PredictionMode::NEAR0MV,
              PredictionMode::NEAR1MV,
              PredictionMode::NEAR2MV,
            ]
            .iter(),
          ) {
            if c.this_mv.row == mvs[0].row && c.this_mv.col == mvs[0].col {
              mode_luma = *m;
            }
          }
          if mode_luma == PredictionMode::NEWMV
            && mvs[0].row == 0
            && mvs[0].col == 0
          {
            mode_luma = if mv_stack.is_empty() {
              PredictionMode::NEARESTMV
            } else if mv_stack.len() == 1 {
              PredictionMode::NEAR0MV
            } else {
              PredictionMode::GLOBALMV
            };
          }
          mode_chroma = mode_luma;
        }

        save_block_motion(
          ts,
          part_decision.bsize,
          part_decision.bo,
          part_decision.ref_frames[0].to_index(),
          part_decision.mvs[0],
        );
      }

      // FIXME: every final block that has gone through the RDO decision process is encoded twice
      cdef_coded = encode_block_pre_cdef(
        &fi.sequence,
        ts,
        cw,
        if cdef_coded { w_post_cdef } else { w_pre_cdef },
        bsize,
        tile_bo,
        skip,
      );
      encode_block_post_cdef(
        fi,
        ts,
        cw,
        if cdef_coded { w_post_cdef } else { w_pre_cdef },
        mode_luma,
        mode_chroma,
        part_decision.angle_delta,
        part_decision.filter_intra,
        part_decision.palette,
        ref_frames,
        mvs,
        part_decision.interp_filters,
        part_decision.motion_mode,
        part_decision.blend,
        bsize,
        tile_bo,
        skip,
        cfl,
        tx_size,
        tx_type,
        mode_context,
        &mv_stack,
        RDOType::Encode,
        true,
        Some(enc_stats),
      );
    }
    PARTITION_SPLIT | PARTITION_HORZ | PARTITION_VERT => {
      if !rdo_output.part_modes.is_empty() {
        debug_assert!(can_split && !must_split);

        // The optimal prediction modes for each split block is known from an rdo_partition_decision() call
        for mode in rdo_output.part_modes {
          // Each block is subjected to a new splitting decision
          encode_partition_topdown(
            fi,
            ts,
            cw,
            w_pre_cdef,
            w_post_cdef,
            subsize,
            mode.bo,
            &Some(PartitionGroupParameters {
              rd_cost: mode.rd_cost,
              part_type: PartitionType::PARTITION_NONE,
              part_modes: [mode][..].try_into().unwrap(),
            }),
            inter_cfg,
            enc_stats,
          );
        }
      } else {
        debug_assert!(must_split);
        let hbsw = subsize.width_mi(); // Half the block size width in blocks
        let hbsh = subsize.height_mi(); // Half the block size height in blocks
        let four_partitions = [
          tile_bo,
          TileBlockOffset(BlockOffset {
            x: tile_bo.0.x + hbsw,
            y: tile_bo.0.y,
          }),
          TileBlockOffset(BlockOffset {
            x: tile_bo.0.x,
            y: tile_bo.0.y + hbsh,
          }),
          TileBlockOffset(BlockOffset {
            x: tile_bo.0.x + hbsw,
            y: tile_bo.0.y + hbsh,
          }),
        ];
        let partitions = get_sub_partitions(&four_partitions, partition);

        partitions.iter().for_each(|&offset| {
          encode_partition_topdown(
            fi,
            ts,
            cw,
            w_pre_cdef,
            w_post_cdef,
            subsize,
            offset,
            &None,
            inter_cfg,
            enc_stats,
          );
        });
      }
    }
    _ => unreachable!(),
  }

  if is_square
    && bsize >= BlockSize::BLOCK_8X8
    && (bsize == BlockSize::BLOCK_8X8
      || partition != PartitionType::PARTITION_SPLIT)
  {
    cw.bc.update_partition_context(tile_bo, subsize, bsize);
  }
  if bsize == BlockSize::BLOCK_64X64 && fi.is_filter_switchable {
    count_interp_filters(fi, &cw.bc.blocks.as_const(), tile_bo, enc_stats);
  }
  #[cfg(test)]
  if bsize == BlockSize::BLOCK_64X64
    && (fi.sequence.enable_filter_intra || fi.config.palette)
  {
    count_intra_tool_blocks(
      &cw.bc.blocks.as_const(),
      &ts.coded_block_info,
      tile_bo,
      enc_stats,
    );
  }
}

// Inspect each final block origin once, after all partition trials and recodes.
#[cfg(test)]
fn count_intra_tool_blocks(
  blocks: &TileBlocks<'_>, info: &MiTileState, bo: TileBlockOffset,
  stats: &mut EncoderStats,
) {
  for y in bo.0.y..(bo.0.y + MIB_SIZE).min(blocks.rows()) {
    for x in bo.0.x..(bo.0.x + MIB_SIZE).min(blocks.cols()) {
      let block = &blocks[y][x];
      if x % block.bsize.width_mi() == 0 && y % block.bsize.height_mi() == 0 {
        for (count, &size) in
          stats.palette_blocks.iter_mut().zip(&block.palette.size)
        {
          *count += usize::from(size > 0);
        }
        if let Some(mode) = block.filter_intra {
          stats.filter_intra_blocks[mode as usize] += 1;
          stats.filter_intra_split_blocks +=
            usize::from(block.txsize.block_size() != block.bsize);
          stats.filter_intra_cfl_blocks +=
            usize::from(info[y][x].chroma_mode.is_cfl());
        }
      }
    }
  }
}

// Count the final block at its top-left MI after partition trials and rollbacks.
fn count_interp_filters<T: Pixel>(
  fi: &FrameInvariants<T>, blocks: &TileBlocks<'_>, bo: TileBlockOffset,
  stats: &mut EncoderStats,
) {
  let extent = BlockSize::BLOCK_64X64.width_mi();
  for y in bo.0.y..(bo.0.y + extent).min(blocks.rows()) {
    let mut x = bo.0.x;
    while x < (bo.0.x + extent).min(blocks.cols()) {
      let b = &blocks[y][x];
      if y % b.bsize.height_mi() == 0
        && b.mode.needs_interp_filter(
          b.bsize,
          b.ref_frames,
          &fi.globalmv_transformation_type,
        )
      {
        let refs = if b.mode.is_compound() { 2 } else { 1 };
        let mvs = &b.mv[..refs];
        let cs = fi.sequence.chroma_sampling;
        let vertical_mask = if cs == ChromaSampling::Cs420 { 15 } else { 7 };
        let horizontal_mask =
          if matches!(cs, ChromaSampling::Cs420 | ChromaSampling::Cs422) {
            15
          } else {
            7
          };
        let active = [
          mvs.iter().any(|mv| mv.row & vertical_mask != 0),
          mvs.iter().any(|mv| mv.col & horizontal_mask != 0),
        ];
        for (f, active) in b.interp_filters.into_iter().zip(active) {
          if active {
            stats.interp_filter_counts[f as usize] += 1;
          }
        }
        let fractional = mvs.iter().any(|mv| (mv.row | mv.col) & 7 != 0);
        stats.interp_motion_counts[fractional as usize] += 1;
      }
      x += b.bsize.width_mi();
    }
  }
}

fn get_initial_cdfcontext<T: Pixel>(fi: &FrameInvariants<T>) -> CDFContext {
  let cdf = if fi.primary_ref_frame == PRIMARY_REF_NONE {
    None
  } else {
    let ref_frame_idx = fi.ref_frames[fi.primary_ref_frame as usize] as usize;
    let ref_frame = fi.rec_buffer.frames[ref_frame_idx].as_ref();
    ref_frame.map(|rec| rec.cdfs)
  };

  // return the retrieved instance if any, a new one otherwise
  cdf.unwrap_or_else(|| CDFContext::new(fi.base_q_idx))
}

enum TileBitstream {
  Encoded(Vec<u8>),
  Recorded(WriterBase<WriterRecorder>),
}

// libaom: fix_interp_filter signals a fixed filter only for a single used value.
fn unanimous_interp_filter(mask: u16) -> Option<FilterMode> {
  match mask {
    1 => Some(FilterMode::REGULAR),
    2 => Some(FilterMode::SMOOTH),
    4 => Some(FilterMode::SHARP),
    _ => None,
  }
}

#[profiling::function]
fn encode_tile_group<T: Pixel>(
  fi: &mut FrameInvariants<T>, fs: &mut FrameState<T>, inter_cfg: &InterConfig,
) -> (Vec<u8>, Option<FilterMode>) {
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
  let mut blocks = FrameBlocks::new(fi.w_in_b, fi.h_in_b);
  let ti = fi.sequence.tiling;
  let full_search = fi.cdef_search_method == CDEFSearchMethod::FullSearch;
  // The frame restoration search needs the whole CDEF'd frame, so its
  // superblocks are coded after the frame filters as with the CDEF search.
  let lr_search = fi.config.restoration_search.is_some()
    && fi.sequence.enable_restoration
    && !fi.allow_intrabc;
  let deferred = full_search || lr_search;

  let initial_cdf = get_initial_cdfcontext(fi);
  // dynamic allocation: once per frame
  let mut cdfs = vec![initial_cdf; ti.tile_count()];

  let defer_filters = fi.frame_type.has_inter() && fi.is_filter_switchable;
  let frame_me_stats = fs.frame_me_stats.clone();
  let mut frame_me_stats = frame_me_stats.write().expect("poisoned lock");
  let tile_contexts = ti
    .tile_iter_mut(fs, &mut blocks, &mut frame_me_stats[..])
    .zip(cdfs.iter_mut())
    .collect::<Vec<_>>()
    .into_par_iter();
  let mut recordings = Vec::new();
  let (mut tiles, stats): (Vec<TileBitstream>, Vec<_>) = if deferred {
    let (queues, stats): (Vec<_>, Vec<_>) = tile_contexts
      .map(|(mut ctx, cdf)| {
        let mut queue = VecDeque::new();
        let (_, stats) = encode_tile(
          fi,
          &mut ctx.ts,
          cdf,
          &mut ctx.tb,
          inter_cfg,
          WriterRecorder::new(),
          Some(&mut queue),
        );
        (queue, stats)
      })
      .unzip();
    recordings = queues;
    (Vec::new(), stats)
  } else {
    tile_contexts
      .map(|(mut ctx, cdf)| {
        if defer_filters {
          let (symbols, stats) = encode_tile(
            fi,
            &mut ctx.ts,
            cdf,
            &mut ctx.tb,
            inter_cfg,
            WriterRecorder::new(),
            None,
          );
          (TileBitstream::Recorded(symbols), stats)
        } else {
          let (mut writer, stats) = encode_tile(
            fi,
            &mut ctx.ts,
            cdf,
            &mut ctx.tb,
            inter_cfg,
            WriterEncoder::new(),
            None,
          );
          (TileBitstream::Encoded(writer.done()), stats)
        }
      })
      .unzip()
  };
  drop(frame_me_stats);

  if fi.sequence.enable_ref_frame_mvs {
    fs.saved_field =
      Some(Arc::new(crate::temporal_mv::SavedField::save(fi, &blocks)));
  }
  #[cfg(test)]
  if fi.sequence.enable_ref_frame_mvs {
    for y in 0..blocks.rows {
      for x in 0..blocks.cols {
        let b = &blocks[y][x];
        if b.n4_w > 0
          && b.n4_h > 0
          && x % b.n4_w as usize == 0
          && y % b.n4_h as usize == 0
        {
          fs.enc_stats.temporal_counts[0] += 1;
          fs.enc_stats.temporal_counts[1] += usize::from(b.temporal_candidate);
          fs.enc_stats.temporal_counts[2] += usize::from(b.skip_mode);
        }
      }
    }
  }
  for tile_stats in stats {
    fs.enc_stats += &tile_stats;
  }
  if (fi.config.coeff_opt || fi.config.sah_tune) && !fi.intra_only {
    // SAH: update_b counts the intra area for later frames' lambda.
    let intra = (0..blocks.rows)
      .map(|y| blocks[y].iter().filter(|b| !b.is_inter()).count())
      .sum::<usize>();
    fs.intra_coded_area =
      Some((100 * intra / (blocks.rows * blocks.cols)) as u8);
  }
  // Count each final block once, at its top-left 4x4, after every partition
  // trial has been rolled back.
  fs.obmc_used = [[0; 2]; BlockSize::BLOCK_SIZES_ALL];
  if fi.is_motion_mode_switchable {
    for y in 0..blocks.rows {
      for (x, b) in blocks[y].iter().enumerate() {
        if b.n4_w > 0
          && b.n4_h > 0
          && x % b.n4_w as usize == 0
          && y % b.n4_h as usize == 0
        {
          if let Some(m) = b.motion_mode {
            fs.enc_stats.motion_mode_counts[m as usize] += 1;
            // libaom: update_state counts blocks whose motion_mode_allowed
            // reaches OBMC_CAUSAL.
            fs.obmc_used[b.bsize as usize]
              [usize::from(m == MotionMode::OBMC_CAUSAL)] += 1;
          }
        }
      }
    }
  }
  #[cfg(test)]
  for y in 0..blocks.rows {
    for block in &blocks[y] {
      if !block.is_inter() {
        continue;
      }
      let compound = usize::from(block.has_second_ref());
      if fi.is_filter_switchable
        && !block.mode.needs_interp_filter(
          block.bsize,
          block.ref_frames,
          &fi.globalmv_transformation_type,
        )
      {
        assert_eq!(block.interp_filters, [FilterMode::REGULAR; 2]);
        fs.enc_stats.inferred_global_modes |= 1 << compound;
        continue;
      }
      let [v, h] = block.interp_filters;
      fs.enc_stats.interp_filter_masks[compound] |=
        1 << (3 * v as usize + h as usize);
    }
  }
  if fi.config.eighth_pel && fi.frame_type.has_inter() {
    // SAH: update_b, svt_aom_rest_kernel_iter. Count the aligned luma area using either reference.
    let grid = blocks.as_tile_blocks();
    let mut odd = 0u64;
    if fi.allow_high_precision_mv {
      for y in 0..grid.rows() {
        for b in &grid[y][..grid.cols()] {
          let odd_mv = |mv: MotionVector| (mv.row | mv.col) & 1 != 0;
          if !b.mode.is_intra()
            && (odd_mv(b.mv[0]) || b.mode.is_compound() && odd_mv(b.mv[1]))
          {
            odd += 1;
          }
        }
      }
    }
    fs.frame_me_stats
      .write()
      .expect("poisoned lock")
      .high_precision_area_pct =
      Some((100 * odd / (grid.cols() * grid.rows()) as u64) as u8);
  }
  #[cfg(test)]
  if fi.frame_type.has_inter() {
    fs.enc_stats.high_precision_mv = Some(fi.allow_high_precision_mv);
    fs.enc_stats.reference_hp_areas = fi.reference_hp_areas();
    let grid = blocks.as_tile_blocks();
    for y in 0..grid.rows() {
      let mut x = 0;
      while x < grid.cols() {
        let b = &grid[y][x];
        if y % b.bsize.height_mi() == 0 && !b.mode.is_intra() {
          if b.mode.is_compound() {
            fs.enc_stats.compound_mv_blocks += 1;
          }
          for i in 0..if b.mode.is_compound() { 2 } else { 1 } {
            let mv = b.mv[i];
            assert_eq!(fi.mv_precision().lower(mv), mv);
            let coded = if i == 0 {
              matches!(
                b.mode,
                PredictionMode::NEWMV
                  | PredictionMode::NEW_NEWMV
                  | PredictionMode::NEW_NEARESTMV
              )
            } else {
              matches!(
                b.mode,
                PredictionMode::NEW_NEWMV | PredictionMode::NEAREST_NEWMV
              )
            };
            if coded {
              fs.enc_stats.coded_mv_counts
                [((mv.row | mv.col) & 1) as usize] += 1;
            }
          }
        }
        x += b.bsize.width_mi();
      }
    }
  }

  /* Frame deblocking operates over a single large tile wrapping the
   * frame rather than the frame itself so that deblocking is
   * available inside RDO when needed */
  /* TODO: Don't apply if lossless */
  let levels = fs.apply_tile_state_mut(|ts| {
    let rec = &mut ts.rec;
    deblock_filter_optimize(
      fi,
      &rec.as_const(),
      &ts.input.as_tile(),
      &blocks.as_tile_blocks(),
      fi.width,
      fi.height,
    )
  });
  fs.deblock.levels = levels;

  if fs.deblock.levels[0] != 0 || fs.deblock.levels[1] != 0 {
    fs.apply_tile_state_mut(|ts| {
      let rec = &mut ts.rec;
      deblock_filter_frame(
        ts.deblock,
        rec,
        &blocks.as_tile_blocks(),
        fi.width,
        fi.height,
        fi.sequence.bit_depth,
        planes,
      );
    });
  }

  let decision = full_search
    .then(|| search_frame_cdef(fi, &fs.rec, &fs.input, &mut blocks));
  if let Some(decision) = &decision {
    fi.cdef_bits = decision.bits;
    fi.cdef_damping = decision.damping;
    fi.cdef_y_strengths = decision.y_strengths;
    fi.cdef_uv_strengths = decision.uv_strengths;
  }
  if lr_search && !full_search && fi.sequence.enable_cdef {
    // The superblock CDEF choice, without restoration, on the deblocked
    // frame; the restoration search follows on the CDEF'd frame.
    let frame_me_stats = fs.frame_me_stats.clone();
    let frame_me_stats = &mut *frame_me_stats.write().expect("poisoned lock");
    ti.tile_iter_mut(fs, &mut blocks, &mut frame_me_stats[..])
      .zip(&cdfs)
      .zip(&recordings)
      .collect::<Vec<_>>()
      .into_par_iter()
      .for_each(|((mut ctx, cdf), queue)| {
        let mut trial_cdf = *cdf;
        replay_tile(
          fi,
          &mut ctx.ts,
          &mut ctx.tb,
          &mut trial_cdf,
          queue,
          &mut WriterCounter::new(),
          true,
          false,
        );
      });
  }

  if fi.sequence.enable_cdef || fi.sequence.enable_restoration {
    // Until the loop filters are better pipelined, we'll need to keep
    // around a copy of both the deblocked and cdeffed frame.
    let deblocked_frame = (*fs.rec).clone();

    /* TODO: Don't apply if lossless */
    if fi.sequence.enable_cdef {
      fs.apply_tile_state_mut(|ts| {
        let rec = &mut ts.rec;
        let tb = blocks.as_tile_blocks();
        if let Some(decision) = decision {
          decision.filter_frame(fi, &deblocked_frame, &tb, rec);
        } else {
          cdef_filter_tile(fi, &deblocked_frame, &tb, rec);
        }
      });
    }
    /* TODO: Don't apply if lossless */
    if lr_search {
      fs.restoration = crate::lrf_search::pick_filter_restoration(
        fi,
        &fs.input,
        &fs.rec,
        &deblocked_frame,
        &initial_cdf,
      );
    } else if full_search && fi.sequence.enable_restoration {
      // The counting pass sees the same symbol order and restoration CDFs
      // as the final writer. Only its chosen restoration units persist.
      let frame_me_stats = fs.frame_me_stats.clone();
      let frame_me_stats =
        &mut *frame_me_stats.write().expect("poisoned lock");
      ti.tile_iter_mut(fs, &mut blocks, &mut frame_me_stats[..])
        .zip(&cdfs)
        .zip(&recordings)
        .collect::<Vec<_>>()
        .into_par_iter()
        .for_each(|((mut ctx, cdf), queue)| {
          let mut trial_cdf = *cdf;
          ctx.ts.integral_buffer =
            IntegralImageBuffer::zeroed(SOLVE_IMAGE_SIZE);
          replay_tile(
            fi,
            &mut ctx.ts,
            &mut ctx.tb,
            &mut trial_cdf,
            queue,
            &mut WriterCounter::new(),
            true,
            true,
          );
        });
    }
    if fi.sequence.enable_restoration {
      fs.restoration.lrf_filter_frame(
        Arc::get_mut(&mut fs.rec).unwrap(),
        &deblocked_frame,
        fi,
      );
    }
  }

  if deferred {
    let frame_me_stats = fs.frame_me_stats.clone();
    let frame_me_stats = &mut *frame_me_stats.write().expect("poisoned lock");
    tiles = ti
      .tile_iter_mut(fs, &mut blocks, &mut frame_me_stats[..])
      .zip(&mut cdfs)
      .zip(recordings)
      .collect::<Vec<_>>()
      .into_par_iter()
      .map(|((mut ctx, cdf), queue)| {
        if defer_filters {
          // Filter tags follow the tokens into this recorder, so the frame
          // filter is decided from the final coding of each tile.
          let mut w = WriterRecorder::new();
          replay_tile(
            fi,
            &mut ctx.ts,
            &mut ctx.tb,
            cdf,
            &queue,
            &mut w,
            false,
            false,
          );
          TileBitstream::Recorded(w)
        } else {
          let mut w = WriterEncoder::new();
          replay_tile(
            fi,
            &mut ctx.ts,
            &mut ctx.tb,
            cdf,
            &queue,
            &mut w,
            false,
            false,
          );
          TileBitstream::Encoded(w.done())
        }
      })
      .collect();
  }

  #[cfg(test)]
  {
    let origin = TileSuperBlockOffset(SuperBlockOffset { x: 0, y: 0 });
    let tb = blocks.as_tile_blocks();
    fs.enc_stats.perceptual_distortion = (0..planes)
      .map(|pli| {
        frame_loop_plane_error(
          PlaneBlockOffset(BlockOffset::default()),
          origin,
          fi.sb_width,
          fi.sb_height,
          fi,
          &tb,
          &fs.rec,
          &fs.input.as_tile(),
          pli,
        )
      })
      .sum();
    if full_search {
      for y in 0..tb.rows() {
        for x in 0..tb.cols() {
          if !tb[y][x].skip {
            let sbo = TileSuperBlockOffset(SuperBlockOffset {
              x: x / MIB_SIZE,
              y: y / MIB_SIZE,
            });
            fs.enc_stats.cdef_indices_used |= 1 << tb.get_cdef(sbo);
          }
        }
      }
    }
    if fi.sequence.enable_restoration && !fi.allow_intrabc {
      for rp in &fs.restoration.planes[..planes] {
        if rp.cfg.lrf_type == RESTORE_NONE {
          continue;
        }
        for y in 0..rp.units.rows {
          for unit in &rp.units[y] {
            fs.enc_stats.lrf_units[match unit.filter {
              RestorationFilter::None => 0,
              RestorationFilter::Wiener { .. } => 1,
              RestorationFilter::Sgrproj { .. } => 2,
            }] += 1;
          }
        }
      }
    }
  }

  // libaom: av1_finalize_encoded_frame aggregates usage across all coded tiles.
  let fixed_filter = if defer_filters {
    let mut mask = 0;
    for tile in &tiles {
      if let TileBitstream::Recorded(symbols) = tile {
        mask |= symbols.interp_filter_mask();
      }
    }
    // AV1: a skip-mode block codes no filter and predicts with the regular
    // one while the frame header says switchable. Count it so that the frame
    // is not finalized with a different fixed filter.
    if fi.skip_mode_refs.is_some()
      && (0..blocks.rows)
        .any(|y| (0..blocks.cols).any(|x| blocks[y][x].skip_mode))
    {
      mask |= 1 << FilterMode::REGULAR as u16;
    }
    unanimous_interp_filter(mask)
  } else {
    Some(fi.default_filter)
  };
  let raw_tiles: Vec<_> = tiles
    .into_par_iter()
    .map(|tile| match tile {
      TileBitstream::Encoded(bytes) => bytes,
      TileBitstream::Recorded(mut symbols) => {
        let mut writer = WriterEncoder::new();
        symbols.replay_filters(&mut writer, fixed_filter.is_none());
        writer.done()
      }
    })
    .collect();
  let (idx_max, max_len) = raw_tiles
    .iter()
    .map(Vec::len)
    .enumerate()
    .max_by_key(|&(_, len)| len)
    .unwrap();

  if !fi.disable_frame_end_update_cdf {
    // use the biggest tile (in bytes) for CDF update
    fs.context_update_tile_id = idx_max;
    fs.cdfs = cdfs[idx_max];
    if defer_filters && fixed_filter.is_some() {
      // The decoder never adapts these CDFs on a fixed-filter frame.
      fs.cdfs.switchable_interp_cdf = initial_cdf.switchable_interp_cdf;
    }
    fs.cdfs.reset_counts();
  }

  let max_tile_size_bytes = ILog::ilog(max_len).div_ceil(8) as u32;
  debug_assert!(max_tile_size_bytes > 0 && max_tile_size_bytes <= 4);
  fs.max_tile_size_bytes = max_tile_size_bytes;

  (build_raw_tile_group(&ti, &raw_tiles, max_tile_size_bytes), fixed_filter)
}

fn build_raw_tile_group(
  ti: &TilingInfo, raw_tiles: &[Vec<u8>], max_tile_size_bytes: u32,
) -> Vec<u8> {
  // <https://aomediacodec.github.io/av1-spec/#general-tile-group-obu-syntax>
  let mut raw = Vec::new();
  let mut bw = BitWriter::endian(&mut raw, BigEndian);
  if ti.cols * ti.rows > 1 {
    // tile_start_and_end_present_flag
    bw.write_bit(false).unwrap();
  }
  bw.byte_align().unwrap();
  for (i, raw_tile) in raw_tiles.iter().enumerate() {
    let last = raw_tiles.len() - 1;
    if i != last {
      let tile_size_minus_1 = raw_tile.len() - 1;
      bw.write_le(max_tile_size_bytes, tile_size_minus_1 as u64).unwrap();
    }
    bw.write_bytes(raw_tile).unwrap();
  }
  raw
}

pub struct SBSQueueEntry {
  pub sbo: TileSuperBlockOffset,
  pub lru_index: [i32; MAX_PLANES],
  pub cdef_coded: bool,
  pub w_pre_cdef: WriterBase<WriterRecorder>,
  pub w_post_cdef: WriterBase<WriterRecorder>,
}

#[profiling::function]
fn check_lf_queue<T: Pixel, W: Writer + StorageBackend>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, sbs_q: &mut VecDeque<SBSQueueEntry>,
  last_lru_ready: &mut [i32; 3], last_lru_rdoed: &mut [i32; 3],
  last_lru_coded: &mut [i32; 3], deblock_p: bool,
) {
  let planes = if fi.sequence.chroma_sampling == ChromaSampling::Cs400 {
    1
  } else {
    MAX_PLANES
  };
  while let Some(entry) = sbs_q.front() {
    if (0..planes).any(|pli| entry.lru_index[pli] > last_lru_ready[pli]) {
      break;
    }
    process_recorded_superblock(
      fi,
      ts,
      cw,
      w,
      entry,
      &entry.lru_index,
      last_lru_rdoed,
      last_lru_coded,
      true,
      true,
      deblock_p,
    );
    sbs_q.pop_front();
  }
}

fn process_recorded_superblock<T: Pixel, W: Writer + StorageBackend>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  cw: &mut ContextWriter, w: &mut W, entry: &SBSQueueEntry,
  lru_index: &[i32; MAX_PLANES], last_rdo: &mut [i32; 3],
  last_coded: &mut [i32; 3], decide: bool, search_lrf: bool, deblock_p: bool,
) {
  let planes = if fi.sequence.chroma_sampling == ChromaSampling::Cs400 {
    1
  } else {
    MAX_PLANES
  };
  if decide && (entry.cdef_coded || fi.sequence.enable_restoration) {
    // The largest restoration unit encloses the smaller units in other
    // planes. Deciding any of its planes decides that whole area once.
    let decided =
      (0..planes).any(|p| lru_index[p] >= 0 && lru_index[p] <= last_rdo[p]);
    if !decided {
      rdo_loop_decision(entry.sbo, fi, ts, cw, w, deblock_p, search_lrf);
      for p in 0..planes {
        last_rdo[p] = last_rdo[p].max(lru_index[p]);
      }
    }
  }
  if !fi.allow_intrabc && fi.sequence.enable_restoration {
    for p in 0..planes {
      if lru_index[p] > last_coded[p] {
        cw.write_lrf(w, &mut ts.restoration, entry.sbo, p);
        last_coded[p] = lru_index[p];
      }
    }
  }
  entry.w_pre_cdef.replay_to(w);
  if entry.cdef_coded {
    cw.write_cdef(w, cw.bc.blocks.get_cdef(entry.sbo), fi.cdef_bits);
    entry.w_post_cdef.replay_to(w);
  }
}

// Counting and final coding start with the same end-of-block CDF state.
// Restoration predictors are tile-local and reinitialized by tile_iter_mut.
fn replay_tile<'a, T: Pixel, W: Writer + StorageBackend>(
  fi: &FrameInvariants<T>, ts: &mut TileStateMut<'_, T>,
  blocks: &'a mut TileBlocksMut<'a>, fc: &'a mut CDFContext,
  queue: &VecDeque<SBSQueueEntry>, w: &mut W, decide_restoration: bool,
  search_lrf: bool,
) {
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
  let mut cw = ContextWriter::new(fc, BlockContext::new(blocks));
  let mut last_rdo = [-1; 3];
  let mut last_coded = [-1; 3];
  for entry in queue {
    cw.fc_log.clear();
    // The restoration search may have changed the unit size since the
    // superblock was queued.
    let mut lru_index = [-1; MAX_PLANES];
    for pli in 0..planes {
      let rp = &ts.restoration.planes[pli];
      if let Some((x, y)) = rp.restoration_unit_index(entry.sbo, false) {
        lru_index[pli] = rp.restoration_unit_countable(x, y) as i32;
      }
    }
    process_recorded_superblock(
      fi,
      ts,
      &mut cw,
      w,
      entry,
      &lru_index,
      &mut last_rdo,
      &mut last_coded,
      decide_restoration,
      search_lrf,
      false,
    );
  }
}

#[profiling::function]
fn encode_tile<'a, T: Pixel, W: Writer + StorageBackend>(
  fi: &FrameInvariants<T>, ts: &'a mut TileStateMut<'_, T>,
  fc: &'a mut CDFContext, blocks: &'a mut TileBlocksMut<'a>,
  inter_cfg: &InterConfig, mut w: W,
  deferred: Option<&mut VecDeque<SBSQueueEntry>>,
) -> (W, EncoderStats) {
  // The tile's working buffers live only while it encodes, so tiles that
  // wait for a thread hold none.
  ts.skip_mode_present = fi.skip_mode_refs.is_some();
  if deferred.is_none() {
    ts.integral_buffer = IntegralImageBuffer::zeroed(SOLVE_IMAGE_SIZE);
  }
  ts.inter_compound_buffers = InterCompoundBuffers::default();
  // libaom: av1_inter_mode_data_init
  ts.inter_mode_rd_models = Default::default();
  let mut enc_stats = EncoderStats::default();
  let planes =
    if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };

  let mut bc = BlockContext::new(blocks);
  bc.current_qidx = fi.base_q_idx;
  let mut cw = ContextWriter::new(fc, bc);
  let mut sbs_q: VecDeque<SBSQueueEntry> = VecDeque::new();
  let mut last_lru_ready = [-1; 3];
  let mut last_lru_rdoed = [-1; 3];
  let mut last_lru_coded = [-1; 3];

  // main loop
  for sby in 0..ts.sb_height {
    cw.bc.reset_left_contexts(planes);

    for sbx in 0..ts.sb_width {
      cw.fc_log.clear();
      if fi.config.coeff_opt {
        cw.refresh_coeff_costs();
      }

      let tile_sbo = TileSuperBlockOffset(SuperBlockOffset { x: sbx, y: sby });
      let mut sbs_qe = SBSQueueEntry {
        sbo: tile_sbo,
        lru_index: [-1; MAX_PLANES],
        cdef_coded: false,
        w_pre_cdef: WriterRecorder::new(),
        w_post_cdef: WriterRecorder::new(),
      };

      let tile_bo = tile_sbo.block_offset(0, 0);
      cw.bc.cdef_coded = false;
      cw.bc.code_deltas = fi.delta_q_present;

      let is_straddle_sbx =
        tile_bo.0.x + BlockSize::BLOCK_64X64.width_mi() > ts.mi_width;
      let is_straddle_sby =
        tile_bo.0.y + BlockSize::BLOCK_64X64.height_mi() > ts.mi_height;

      // Encode SuperBlock
      if fi.config.speed_settings.partition.encode_bottomup
        || is_straddle_sbx
        || is_straddle_sby
      {
        encode_partition_bottomup(
          fi,
          ts,
          &mut cw,
          &mut sbs_qe.w_pre_cdef,
          &mut sbs_qe.w_post_cdef,
          BlockSize::BLOCK_64X64,
          tile_bo,
          f64::MAX,
          inter_cfg,
          &mut enc_stats,
        );
      } else {
        encode_partition_topdown(
          fi,
          ts,
          &mut cw,
          &mut sbs_qe.w_pre_cdef,
          &mut sbs_qe.w_post_cdef,
          BlockSize::BLOCK_64X64,
          tile_bo,
          &None,
          inter_cfg,
          &mut enc_stats,
        );
      }
      // libaom: encode_sb_row, av1_inter_mode_data_fit after each
      // superblock, only when the frame is a single tile
      if fi.config.tx_search
        && fi.sequence.tiling.cols == 1
        && fi.sequence.tiling.rows == 1
      {
        ts.inter_mode_rd_models.fit();
      }

      {
        let mut check_queue = false;
        // queue our superblock for when the LRU is complete
        sbs_qe.cdef_coded = cw.bc.cdef_coded;
        for pli in 0..planes {
          if let Some((lru_x, lru_y)) =
            ts.restoration.planes[pli].restoration_unit_index(tile_sbo, false)
          {
            let lru_index = ts.restoration.planes[pli]
              .restoration_unit_countable(lru_x, lru_y)
              as i32;
            sbs_qe.lru_index[pli] = lru_index;
            if ts.restoration.planes[pli]
              .restoration_unit_last_sb_for_rdo(fi, ts.sbo, tile_sbo)
            {
              last_lru_ready[pli] = lru_index;
              check_queue = true;
            }
          } else {
            // we're likely in an area stretched into a new tile
            // tag this SB to be ignored in LRU decisions
            sbs_qe.lru_index[pli] = -1;
            check_queue = true;
          }
        }
        sbs_q.push_back(sbs_qe);

        if check_queue
          && !fi.sequence.enable_delayed_loopfilter_rdo
          && deferred.is_none()
        {
          check_lf_queue(
            fi,
            ts,
            &mut cw,
            &mut w,
            &mut sbs_q,
            &mut last_lru_ready,
            &mut last_lru_rdoed,
            &mut last_lru_coded,
            true,
          );
        }
      }
    }
  }

  if let Some(queue) = deferred {
    *queue = sbs_q;
    return (w, enc_stats);
  }
  if fi.sequence.enable_delayed_loopfilter_rdo {
    // Solve deblocking for just this tile
    /* TODO: Don't apply if lossless */
    let deblock_levels = deblock_filter_optimize(
      fi,
      &ts.rec.as_const(),
      &ts.input_tile,
      &cw.bc.blocks.as_const(),
      fi.width,
      fi.height,
    );

    if deblock_levels[0] != 0 || deblock_levels[1] != 0 {
      // copy reconstruction to a temp frame to restore it later
      let rec_copy = if planes == 3 {
        vec![
          ts.rec.planes[0].scratch_copy(),
          ts.rec.planes[1].scratch_copy(),
          ts.rec.planes[2].scratch_copy(),
        ]
      } else {
        vec![ts.rec.planes[0].scratch_copy()]
      };

      // copy ts.deblock because we need to set some of our own values here
      let mut deblock_copy = *ts.deblock;
      deblock_copy.levels = deblock_levels;

      // temporarily deblock the reference
      deblock_filter_frame(
        &deblock_copy,
        &mut ts.rec,
        &cw.bc.blocks.as_const(),
        fi.width,
        fi.height,
        fi.sequence.bit_depth,
        planes,
      );

      // rdo lf and write
      check_lf_queue(
        fi,
        ts,
        &mut cw,
        &mut w,
        &mut sbs_q,
        &mut last_lru_ready,
        &mut last_lru_rdoed,
        &mut last_lru_coded,
        false,
      );

      // copy original reference back in
      for pli in 0..planes {
        let dst = &mut ts.rec.planes[pli];
        let src = &rec_copy[pli];
        for (dst_row, src_row) in dst.rows_iter_mut().zip(src.rows_iter()) {
          for (out, input) in dst_row.iter_mut().zip(src_row) {
            *out = *input;
          }
        }
      }
    } else {
      // rdo lf and write
      check_lf_queue(
        fi,
        ts,
        &mut cw,
        &mut w,
        &mut sbs_q,
        &mut last_lru_ready,
        &mut last_lru_rdoed,
        &mut last_lru_coded,
        false,
      );
    }
  }

  assert!(
    sbs_q.is_empty(),
    "Superblock queue not empty in tile at offset {}:{}",
    ts.sbo.0.x,
    ts.sbo.0.y
  );
  ts.integral_buffer = IntegralImageBuffer::zeroed(0);
  ts.lr_scratch = LrScratch::default();
  ts.inter_compound_buffers = InterCompoundBuffers::empty();
  (w, enc_stats)
}

#[allow(unused)]
fn write_tile_group_header(tile_start_and_end_present_flag: bool) -> Vec<u8> {
  let mut buf = Vec::new();
  {
    let mut bw = BitWriter::endian(&mut buf, BigEndian);
    bw.write_bit(tile_start_and_end_present_flag).unwrap();
    bw.byte_align().unwrap();
  }
  buf
}

/// Write a packet containing only the placeholder that tells the decoder
/// to present the already decoded frame present at `frame_to_show_map_idx`
///
/// See `av1-spec` Section 6.8.2 and 7.18.
///
/// # Panics
///
/// - If the frame packets cannot be written
#[profiling::function]
pub fn encode_show_existing_frame<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &mut FrameState<T>, inter_cfg: &InterConfig,
) -> Vec<u8> {
  debug_assert!(fi.is_show_existing_frame());
  let obu_extension = 0;

  let mut packet = Vec::new();

  if fi.frame_type == FrameType::KEY {
    write_key_frame_obus(&mut packet, fi, obu_extension).unwrap();
  }

  for t35 in fi.t35_metadata.iter() {
    let mut t35_buf = Vec::new();
    let mut t35_bw = BitWriter::endian(&mut t35_buf, BigEndian);
    t35_bw.write_t35_metadata_obu(t35).unwrap();
    packet.write_all(&t35_buf).unwrap();
    t35_buf.clear();
  }

  let mut buf1 = Vec::new();
  let mut buf2 = Vec::new();
  {
    let mut bw2 = BitWriter::endian(&mut buf2, BigEndian);
    bw2.write_frame_header_obu(fi, fs, inter_cfg, None).unwrap();
  }

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_obu_header(ObuType::OBU_FRAME_HEADER, obu_extension).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_uleb128(buf2.len() as u64).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  packet.write_all(&buf2).unwrap();
  buf2.clear();

  let map_idx = fi.frame_to_show_map_idx as usize;
  if let Some(ref rec) = fi.rec_buffer.frames[map_idx] {
    #[cfg(test)]
    {
      fs.enc_stats.temporal_counts = rec.temporal_counts;
    }
    let fs_rec = Arc::get_mut(&mut fs.rec).unwrap();
    let planes =
      if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
    for p in 0..planes {
      fs_rec.planes[p].data.copy_from_slice(&rec.frame.planes[p].data);
    }
  }
  packet
}

/// Choose the per-superblock quantizers of variance boost for a frame.
fn variance_boost_quantizers<T: Pixel>(
  fi: &FrameInvariants<T>, fs: &FrameState<T>,
) -> Option<crate::variance_boost::SbQuantizers> {
  use crate::variance_boost::*;

  // Coded blocks use segments min_segment..=max_segment; keep every such
  // block above qindex 0.
  let seg = &fs.segmentation;
  let min_segment_delta = if fi.enable_segmentation && seg.enabled {
    (seg.min_segment..=seg.max_segment)
      .filter(|&i| seg.features[i as usize][SegLvl::SEG_LVL_ALT_Q as usize])
      .map(|i| seg.data[i as usize][SegLvl::SEG_LVL_ALT_Q as usize])
      .min()
      .unwrap_or(0)
      .min(0)
  } else {
    0
  };

  let curve = if fi.config.is_hdr() { Curve::Pq } else { Curve::Default };
  let kind = if fi.frame_type == FrameType::KEY {
    RdFrameKind::Key
  } else if fi.pyramid_level == 0 {
    RdFrameKind::AltRef
  } else {
    RdFrameKind::Inter
  };
  let stats = if fi.config.variance_boost {
    // The variances come from the source picture, before temporal filtering.
    // SAH: compute_picture_spatial_statistics runs in picture analysis.
    let source = fs.unfiltered_input.as_deref().unwrap_or(&fs.input);
    frame_sb_stats(
      &source.planes[0],
      fi.width,
      fi.height,
      fi.sequence.bit_depth,
      fi.sb_width,
      fi.sb_height,
    )
  } else {
    Vec::new()
  };
  // Propagation statistics adjust the quantizers and block lambdas of the
  // base layer only, as the reference does for a three-level hierarchy.
  // With the temporal dependency model, the model decides which frames.
  // SAH: svt_aom_initial_rate_control_kernel_iter (r0_delta_qp_md)
  let temporal = fi
    .coded_frame_data
    .as_ref()
    .filter(|cd| {
      !fi.config.tpl_recon
        && fi.pyramid_level == 0
        && cd.lookahead_intra_costs.len() == cd.w_in_imp_b * cd.h_in_imp_b
    })
    .map(|cd| TemporalStats {
      intra_costs: &cd.lookahead_intra_costs,
      importances: &cd.block_importances,
      w: cd.w_in_imp_b,
      h: cd.h_in_imp_b,
    });
  let propagation = match (&temporal, fi.tpl_model.as_deref()) {
    (_, Some(model)) => Some(Propagation::Model(model)),
    (Some(t), None) => Some(Propagation::Lookahead(t)),
    (None, None) => None,
  };
  crate::variance_boost::choose_sb_quantizers(
    &stats,
    fi.sb_width,
    fi.base_q_idx,
    crate::seq_qp::sequence_quantizer(&fi.config).min(255) as u8,
    fi.sequence.bit_depth,
    curve,
    kind,
    min_segment_delta,
    fi.config.variance_boost,
    propagation,
  )
}

fn get_initial_segmentation<T: Pixel>(
  fi: &FrameInvariants<T>,
) -> SegmentationState {
  let segmentation = if fi.primary_ref_frame == PRIMARY_REF_NONE {
    None
  } else {
    let ref_frame_idx = fi.ref_frames[fi.primary_ref_frame as usize] as usize;
    let ref_frame = fi.rec_buffer.frames[ref_frame_idx].as_ref();
    ref_frame.map(|rec| rec.segmentation)
  };

  // return the retrieved instance if any, a new one otherwise
  segmentation.unwrap_or_default()
}

/// # Panics
///
/// - If the frame packets cannot be written
#[profiling::function]
pub fn encode_frame<T: Pixel>(
  fi: &mut FrameInvariants<T>, fs: &mut FrameState<T>, inter_cfg: &InterConfig,
) -> Vec<u8> {
  debug_assert!(!fi.is_show_existing_frame());
  let obu_extension = 0;

  let mut packet = Vec::new();

  if fi.enable_segmentation {
    fs.segmentation = get_initial_segmentation(fi);
    segmentation_optimize(fi, fs);
  }
  // Recomputed on every attempt, so a frame coded again never keeps the
  //  superblock quantizers of an earlier one.
  fi.sb_quantizers = if fi.config.variance_boost || fi.tpl_model.is_some() {
    variance_boost_quantizers(fi, fs).map(Arc::new)
  } else {
    None
  };
  fi.delta_q_present =
    fi.sb_quantizers.as_deref().is_some_and(|sbq| sbq.delta_q);
  if fi.config.variance_boost {
    if let Some(base) = fi.sb_quantizers.as_deref().map(|sbq| sbq.base_q_idx) {
      // The frame lambda follows the new base quantizer.
      // SAH: svt_av1_variance_adjust_qp, svt_aom_lambda_assign
      fi.lambda *= crate::variance_boost::frame_rd_mult_ratio(
        base,
        fi.base_q_idx,
        fi.sequence.bit_depth,
        fi.frame_type == FrameType::KEY,
        fi.pyramid_level,
      );
      fi.me_lambda = fi.lambda.sqrt();
      fi.base_q_idx = base;
      // SAH: svt_av1_qm_init. Matrix levels follow the final base quantizer.
      fi.qm_levels = quant_matrix_levels(
        fi.base_q_idx,
        fi.ac_delta_q,
        fi.config.quant_matrices,
      );
    }
  }
  if fi.config.psy_rd {
    let planes =
      if fi.sequence.chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
    fi.psy_source = Some(Arc::new(crate::ac_bias::SourceEnergy::new(
      &fs.input,
      planes,
      fi.sequence.bit_depth,
      fi.cpu_feature_level,
    )));
  }
  // After variance boost, so the statistics key to the final base quantizer.
  if fi.config.coeff_opt || fi.config.sah_tune {
    prepare_lambda_modulation(fi, fs);
  }
  // SAH: av1_lambda_assign_md. The frame's motion search lambda keeps its
  // own derivation; mode decision's takes the same factors in md_me_lambda.
  if fi.config.sah_tune {
    fi.lambda = sah_frame_lambda(fi);
  }
  crate::global_motion::estimate_global_motion(fi, &fs.input, inter_cfg);
  let (tile_group, fixed_filter) = encode_tile_group(fi, fs, inter_cfg);
  if fi.frame_type.has_inter() {
    fs.enc_stats.interp_frame_counts
      [fixed_filter.map_or(3, |filter| filter as usize)] += 1;
  }

  if fi.frame_type == FrameType::KEY {
    write_key_frame_obus(&mut packet, fi, obu_extension).unwrap();
  }

  for t35 in fi.t35_metadata.iter() {
    let mut t35_buf = Vec::new();
    let mut t35_bw = BitWriter::endian(&mut t35_buf, BigEndian);
    t35_bw.write_t35_metadata_obu(t35).unwrap();
    packet.write_all(&t35_buf).unwrap();
    t35_buf.clear();
  }

  let mut buf1 = Vec::new();
  let mut buf2 = Vec::new();
  {
    let mut bw2 = BitWriter::endian(&mut buf2, BigEndian);
    bw2.write_frame_header_obu(fi, fs, inter_cfg, fixed_filter).unwrap();
  }

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_obu_header(ObuType::OBU_FRAME, obu_extension).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  {
    let mut bw1 = BitWriter::endian(&mut buf1, BigEndian);
    bw1.write_uleb128((buf2.len() + tile_group.len()) as u64).unwrap();
  }
  packet.write_all(&buf1).unwrap();
  buf1.clear();

  packet.write_all(&buf2).unwrap();
  buf2.clear();

  packet.write_all(&tile_group).unwrap();
  // libaom: denoise_and_encode keeps the displayed source for quality metrics.
  if let Some(original) = fs.unfiltered_input.take() {
    fs.input = original;
  }
  packet
}

pub fn update_rec_buffer<T: Pixel>(
  output_frameno: u64, fi: &mut FrameInvariants<T>, fs: &FrameState<T>,
) {
  let rfs = Arc::new(ReferenceFrame {
    order_hint: fi.order_hint,
    width: fi.width as u32,
    height: fi.height as u32,
    render_width: fi.render_width,
    render_height: fi.render_height,
    frame: fs.rec.clone(),
    input_hres: fs.input_hres.clone(),
    input_qres: fs.input_qres.clone(),
    cdfs: fs.cdfs,
    frame_me_stats: fs.frame_me_stats.clone(),
    saved_field: fs.saved_field.clone(),
    #[cfg(test)]
    temporal_counts: fs.enc_stats.temporal_counts,
    output_frameno,
    segmentation: fs.segmentation,
    intra_coded_area: fs.intra_coded_area,
    film_grain: fi.film_grain_params().and(fi.source_grain.clone()),
    global_motion: fi.global_motion,
    pyramid_level: fi.pyramid_level,
  });
  for i in 0..REF_FRAMES {
    if (fi.refresh_frame_flags & (1 << i)) != 0 {
      fi.rec_buffer.frames[i] = Some(Arc::clone(&rfs));
      fi.rec_buffer.deblock[i] = fs.deblock;
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn variance_boost_reads_the_unfiltered_source() {
    let (w, h) = (128, 128);
    let config = EncoderConfig {
      width: w,
      height: h,
      chroma_sampling: ChromaSampling::Cs400,
      quantizer: 160,
      variance_boost: true,
      ..EncoderConfig::with_speed_preset(2)
    };
    let seq = Arc::new(Sequence::new(&config));
    let fi =
      FrameInvariants::new_key_frame(Arc::new(config), seq, 0, Box::new([]));
    // The source has texture in the first superblock only; the filtered
    // picture is flat everywhere.
    let picture = |textured: bool| {
      let mut f = Frame::<u8>::new(w, h, ChromaSampling::Cs400);
      let plane = &mut f.planes[0];
      let stride = plane.cfg.stride;
      let mut seed = 7u32;
      for y in 0..h {
        for x in 0..w {
          seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
          let noise = if textured && x < 64 && y < 64 {
            ((seed >> 16) % 61) as i32 - 30
          } else {
            0
          };
          plane.data_origin_mut()[y * stride + x] = (100 + noise) as u8;
        }
      }
      Arc::new(f)
    };
    let quantizers = |input: Arc<Frame<u8>>, unfiltered: Option<_>| {
      let mut fs = FrameState::new_with_frame(&fi, input);
      fs.unfiltered_input = unfiltered;
      variance_boost_quantizers(&fi, &fs).unwrap().qidx
    };
    let from_source = quantizers(picture(true), None);
    let from_filtered = quantizers(picture(false), None);
    assert_ne!(from_source, from_filtered);
    assert_eq!(quantizers(picture(false), Some(picture(true))), from_source);
  }

  #[test]
  fn interp_filter_requires_unanimous_symbols() {
    use FilterMode::*;
    assert_eq!(unanimous_interp_filter(0), None);
    assert_eq!(unanimous_interp_filter(1), Some(REGULAR));
    assert_eq!(unanimous_interp_filter(2), Some(SMOOTH));
    assert_eq!(unanimous_interp_filter(4), Some(SHARP));
    for mixed in [3, 5, 6, 7] {
      assert_eq!(unanimous_interp_filter(mixed), None);
    }
  }

  #[test]
  fn coeff_opt_outer_qm_distortion_matches_reference() {
    // SAH: svt_av1_init_qmpsnr_weights, svt_qm_full_distortion_c, tx_type_search.
    // Reference outputs include the unweighted energy outside the coded extent.
    for (tx, expected) in [
      (TxSize::TX_4X8, [568, 518]),
      (TxSize::TX_16X32, [31_269, 28_932]),
      (TxSize::TX_16X64, [4_594_863, 4_592_526]),
      (TxSize::TX_64X16, [4_594_863, 4_592_526]),
      (TxSize::TX_64X64, [109_603_438, 109_582_503]),
    ] {
      let c: Vec<i32> =
        (0..tx.area()).map(|i| (i as i32 * 991) % 1307 - 653).collect();
      let coded = tx.width().min(32) * tx.height().min(32);
      let r: Vec<i32> = c[..coded].iter().map(|v| v / 67 * 65).collect();
      for (plane, result) in expected.into_iter().enumerate() {
        let m = quant_matrix(7, plane != 0, tx);
        assert_eq!(
          qm_tx_distortion(&c, &r, m, tx, 2 * (3 - get_log_tx_scale(tx))),
          result
        );
      }
    }
  }

  #[test]
  fn eighth_pel_decision_boundaries() {
    assert!(allows_eighth_pel(127, 0xa13ff, || panic!("unused references")));
    assert!(!allows_eighth_pel(127, 0xa1400, || panic!("unused references")));
    assert!(!allows_eighth_pel(196, 640 * 480, || panic!(
      "unused references"
    )));
    for q in [128, 195] {
      for (areas, expected) in [
        ([None, None], false),
        ([Some(50), None], false),
        ([None, Some(51)], true),
        ([Some(40), Some(61)], false),
        ([Some(60), Some(42)], true),
      ] {
        assert_eq!(allows_eighth_pel(q, 640 * 480, || areas), expected);
      }
    }
  }

  #[test]
  fn coeff_opt_lambda_uses_transform_cells_and_plane_metric() {
    let mut config = EncoderConfig::with_speed_preset(2);
    config.width = 17;
    config.height = 8;
    config.tune = Tune::Psychovisual;
    config.speed_settings.transform.tx_domain_distortion = false;
    let sequence = Arc::new(Sequence::new(&config));
    let mut fi = FrameInvariants::<u8>::new_key_frame(
      Arc::new(config),
      sequence,
      0,
      Box::new([]),
    );
    fi.base_q_idx = 100;
    let bo = |x| PlaneBlockOffset(BlockOffset { x, y: 0 });
    let base = coeff_opt_lambda(&fi, bo(0), 8, 8, 0, None);
    let data = fi.coded_frame_data.as_mut().unwrap();
    data.distortion_scales[1] = DistortionScale::from(4.0);
    data.activity_scales[1] = DistortionScale::from(2.0);
    assert_eq!(coeff_opt_lambda(&fi, bo(0), 8, 8, 0, None), base);
    let temporal = (base as f64 / 4.0).round();
    assert_eq!(coeff_opt_lambda(&fi, bo(2), 8, 8, 1, None), temporal as u64);
    assert_eq!(
      coeff_opt_lambda(&fi, bo(2), 8, 8, 0, None),
      (temporal / 2.0).round() as u64
    );
    // A subsampled plane's 8x4 transform covers two luma importance cells.
    assert_eq!(coeff_opt_lambda(&fi, bo(0), 16, 8, 1, None), (base + 1) / 2);
    assert_eq!(coeff_opt_lambda(&fi, bo(4), 1, 8, 0, None), base);
    assert_eq!(coeff_opt_lambda(&fi, bo(4), 0, 8, 0, None), base);
  }

  #[test]
  fn coeff_opt_me_lambda_factors_follow_cost_variance() {
    assert!(me_lambda_factors(100, &[]).is_empty());
    assert_eq!(&*me_lambda_factors(100, &[7, 7, 7]), &[128, 128, 128]);
    // Mean 100: offsets -8, -5, -4, -1, +8 scale toward each extreme.
    let factors = me_lambda_factors(100, &[0, 30, 50, 80, 400, 40]);
    assert_eq!(&*factors, &[100, 100, 100, 115, 150, 100]);
    // Mean 100: offsets -8, -2, 0, +3, +8.
    let factors = me_lambda_factors(100, &[0, 75, 100, 140, 185]);
    assert_eq!(&*factors, &[100, 115, 128, 135, 150]);
    // The offset is clamped at the bottom of the quantizer range.
    assert_eq!(&*me_lambda_factors(2, &[0, 10]), &[115, 150]);
  }

  #[test]
  fn coeff_opt_sb_lambda_scales_each_64x64_block() {
    let mut config = EncoderConfig::with_speed_preset(2);
    config.width = 128;
    config.height = 64;
    config.tune = Tune::Psnr;
    let sequence = Arc::new(Sequence::new(&config));
    let mut fi = FrameInvariants::<u8>::new_key_frame(
      Arc::new(config),
      sequence,
      0,
      Box::new([]),
    );
    fi.base_q_idx = 100;
    let bo = |x| PlaneBlockOffset(BlockOffset { x, y: 0 });
    let base = coeff_opt_lambda(&fi, bo(0), 8, 8, 0, None);
    let data = fi.coded_frame_data.as_mut().unwrap();
    data.sb_lambda_factors = Box::new([128, 150]);
    assert_eq!(coeff_opt_lambda(&fi, bo(15), 8, 8, 0, None), base);
    assert_eq!(
      coeff_opt_lambda(&fi, bo(16), 8, 8, 0, None),
      (base * 150) >> 7
    );
    fi.coded_frame_data.as_mut().unwrap().ref_intra_lambda = true;
    assert_eq!(coeff_opt_lambda(&fi, bo(0), 8, 8, 0, None), (base * 138) >> 7);
    assert_eq!(
      coeff_opt_lambda(&fi, bo(16), 8, 8, 2, None),
      (((base * 150) >> 7) * 138) >> 7
    );
  }

  #[test]
  fn sah_tune_lambda_weight_and_picture_lambda() {
    let frame = |sah_tune: bool| {
      let mut config = EncoderConfig::with_speed_preset(2);
      config.width = 128;
      config.height = 64;
      config.tune = Tune::Psnr;
      config.sah_tune = sah_tune;
      let sequence = Arc::new(Sequence::new(&config));
      let mut fi = FrameInvariants::<u8>::new_key_frame(
        Arc::new(config),
        sequence,
        0,
        Box::new([]),
      );
      fi.base_q_idx = 100;
      fi
    };
    let bo = |x| PlaneBlockOffset(BlockOffset { x, y: 0 });
    let off = frame(false);
    let base = coeff_opt_lambda(&off, bo(0), 0, 0, 1, None);
    assert_eq!(base, picture_rd_mult(&off));

    // Picture qp 25 weighs the lambda by 150/128, in the coefficient
    // optimization and in mode decision alike.
    let mut fi = frame(true);
    let weighted = (base * 150) >> 7;
    assert_eq!(coeff_opt_lambda(&fi, bo(0), 0, 0, 1, None), weighted);
    assert_eq!(sah_frame_lambda(&fi), weighted as f64 / 2048.0);

    // Under delta-q the superblock quantizer replaces the motion statistics.
    fi.coded_frame_data.as_mut().unwrap().sb_lambda_factors =
      Box::new([150, 150]);
    assert_eq!(
      coeff_opt_lambda(&fi, bo(16), 0, 0, 1, None),
      (((base * 150) >> 7) * 150) >> 7
    );
    fi.delta_q_present = true;
    assert_eq!(coeff_opt_lambda(&fi, bo(16), 0, 0, 1, None), weighted);

    // Tuned block lambdas start from the unweighted picture lambda.
    fi.coded_frame_data.as_mut().unwrap().ref_intra_lambda = true;
    fi.sb_quantizers = Some(Arc::new(crate::variance_boost::SbQuantizers {
      block_scale: Some(Vec::new()),
      ..Default::default()
    }));
    assert_eq!(coeff_opt_lambda(&fi, bo(16), 0, 0, 1, None), base);
    assert_eq!(sah_frame_lambda(&fi), base as f64 / 2048.0);
  }

  fn sah_tune_frame(
    sah_tune: bool, variance_boost: bool,
  ) -> FrameInvariants<u8> {
    let mut config = EncoderConfig::with_speed_preset(2);
    config.width = 192;
    config.height = 64;
    config.tune = Tune::Psnr;
    config.sah_tune = sah_tune;
    config.variance_boost = variance_boost;
    let sequence = Arc::new(Sequence::new(&config));
    let mut fi = FrameInvariants::<u8>::new_key_frame(
      Arc::new(config),
      sequence,
      0,
      Box::new([]),
    );
    fi.base_q_idx = 100;
    fi.coded_frame_data.as_mut().unwrap().sb_lambda_factors =
      Box::new([128, 150, 100]);
    fi
  }

  #[test]
  fn sah_tune_me_factor_scales_mode_decision_distortion() {
    // SAH: update_lambda. The lambda of each 64x64 block is scaled by its
    // factor / 128, so its distortion by 128 / factor in Q14:
    // (128 << 14 + 75) / 150 = 13981 and (128 << 14 + 50) / 100 = 20972.
    use crate::rdo::{coding_block_scale, frame_distortion_scale};
    let bo = |x| PlaneBlockOffset(BlockOffset { x, y: 0 });
    let md = |fi: &FrameInvariants<u8>, x| {
      distortion_scale(fi, bo(x), BlockSize::BLOCK_8X8).0
    };
    let mut fi = sah_tune_frame(true, false);
    assert!(me_lambda_scale(&fi, bo(0)).is_none());
    assert_eq!(me_lambda_scale(&fi, bo(16)).map(|s| s.0), Some(13_981));
    assert_eq!(me_lambda_scale(&fi, bo(47)).map(|s| s.0), Some(20_972));
    assert_eq!(
      [md(&fi, 0), md(&fi, 16), md(&fi, 32)],
      [16_384, 13_981, 20_972]
    );
    // The loop filter searches keep the frame lambda.
    assert_eq!(
      frame_distortion_scale(&fi, bo(16), BlockSize::BLOCK_8X8).0,
      16_384
    );
    // With variance boost, the coding block scale carries the factor too.
    let vb = sah_tune_frame(true, true);
    assert_eq!(
      coding_block_scale(&vb, bo(16), BlockSize::BLOCK_64X64).map(|s| s.0),
      Some(13_981)
    );
    // Without sah_tune, or on a frame that signals delta-q, it does not apply.
    assert_eq!(md(&sah_tune_frame(false, false), 16), 16_384);
    fi.delta_q_present = true;
    assert!(me_lambda_scale(&fi, bo(16)).is_none());
    assert_eq!(md(&fi, 16), 16_384);
  }

  #[test]
  fn coeff_opt_and_sah_tune_apply_the_me_factor_once() {
    // With both options, the coefficient lambda applies the factor itself
    // and takes the block scale without it: picture lambda, times the qp 25
    // lambda weight 150 / 128, times the factor 150 / 128, once.
    let fi = sah_tune_frame(true, true);
    let bo = PlaneBlockOffset(BlockOffset { x: 16, y: 0 });
    let block =
      crate::rdo::quantizer_block_scale(&fi, bo, BlockSize::BLOCK_64X64);
    assert_eq!(block.map(|s| s.0), Some(16_384));
    let weighted = (picture_rd_mult(&fi) * 150) >> 7;
    assert_eq!(
      coeff_opt_lambda(&fi, bo, 0, 0, 1, block),
      (weighted * 150) >> 7
    );
    // The mode decision block scale already carries the factor; dividing
    // the coefficient lambda by it would apply the factor twice.
    let md = crate::rdo::coding_block_scale(&fi, bo, BlockSize::BLOCK_64X64);
    assert_ne!(coeff_opt_lambda(&fi, bo, 0, 0, 1, md), (weighted * 150) >> 7);
  }

  #[test]
  fn tx_distortion_12bit_large_coefficients() {
    let coeffs = [-42_000i32, 65_536, -60_000];
    let reconstructed = [8_000, 0];
    let legacy = tx_coefficient_distortion::<i32, false>;
    let wide = tx_coefficient_distortion::<i32, true>;
    // The coded errors are -50_000 and 65_536. The implicit tail is -60_000.
    assert_eq!(legacy(&coeffs, &reconstructed, 2), 4_611_686_017_804_904_256);
    assert_eq!(wide(&coeffs, &reconstructed, 2), 2_598_741_824);
    // The signed 32-bit products sum to -1. Rounding wraps before the shift.
    let near_wrap = [65_535, 256, 255, 22, 5];
    assert_eq!(legacy(&near_wrap, &[0], 2), 0);
    assert_eq!(wide(&near_wrap, &[0], 2), 1_073_741_824);

    // Verify the legacy score survives both consumers of transform distortion.
    let score = legacy(&coeffs, &reconstructed, 6);
    assert_eq!(
      DistortionScale::default().mul_u64(score),
      1_125_899_867_937_396
    );
    assert_eq!(
      estimate_rate(0, TxSize::TX_4X4, score),
      15_762_600_643_825_255
    );
  }

  #[test]
  fn eighth_pel_uses_refreshed_reference_areas() {
    let config = Arc::new(EncoderConfig {
      width: 32,
      height: 32,
      eighth_pel: true,
      ..Default::default()
    });
    let mut fi = FrameInvariants::<u8>::new(
      config.clone(),
      Arc::new(Sequence::new(&config)),
    );
    let qps = QuantizerParameters {
      log_base_q: 0,
      log_target_q: 0,
      dc_qi: [170; 3],
      ac_qi: [170; 3],
      lambda: 1.0,
      dist_scale: [1.0; 3],
      pass2_target: None,
      pass2_log_estimate: None,
      pass2_recode: None,
    };
    let past = FrameState::new(&fi);
    past.frame_me_stats.write().unwrap().high_precision_area_pct = Some(60);
    let future = FrameState::new(&fi);
    future.frame_me_stats.write().unwrap().high_precision_area_pct = Some(20);
    fi.refresh_frame_flags = 1;
    update_rec_buffer(0, &mut fi, &past);
    fi.refresh_frame_flags = 2;
    update_rec_buffer(1, &mut fi, &future);
    fi.ref_frames[LAST_FRAME.to_index()] = 0;
    fi.ref_frames[ALTREF_FRAME.to_index()] = 1;
    fi.frame_type = FrameType::INTER;
    fi.force_integer_mv = 0;
    fi.pyramid_level = 0;
    fi.set_quantizers(&qps);
    assert!(fi.allow_high_precision_mv);
    fi.pyramid_level = 1;
    fi.set_quantizers(&qps);
    assert!(!fi.allow_high_precision_mv);
    future.frame_me_stats.write().unwrap().high_precision_area_pct = None;
    fi.set_quantizers(&qps);
    assert!(fi.allow_high_precision_mv);
    fi.force_integer_mv = 1;
    fi.set_quantizers(&qps);
    assert!(!fi.allow_high_precision_mv);
  }

  #[test]
  fn check_partition_types_order() {
    assert_eq!(
      RAV1E_PARTITION_TYPES[RAV1E_PARTITION_TYPES.len() - 1],
      PartitionType::PARTITION_SPLIT
    );
  }
}

/// Whether two film grain models synthesize the same grain; the seed is
/// signalled per frame and is not compared.
// SAH: svt_aom_film_grain_params_equal
fn film_grain_params_equal(
  a: &GrainTableSegment, b: &GrainTableSegment,
) -> bool {
  a.overlap_flag == b.overlap_flag
    && a.chroma_scaling_from_luma == b.chroma_scaling_from_luma
    && a.grain_scale_shift == b.grain_scale_shift
    && a.ar_coeff_shift == b.ar_coeff_shift
    && a.cb_mult == b.cb_mult
    && a.cb_luma_mult == b.cb_luma_mult
    && a.cb_offset == b.cb_offset
    && a.cr_mult == b.cr_mult
    && a.cr_luma_mult == b.cr_luma_mult
    && a.cr_offset == b.cr_offset
    && a.scaling_shift == b.scaling_shift
    && a.ar_coeff_lag == b.ar_coeff_lag
    && a.scaling_points_y == b.scaling_points_y
    && a.scaling_points_cb == b.scaling_points_cb
    && a.scaling_points_cr == b.scaling_points_cr
    && a.ar_coeffs_y == b.ar_coeffs_y
    && a.ar_coeffs_cb == b.ar_coeffs_cb
    && a.ar_coeffs_cr == b.ar_coeffs_cr
}
