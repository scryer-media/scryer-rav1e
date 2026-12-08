// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.
#![deny(missing_docs)]

use crate::activity::ActivityMask;
use crate::api::deep::{self, DeepState};
use crate::api::lookahead::*;
use crate::api::tpl::{
  crf_qindex_calc, r0_flags, CrfRefs, TplCoded, TplFrame, TplParams, TplRef,
  TplState,
};
use crate::api::{
  EncoderConfig, EncoderStatus, FrameType, Opaque, Packet, T35,
};
use crate::color::ChromaSampling::Cs400;
use crate::dist::get_satd;
use crate::encoder::*;
use crate::frame::*;
use crate::grain_analysis::GrainAnalysis;
use crate::partition::*;
use crate::rate::{
  RCState, RecodeLoop, FRAME_NSUBTYPES, FRAME_SUBTYPE_I, FRAME_SUBTYPE_P,
  FRAME_SUBTYPE_SEF,
};
use crate::rdo::DistortionScale;
use crate::stats::EncoderStats;
use crate::tiling::Area;
use crate::util::Pixel;
use crate::variance_boost::TplSbModel;
use arrayvec::ArrayVec;
use av1_grain::GrainTableSegment;
use av_scenechange::SceneChangeDetector;
use std::cmp;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

// A copy of a frame's encoder state that coding the original cannot change,
//  so the frame can be coded again from where it started. The motion
//  statistics are shared behind a lock, so they are copied too.
fn snapshot_frame_state<T: Pixel>(fs: &FrameState<T>) -> FrameState<T> {
  let mut snapshot = fs.clone();
  let me_stats = fs.frame_me_stats.read().expect("poisoned lock").clone();
  snapshot.frame_me_stats = Arc::new(RwLock::new(me_stats));
  snapshot
}

/// The set of options that controls frame re-ordering and reference picture
///  selection.
/// The options stored here are invariant over the whole encode.
#[derive(Debug, Clone, Copy)]
pub struct InterConfig {
  /// Whether frame re-ordering is enabled.
  reorder: bool,
  /// Whether deep hierarchical groups are used.
  /// The group structure is then planned per group (see `api::deep`), and
  ///  the formula-based methods below that describe the fixed 4-frame group
  ///  do not apply.
  pub(crate) deep: bool,
  /// Whether P-frames can use multiple references.
  pub(crate) multiref: bool,
  /// The depth of the re-ordering pyramid.
  /// The current code cannot support values larger than 2.
  pub(crate) pyramid_depth: u64,
  /// Number of input frames in group.
  pub(crate) group_input_len: u64,
  /// Number of output frames in group.
  /// This includes both hidden frames and "show existing frame" frames.
  group_output_len: u64,
  /// Interval between consecutive S-frames.
  /// Keyframes reset this interval.
  /// This MUST be a multiple of `group_input_len`.
  pub(crate) switch_frame_interval: u64,
}

impl InterConfig {
  pub(crate) fn new(enc_config: &EncoderConfig) -> InterConfig {
    let reorder = !enc_config.low_latency;
    // A group always starts with (group_output_len - group_input_len) hidden
    //  frames, followed by group_input_len shown frames.
    // The shown frames iterate over the input frames in order, with frames
    //  already encoded as hidden frames now displayed with Show Existing
    //  Frame.
    // For example, for a pyramid depth of 2, the group is as follows:
    //                      |TU         |TU |TU |TU
    // idx_in_group_output:   0   1   2   3   4   5
    // input_frameno:         4   2   1  SEF  3  SEF
    // output_frameno:        1   2   3   4   5   6
    // level:                 0   1   2   1   2   0
    //                        ^^^^^   ^^^^^^^^^^^^^
    //                        hidden      shown
    // TODO: This only works for pyramid_depth <= 2 --- after that we need
    //  more hidden frames in the middle of the group.
    let pyramid_depth = if reorder { 2 } else { 0 };
    let group_input_len = 1 << pyramid_depth;
    let group_output_len = group_input_len + pyramid_depth;
    let switch_frame_interval = enc_config.switch_frame_interval;
    assert!(switch_frame_interval % group_input_len == 0);
    let deep = reorder && enc_config.deep_pyramids;
    if deep {
      // Switch frames require low latency mode.
      assert!(switch_frame_interval == 0);
      return InterConfig {
        reorder,
        deep,
        multiref: true,
        pyramid_depth: crate::api::deep::MAX_PYRAMID_DEPTH,
        group_input_len: crate::api::deep::MAX_GROUP_LEN,
        group_output_len: 0,
        switch_frame_interval,
      };
    }
    InterConfig {
      reorder,
      deep,
      multiref: reorder || enc_config.speed_settings.multiref,
      pyramid_depth,
      group_input_len,
      group_output_len,
      switch_frame_interval,
    }
  }

  /// Get the index of an output frame in its re-ordering group given the output
  ///  frame number of the frame in the current keyframe gop.
  /// When re-ordering is disabled, this always returns 0.
  pub(crate) fn get_idx_in_group_output(
    &self, output_frameno_in_gop: u64,
  ) -> u64 {
    // The first frame in the GOP should be a keyframe and is not re-ordered,
    //  so we should not be calling this function on it.
    debug_assert!(output_frameno_in_gop > 0);
    (output_frameno_in_gop - 1) % self.group_output_len
  }

  /// Get the order-hint of an output frame given the output frame number of the
  ///  frame in the current keyframe gop and the index of that output frame
  ///  in its re-ordering gorup.
  pub(crate) fn get_order_hint(
    &self, output_frameno_in_gop: u64, idx_in_group_output: u64,
  ) -> u32 {
    // The first frame in the GOP should be a keyframe, but currently this
    //  function only handles inter frames.
    // We could return 0 for keyframes if keyframe support is needed.
    debug_assert!(output_frameno_in_gop > 0);
    // Which P-frame group in the current gop is this output frame in?
    // Subtract 1 because the first frame in the gop is always a keyframe.
    let group_idx = (output_frameno_in_gop - 1) / self.group_output_len;
    // Get the offset to the corresponding input frame.
    // TODO: This only works with pyramid_depth <= 2.
    let offset = if idx_in_group_output < self.pyramid_depth {
      self.group_input_len >> idx_in_group_output
    } else {
      idx_in_group_output - self.pyramid_depth + 1
    };
    // Construct the final order hint relative to the start of the group.
    (self.group_input_len * group_idx + offset) as u32
  }

  /// Get the level of the current frame in the pyramid.
  pub(crate) const fn get_level(&self, idx_in_group_output: u64) -> u64 {
    if !self.reorder {
      0
    } else if idx_in_group_output < self.pyramid_depth {
      // Hidden frames are output first (to be shown in the future).
      idx_in_group_output
    } else {
      // Shown frames
      // TODO: This only works with pyramid_depth <= 2.
      pos_to_lvl(
        idx_in_group_output - self.pyramid_depth + 1,
        self.pyramid_depth,
      )
    }
  }

  pub(crate) const fn get_slot_idx(&self, level: u64, order_hint: u32) -> u32 {
    // Frames with level == 0 are stored in slots 0..4, and frames with higher
    //  values of level in slots 4..8
    if level == 0 {
      (order_hint >> self.pyramid_depth) & 3
    } else {
      // This only works with pyramid_depth <= 4.
      3 + level as u32
    }
  }

  pub(crate) const fn get_show_frame(&self, idx_in_group_output: u64) -> bool {
    idx_in_group_output >= self.pyramid_depth
  }

  pub(crate) const fn get_show_existing_frame(
    &self, idx_in_group_output: u64,
  ) -> bool {
    // The self.reorder test here is redundant, but short-circuits the rest,
    //  avoiding a bunch of work when it's false.
    self.reorder
      && self.get_show_frame(idx_in_group_output)
      && (idx_in_group_output - self.pyramid_depth + 1).count_ones() == 1
      && idx_in_group_output != self.pyramid_depth
  }

  pub(crate) fn get_input_frameno(
    &self, output_frameno_in_gop: u64, gop_input_frameno_start: u64,
  ) -> u64 {
    if output_frameno_in_gop == 0 {
      gop_input_frameno_start
    } else {
      let idx_in_group_output =
        self.get_idx_in_group_output(output_frameno_in_gop);
      let order_hint =
        self.get_order_hint(output_frameno_in_gop, idx_in_group_output);
      gop_input_frameno_start + order_hint as u64
    }
  }

  /// The maximum number of input frames between the input of a frame and its
  ///  output.
  /// With deep pyramids this is the longest group length.
  const fn max_reordering_latency(&self) -> u64 {
    self.group_input_len
  }

  /// The number of frames after a frame that must be available before its
  ///  frame properties can be computed.
  pub(crate) const fn keyframe_lookahead_distance(&self) -> u64 {
    self.max_reordering_latency() + 1
  }

  /// The lookahead distance given to the scene change detector.
  /// Deep pyramids keep the scene detection lookahead of the default
  ///  structure, so cut decisions do not depend on the group structure; the
  ///  group planner waits for the decisions covering a whole group instead.
  pub(crate) const fn scenecut_lookahead_distance(&self) -> u64 {
    if self.deep {
      crate::api::deep::SCENECUT_LOOKAHEAD_DISTANCE
    } else {
      self.keyframe_lookahead_distance()
    }
  }

  pub(crate) const fn allowed_ref_frames(&self) -> &[RefType] {
    use crate::partition::RefType::*;
    if self.reorder {
      &ALL_INTER_REFS
    } else if self.multiref {
      &[LAST_FRAME, LAST2_FRAME, LAST3_FRAME, GOLDEN_FRAME]
    } else {
      &[LAST_FRAME]
    }
  }
}

// Thin wrapper for frame-related data
// that gets cached and reused throughout the life of a frame.
#[derive(Clone)]
pub(crate) struct FrameData<T: Pixel> {
  pub(crate) fi: FrameInvariants<T>,
  pub(crate) fs: FrameState<T>,
}

impl<T: Pixel> FrameData<T> {
  pub(crate) fn new(fi: FrameInvariants<T>, frame: Arc<Frame<T>>) -> Self {
    let fs = FrameState::new_with_frame(&fi, frame);
    FrameData { fi, fs }
  }
}

type FrameQueue<T> = BTreeMap<u64, Option<Arc<Frame<T>>>>;
type FrameDataQueue<T> = BTreeMap<u64, Option<FrameData<T>>>;

/// A source picture after film grain estimation.
pub(crate) struct PreparedSource<T: Pixel> {
  /// The picture to code.
  pub(crate) frame: Arc<Frame<T>>,
  pub(crate) grain: Option<Arc<GrainTableSegment>>,
  /// The source picture, when `frame` is its denoised copy.
  pub(crate) original: Option<Arc<Frame<T>>>,
}

/// Estimate film grain once per input picture, in input order, before
/// lookahead or assignment to a GOP worker.
// SAH: svt_aom_picture_pre_processing_operations runs
// denoise_estimate_film_grain on every input picture when
// film_grain_denoise_strength is set.
pub(super) fn prepare_source<T: Pixel>(
  analysis: &mut GrainAnalysis, config: &EncoderConfig, frame: Arc<Frame<T>>,
) -> PreparedSource<T> {
  if config.film_grain == 0 {
    return PreparedSource { frame, grain: None, original: None };
  }
  // SAH: assign_film_grain_random_seed gives every input picture the next
  // seed, whether or not grain is signalled for it.
  let seed = analysis.next_seed();
  let Some(estimate) = GrainAnalysis::analyze(
    &frame,
    config.chroma_sampling,
    config.bit_depth,
    (config.width, config.height),
    config.film_grain,
    config.film_grain_denoise,
  ) else {
    return PreparedSource { frame, grain: None, original: None };
  };
  let mut grain = estimate.grain;
  grain.random_seed = seed;
  let grain = Some(Arc::new(grain));
  match estimate.denoised {
    Some(denoised) => PreparedSource {
      frame: Arc::new(denoised),
      grain,
      original: Some(frame),
    },
    None => PreparedSource { frame, grain, original: None },
  }
}

// the fields pub(super) are accessed only by the tests
pub(crate) struct ContextInner<T: Pixel> {
  pub(crate) frame_count: u64,
  pub(crate) limit: Option<u64>,
  pub(crate) output_frameno: u64,
  pub(super) inter_cfg: InterConfig,
  pub(super) frames_processed: u64,
  /// Maps *`input_frameno`* to frames
  pub(super) frame_q: FrameQueue<T>,
  grain_analysis: GrainAnalysis,
  /// Maps *`input_frameno`* to the estimated film grain
  source_grain: BTreeMap<u64, Arc<GrainTableSegment>>,
  /// Maps *`input_frameno`* to the source of a picture coded denoised
  grain_originals: BTreeMap<u64, Arc<Frame<T>>>,
  /// Maps *`output_frameno`* to frame data
  pub(super) frame_data: FrameDataQueue<T>,
  /// A list of the `input_frameno` for keyframes in this encode.
  /// Needed so that we don't need to keep all of the `frame_invariants` in
  ///  memory for the whole life of the encode.
  // TODO: Is this needed at all?
  keyframes: BTreeSet<u64>,
  // TODO: Is this needed at all?
  keyframes_forced: BTreeSet<u64>,
  /// A storage space for reordered frames.
  packet_data: Vec<u8>,
  /// Maps `output_frameno` to `gop_output_frameno_start`.
  gop_output_frameno_start: BTreeMap<u64, u64>,
  /// Maps `output_frameno` to `gop_input_frameno_start`.
  pub(crate) gop_input_frameno_start: BTreeMap<u64, u64>,
  keyframe_detector: SceneChangeDetector<T>,
  pub(crate) config: Arc<EncoderConfig>,
  seq: Arc<Sequence>,
  pub(crate) rc_state: RCState,
  maybe_prev_log_base_q: Option<i64>,
  temporal_filter: crate::temporal_filter::FilterState,
  /// The next `input_frameno` to be processed by lookahead.
  next_lookahead_frame: u64,
  /// The next `output_frameno` to be computed by lookahead.
  next_lookahead_output_frameno: u64,
  /// Optional opaque to be sent back to the user
  opaque_q: BTreeMap<u64, Opaque>,
  /// Optional T35 metadata per frame
  t35_q: BTreeMap<u64, Box<[T35]>>,
  /// The group planner, when deep groups are used.
  pub(super) deep: Option<DeepState>,
  /// Reconstruction-based temporal dependency model state
  tpl: TplState<T>,
  /// Statistics of coded frames that prune the search of later ones.
  motion_stats: crate::motion_stats::MotionStats,
}

impl<T: Pixel> ContextInner<T> {
  pub fn new(enc: &EncoderConfig) -> Self {
    // initialize with temporal delimiter
    let packet_data = TEMPORAL_DELIMITER.to_vec();
    let mut keyframes = BTreeSet::new();
    keyframes.insert(0);

    let maybe_ac_qi_max =
      if enc.quantizer < 255 { Some(enc.quantizer as u8) } else { None };

    let seq = Arc::new(Sequence::new(enc));
    let inter_cfg = InterConfig::new(enc);
    let lookahead_distance = inter_cfg.scenecut_lookahead_distance() as usize;
    let mut keyframe_detector = SceneChangeDetector::new(
      (enc.width, enc.height),
      enc.bit_depth,
      av_scenechange::Rational32::new(
        enc.time_base.den as i32,
        enc.time_base.num as i32,
      ),
      enc.chroma_sampling,
      lookahead_distance,
      match enc.speed_settings.scene_detection_mode {
        super::SceneDetectionSpeed::Fast => {
          av_scenechange::SceneDetectionSpeed::Fast
        }
        super::SceneDetectionSpeed::Standard => {
          av_scenechange::SceneDetectionSpeed::Standard
        }
        super::SceneDetectionSpeed::None => {
          av_scenechange::SceneDetectionSpeed::None
        }
      },
      enc.min_key_frame_interval as usize,
      enc.max_key_frame_interval as usize,
      av_scenechange::CpuFeatureLevel::default(),
    );
    keyframe_detector.enable_cache();

    ContextInner {
      frame_count: 0,
      limit: None,
      inter_cfg,
      output_frameno: 0,
      frames_processed: 0,
      frame_q: BTreeMap::new(),
      grain_analysis: GrainAnalysis::default(),
      source_grain: BTreeMap::new(),
      grain_originals: BTreeMap::new(),
      frame_data: BTreeMap::new(),
      keyframes,
      keyframes_forced: BTreeSet::new(),
      packet_data,
      gop_output_frameno_start: BTreeMap::new(),
      gop_input_frameno_start: BTreeMap::new(),
      keyframe_detector,
      config: Arc::new({
        let mut config = enc.clone();
        // SAH: set_rdoq_controls. The tuning's coefficient decisions run in
        // the coefficient optimization, which the reference preset enables.
        config.coeff_opt |= config.sah_tune;
        config
      }),
      seq,
      rc_state: RCState::new(
        enc.width as i32,
        enc.height as i32,
        enc.time_base.den as i64,
        enc.time_base.num as i64,
        enc.bitrate,
        maybe_ac_qi_max,
        enc.min_quantizer,
        enc.max_key_frame_interval as i32,
        enc.reservoir_frame_delay,
        inter_cfg.deep,
      ),
      maybe_prev_log_base_q: None,
      temporal_filter: Default::default(),
      next_lookahead_frame: 1,
      next_lookahead_output_frameno: 0,
      opaque_q: BTreeMap::new(),
      t35_q: BTreeMap::new(),
      // SAH: enable_dg is off with a bitrate target and from 4K up.
      deep: inter_cfg.deep.then(|| {
        let dg = enc.bitrate == 0 && enc.width * enc.height < 0x53_5200;
        DeepState::new(dg, enc.width, enc.height)
      }),
      tpl: TplState::default(),
      motion_stats: Default::default(),
    }
  }

  #[profiling::function]
  pub fn send_frame(
    &mut self, frame: Option<Arc<Frame<T>>>, params: Option<FrameParameters>,
  ) -> Result<(), EncoderStatus> {
    let source =
      frame.map(|f| prepare_source(&mut self.grain_analysis, &self.config, f));
    self.send_prepared_frame(source, params)
  }

  /// Queue a source picture whose grain has already been estimated at intake.
  pub(super) fn send_prepared_frame(
    &mut self, source: Option<PreparedSource<T>>,
    params: Option<FrameParameters>,
  ) -> Result<(), EncoderStatus> {
    let (mut frame, grain, original) = match source {
      Some(PreparedSource { frame, grain, original }) => {
        (Some(frame), grain, original)
      }
      None => (None, None, None),
    };
    if let Some(ref mut frame) = frame {
      use crate::api::color::ChromaSampling;
      let EncoderConfig { width, height, chroma_sampling, .. } = *self.config;
      let planes =
        if chroma_sampling == ChromaSampling::Cs400 { 1 } else { 3 };
      // Try to add padding
      if let Some(ref mut frame) = Arc::get_mut(frame) {
        for plane in frame.planes[..planes].iter_mut() {
          plane.pad(width, height);
        }
      }
      // Enforce that padding is added
      for (p, plane) in frame.planes[..planes].iter().enumerate() {
        assert!(
          plane.probe_padding(width, height),
          "Plane {p} was not padded before passing Frame to send_frame()."
        );
      }
    }

    let input_frameno = self.frame_count;
    let is_flushing = frame.is_none();
    if let Some(grain) = grain {
      self.source_grain.insert(input_frameno, grain);
    }
    if let Some(original) = original {
      self.grain_originals.insert(input_frameno, original);
    }
    if !is_flushing {
      self.frame_count += 1;
    }
    self.frame_q.insert(input_frameno, frame);

    if let Some(params) = params {
      if params.frame_type_override == FrameTypeOverride::Key {
        self.keyframes_forced.insert(input_frameno);
      }
      if let Some(op) = params.opaque {
        self.opaque_q.insert(input_frameno, op);
      }
      self.t35_q.insert(input_frameno, params.t35_metadata);
    }

    if !self.needs_more_frame_q_lookahead_by(
      self.next_lookahead_frame,
      self.inter_cfg.scenecut_lookahead_distance(),
    ) {
      let lookahead_frames = self
        .frame_q
        .range(self.next_lookahead_frame - 1..)
        .filter_map(|(&_input_frameno, frame)| frame.as_ref())
        .collect::<Vec<&Arc<Frame<T>>>>();

      if is_flushing {
        // This is the last time send_frame is called, process all the
        // remaining frames.
        for cur_lookahead_frames in
          std::iter::successors(Some(&lookahead_frames[..]), |s| s.get(1..))
        {
          if cur_lookahead_frames.len() < 2 {
            // All frames have been processed
            break;
          }

          Self::compute_keyframe_placement(
            cur_lookahead_frames,
            &self.keyframes_forced,
            &mut self.keyframe_detector,
            &mut self.next_lookahead_frame,
            &mut self.keyframes,
          );
        }
      } else {
        Self::compute_keyframe_placement(
          &lookahead_frames,
          &self.keyframes_forced,
          &mut self.keyframe_detector,
          &mut self.next_lookahead_frame,
          &mut self.keyframes,
        );
      }
    }

    self.compute_frame_invariants();

    Ok(())
  }

  /// Indicates whether more frames need to be read into the frame queue
  /// in order for frame queue lookahead to be full.
  fn needs_more_frame_q_lookahead(&self, input_frameno: u64) -> bool {
    self.needs_more_frame_q_lookahead_by(
      input_frameno,
      self.inter_cfg.keyframe_lookahead_distance(),
    )
  }

  /// Indicates whether more frames need to be read into the frame queue
  /// for `distance` frames after `input_frameno` to be available.
  fn needs_more_frame_q_lookahead_by(
    &self, input_frameno: u64, distance: u64,
  ) -> bool {
    let lookahead_end = self.frame_q.keys().last().cloned().unwrap_or(0);
    let frames_needed = input_frameno + distance + 1;
    lookahead_end < frames_needed && self.needs_more_frames(lookahead_end)
  }

  /// The number of coded frames after the current one whose
  /// `FrameInvariants` are needed for the RDO lookahead.
  /// Deep groups always look ahead over a whole group.
  fn rdo_lookahead_frames(&self) -> usize {
    let frames = self.config.speed_settings.rdo_lookahead_frames;
    if self.inter_cfg.deep {
      frames.max(deep::MAX_GROUP_LEN as usize)
    } else {
      frames
    }
  }

  /// Indicates whether more frames need to be processed into `FrameInvariants`
  /// in order for FI lookahead to be full.
  pub fn needs_more_fi_lookahead(&self) -> bool {
    let needed = self.fi_lookahead_frames();
    let ready_frames = self
      .frame_data
      .range(self.output_frameno..)
      .filter_map(|(_, data)| data.as_ref())
      .filter(|data| !data.fi.is_show_existing_frame())
      .take(needed + 1)
      .count();
    ready_frames < needed + 1
      && self.needs_more_frames(self.next_lookahead_frame)
  }

  /// The number of coded frames after the current one whose
  /// `FrameInvariants` must exist before it is coded: the RDO lookahead,
  /// or with the model over deep groups, two whole groups.
  // SAH: store_extended_group; tpl_lad_mg = 1 adds one mini-GOP of lookahead.
  fn fi_lookahead_frames(&self) -> usize {
    let frames = self.rdo_lookahead_frames();
    if self.inter_cfg.deep && self.config.tpl_recon {
      frames.max(2 * deep::MAX_GROUP_LEN as usize)
    } else {
      frames
    }
  }

  /// Whether key frame placement covers every future source the temporal
  /// filter may use for `input_frameno`, so it can run before lookahead.
  fn temporal_filter_window_known(&self, input_frameno: u64) -> bool {
    // SAH: derive_tf_window_params takes at most one mini-GOP of future pictures.
    // In deep groups, the next group's length for a key frame is also known.
    let end = input_frameno + (1 << self.inter_cfg.pyramid_depth);
    !self.config.temporal_filter
      || self.next_lookahead_frame > end
      || !self.needs_more_frames(self.next_lookahead_frame)
      || matches!(self.frame_q.values().next_back(), Some(None))
  }

  pub fn needs_more_frames(&self, frame_count: u64) -> bool {
    self.limit.map(|limit| frame_count < limit).unwrap_or(true)
  }

  fn get_rdo_lookahead_frames(
    &self,
  ) -> impl Iterator<Item = (&u64, &FrameData<T>)> {
    self
      .frame_data
      .iter()
      .skip_while(move |(&output_frameno, _)| {
        output_frameno < self.output_frameno
      })
      .filter_map(|(fno, data)| data.as_ref().map(|data| (fno, data)))
      .filter(|(_, data)| !data.fi.is_show_existing_frame())
      .take(self.rdo_lookahead_frames() + 1)
  }

  fn next_keyframe_input_frameno(
    &self, gop_input_frameno_start: u64, ignore_limit: bool,
  ) -> u64 {
    let next_detected = self
      .keyframes
      .iter()
      .find(|&&input_frameno| input_frameno > gop_input_frameno_start)
      .cloned();
    let mut next_limit =
      gop_input_frameno_start + self.config.max_key_frame_interval;
    if !ignore_limit && self.limit.is_some() {
      next_limit = next_limit.min(self.limit.unwrap());
    }
    if next_detected.is_none() {
      return next_limit;
    }
    cmp::min(next_detected.unwrap(), next_limit)
  }

  fn set_frame_properties(
    &mut self, output_frameno: u64,
  ) -> Result<(), EncoderStatus> {
    let mut fi = self.build_frame_properties(output_frameno)?;
    if let Some(fi) = fi.as_mut().filter(|_| self.config.film_grain > 0) {
      fi.source_grain = self.source_grain.get(&fi.input_frameno).cloned();
    }

    self.frame_data.insert(
      output_frameno,
      fi.map(|fi| {
        let frame = self
          .frame_q
          .get(&fi.input_frameno)
          .as_ref()
          .unwrap()
          .as_ref()
          .unwrap();
        FrameData::new(fi, frame.clone())
      }),
    );

    Ok(())
  }

  #[allow(unused)]
  pub fn build_dump_properties() -> PathBuf {
    let mut data_location = PathBuf::new();
    if env::var_os("RAV1E_DATA_PATH").is_some() {
      data_location.push(env::var_os("RAV1E_DATA_PATH").unwrap());
    } else {
      data_location.push(env::current_dir().unwrap());
      data_location.push(".lookahead_data");
    }
    fs::create_dir_all(&data_location).unwrap();
    data_location
  }

  fn build_frame_properties(
    &mut self, output_frameno: u64,
  ) -> Result<Option<FrameInvariants<T>>, EncoderStatus> {
    if self.inter_cfg.deep {
      return self.build_deep_frame_properties(output_frameno).map(Some);
    }

    let (prev_gop_output_frameno_start, prev_gop_input_frameno_start) =
      if output_frameno == 0 {
        (0, 0)
      } else {
        (
          self.gop_output_frameno_start[&(output_frameno - 1)],
          self.gop_input_frameno_start[&(output_frameno - 1)],
        )
      };

    self
      .gop_output_frameno_start
      .insert(output_frameno, prev_gop_output_frameno_start);
    self
      .gop_input_frameno_start
      .insert(output_frameno, prev_gop_input_frameno_start);

    let output_frameno_in_gop =
      output_frameno - self.gop_output_frameno_start[&output_frameno];
    let mut input_frameno = self.inter_cfg.get_input_frameno(
      output_frameno_in_gop,
      self.gop_input_frameno_start[&output_frameno],
    );

    if self.needs_more_frame_q_lookahead(input_frameno)
      || !self.temporal_filter_window_known(input_frameno)
    {
      return Err(EncoderStatus::NeedMoreData);
    }

    let t35_metadata = if let Some(t35) = self.t35_q.remove(&input_frameno) {
      t35
    } else {
      Box::new([])
    };

    if output_frameno_in_gop > 0 {
      let next_keyframe_input_frameno = self.next_keyframe_input_frameno(
        self.gop_input_frameno_start[&output_frameno],
        false,
      );
      let prev_input_frameno =
        self.get_previous_fi(output_frameno).input_frameno;
      if input_frameno >= next_keyframe_input_frameno {
        if !self.inter_cfg.reorder
          || ((output_frameno_in_gop - 1) % self.inter_cfg.group_output_len
            == 0
            && prev_input_frameno == (next_keyframe_input_frameno - 1))
        {
          input_frameno = next_keyframe_input_frameno;

          // If we'll return early, do it before modifying the state.
          match self.frame_q.get(&input_frameno) {
            Some(Some(_)) => {}
            _ => {
              return Err(EncoderStatus::NeedMoreData);
            }
          }

          *self.gop_output_frameno_start.get_mut(&output_frameno).unwrap() =
            output_frameno;
          *self.gop_input_frameno_start.get_mut(&output_frameno).unwrap() =
            next_keyframe_input_frameno;
        } else {
          let fi = FrameInvariants::new_inter_frame(
            self.get_previous_coded_fi(output_frameno),
            &self.inter_cfg,
            self.gop_input_frameno_start[&output_frameno],
            output_frameno_in_gop,
            next_keyframe_input_frameno,
            self.config.error_resilient,
            t35_metadata,
          );
          assert!(fi.is_none());
          return Ok(fi);
        }
      }
    }

    match self.frame_q.get(&input_frameno) {
      Some(Some(_)) => {}
      _ => {
        return Err(EncoderStatus::NeedMoreData);
      }
    }

    // Now that we know the input_frameno, look up the correct frame type
    let frame_type = if self.keyframes.contains(&input_frameno) {
      FrameType::KEY
    } else {
      FrameType::INTER
    };
    if frame_type == FrameType::KEY {
      *self.gop_output_frameno_start.get_mut(&output_frameno).unwrap() =
        output_frameno;
      *self.gop_input_frameno_start.get_mut(&output_frameno).unwrap() =
        input_frameno;
    }

    let output_frameno_in_gop =
      output_frameno - self.gop_output_frameno_start[&output_frameno];
    if output_frameno_in_gop == 0 {
      let fi = FrameInvariants::new_key_frame(
        self.config.clone(),
        self.seq.clone(),
        self.gop_input_frameno_start[&output_frameno],
        t35_metadata,
      );
      Ok(Some(fi))
    } else {
      let next_keyframe_input_frameno = self.next_keyframe_input_frameno(
        self.gop_input_frameno_start[&output_frameno],
        false,
      );
      let fi = FrameInvariants::new_inter_frame(
        self.get_previous_coded_fi(output_frameno),
        &self.inter_cfg,
        self.gop_input_frameno_start[&output_frameno],
        output_frameno_in_gop,
        next_keyframe_input_frameno,
        self.config.error_resilient,
        t35_metadata,
      );
      assert!(fi.is_some());
      Ok(fi)
    }
  }

  /// Builds the next output frame of a deep group, planning the next group
  ///  (or keyframe) when the planned frames run out.
  /// Returns `NeedMoreData` without changing any state when the frames or
  ///  keyframe decisions the next group depends on are not available yet.
  fn build_deep_frame_properties(
    &mut self, output_frameno: u64,
  ) -> Result<FrameInvariants<T>, EncoderStatus> {
    enum Next {
      Planned,
      Key(u64),
      Group(u64),
    }

    let deep_state = self.deep.as_ref().unwrap();
    let next = if !deep_state.started {
      Next::Key(0)
    } else if !deep_state.pending.is_empty() {
      Next::Planned
    } else {
      let base = deep_state.base;
      let mut horizon = base + deep::MAX_GROUP_LEN;
      if let Some(limit) = self.limit {
        if base + 1 >= limit {
          // All frames are planned.
          return Err(EncoderStatus::NeedMoreData);
        }
        horizon = horizon.min(limit - 1);
      }
      // Keyframe decisions are known for the frames before
      //  next_lookahead_frame.
      if self.next_lookahead_frame <= horizon {
        return Err(EncoderStatus::NeedMoreData);
      }
      let next_keyframe =
        self.next_keyframe_input_frameno(deep_state.gop_start, false);
      debug_assert!(next_keyframe > base);
      if next_keyframe == base + 1 {
        // next_keyframe is not the end of the stream, checked above.
        Next::Key(next_keyframe)
      } else {
        Next::Group((next_keyframe - 1 - base).min(deep::MAX_GROUP_LEN))
      }
    };

    // The temporal filter reads the frames after the next coded frame.
    let filtered = match next {
      Next::Planned => deep_state.pending.front().map(|f| f.input_frameno),
      Next::Key(input_frameno) => Some(input_frameno),
      // The anchor, coded first, is at most len_cap frames on.
      Next::Group(len_cap) => Some(deep_state.base + len_cap),
    };
    if filtered.is_some_and(|f| !self.temporal_filter_window_known(f)) {
      return Err(EncoderStatus::NeedMoreData);
    }

    let bit_depth = self.config.bit_depth;
    let deep_state = self.deep.as_mut().unwrap();
    match next {
      Next::Planned => {}
      Next::Key(input_frameno) => {
        if !matches!(self.frame_q.get(&input_frameno), Some(Some(_))) {
          return Err(EncoderStatus::NeedMoreData);
        }
        deep_state.start_gop(input_frameno);
        self.gop_output_frameno_start.insert(output_frameno, output_frameno);
        self.gop_input_frameno_start.insert(output_frameno, input_frameno);
        let t35_metadata =
          self.t35_q.remove(&input_frameno).unwrap_or_else(|| Box::new([]));
        return Ok(FrameInvariants::new_key_frame(
          self.config.clone(),
          self.seq.clone(),
          input_frameno,
          t35_metadata,
        ));
      }
      Next::Group(len_cap) => {
        let base = deep_state.base;
        if !(base + 1..=base + len_cap)
          .all(|f| matches!(self.frame_q.get(&f), Some(Some(_))))
        {
          return Err(EncoderStatus::NeedMoreData);
        }
        let len =
          deep_state.choose_group_len(&self.frame_q, len_cap, bit_depth);
        deep_state.plan(len);
      }
    }

    let frame = deep_state.pending.pop_front().unwrap();
    let gop_output_frameno_start =
      self.gop_output_frameno_start[&(output_frameno - 1)];
    let gop_input_frameno_start =
      self.gop_input_frameno_start[&(output_frameno - 1)];
    self
      .gop_output_frameno_start
      .insert(output_frameno, gop_output_frameno_start);
    self
      .gop_input_frameno_start
      .insert(output_frameno, gop_input_frameno_start);
    let t35_metadata = if frame.show_frame {
      self.t35_q.remove(&frame.input_frameno).unwrap_or_else(|| Box::new([]))
    } else {
      Box::new([])
    };
    Ok(FrameInvariants::new_deep_inter_frame(
      self.get_previous_coded_fi(output_frameno),
      &frame,
      (frame.input_frameno - gop_input_frameno_start) as u32,
      self.config.error_resilient,
      t35_metadata,
    ))
  }

  fn get_previous_fi(&self, output_frameno: u64) -> &FrameInvariants<T> {
    let res = self
      .frame_data
      .iter()
      .filter(|(fno, _)| **fno < output_frameno)
      .rfind(|(_, fd)| fd.is_some())
      .unwrap();
    &res.1.as_ref().unwrap().fi
  }

  fn get_previous_coded_fi(&self, output_frameno: u64) -> &FrameInvariants<T> {
    let res = self
      .frame_data
      .iter()
      .filter(|(fno, _)| **fno < output_frameno)
      .rfind(|(_, fd)| {
        fd.as_ref().map(|fd| !fd.fi.is_show_existing_frame()).unwrap_or(false)
      })
      .unwrap();
    &res.1.as_ref().unwrap().fi
  }

  pub(crate) fn done_processing(&self) -> bool {
    self.limit.map(|limit| self.frames_processed == limit).unwrap_or(false)
  }

  /// Computes lookahead motion vectors and fills in `lookahead_mvs`,
  /// `rec_buffer` and `lookahead_rec_buffer` on the `FrameInvariants`. This
  /// function must be called after every new `FrameInvariants` is initially
  /// computed.
  #[profiling::function]
  fn compute_lookahead_motion_vectors(&mut self, output_frameno: u64) {
    let frame_data = self.frame_data.get(&output_frameno).unwrap();

    // We're only interested in valid frames which are not show-existing-frame.
    // Those two don't modify the rec_buffer so there's no need to do anything
    // special about it either, it'll propagate on its own.
    if frame_data
      .as_ref()
      .map(|fd| fd.fi.is_show_existing_frame())
      .unwrap_or(true)
    {
      return;
    }

    let qps = {
      let fti = frame_data.as_ref().unwrap().fi.get_frame_subtype();
      self.rc_state.select_qi(
        self,
        output_frameno,
        fti,
        self.maybe_prev_log_base_q,
        0,
      )
    };

    let frame_data =
      self.frame_data.get_mut(&output_frameno).unwrap().as_mut().unwrap();
    let fs = &mut frame_data.fs;
    let fi = &mut frame_data.fi;
    let coded_data = fi.coded_frame_data.as_mut().unwrap();

    #[cfg(feature = "dump_lookahead_data")]
    {
      let data_location = Self::build_dump_properties();
      let plane = &fs.input_qres;
      let mut file_name = format!("{:010}-qres", fi.input_frameno);
      let buf: Vec<_> = plane.iter().map(|p| p.as_()).collect();
      image::GrayImage::from_vec(
        plane.cfg.width as u32,
        plane.cfg.height as u32,
        buf,
      )
      .unwrap()
      .save(data_location.join(file_name).with_extension("png"))
      .unwrap();
      let plane = &fs.input_hres;
      file_name = format!("{:010}-hres", fi.input_frameno);
      let buf: Vec<_> = plane.iter().map(|p| p.as_()).collect();
      image::GrayImage::from_vec(
        plane.cfg.width as u32,
        plane.cfg.height as u32,
        buf,
      )
      .unwrap()
      .save(data_location.join(file_name).with_extension("png"))
      .unwrap();
    }

    // Do not modify the next output frame's FrameInvariants.
    if self.output_frameno == output_frameno {
      // We do want to propagate the lookahead_rec_buffer though.
      let rfs = Arc::new(ReferenceFrame {
        order_hint: fi.order_hint,
        width: fi.width as u32,
        height: fi.height as u32,
        render_width: fi.render_width,
        render_height: fi.render_height,
        // Use the original frame contents.
        frame: fs.input.clone(),
        input_hres: fs.input_hres.clone(),
        input_qres: fs.input_qres.clone(),
        cdfs: fs.cdfs,
        saved_field: Default::default(),
        #[cfg(test)]
        temporal_counts: [0; 3],
        frame_me_stats: fs.frame_me_stats.clone(),
        output_frameno,
        segmentation: fs.segmentation,
        intra_coded_area: None,
        film_grain: None,
        global_motion: Default::default(),
        pyramid_level: fi.pyramid_level,
      });
      for i in 0..REF_FRAMES {
        if (fi.refresh_frame_flags & (1 << i)) != 0 {
          coded_data.lookahead_rec_buffer.frames[i] = Some(Arc::clone(&rfs));
          coded_data.lookahead_rec_buffer.deblock[i] = fs.deblock;
        }
      }

      return;
    }

    // Our lookahead_rec_buffer should be filled with correct original frame
    // data from the previous frames. Copy it into rec_buffer because that's
    // what the MV search uses. During the actual encoding rec_buffer is
    // overwritten with its correct values anyway.
    fi.rec_buffer = coded_data.lookahead_rec_buffer.clone();

    // Estimate lambda with rate-control dry-run
    fi.set_quantizers(&qps);

    // TODO: as in the encoding code, key frames will have no references.
    // However, for block importance purposes we want key frames to act as
    // P-frames in this instance.
    //
    // Compute the motion vectors.
    compute_motion_vectors(fi, fs, &self.inter_cfg);

    let coded_data = fi.coded_frame_data.as_mut().unwrap();

    #[cfg(feature = "dump_lookahead_data")]
    {
      use crate::partition::RefType::*;
      let data_location = Self::build_dump_properties();
      let file_name = format!("{:010}-mvs", fi.input_frameno);
      let second_ref_frame = if !self.inter_cfg.multiref {
        LAST_FRAME // make second_ref_frame match first
      } else if fi.idx_in_group_output == 0 {
        LAST2_FRAME
      } else {
        ALTREF_FRAME
      };

      // Use the default index, it corresponds to the last P-frame or to the
      // backwards lower reference (so the closest previous frame).
      let index = if second_ref_frame.to_index() != 0 { 0 } else { 1 };

      let me_stats = &fs.frame_me_stats.read().expect("poisoned lock")[index];
      use byteorder::{NativeEndian, WriteBytesExt};
      // dynamic allocation: debugging only
      let mut buf = vec![];
      buf.write_u64::<NativeEndian>(me_stats.rows as u64).unwrap();
      buf.write_u64::<NativeEndian>(me_stats.cols as u64).unwrap();
      for y in 0..me_stats.rows {
        for x in 0..me_stats.cols {
          let mv = me_stats[y][x].mv;
          buf.write_i16::<NativeEndian>(mv.row).unwrap();
          buf.write_i16::<NativeEndian>(mv.col).unwrap();
        }
      }
      ::std::fs::write(
        data_location.join(file_name).with_extension("bin"),
        buf,
      )
      .unwrap();
    }

    // Set lookahead_rec_buffer on this FrameInvariants for future
    // FrameInvariants to pick it up.
    let rfs = Arc::new(ReferenceFrame {
      order_hint: fi.order_hint,
      width: fi.width as u32,
      height: fi.height as u32,
      render_width: fi.render_width,
      render_height: fi.render_height,
      // Use the original frame contents.
      frame: fs.input.clone(),
      input_hres: fs.input_hres.clone(),
      input_qres: fs.input_qres.clone(),
      cdfs: fs.cdfs,
      saved_field: Default::default(),
      #[cfg(test)]
      temporal_counts: [0; 3],
      frame_me_stats: fs.frame_me_stats.clone(),
      output_frameno,
      segmentation: fs.segmentation,
      intra_coded_area: None,
      film_grain: None,
      global_motion: Default::default(),
      pyramid_level: fi.pyramid_level,
    });
    for i in 0..REF_FRAMES {
      if (fi.refresh_frame_flags & (1 << i)) != 0 {
        coded_data.lookahead_rec_buffer.frames[i] = Some(Arc::clone(&rfs));
        coded_data.lookahead_rec_buffer.deblock[i] = fs.deblock;
      }
    }
  }

  /// Computes lookahead intra cost approximations and fills in
  /// `lookahead_intra_costs` on the `FrameInvariants`.
  fn compute_lookahead_intra_costs(&mut self, output_frameno: u64) {
    let frame_data = self.frame_data.get(&output_frameno).unwrap();
    let fd = &frame_data.as_ref();

    // We're only interested in valid frames which are not show-existing-frame.
    if fd.map(|fd| fd.fi.is_show_existing_frame()).unwrap_or(true) {
      return;
    }

    let fd = fd.unwrap();
    let fi = &fd.fi;
    // SAH: TPL intra costs of a filtered frame come from the filtered picture,
    // so the scene detector's cost of the source does not apply.
    let filtered = fd.fs.unfiltered_input.is_some();
    let cached = self
      .keyframe_detector
      .intra_costs
      .as_mut()
      .and_then(|intra_costs| intra_costs.remove(&(fi.input_frameno as usize)))
      .filter(|_| !filtered);
    let costs = cached.unwrap_or_else(|| {
      // We use the cached values from scenechange above if available,
      // otherwise we need to calculate them here.
      let frame = &fd.fs.input;
      let mut temp_plane = frame.planes[0].clone();

      estimate_intra_costs(
        &mut temp_plane,
        &**frame,
        fi.sequence.bit_depth,
        fi.cpu_feature_level,
      )
    });

    self
      .frame_data
      .get_mut(&output_frameno)
      .unwrap()
      .as_mut()
      .unwrap()
      .fi
      .coded_frame_data
      .as_mut()
      .unwrap()
      .lookahead_intra_costs = costs;
  }

  #[profiling::function]
  pub fn compute_keyframe_placement(
    lookahead_frames: &[&Arc<Frame<T>>], keyframes_forced: &BTreeSet<u64>,
    keyframe_detector: &mut SceneChangeDetector<T>,
    next_lookahead_frame: &mut u64, keyframes: &mut BTreeSet<u64>,
  ) {
    if keyframes_forced.contains(next_lookahead_frame)
      || keyframe_detector.analyze_next_frame(
        lookahead_frames,
        *next_lookahead_frame as usize,
        *keyframes.iter().last().unwrap() as usize,
      )
    {
      keyframes.insert(*next_lookahead_frame);
    }

    *next_lookahead_frame += 1;
  }

  /// The hierarchy the temporal filter sees for an output frame.
  // SAH: copy_tf_params and derive_tf_window_params read the picture's
  //  mini-GOP; a delayed-intra key frame takes the next mini-GOP's levels.
  fn temporal_filter_layers(
    &mut self, output_frameno: u64,
  ) -> Option<crate::temporal_filter::Layers> {
    use crate::temporal_filter::Layers;
    let fi = &self.frame_data.get(&output_frameno)?.as_ref()?.fi;
    let sequence = self.inter_cfg.pyramid_depth;
    if self.deep.is_none() {
      let past = (1u64 << sequence.saturating_sub(fi.pyramid_level)) - 1;
      return Some(Layers { sequence, group: sequence, past });
    }
    if let Some((len, offset)) = fi.deep_group {
      let group = deep::ceil_log2(len);
      return Some(Layers { sequence, group, past: offset - 1 });
    }
    if fi.frame_type != FrameType::KEY {
      return None;
    }
    // The length build_deep_frame_properties chooses for the group after
    //  the key frame.
    let base = fi.input_frameno;
    if self.limit.is_some_and(|limit| base + 1 >= limit) {
      return Some(Layers { sequence, group: sequence, past: 0 });
    }
    let next_keyframe = self.next_keyframe_input_frameno(base, false);
    let len_cap = (next_keyframe - 1 - base).min(deep::MAX_GROUP_LEN);
    if len_cap == 0
      || !(base..=base + len_cap)
        .all(|f| matches!(self.frame_q.get(&f), Some(Some(_))))
    {
      return Some(Layers { sequence, group: sequence, past: 0 });
    }
    let bit_depth = self.config.bit_depth;
    let deep_state = self.deep.as_mut().unwrap();
    debug_assert_eq!(deep_state.base, base);
    let len = deep_state.choose_group_len(&self.frame_q, len_cap, bit_depth);
    Some(Layers { sequence, group: deep::ceil_log2(len), past: 0 })
  }

  /// The quantizer index of a frame coded with deep pyramids in
  ///  constant-quality mode, or `None` when rate control or the default
  ///  pyramid chooses it.
  ///
  /// With `tpl_recon`, a frame the model has valid statistics for takes
  ///  [`Self::deep_tpl_qindex`] (SAH with TPL). Every other frame returns
  ///  `None` and keeps the default quantizer path.
  fn deep_cq_qindex(
    &self, fi: &FrameInvariants<T>, output_frameno: u64,
  ) -> Option<u8> {
    if self.deep.is_none() || self.config.bitrate > 0 {
      return None;
    }
    // The join point of the two quantizer paths: a frame the model has
    //  valid statistics for takes its quantizer from them.
    if self.config.tpl_recon {
      return self.deep_tpl_qindex(fi, output_frameno);
    }
    None
  }

  #[profiling::function]
  pub fn compute_frame_invariants(&mut self) {
    while self.set_frame_properties(self.next_lookahead_output_frameno).is_ok()
    {
      // SAH: mctf_frame filters the source before the TPL and pa-reference
      // statistics read it, so lookahead sees the coded picture.
      if self.config.temporal_filter {
        let layers =
          self.temporal_filter_layers(self.next_lookahead_output_frameno);
        if let (Some(Some(data)), Some(layers)) = (
          self.frame_data.get_mut(&self.next_lookahead_output_frameno),
          layers,
        ) {
          self.temporal_filter.prepare(
            data,
            &self.frame_q,
            &self.keyframes,
            &self.keyframes_forced,
            self.next_lookahead_frame,
            layers,
          );
        }
      }
      self
        .compute_lookahead_motion_vectors(self.next_lookahead_output_frameno);
      if self.config.temporal_rdo() {
        self.compute_lookahead_intra_costs(self.next_lookahead_output_frameno);
      }
      self.next_lookahead_output_frameno += 1;
    }
  }

  #[profiling::function]
  fn update_block_importances(
    fi: &FrameInvariants<T>, me_stats: &crate::me::FrameMEStats,
    frame: &Frame<T>, reference_frame: &Frame<T>, bit_depth: usize,
    bsize: BlockSize, len: usize,
    reference_frame_block_importances: &mut [f32],
  ) {
    let coded_data = fi.coded_frame_data.as_ref().unwrap();
    let plane_org = &frame.planes[0];
    let plane_ref = &reference_frame.planes[0];
    let lookahead_intra_costs_lines =
      coded_data.lookahead_intra_costs.chunks_exact(coded_data.w_in_imp_b);
    let block_importances_lines =
      coded_data.block_importances.chunks_exact(coded_data.w_in_imp_b);

    lookahead_intra_costs_lines
      .zip(block_importances_lines)
      .zip(me_stats.rows_iter().step_by(2))
      .enumerate()
      .flat_map(
        |(y, ((lookahead_intra_costs, block_importances), me_stats_line))| {
          lookahead_intra_costs
            .iter()
            .zip(block_importances.iter())
            .zip(me_stats_line.iter().step_by(2))
            .enumerate()
            .map(move |(x, ((&intra_cost, &future_importance), &me_stat))| {
              let mv = me_stat.mv;

              // Coordinates of the top-left corner of the reference block, in MV
              // units.
              let reference_x =
                x as i64 * IMP_BLOCK_SIZE_IN_MV_UNITS + mv.col as i64;
              let reference_y =
                y as i64 * IMP_BLOCK_SIZE_IN_MV_UNITS + mv.row as i64;

              let region_org = plane_org.region(Area::Rect {
                x: (x * IMPORTANCE_BLOCK_SIZE) as isize,
                y: (y * IMPORTANCE_BLOCK_SIZE) as isize,
                width: IMPORTANCE_BLOCK_SIZE,
                height: IMPORTANCE_BLOCK_SIZE,
              });

              let region_ref = plane_ref.region(Area::Rect {
                x: reference_x as isize
                  / IMP_BLOCK_MV_UNITS_PER_PIXEL as isize,
                y: reference_y as isize
                  / IMP_BLOCK_MV_UNITS_PER_PIXEL as isize,
                width: IMPORTANCE_BLOCK_SIZE,
                height: IMPORTANCE_BLOCK_SIZE,
              });

              let inter_cost = get_satd(
                &region_org,
                &region_ref,
                bsize.width(),
                bsize.height(),
                bit_depth,
                fi.cpu_feature_level,
              ) as f32;

              let intra_cost = intra_cost as f32;
              //          let intra_cost = lookahead_intra_costs[x] as f32;
              //          let future_importance = block_importances[x];

              let propagate_fraction = if intra_cost <= inter_cost {
                0.
              } else {
                1. - inter_cost / intra_cost
              };

              let propagate_amount = (intra_cost + future_importance)
                * propagate_fraction
                / len as f32;
              (propagate_amount, reference_x, reference_y)
            })
        },
      )
      .for_each(|(propagate_amount, reference_x, reference_y)| {
        let mut propagate =
          |block_x_in_mv_units, block_y_in_mv_units, fraction| {
            let x = block_x_in_mv_units / IMP_BLOCK_SIZE_IN_MV_UNITS;
            let y = block_y_in_mv_units / IMP_BLOCK_SIZE_IN_MV_UNITS;

            // TODO: propagate partially if the block is partially off-frame
            // (possible on right and bottom edges)?
            if x >= 0
              && y >= 0
              && (x as usize) < coded_data.w_in_imp_b
              && (y as usize) < coded_data.h_in_imp_b
            {
              reference_frame_block_importances
                [y as usize * coded_data.w_in_imp_b + x as usize] +=
                propagate_amount * fraction;
            }
          };

        // Coordinates of the top-left corner of the block intersecting the
        // reference block from the top-left.
        let top_left_block_x = (reference_x
          - if reference_x < 0 { IMP_BLOCK_SIZE_IN_MV_UNITS - 1 } else { 0 })
          / IMP_BLOCK_SIZE_IN_MV_UNITS
          * IMP_BLOCK_SIZE_IN_MV_UNITS;
        let top_left_block_y = (reference_y
          - if reference_y < 0 { IMP_BLOCK_SIZE_IN_MV_UNITS - 1 } else { 0 })
          / IMP_BLOCK_SIZE_IN_MV_UNITS
          * IMP_BLOCK_SIZE_IN_MV_UNITS;

        debug_assert!(reference_x >= top_left_block_x);
        debug_assert!(reference_y >= top_left_block_y);

        let top_right_block_x = top_left_block_x + IMP_BLOCK_SIZE_IN_MV_UNITS;
        let top_right_block_y = top_left_block_y;
        let bottom_left_block_x = top_left_block_x;
        let bottom_left_block_y =
          top_left_block_y + IMP_BLOCK_SIZE_IN_MV_UNITS;
        let bottom_right_block_x = top_right_block_x;
        let bottom_right_block_y = bottom_left_block_y;

        let top_left_block_fraction = ((top_right_block_x - reference_x)
          * (bottom_left_block_y - reference_y))
          as f32
          / IMP_BLOCK_AREA_IN_MV_UNITS as f32;

        propagate(top_left_block_x, top_left_block_y, top_left_block_fraction);

        let top_right_block_fraction =
          ((reference_x + IMP_BLOCK_SIZE_IN_MV_UNITS - top_right_block_x)
            * (bottom_left_block_y - reference_y)) as f32
            / IMP_BLOCK_AREA_IN_MV_UNITS as f32;

        propagate(
          top_right_block_x,
          top_right_block_y,
          top_right_block_fraction,
        );

        let bottom_left_block_fraction = ((top_right_block_x - reference_x)
          * (reference_y + IMP_BLOCK_SIZE_IN_MV_UNITS - bottom_left_block_y))
          as f32
          / IMP_BLOCK_AREA_IN_MV_UNITS as f32;

        propagate(
          bottom_left_block_x,
          bottom_left_block_y,
          bottom_left_block_fraction,
        );

        let bottom_right_block_fraction =
          ((reference_x + IMP_BLOCK_SIZE_IN_MV_UNITS - top_right_block_x)
            * (reference_y + IMP_BLOCK_SIZE_IN_MV_UNITS - bottom_left_block_y))
            as f32
            / IMP_BLOCK_AREA_IN_MV_UNITS as f32;

        propagate(
          bottom_right_block_x,
          bottom_right_block_y,
          bottom_right_block_fraction,
        );
      });
  }

  /// Leaf-layer quantizer index the model and the frame quantizer start from.
  fn tpl_leaf_qindex(&self, output_frameno: u64) -> usize {
    let fti = cmp::min(
      FRAME_SUBTYPE_P + self.inter_cfg.pyramid_depth as usize,
      FRAME_SUBTYPE_SEF - 1,
    );
    self.rc_state.select_qi(self, output_frameno, fti, None, 0).ac_qi[0]
      as usize
  }

  /// Quantizer index the model and the frame quantizer start from: the
  /// sequence quantizer with deep groups, the leaf quantizer otherwise.
  // SAH: tpl_mc_flow_dispenser and crf_qindex_calc start from the CRF
  //  qindex (active_worst_quality).
  fn tpl_cq(&self, output_frameno: u64) -> usize {
    if self.deep.is_some() {
      crate::seq_qp::sequence_quantizer(&self.config)
    } else {
      self.tpl_leaf_qindex(output_frameno)
    }
  }

  /// Hierarchy levels of the mini-GOP a frame belongs to; a key frame
  /// takes those of the group coded after it.
  // SAH: hierarchical_levels; a delayed-intra key frame is part of the next
  //  mini-GOP.
  fn tpl_levels(&self, fi: &FrameInvariants<T>, output_frameno: u64) -> usize {
    if self.deep.is_none() {
      return self.inter_cfg.pyramid_depth as usize;
    }
    let group = if fi.frame_type == FrameType::KEY {
      self
        .frame_data
        .get(&(output_frameno + 1))
        .and_then(|d| d.as_ref())
        .and_then(|d| d.fi.deep_group)
    } else {
      fi.deep_group
    };
    // A one-frame group is coded low-delay at one level.
    group.map_or(
      0,
      |(len, _)| if len == 1 { 1 } else { deep::ceil_log2(len) as usize },
    )
  }

  /// Runs the reconstruction-based temporal dependency model when the
  /// current output frame starts a new model window.
  // SAH: tpl_mc_flow
  fn run_tpl(&mut self) {
    let cur = self.output_frameno;
    let Some(cur_fd) = self.frame_data.get(&cur).and_then(|d| d.as_ref())
    else {
      return;
    };
    let cur_fi = &cur_fd.fi;
    if cur_fi.is_show_existing_frame() {
      return;
    }
    let cur_key = cur_fi.frame_type == FrameType::KEY;
    if !cur_key && cur_fi.pyramid_level != 0 {
      return;
    }
    if self.tpl.last_run_ofn == Some(cur) {
      return;
    }
    // SAH: store_extended_group; the window holds the picture's mini-GOP
    //  and one more (tpl_lad_mg = 1), at most two mini-GOPs of the
    //  picture's size, plus the key frame itself.
    let deep = self.deep.is_some();
    let group = if deep {
      1usize << self.tpl_levels(cur_fi, cur)
    } else {
      self.inter_cfg.group_input_len as usize
    };
    let cap = if cur_key { 1 + 2 * group } else { 2 * group };

    // SAH: input_padded_pic shares its luma with enhanced_pic, so a
    //  filtered reference is searched in its filtered picture.
    let source_of = |ofn: u64| -> Option<Arc<Frame<T>>> {
      Some(self.frame_data.get(&ofn)?.as_ref()?.fs.input.clone())
    };

    let mut frames = Vec::with_capacity(cap);
    let mut mini_gops = 0;
    for (&ofn, data) in self.frame_data.range(cur..) {
      if frames.len() >= cap {
        break;
      }
      let Some(fd) = data.as_ref() else { break };
      let fi = &fd.fi;
      if fi.is_show_existing_frame() {
        continue;
      }
      if ofn != cur && fi.frame_type == FrameType::KEY {
        break;
      }
      // A deep group's base frame is coded first and opens its mini-GOP.
      if deep && fi.deep_group.is_some_and(|(len, offset)| offset == len) {
        mini_gops += 1;
        if mini_gops > 2 {
          break;
        }
      }
      // SAH: enhanced_pic; the frame is modelled from its filtered picture
      //  and later frames search the same picture.
      let source = fd.fs.input.clone();
      let intra = fi.frame_type == FrameType::KEY || fi.intra_only;
      let mut refs = ArrayVec::new();
      if !intra {
        let mut seen = ArrayVec::<u8, 7>::new();
        for (mv_index, &rec_index) in fi.ref_frames.iter().enumerate() {
          if seen.contains(&rec_index) {
            continue;
          }
          seen.push(rec_index);
          let Some(r) = fi.rec_buffer.frames[rec_index as usize].as_ref()
          else {
            continue;
          };
          let frame =
            source_of(r.output_frameno).unwrap_or_else(|| r.frame.clone());
          refs.push(TplRef { ofn: r.output_frameno, mv_index, frame });
        }
      }
      frames.push(TplFrame {
        ofn,
        intra,
        layer: fi.pyramid_level as usize,
        hl: self.tpl_levels(fi, ofn),
        source,
        refs,
        me: if intra { None } else { Some(fd.fs.frame_me_stats.clone()) },
      });
    }
    if frames.is_empty() {
      return;
    }
    let params = TplParams {
      w: self.config.width,
      h: self.config.height,
      bd: self.config.bit_depth,
      cq: self.tpl_cq(cur),
      cpu: cur_fi.cpu_feature_level,
    };
    self.tpl.run(&frames, &params);
  }

  /// Frame quantizer from the model.
  // SAH: crf_qindex_calc
  fn tpl_frame_qps(
    &self, fi: &FrameInvariants<T>, output_frameno: u64, fti: usize,
  ) -> crate::rate::QuantizerParameters {
    let r0 = self
      .tpl
      .results
      .get(&output_frameno)
      .filter(|r| r.valid)
      .map(|r| (r.r0, r.group_size));
    let q = self.tpl_crf_qindex(fi, output_frameno, r0);
    crate::rate::QuantizerParameters::new_from_base_q_idx(
      q as u8,
      self.config.bit_depth,
      self.config.chroma_sampling,
      fti == FRAME_SUBTYPE_I,
    )
  }

  /// The quantizer index of a deep-group frame from the model, or `None`
  /// when the model has no valid statistics for the frame. This is the
  /// value [`Self::deep_cq_qindex`] returns with `tpl_recon`.
  // SAH: svt_av1_rc_calc_qindex_crf_cqp calls crf_qindex_calc when TPL is
  //  enabled and cqp_qindex_calc otherwise.
  fn deep_tpl_qindex(
    &self, fi: &FrameInvariants<T>, output_frameno: u64,
  ) -> Option<u8> {
    let r0 = self
      .tpl
      .results
      .get(&output_frameno)
      .filter(|r| r.valid)
      .map(|r| (r.r0, r.group_size))?;
    Some(self.tpl_crf_qindex(fi, output_frameno, Some(r0)) as u8)
  }

  // SAH: crf_qindex_calc
  fn tpl_crf_qindex(
    &self, fi: &FrameInvariants<T>, output_frameno: u64,
    r0: Option<(f64, usize)>,
  ) -> usize {
    let intra = fi.frame_type == FrameType::KEY || fi.intra_only;
    let hl = self.tpl_levels(fi, output_frameno);
    let layer = fi.pyramid_level as usize;
    let cq = self.tpl_cq(output_frameno);
    let mut refs = CrfRefs::default();
    if !intra {
      let coded_ref = |idx: usize| {
        let r = fi.rec_buffer.frames[fi.ref_frames[idx] as usize].as_ref()?;
        self.tpl.coded.get(&r.output_frameno).copied()
      };
      if let Some(c) = coded_ref(0) {
        refs.l0_q = Some(c.q);
        refs.l0_layer = c.layer;
      }
      if let Some(c) = (4..7)
        .filter_map(coded_ref)
        .find(|c| c.input_frameno > fi.input_frameno)
      {
        refs.l1_q = Some(c.q);
        refs.l1_layer = Some(c.layer);
      }
    }
    let best = cmp::max(1, self.config.min_quantizer as usize);
    crf_qindex_calc(
      cq,
      hl,
      layer,
      intra,
      r0,
      refs,
      best,
      255,
      self.config.bit_depth,
    )
  }

  /// Hands the model's superblock results to the frame when its layer
  /// derives superblock quantizers and block lambdas from them. The
  /// lookahead's temporal distortion scales are not used.
  // SAH: svt_aom_sb_qp_derivation_tpl_la
  fn tpl_apply_lambda(
    &self, frame_data: &mut FrameData<T>, output_frameno: u64, base_q: usize,
  ) {
    let fi = &mut frame_data.fi;
    let intra = fi.frame_type == FrameType::KEY || fi.intra_only;
    let hl = self.tpl_levels(fi, output_frameno);
    let layer = fi.pyramid_level as usize;
    let (_, md, signal) = r0_flags(hl, layer, intra);
    fi.tpl_model = if md && base_q != 0 {
      self.tpl.results.get(&output_frameno).filter(|r| r.valid).map(|r| {
        Arc::new(TplSbModel {
          beta: r.beta.clone(),
          factors: r.factors.clone(),
          cols: r.grid.cols,
          rows: r.grid.rows,
          intra,
          signal,
        })
      })
    } else {
      None
    };
    if let Some(coded_data) = fi.coded_frame_data.as_mut() {
      coded_data.distortion_scales.fill(DistortionScale::default());
    }
  }

  /// Computes the block importances for the current output frame.
  #[profiling::function]
  fn compute_block_importances(&mut self) {
    // SEF don't need block importances.
    if self.frame_data[&self.output_frameno]
      .as_ref()
      .unwrap()
      .fi
      .is_show_existing_frame()
    {
      return;
    }

    // Get a list of output_framenos that we want to propagate through.
    let output_framenos = self
      .get_rdo_lookahead_frames()
      .map(|(&output_frameno, _)| output_frameno)
      .collect::<Vec<_>>();

    // The first one should be the current output frame.
    assert_eq!(output_framenos[0], self.output_frameno);

    // First, initialize them all with zeros.
    for output_frameno in output_framenos.iter() {
      let fi = &mut self
        .frame_data
        .get_mut(output_frameno)
        .unwrap()
        .as_mut()
        .unwrap()
        .fi;
      for x in
        fi.coded_frame_data.as_mut().unwrap().block_importances.iter_mut()
      {
        *x = 0.;
      }
    }

    // Now compute and propagate the block importances from the end. The
    // current output frame will get its block importances from the future
    // frames.
    let bsize = BlockSize::from_width_and_height(
      IMPORTANCE_BLOCK_SIZE,
      IMPORTANCE_BLOCK_SIZE,
    );

    for &output_frameno in output_framenos.iter().skip(1).rev() {
      // TODO: see comment above about key frames not having references.
      if self
        .frame_data
        .get(&output_frameno)
        .unwrap()
        .as_ref()
        .unwrap()
        .fi
        .frame_type
        == FrameType::KEY
      {
        continue;
      }

      // Remove fi from the map temporarily and put it back in in the end of
      // the iteration. This is required because we need to mutably borrow
      // referenced fis from the map, and that wouldn't be possible if this was
      // an active borrow.
      //
      // Performance note: Contrary to intuition,
      // removing the data and re-inserting it at the end
      // is more performant because it avoids a very expensive clone.
      let output_frame_data =
        self.frame_data.remove(&output_frameno).unwrap().unwrap();
      {
        let fi = &output_frame_data.fi;
        let fs = &output_frame_data.fs;

        // SAH: TPL reads the filtered picture of a filtered frame.
        let frame = &fs.input;

        // There can be at most 3 of these in the default structure, and one
        //  per reference type in deep groups.
        let mut unique_indices = ArrayVec::<_, INTER_REFS_PER_FRAME>::new();

        for (mv_index, &rec_index) in fi.ref_frames.iter().enumerate() {
          if !unique_indices.iter().any(|&(_, r)| r == rec_index) {
            unique_indices.push((mv_index, rec_index));
          }
        }

        let bit_depth = self.config.bit_depth;
        let frame_data = &mut self.frame_data;
        let len = unique_indices.len();

        let lookahead_me_stats =
          fs.frame_me_stats.read().expect("poisoned lock");

        // Compute and propagate the importance, split evenly between the
        // referenced frames.
        unique_indices.iter().for_each(|&(mv_index, rec_index)| {
          // Use rec_buffer here rather than lookahead_rec_buffer because
          // rec_buffer still contains the reference frames for the current frame
          // (it's only overwritten when the frame is encoded), while
          // lookahead_rec_buffer already contains reference frames for the next
          // frame (for the reference propagation to work correctly).
          let reference =
            fi.rec_buffer.frames[rec_index as usize].as_ref().unwrap();
          let reference_frame = &reference.frame;
          let reference_output_frameno = reference.output_frameno;
          let me_stats = &lookahead_me_stats[mv_index];

          // We should never use frame as its own reference.
          assert_ne!(reference_output_frameno, output_frameno);

          if let Some(reference_frame_block_importances) =
            frame_data.get_mut(&reference_output_frameno).map(|data| {
              &mut data
                .as_mut()
                .unwrap()
                .fi
                .coded_frame_data
                .as_mut()
                .unwrap()
                .block_importances
            })
          {
            Self::update_block_importances(
              fi,
              me_stats,
              frame,
              reference_frame,
              bit_depth,
              bsize,
              len,
              reference_frame_block_importances,
            );
          }
        });
      }
      self.frame_data.insert(output_frameno, Some(output_frame_data));
    }

    if !output_framenos.is_empty() {
      let fi = &mut self
        .frame_data
        .get_mut(&output_framenos[0])
        .unwrap()
        .as_mut()
        .unwrap()
        .fi;
      let coded_data = fi.coded_frame_data.as_mut().unwrap();
      let block_importances = coded_data.block_importances.iter();
      let lookahead_intra_costs = coded_data.lookahead_intra_costs.iter();
      let distortion_scales = coded_data.distortion_scales.iter_mut();
      for ((&propagate_cost, &intra_cost), distortion_scale) in
        block_importances.zip(lookahead_intra_costs).zip(distortion_scales)
      {
        *distortion_scale = crate::rdo::distortion_scale_for(
          propagate_cost as f64,
          intra_cost as f64,
        );
      }
      #[cfg(feature = "dump_lookahead_data")]
      {
        use byteorder::{NativeEndian, WriteBytesExt};

        let coded_data = fi.coded_frame_data.as_ref().unwrap();

        let mut buf = vec![];
        let data_location = Self::build_dump_properties();
        let file_name = format!("{:010}-imps", fi.input_frameno);
        buf.write_u64::<NativeEndian>(coded_data.h_in_imp_b as u64).unwrap();
        buf.write_u64::<NativeEndian>(coded_data.w_in_imp_b as u64).unwrap();
        buf.write_u64::<NativeEndian>(fi.get_frame_subtype() as u64).unwrap();
        for y in 0..coded_data.h_in_imp_b {
          for x in 0..coded_data.w_in_imp_b {
            buf
              .write_f32::<NativeEndian>(f64::from(
                coded_data.distortion_scales[y * coded_data.w_in_imp_b + x],
              ) as f32)
              .unwrap();
          }
        }
        ::std::fs::write(
          data_location.join(file_name).with_extension("bin"),
          buf,
        )
        .unwrap();
      }
    }
  }

  pub(crate) fn encode_packet(
    &mut self, cur_output_frameno: u64,
  ) -> Result<Packet<T>, EncoderStatus> {
    if self
      .frame_data
      .get(&cur_output_frameno)
      .unwrap()
      .as_ref()
      .unwrap()
      .fi
      .is_show_existing_frame()
    {
      if !self.rc_state.ready() {
        return Err(EncoderStatus::NotReady);
      }

      self.encode_show_existing_packet(cur_output_frameno)
    } else if let Some(Some(_)) = self.frame_q.get(
      &self
        .frame_data
        .get(&cur_output_frameno)
        .unwrap()
        .as_ref()
        .unwrap()
        .fi
        .input_frameno,
    ) {
      if !self.rc_state.ready() {
        return Err(EncoderStatus::NotReady);
      }

      self.encode_normal_packet(cur_output_frameno)
    } else {
      Err(EncoderStatus::NeedMoreData)
    }
  }

  #[profiling::function]
  pub fn encode_show_existing_packet(
    &mut self, cur_output_frameno: u64,
  ) -> Result<Packet<T>, EncoderStatus> {
    let frame_data =
      self.frame_data.get_mut(&cur_output_frameno).unwrap().as_mut().unwrap();
    let sef_data = encode_show_existing_frame(
      &frame_data.fi,
      &mut frame_data.fs,
      &self.inter_cfg,
    );
    let bits = (sef_data.len() * 8) as i64;
    self.packet_data.extend(sef_data);
    self.rc_state.update_state(
      bits,
      FRAME_SUBTYPE_SEF,
      frame_data.fi.show_frame,
      0,
      false,
      false,
    );
    let (rec, source) = if frame_data.fi.show_frame {
      (Some(frame_data.fs.rec.clone()), Some(frame_data.fs.input.clone()))
    } else {
      (None, None)
    };

    self.output_frameno += 1;

    let input_frameno = frame_data.fi.input_frameno;
    let frame_type = frame_data.fi.frame_type;
    let qp = frame_data.fi.base_q_idx;
    let enc_stats = frame_data.fs.enc_stats.clone();
    self.finalize_packet(rec, source, input_frameno, frame_type, qp, enc_stats)
  }

  #[profiling::function]
  pub fn encode_normal_packet(
    &mut self, cur_output_frameno: u64,
  ) -> Result<Packet<T>, EncoderStatus> {
    let mut frame_data =
      self.frame_data.remove(&cur_output_frameno).unwrap().unwrap();

    let mut log_isqrt_mean_scale = 0i64;

    let tpl_recon = self.config.tpl_recon;
    if tpl_recon {
      if let Some(coded_data) = frame_data.fi.coded_frame_data.as_mut() {
        // Variance boost replaces activity masking, which the reference does
        // not have.
        if self.config.tune == Tune::Psychovisual
          && !self.config.variance_boost
        {
          let frame =
            self.frame_q[&frame_data.fi.input_frameno].as_ref().unwrap();
          coded_data.activity_mask =
            ActivityMask::from_plane(&frame.planes[0]);
          coded_data.activity_mask.fill_scales(
            frame_data.fi.sequence.bit_depth,
            &mut coded_data.activity_scales,
          );
          let inv_mean =
            DistortionScale::inv_mean(&coded_data.activity_scales);
          for scale in coded_data.activity_scales.iter_mut() {
            *scale *= inv_mean;
          }
          coded_data
            .spatiotemporal_scores
            .clone_from(&coded_data.activity_scales);
        } else {
          coded_data.activity_mask = ActivityMask::default();
          coded_data.spatiotemporal_scores =
            vec![DistortionScale::default(); coded_data.activity_scales.len()]
              .into_boxed_slice();
        }
      }
    } else if let Some(coded_data) = frame_data.fi.coded_frame_data.as_mut() {
      // Variance boost replaces activity masking, which the reference does
      // not have.
      if self.config.tune == Tune::Psychovisual && !self.config.variance_boost
      {
        let frame =
          self.frame_q[&frame_data.fi.input_frameno].as_ref().unwrap();
        coded_data.activity_mask = ActivityMask::from_plane(&frame.planes[0]);
        coded_data.activity_mask.fill_scales(
          frame_data.fi.sequence.bit_depth,
          &mut coded_data.activity_scales,
        );
        log_isqrt_mean_scale = coded_data.compute_spatiotemporal_scores();
      } else {
        coded_data.activity_mask = ActivityMask::default();
        log_isqrt_mean_scale = coded_data.compute_temporal_scores();
      }
      #[cfg(feature = "dump_lookahead_data")]
      {
        use crate::encoder::Scales::*;
        let input_frameno = frame_data.fi.input_frameno;
        if self.config.tune == Tune::Psychovisual {
          coded_data.dump_scales(
            Self::build_dump_properties(),
            ActivityScales,
            input_frameno,
          );
          coded_data.dump_scales(
            Self::build_dump_properties(),
            SpatiotemporalScales,
            input_frameno,
          );
        }
        coded_data.dump_scales(
          Self::build_dump_properties(),
          DistortionScales,
          input_frameno,
        );
      }
    }

    let fti = frame_data.fi.get_frame_subtype();
    self.rc_state.pass2_begin_frame(fti);
    // Deep groups take the model's quantizer through deep_cq_qindex.
    let tpl_qps =
      if tpl_recon && self.deep.is_none() && self.rc_state.quantizer_mode() {
        Some(self.tpl_frame_qps(&frame_data.fi, cur_output_frameno, fti))
      } else {
        None
      };
    let mut qps = match tpl_qps {
      Some(qps) => qps,
      None => match self.deep_cq_qindex(&frame_data.fi, cur_output_frameno) {
        // The index is final: no activity scale moves it again.
        Some(qindex) => self.rc_state.select_qindex_qi(
          qindex,
          self.config.bit_depth,
          self.config.chroma_sampling,
        ),
        None => self.rc_state.select_qi(
          self,
          cur_output_frameno,
          fti,
          self.maybe_prev_log_base_q,
          log_isqrt_mean_scale,
        ),
      },
    };
    frame_data.fi.set_quantizers(&qps);
    if tpl_recon {
      self.tpl_apply_lambda(
        &mut frame_data,
        cur_output_frameno,
        qps.ac_qi[0] as usize,
      );
    }

    frame_data.fi.prepare_temporal_prediction();
    frame_data.fi.motion_stats = self.motion_stats.frame(&frame_data.fi);
    if self.rc_state.needs_trial_encode(fti) {
      let mut trial_fs = snapshot_frame_state(&frame_data.fs);
      let data =
        encode_frame(&mut frame_data.fi, &mut trial_fs, &self.inter_cfg);
      self.rc_state.update_state(
        (data.len() * 8) as i64,
        fti,
        frame_data.fi.show_frame,
        qps.log_target_q,
        true,
        false,
      );
      self.rc_state.pass2_trial(&qps, fti, (data.len() * 8) as i64);
      let adjusted = self.rc_state.select_qi(
        self,
        cur_output_frameno,
        fti,
        self.maybe_prev_log_base_q,
        log_isqrt_mean_scale,
      );
      frame_data.fi.set_quantizers(&adjusted);
      if tpl_recon {
        self.tpl_apply_lambda(
          &mut frame_data,
          cur_output_frameno,
          adjusted.ac_qi[0] as usize,
        );
      }
      if self.rc_state.is_second_pass() {
        // Charge the final encode at the quantizer used after the calibration trial.
        qps = adjusted;
      }
    }

    // A second-pass frame coded against a target may be coded again at a new
    //  quantizer, from the same state and references, until it lands within
    //  its size bounds; only the last attempt is kept.
    // SAH: recode_loop_decision_maker
    // libaom: encode_with_recode_loop
    let data = if qps.pass2_recode.is_some() {
      let initial_fs = snapshot_frame_state(&frame_data.fs);
      let mut recode = RecodeLoop::default();
      let mut data =
        encode_frame(&mut frame_data.fi, &mut frame_data.fs, &self.inter_cfg);
      while let Some(next) = self.rc_state.pass2_recode(
        &qps,
        fti,
        (data.len() * 8) as i64,
        &mut recode,
      ) {
        qps = next;
        frame_data.fi.set_quantizers(&qps);
        if tpl_recon {
          self.tpl_apply_lambda(
            &mut frame_data,
            cur_output_frameno,
            qps.ac_qi[0] as usize,
          );
        }
        frame_data.fs = snapshot_frame_state(&initial_fs);
        data = encode_frame(
          &mut frame_data.fi,
          &mut frame_data.fs,
          &self.inter_cfg,
        );
      }
      data
    } else {
      encode_frame(&mut frame_data.fi, &mut frame_data.fs, &self.inter_cfg)
    };
    if tpl_recon {
      self.tpl.coded.insert(
        cur_output_frameno,
        TplCoded {
          q: frame_data.fi.base_q_idx as usize,
          layer: frame_data.fi.pyramid_level as usize,
          input_frameno: frame_data.fi.input_frameno,
        },
      );
    }
    self.motion_stats.update(&frame_data.fi, &frame_data.fs.obmc_used);
    #[cfg(feature = "dump_lookahead_data")]
    {
      let input_frameno = frame_data.fi.input_frameno;
      let data_location = Self::build_dump_properties();
      frame_data.fs.segmentation.dump_threshold(data_location, input_frameno);
    }
    let enc_stats = frame_data.fs.enc_stats.clone();
    self.maybe_prev_log_base_q = Some(qps.log_base_q);
    // TODO: Add support for dropping frames.
    self.rc_state.update_state(
      (data.len() * 8) as i64,
      fti,
      frame_data.fi.show_frame,
      qps.log_target_q,
      false,
      false,
    );
    self.rc_state.pass2_postencode(
      &qps,
      fti,
      frame_data.fi.show_frame,
      (data.len() * 8) as i64,
    );
    self.packet_data.extend(data);

    let planes =
      if frame_data.fi.sequence.chroma_sampling == Cs400 { 1 } else { 3 };

    Arc::get_mut(&mut frame_data.fs.rec).unwrap().pad(
      frame_data.fi.width,
      frame_data.fi.height,
      planes,
    );

    let (rec, source) = if frame_data.fi.show_frame {
      (Some(frame_data.fs.rec.clone()), Some(frame_data.fs.input.clone()))
    } else {
      (None, None)
    };

    update_rec_buffer(cur_output_frameno, &mut frame_data.fi, &frame_data.fs);

    // Copy persistent fields into subsequent FrameInvariants.
    let rec_buffer = frame_data.fi.rec_buffer.clone();
    for subsequent_fi in self
      .frame_data
      .iter_mut()
      .skip_while(|(&output_frameno, _)| output_frameno <= cur_output_frameno)
      // Here we want the next valid non-show-existing-frame inter frame.
      //
      // Copying to show-existing-frame frames isn't actually required
      // for correct encoding, but it's needed for the reconstruction to
      // work correctly.
      .filter_map(|(_, frame_data)| frame_data.as_mut().map(|fd| &mut fd.fi))
      .take_while(|fi| fi.frame_type != FrameType::KEY)
    {
      subsequent_fi.rec_buffer = rec_buffer.clone();
      subsequent_fi.set_ref_frame_sign_bias();

      // Stop after the first non-show-existing-frame.
      if !subsequent_fi.is_show_existing_frame() {
        break;
      }
    }

    self.frame_data.insert(cur_output_frameno, Some(frame_data));
    let frame_data =
      self.frame_data.get(&cur_output_frameno).unwrap().as_ref().unwrap();
    let fi = &frame_data.fi;

    self.output_frameno += 1;

    if fi.show_frame {
      let input_frameno = fi.input_frameno;
      let frame_type = fi.frame_type;
      let qp = fi.base_q_idx;
      self.finalize_packet(
        rec,
        source,
        input_frameno,
        frame_type,
        qp,
        enc_stats,
      )
    } else {
      Err(EncoderStatus::Encoded)
    }
  }

  #[profiling::function]
  pub fn receive_packet(&mut self) -> Result<Packet<T>, EncoderStatus> {
    if self.done_processing() {
      return Err(EncoderStatus::LimitReached);
    }

    if self.needs_more_fi_lookahead() {
      return Err(EncoderStatus::NeedMoreData);
    }

    // Find the next output_frameno corresponding to a non-skipped frame.
    self.output_frameno = self
      .frame_data
      .iter()
      .skip_while(|(&output_frameno, _)| output_frameno < self.output_frameno)
      .find(|(_, data)| data.is_some())
      .map(|(&output_frameno, _)| output_frameno)
      .ok_or(EncoderStatus::NeedMoreData)?; // TODO: doesn't play well with the below check?

    let input_frameno =
      self.frame_data[&self.output_frameno].as_ref().unwrap().fi.input_frameno;
    if !self.needs_more_frames(input_frameno) {
      return Err(EncoderStatus::LimitReached);
    }

    if self.config.tpl_recon {
      self.run_tpl();
    } else if self.config.temporal_rdo() {
      // Compute the block importances for the current output frame.
      self.compute_block_importances();
    }

    let cur_output_frameno = self.output_frameno;

    let mut ret = self.encode_packet(cur_output_frameno);

    if let Ok(ref mut pkt) = ret {
      self.garbage_collect(pkt.input_frameno);
      pkt.opaque = self.opaque_q.remove(&pkt.input_frameno);
    }

    ret
  }

  fn finalize_packet(
    &mut self, rec: Option<Arc<Frame<T>>>, source: Option<Arc<Frame<T>>>,
    input_frameno: u64, frame_type: FrameType, qp: u8,
    enc_stats: EncoderStats,
  ) -> Result<Packet<T>, EncoderStatus> {
    let data = self.packet_data.clone();
    self.packet_data.clear();
    if write_temporal_delimiter(&mut self.packet_data).is_err() {
      return Err(EncoderStatus::Failure);
    }

    // Quality is always reported against the source, not its denoised copy.
    let source = match self.grain_originals.get(&input_frameno) {
      Some(original) if source.is_some() => Some(original.clone()),
      _ => source,
    };

    self.frames_processed += 1;
    Ok(Packet {
      data,
      rec,
      source,
      input_frameno,
      frame_type,
      qp,
      enc_stats,
      opaque: None,
    })
  }

  #[profiling::function]
  fn garbage_collect(&mut self, cur_input_frameno: u64) {
    if cur_input_frameno == 0 {
      return;
    }
    let frame_q_start = self.frame_q.keys().next().cloned().unwrap_or(0);
    for i in frame_q_start..cur_input_frameno {
      self.frame_q.remove(&i);
      if self.config.film_grain > 0 {
        self.source_grain.remove(&i);
        self.grain_originals.remove(&i);
      }
    }

    if self.output_frameno < 2 {
      return;
    }
    let fi_start = self.frame_data.keys().next().cloned().unwrap_or(0);
    for i in fi_start..(self.output_frameno - 1) {
      self.frame_data.remove(&i);
      self.gop_output_frameno_start.remove(&i);
      self.gop_input_frameno_start.remove(&i);
    }
  }

  /// Counts the number of output frames of each subtype in the next
  ///  `reservoir_frame_delay` temporal units (needed for rate control).
  /// Returns the number of output frames (excluding SEF frames) and output TUs
  ///  until the last keyframe in the next `reservoir_frame_delay` temporal units,
  ///  or the end of the interval, whichever comes first.
  /// The former is needed because it indicates the number of rate estimates we
  ///  will make.
  /// The latter is needed because it indicates the number of times new bitrate
  ///  is added to the buffer.
  pub(crate) fn guess_frame_subtypes(
    &self, nframes: &mut [i32; FRAME_NSUBTYPES + 1],
    reservoir_frame_delay: i32,
  ) -> (i32, i32) {
    if self.inter_cfg.deep {
      return self.guess_deep_frame_subtypes(nframes, reservoir_frame_delay);
    }

    for fti in 0..=FRAME_NSUBTYPES {
      nframes[fti] = 0;
    }

    // Two-pass calls this function before receive_packet(), and in particular
    // before the very first send_frame(), when the following maps are empty.
    // In this case, return 0 as the default value.
    let mut prev_keyframe_input_frameno = *self
      .gop_input_frameno_start
      .get(&self.output_frameno)
      .unwrap_or_else(|| {
        assert!(self.output_frameno == 0);
        &0
      });
    let mut prev_keyframe_output_frameno = *self
      .gop_output_frameno_start
      .get(&self.output_frameno)
      .unwrap_or_else(|| {
        assert!(self.output_frameno == 0);
        &0
      });

    let mut prev_keyframe_ntus = 0;
    // Does not include SEF frames.
    let mut prev_keyframe_nframes = 0;
    let mut acc: [i32; FRAME_NSUBTYPES + 1] = [0; FRAME_NSUBTYPES + 1];
    // Updates the frame counts with the accumulated values when we hit a
    //  keyframe.
    fn collect_counts(
      nframes: &mut [i32; FRAME_NSUBTYPES + 1],
      acc: &mut [i32; FRAME_NSUBTYPES + 1],
    ) {
      for fti in 0..=FRAME_NSUBTYPES {
        nframes[fti] += acc[fti];
        acc[fti] = 0;
      }
      acc[FRAME_SUBTYPE_I] += 1;
    }
    let mut output_frameno = self.output_frameno;
    let mut ntus = 0;
    // Does not include SEF frames.
    let mut nframes_total = 0;
    while ntus < reservoir_frame_delay {
      let output_frameno_in_gop =
        output_frameno - prev_keyframe_output_frameno;
      let is_kf =
        if let Some(Some(frame_data)) = self.frame_data.get(&output_frameno) {
          if frame_data.fi.frame_type == FrameType::KEY {
            prev_keyframe_input_frameno = frame_data.fi.input_frameno;
            // We do not currently use forward keyframes, so they should always
            //  end the current TU (thus we always increment ntus below).
            debug_assert!(frame_data.fi.show_frame);
            true
          } else {
            false
          }
        } else {
          // It is possible to be invoked for the first time from twopass_out()
          //  before receive_packet() is called, in which case frame_invariants
          //  will not be populated.
          // Force the first frame in each GOP to be a keyframe in that case.
          output_frameno_in_gop == 0
        };
      if is_kf {
        collect_counts(nframes, &mut acc);
        prev_keyframe_output_frameno = output_frameno;
        prev_keyframe_ntus = ntus;
        prev_keyframe_nframes = nframes_total;
        output_frameno += 1;
        ntus += 1;
        nframes_total += 1;
        continue;
      }
      let idx_in_group_output =
        self.inter_cfg.get_idx_in_group_output(output_frameno_in_gop);
      let input_frameno = prev_keyframe_input_frameno
        + self
          .inter_cfg
          .get_order_hint(output_frameno_in_gop, idx_in_group_output)
          as u64;
      // For rate control purposes, ignore any limit on frame count that has
      //  been set.
      // We pretend that we will keep encoding frames forever to prevent the
      //  control loop from driving us into the rails as we come up against a
      //  hard stop (with no more chance to correct outstanding errors).
      let next_keyframe_input_frameno =
        self.next_keyframe_input_frameno(prev_keyframe_input_frameno, true);
      // If we are re-ordering, we may skip some output frames in the final
      //  re-order group of the GOP.
      if input_frameno >= next_keyframe_input_frameno {
        // If we have encoded enough whole groups to reach the next keyframe,
        //  then start the next keyframe gop.
        if 1
          + (output_frameno - prev_keyframe_output_frameno)
            / self.inter_cfg.group_output_len
            * self.inter_cfg.group_input_len
          >= next_keyframe_input_frameno - prev_keyframe_input_frameno
        {
          collect_counts(nframes, &mut acc);
          prev_keyframe_input_frameno = input_frameno;
          prev_keyframe_output_frameno = output_frameno;
          prev_keyframe_ntus = ntus;
          prev_keyframe_nframes = nframes_total;
          // We do not currently use forward keyframes, so they should always
          //  end the current TU.
          output_frameno += 1;
          ntus += 1;
        }
        output_frameno += 1;
        continue;
      }
      if self.inter_cfg.get_show_existing_frame(idx_in_group_output) {
        acc[FRAME_SUBTYPE_SEF] += 1;
      } else {
        // TODO: Implement golden P-frames.
        let fti = FRAME_SUBTYPE_P
          + (self.inter_cfg.get_level(idx_in_group_output) as usize);
        acc[fti] += 1;
        nframes_total += 1;
      }
      if self.inter_cfg.get_show_frame(idx_in_group_output) {
        ntus += 1;
      }
      output_frameno += 1;
    }
    if prev_keyframe_output_frameno <= self.output_frameno {
      // If there were no keyframes at all, or only the first frame was a
      //  keyframe, the accumulators never flushed and still contain counts for
      //  the entire buffer.
      // In both cases, we return these counts.
      collect_counts(nframes, &mut acc);
      (nframes_total, ntus)
    } else {
      // Otherwise, we discard what remains in the accumulators as they contain
      //  the counts from and past the last keyframe.
      (prev_keyframe_nframes, prev_keyframe_ntus)
    }
  }

  /// [`guess_frame_subtypes`] for deep groups.
  /// Counts the frames already planned, then assumes groups of the latest
  ///  planned length until the next keyframes, ignoring any frame limit.
  ///
  /// [`guess_frame_subtypes`]: Self::guess_frame_subtypes
  fn guess_deep_frame_subtypes(
    &self, nframes: &mut [i32; FRAME_NSUBTYPES + 1],
    reservoir_frame_delay: i32,
  ) -> (i32, i32) {
    /// Accumulates counts with the same keyframe handling as
    ///  `guess_frame_subtypes`.
    struct Counter<'a> {
      nframes: &'a mut [i32; FRAME_NSUBTYPES + 1],
      acc: [i32; FRAME_NSUBTYPES + 1],
      limit: i32,
      ntus: i32,
      // Does not include SEF frames.
      nframes_total: i32,
      prev_keyframe_ntus: i32,
      prev_keyframe_nframes: i32,
      // Whether a keyframe after the current output frame was counted.
      later_keyframe: bool,
      first: bool,
    }
    impl Counter<'_> {
      fn full(&self) -> bool {
        self.ntus >= self.limit
      }
      fn collect(&mut self) {
        for fti in 0..=FRAME_NSUBTYPES {
          self.nframes[fti] += self.acc[fti];
          self.acc[fti] = 0;
        }
        self.acc[FRAME_SUBTYPE_I] += 1;
      }
      fn keyframe(&mut self) {
        self.collect();
        self.later_keyframe |= !self.first;
        self.first = false;
        self.prev_keyframe_ntus = self.ntus;
        self.prev_keyframe_nframes = self.nframes_total;
        self.ntus += 1;
        self.nframes_total += 1;
      }
      fn frame(&mut self, level: u64, show_existing_frame: bool, show: bool) {
        self.first = false;
        if show_existing_frame {
          self.acc[FRAME_SUBTYPE_SEF] += 1;
        } else {
          self.acc[FRAME_SUBTYPE_P + level as usize] += 1;
          self.nframes_total += 1;
        }
        if show {
          self.ntus += 1;
        }
      }
    }

    nframes.fill(0);
    let mut c = Counter {
      nframes,
      acc: [0; FRAME_NSUBTYPES + 1],
      limit: reservoir_frame_delay,
      ntus: 0,
      nframes_total: 0,
      prev_keyframe_ntus: 0,
      prev_keyframe_nframes: 0,
      later_keyframe: false,
      first: true,
    };
    let deep_state = self.deep.as_ref().unwrap();

    // Frames with FrameInvariants.
    for fd in self
      .frame_data
      .range(self.output_frameno..)
      .filter_map(|(_, fd)| fd.as_ref())
    {
      if c.full() {
        break;
      }
      let fi = &fd.fi;
      if fi.frame_type == FrameType::KEY {
        c.keyframe();
      } else {
        c.frame(fi.rc_level, fi.is_show_existing_frame(), fi.show_frame);
      }
    }
    // Frames planned without FrameInvariants yet.
    for frame in deep_state.pending.iter() {
      if c.full() {
        break;
      }
      c.frame(frame.rc_level, frame.show_existing_frame, frame.show_frame);
    }
    // Groups not planned yet.
    let (mut base, mut gop_start) = (deep_state.base, deep_state.gop_start);
    if !deep_state.started && !c.full() {
      c.keyframe();
      (base, gop_start) = (0, 0);
    }
    while !c.full() {
      let next_keyframe = self.next_keyframe_input_frameno(gop_start, true);
      debug_assert!(next_keyframe > base);
      if next_keyframe <= base + 1 {
        c.keyframe();
        (base, gop_start) = (next_keyframe, next_keyframe);
        continue;
      }
      // Full windows are assumed to repeat the latest group length; fewer
      //  frames before a keyframe take the powers of two they add up to.
      let remaining = next_keyframe - 1 - base;
      let len = if remaining >= deep::MAX_GROUP_LEN {
        deep_state.last_group_len
      } else {
        1 << (u64::BITS - 1 - remaining.leading_zeros())
      };
      for gf in deep::plan_group(len) {
        if c.full() {
          break;
        }
        c.frame(gf.rc_level, gf.show_existing_frame, gf.show_frame);
      }
      base += len;
    }

    if !c.later_keyframe {
      // If there were no keyframes at all, or only the first frame was a
      //  keyframe, the accumulators never flushed and still contain counts for
      //  the entire buffer.
      c.collect();
      // collect() starts counting a new keyframe group; nothing follows.
      (c.nframes_total, c.ntus)
    } else {
      // Otherwise, we discard what remains in the accumulators as they contain
      //  the counts from and past the last keyframe.
      (c.prev_keyframe_nframes, c.prev_keyframe_ntus)
    }
  }
}
