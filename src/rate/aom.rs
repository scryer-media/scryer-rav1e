// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

// The two-pass VBR rate control of libaom, driven by the first-pass record
//  of a version 3 stats file. rav1e decides key frames and group structure;
//  each frame is mapped onto the libaom group entry it plays.

use super::*;

// libaom: FRAME_UPDATE_TYPE
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Update {
  Kf,
  Arf,
  Gf,
  IntnlArf,
  Lf,
  Overlay,
  IntnlOverlay,
}

// libaom: RATE_FACTOR_LEVEL
const INTER_NORMAL: usize = 0;
const GF_ARF_LOW: usize = 1;
const GF_ARF_STD: usize = 2;
const KF_STD: usize = 3;

impl Update {
  // libaom: get_rate_factor_level
  fn rf_level(self) -> usize {
    match self {
      Update::Kf => KF_STD,
      Update::Arf | Update::Gf => GF_ARF_STD,
      Update::IntnlArf => GF_ARF_LOW,
      _ => INTER_NORMAL,
    }
  }
  // libaom: frame_is_kf_gf_arf
  fn kf_gf_arf(self) -> bool {
    matches!(self, Update::Kf | Update::Gf | Update::Arf)
  }
  // libaom: RefreshFrameInfo::golden_frame
  fn golden(self) -> bool {
    matches!(self, Update::Kf | Update::Gf | Update::Overlay)
  }
  // libaom: RefreshFrameInfo::alt_ref_frame
  fn alt_ref(self) -> bool {
    matches!(self, Update::Kf | Update::Arf)
  }
  // libaom: RATE_CONTROL::is_src_frame_alt_ref
  fn src_alt_ref(self) -> bool {
    matches!(self, Update::Overlay | Update::IntnlOverlay)
  }
  fn is_arf(self) -> bool {
    matches!(self, Update::Arf | Update::IntnlArf)
  }
}

// libaom: BPER_MB_NORMBITS
const BPER_MB_NORMBITS: u32 = 9;
// libaom: STATIC_KF_GROUP_THRESH
const STATIC_KF_GROUP_THRESH: i32 = 99;
// libaom: STATIC_MOTION_THRESH
const STATIC_MOTION_THRESH: i32 = 95;
// libaom: kf_low, kf_high
const KF_LOW: i32 = 553;
const KF_HIGH: i32 = 8000;
// libaom: gf_low_1, gf_high_1, gf_low_2, gf_high_2
const GF_LOW_1: i32 = 562;
const GF_HIGH_1: i32 = 2875;
const GF_LOW_2: i32 = 100;
const GF_HIGH_2: i32 = 4994;
// libaom: gfboost_thresh
const GFBOOST_THRESH: [i32; 3] = [4000, 4000, 3000];
// libaom: arf_layer_deltas
const ARF_LAYER_DELTAS: [f64; MAX_ARF_LAYERS + 1] =
  [2.50, 2.00, 1.75, 1.50, 1.25, 1.15, 1.0];
// libaom: MAX_GF_BOOST
const MAX_GF_BOOST: i32 = 5400;
// libaom: LAST_ALR_BOOST_FACTOR
const LAST_ALR_BOOST_FACTOR: f32 = 0.2;
// libaom: REDUCE_GF_LENGTH_BY
const REDUCE_GF_LENGTH_BY: i32 = 1;
// libaom: ERR_DIVISOR
const ERR_DIVISOR: f64 = 96.0;
// libaom: q_pow_term
const Q_POW_TERM: [f64; 9] =
  [0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.95, 0.95];
// libaom: MIN_ACTIVE_AREA, MAX_ACTIVE_AREA, ACT_AREA_CORRECTION
const MIN_ACTIVE_AREA: f64 = 0.5;
const MAX_ACTIVE_AREA: f64 = 1.0;
const ACT_AREA_CORRECTION: f64 = 0.5;
// libaom: INTRA_PART, DEFAULT_DECAY_LIMIT, LOW_SR_DIFF_TRHESH,
//  NCOUNT_FRAME_II_THRESH, LOW_CODED_ERR_PER_MB, DEFAULT_ZM_FACTOR
const INTRA_PART: f64 = 0.005;
const DEFAULT_DECAY_LIMIT: f64 = 0.75;
const LOW_SR_DIFF_TRHESH: f64 = 0.01;
const NCOUNT_FRAME_II_THRESH: f64 = 5.0;
const LOW_CODED_ERR_PER_MB: f64 = 0.01;
const DEFAULT_ZM_FACTOR: f64 = 0.5;
// libaom: av1_rc_init sets baseline_gf_interval to the middle of the default
//  group interval range, 18 for a lag of 35.
const DEFAULT_BASELINE_GF_INTERVAL: i32 = 18;
// libaom: rc_cfg under_shoot_pct and over_shoot_pct defaults
const RATE_ERR_TOL: i32 = 25;
// libaom: MAX_MB_RATE, MAXRATE_1080P are in rate.rs

// libaom: av1_find_qindex
fn find_qindex(
  desired_q: f64, bit_depth: usize, best: i32, worst: i32,
) -> i32 {
  let mut low = best;
  let mut high = worst;
  while low < high {
    let mid = (low + high) >> 1;
    if convert_qindex_to_q(mid, bit_depth) < desired_q {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  low
}

// libaom: get_minq_index
fn get_minq_index(
  maxq: f64, x3: f64, x2: f64, x1: f64, bit_depth: usize,
) -> i32 {
  let minqtarget = (((x3 * maxq + x2) * maxq + x1) * maxq).min(maxq);
  if minqtarget <= 2.0 {
    return 0;
  }
  find_qindex(minqtarget, bit_depth, 0, 255)
}

// libaom: init_minq_luts, the good-quality tables for one resolution class
struct MinqLuts {
  kf_low: [i32; 256],
  kf_high: [i32; 256],
  arfgf_low: [i32; 256],
  arfgf_high: [i32; 256],
  inter: [i32; 256],
}

impl MinqLuts {
  fn new(bit_depth: usize, large: bool) -> MinqLuts {
    // libaom: x1
    let x1 = if large {
      [0.1917, 0.3760, 0.34570, 0.6916, 1.14820]
    } else {
      [0.1771, 0.379, 0.3279, 0.6634, 1.385]
    };
    let mut l = MinqLuts {
      kf_low: [0; 256],
      kf_high: [0; 256],
      arfgf_low: [0; 256],
      arfgf_high: [0; 256],
      inter: [0; 256],
    };
    for i in 0..256 {
      let maxq = convert_qindex_to_q(i as i32, bit_depth);
      l.kf_low[i] = get_minq_index(maxq, 0.000001, -0.0004, x1[0], bit_depth);
      l.kf_high[i] =
        get_minq_index(maxq, 0.0000021, -0.00125, x1[1], bit_depth);
      l.arfgf_low[i] =
        get_minq_index(maxq, 0.0000015, -0.0009, x1[2], bit_depth);
      l.arfgf_high[i] =
        get_minq_index(maxq, 0.0000021, -0.00125, x1[3], bit_depth);
      l.inter[i] =
        get_minq_index(maxq, 0.00000271, -0.00113, x1[4], bit_depth);
    }
    l
  }
}

// libaom: get_active_quality
fn get_active_quality(
  q: i32, gfu_boost: i32, low: i32, high: i32, low_motion_minq: &[i32; 256],
  high_motion_minq: &[i32; 256],
) -> i32 {
  let q = q.clamp(0, 255) as usize;
  if gfu_boost > high {
    low_motion_minq[q]
  } else if gfu_boost < low {
    high_motion_minq[q]
  } else {
    let gap = high - low;
    let offset = high - gfu_boost;
    let qdiff = high_motion_minq[q] - low_motion_minq[q];
    let adjustment = (offset * qdiff + (gap >> 1)) / gap;
    low_motion_minq[q] + adjustment
  }
}

// libaom: qbpm_enumerator
fn qbpm_enumerator(rate_err_tol: i32, use_smaller_enumerator: bool) -> i32 {
  (if use_smaller_enumerator { 1_050_000 } else { 1_125_750 })
    + (300_000 * (rate_err_tol - 25).clamp(0, 75)) / 75
}

// libaom: calc_correction_factor
fn calc_correction_factor(
  err_per_mb: f64, q: i32, inactive_zone: f64,
  lower_qindex_on_static_frame: bool,
) -> f64 {
  let mut error_term = err_per_mb / ERR_DIVISOR;
  if lower_qindex_on_static_frame {
    error_term *= 1.0 - inactive_zone.min(0.6);
  }
  let index = (q >> 5) as usize;
  let power_term = Q_POW_TERM[index]
    + ((Q_POW_TERM[index + 1] - Q_POW_TERM[index]) * f64::from(q % 32)) / 32.0;
  error_term.powf(power_term).clamp(0.05, 5.0)
}

// libaom: get_sr_decay_rate
fn get_sr_decay_rate(frame: &FirstPassStats) -> f64 {
  let sr_diff = frame.sr_coded_error - frame.coded_error;
  let mut sr_decay = 1.0;
  let mut modified_pct_inter = frame.pcnt_inter;
  if frame.coded_error > LOW_CODED_ERR_PER_MB
    && frame.intra_error / double_divide_check(frame.coded_error)
      < NCOUNT_FRAME_II_THRESH
  {
    modified_pct_inter = frame.pcnt_inter - frame.pcnt_neutral;
  }
  let modified_pcnt_intra = 100.0 * (1.0 - modified_pct_inter);
  if sr_diff > LOW_SR_DIFF_TRHESH {
    let sr_diff_part = (sr_diff * 0.25) / frame.intra_error;
    sr_decay = 1.0 - sr_diff_part - INTRA_PART * modified_pcnt_intra;
  }
  sr_decay.max(DEFAULT_DECAY_LIMIT)
}

// libaom: get_zero_motion_factor
fn get_zero_motion_factor(frame: &FirstPassStats) -> f64 {
  let zero_motion_pct = frame.pcnt_inter - frame.pcnt_motion;
  get_sr_decay_rate(frame).min(zero_motion_pct)
}

// libaom: get_prediction_decay_rate
fn get_prediction_decay_rate(frame: &FirstPassStats) -> f64 {
  let sr_decay_rate = get_sr_decay_rate(frame);
  let zero_motion_factor = (DEFAULT_ZM_FACTOR
    * (frame.pcnt_inter - frame.pcnt_motion))
    .clamp(0.0, 1.0);
  zero_motion_factor
    .max(sr_decay_rate + (1.0 - sr_decay_rate) * zero_motion_factor)
}

// One group of rav1e's structure: the records from a key frame or P frame
//  up to the next one, in coding order.
#[derive(Clone, Debug)]
struct Group {
  // libaom: GF_GROUP::update_type and layer_depth, one per record
  entries: Vec<(Update, i32)>,
  // libaom: gf_intervals[], the shown frames of the group
  interval: i32,
  // libaom: use_alt_ref
  use_arf: bool,
  // libaom: GF_GROUP::max_layer_depth
  max_layer_depth: i32,
  // For a group that starts with a key frame: the shown frames to the next
  //  key frame, and the intervals of the groups up to it.
  kf: Option<(i32, Vec<i32>)>,
}

/// The pick of libaom for the frame being coded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AomPick {
  pub q: i32,
  pub bottom: i32,
  pub top: i32,
  pub active_worst: i32,
  pub base: i64,
  pub target: i64,
  pub fast_extra: i64,
}

#[derive(Clone, Copy, Debug)]
struct Cur {
  update: Update,
  depth: i32,
  pick: AomPick,
  do_update_fast: bool,
  show: bool,
}

pub(crate) struct AomPass2 {
  // The first-pass record in display order.
  stats: Vec<FirstPassStats>,
  // libaom: total_stats
  tot: FirstPassStats,
  count: f64,
  modified_error_min: f64,
  modified_error_max: f64,
  groups: Vec<Group>,
  // The group and the index in it of each record.
  rec_group: Vec<usize>,
  rec_index: Vec<usize>,
  bit_depth: usize,
  frame_width: i32,
  frame_height: i32,
  mbs: i32,
  mb_rows: i32,
  res_idx: usize,
  luts: MinqLuts,
  best_quality: i32,
  worst_quality: i32,
  avg_frame_bandwidth: i64,
  max_frame_bandwidth: i64,
  key_freq_max: i32,
  max_gf_interval: i32,
  recode_tolerance: i64,

  // libaom: TWO_PASS_FRAME::stats_in, an index into stats
  stats_in: usize,
  // libaom: FIRSTPASS_INFO::cur_index
  cur_index: usize,
  // libaom: CurrentFrame::frame_number
  frame_number: i32,
  frames_to_key: i32,
  frames_since_key: i32,
  next_key_frame_forced: bool,
  this_key_frame_forced: bool,
  gf_frame_index: usize,
  // The group in use and its allocation.
  gf_group: Option<usize>,
  gf_size: usize,
  bit_allocation: Vec<i64>,
  kf_bits: i64,
  kf_intervals: Vec<i32>,
  kf_group_bits: i64,
  kf_group_error_left: f64,
  modified_error_left: f64,
  bits_left: i64,
  kf_boost: i32,
  kf_zeromotion_pct: i32,
  last_kfgroup_zeromotion_pct: i32,
  gfu_boost: i32,
  gfu_boost_average: i32,
  arf_boost_factor: f64,
  baseline_gf_interval: i32,
  constrained_gf_group: bool,
  active_worst_quality: i32,
  rate_correction_factors: [f64; 4],
  last_q: [i32; 2],
  avg_frame_qindex: [i32; 2],
  last_boosted_qindex: i32,
  last_kf_qindex: i32,
  active_best_quality: [i32; MAX_ARF_LAYERS + 1],
  rolling_target_bits: i64,
  rolling_actual_bits: i64,
  total_actual_bits: i64,
  vbr_bits_off_target: i64,
  vbr_bits_off_target_fast: i64,
  rate_error_estimate: i32,
  bpm_factor: f64,
  extend_minq: i32,
  extend_maxq: i32,
  rolling_arf_group_target_bits: i64,
  rolling_arf_group_actual_bits: i64,
  // libaom: CommonQuantParams::base_qindex of the last coded frame
  last_coded_q: i32,
  cur: Option<Cur>,
}

const KEY: usize = 0;
const INTER: usize = 1;

impl AomPass2 {
  /// Builds the state from the whole first-pass record, or returns None if
  ///  a frame lacks its first-pass statistics.
  pub(crate) fn new(
    record: &[RCFrameMetrics], frame_width: i32, frame_height: i32,
    bit_depth: usize, avg_frame_bandwidth: i64, key_freq_max: i32,
    best_quality: i32, worst_quality: i32,
  ) -> Option<AomPass2> {
    if record.is_empty() || record[0].fti != FRAME_SUBTYPE_I {
      return None;
    }
    let disp = display_order(record);
    let ntus = record.iter().filter(|m| m.show_frame).count();
    let mut by_disp: Vec<Option<FirstPassStats>> = vec![None; ntus];
    for (pos, m) in record.iter().enumerate() {
      if m.fti == FRAME_SUBTYPE_SEF {
        continue;
      }
      let slot = by_disp.get_mut(disp[pos])?;
      if slot.is_some() {
        return None;
      }
      *slot = Some(m.fp?);
    }
    let stats: Vec<FirstPassStats> =
      by_disp.into_iter().collect::<Option<Vec<_>>>()?;

    // The libaom group entry each record plays.
    let mut entries = Vec::with_capacity(record.len());
    let mut hidden: Vec<(usize, i32)> = Vec::new();
    for m in record {
      let e = match m.fti {
        FRAME_SUBTYPE_I => (Update::Kf, 0),
        FRAME_SUBTYPE_P if m.show_frame => (Update::Gf, 0),
        FRAME_SUBTYPE_P => {
          hidden.push((FRAME_SUBTYPE_P, 1));
          (Update::Arf, 1)
        }
        FRAME_SUBTYPE_SEF => match hidden.pop() {
          Some((FRAME_SUBTYPE_P, _)) => {
            (Update::Overlay, MAX_ARF_LAYERS as i32)
          }
          Some((_, depth)) => (Update::IntnlOverlay, depth),
          None => (Update::IntnlOverlay, MAX_ARF_LAYERS as i32),
        },
        _ if m.show_frame => (Update::Lf, MAX_ARF_LAYERS as i32),
        fti => {
          let depth = (fti as i32).min(MAX_ARF_LAYERS as i32 - 1);
          hidden.push((fti, depth));
          (Update::IntnlArf, depth)
        }
      };
      entries.push(e);
    }

    // rav1e's groups.
    let mut groups: Vec<Group> = Vec::new();
    let mut rec_group = vec![0; record.len()];
    let mut rec_index = vec![0; record.len()];
    for (pos, m) in record.iter().enumerate() {
      let joins_key_group = m.fti == FRAME_SUBTYPE_P
        && !m.show_frame
        && pos > 0
        && record[pos - 1].fti == FRAME_SUBTYPE_I;
      if (m.fti <= FRAME_SUBTYPE_P && !joins_key_group) || groups.is_empty() {
        groups.push(Group {
          entries: Vec::new(),
          interval: 0,
          use_arf: false,
          max_layer_depth: 0,
          kf: None,
        });
      }
      let g = groups.len() - 1;
      let grp = &mut groups[g];
      rec_group[pos] = g;
      rec_index[pos] = grp.entries.len();
      grp.entries.push(entries[pos]);
      if m.show_frame {
        grp.interval += 1;
      }
    }
    for grp in &mut groups {
      grp.use_arf = grp.entries.iter().any(|e| e.0 == Update::Arf);
      let max_arf_depth = grp
        .entries
        .iter()
        .filter(|e| e.0.is_arf())
        .map(|e| e.1)
        .max()
        .unwrap_or(0);
      grp.max_layer_depth = (max_arf_depth + 1).max(2);
    }
    let ngroups = groups.len();
    for g in 0..ngroups {
      if groups[g].entries[0].0 != Update::Kf {
        continue;
      }
      let mut intervals = Vec::new();
      let mut h = g;
      while h < ngroups && (h == g || groups[h].entries[0].0 != Update::Kf) {
        intervals.push(groups[h].interval);
        h += 1;
      }
      let ftk = intervals.iter().sum();
      groups[g].kf = Some((ftk, intervals));
    }
    let max_gf_interval =
      groups.iter().map(|g| g.interval).max().unwrap_or(1).max(1);

    // libaom: av1_set_mb_mi
    let mi_cols = ((frame_width + 7) & !7) >> 2;
    let mi_rows = ((frame_height + 7) & !7) >> 2;
    let mb_cols = (mi_cols + 2) >> 2;
    let mb_rows = (mi_rows + 2) >> 2;
    let mbs = mb_rows * mb_cols;
    let min_dim = frame_width.min(frame_height);
    let res_idx = usize::from(min_dim >= 480) + usize::from(min_dim >= 608);

    // libaom: av1_init_second_pass
    let mut tot = FirstPassStats::default();
    for f in &stats {
      tot.weight += f.weight;
      tot.intra_error += f.intra_error;
      tot.coded_error += f.coded_error;
      tot.intra_skip_pct += f.intra_skip_pct;
      tot.inactive_zone_rows += f.inactive_zone_rows;
    }
    let count = stats.len() as f64;
    let avg_error = tot.coded_error / double_divide_check(count);
    // libaom: rc_init, max_frame_bandwidth
    let max_frame_bandwidth = (i64::from(mbs) * MAX_MB_RATE)
      .max(MAXRATE_1080P)
      .max(avg_frame_bandwidth.saturating_mul(VBR_MAX_SECTION_PCT) / 100);
    let mut s = AomPass2 {
      stats,
      tot,
      count,
      modified_error_min: avg_error * VBR_MIN_SECTION_PCT / 100.0,
      modified_error_max: avg_error * VBR_MAX_SECTION_PCT as f64 / 100.0,
      groups,
      rec_group,
      rec_index,
      bit_depth,
      frame_width,
      frame_height,
      mbs: mbs.max(1),
      mb_rows: mb_rows.max(1),
      res_idx,
      luts: MinqLuts::new(bit_depth, res_idx > 1),
      best_quality,
      worst_quality,
      avg_frame_bandwidth,
      max_frame_bandwidth,
      key_freq_max,
      max_gf_interval,
      // libaom: speed features, recode_tolerance at good-quality speed 2
      recode_tolerance: if min_dim < 720 { 50 } else { 25 },
      stats_in: 0,
      cur_index: 0,
      frame_number: 0,
      frames_to_key: 0,
      frames_since_key: 0,
      next_key_frame_forced: false,
      this_key_frame_forced: false,
      gf_frame_index: 0,
      gf_group: None,
      gf_size: 0,
      bit_allocation: Vec::new(),
      kf_bits: 0,
      kf_intervals: Vec::new(),
      kf_group_bits: 0,
      kf_group_error_left: 0.0,
      modified_error_left: 0.0,
      bits_left: avg_frame_bandwidth.saturating_mul(count as i64),
      kf_boost: 0,
      kf_zeromotion_pct: 100,
      last_kfgroup_zeromotion_pct: 100,
      gfu_boost: 0,
      gfu_boost_average: 0,
      arf_boost_factor: 1.0,
      baseline_gf_interval: DEFAULT_BASELINE_GF_INTERVAL,
      constrained_gf_group: false,
      active_worst_quality: worst_quality,
      rate_correction_factors: [0.7, 0.7, 0.7, 1.0],
      last_q: [best_quality, worst_quality],
      avg_frame_qindex: [(worst_quality + best_quality) / 2; 2],
      last_boosted_qindex: 0,
      last_kf_qindex: 0,
      active_best_quality: [0; MAX_ARF_LAYERS + 1],
      rolling_target_bits: avg_frame_bandwidth,
      rolling_actual_bits: avg_frame_bandwidth,
      total_actual_bits: 0,
      vbr_bits_off_target: 0,
      vbr_bits_off_target_fast: 0,
      rate_error_estimate: 0,
      bpm_factor: 1.0,
      extend_minq: 0,
      extend_maxq: 0,
      rolling_arf_group_target_bits: 0,
      rolling_arf_group_actual_bits: 0,
      last_coded_q: 0,
      cur: None,
    };
    s.modified_error_left =
      s.stats.iter().map(|f| s.calculate_modified_err(f)).sum();
    Some(s)
  }

  fn q(&self, qindex: i32) -> f64 {
    convert_qindex_to_q(qindex, self.bit_depth)
  }

  // libaom: av1_rc_bits_per_mb
  fn bits_per_mb(
    &self, key: bool, qindex: i32, correction_factor: f64,
  ) -> i32 {
    let enumerator = if key { 2_000_000.0 } else { 1_500_000.0 };
    (enumerator * correction_factor / self.q(qindex)) as i32
  }

  // libaom: av1_estimate_bits_at_q
  fn estimate_bits_at_q(
    &self, key: bool, q: i32, correction_factor: f64,
  ) -> i64 {
    let bpm = self.bits_per_mb(key, q, correction_factor);
    let bits =
      ((bpm as u64).wrapping_mul(self.mbs as u64) as i32) >> BPER_MB_NORMBITS;
    i64::from(bits).max(FRAME_OVERHEAD_BITS)
  }

  // libaom: find_closest_qindex_by_rate
  fn find_closest_qindex_by_rate(
    &self, desired_bits_per_mb: i32, key: bool, correction_factor: f64,
    best: i32, worst: i32,
  ) -> i32 {
    let mut low = best;
    let mut high = worst;
    while low < high {
      let mid = (low + high) >> 1;
      if self.bits_per_mb(key, mid, correction_factor) > desired_bits_per_mb {
        low = mid + 1;
      } else {
        high = mid;
      }
    }
    let curr_q = low;
    let curr_bits = self.bits_per_mb(key, curr_q, correction_factor);
    let curr_diff = if curr_bits <= desired_bits_per_mb {
      desired_bits_per_mb - curr_bits
    } else {
      i32::MAX
    };
    let prev_diff = if curr_diff == i32::MAX || curr_q == best {
      i32::MAX
    } else {
      self.bits_per_mb(key, curr_q - 1, correction_factor)
        - desired_bits_per_mb
    };
    if curr_diff <= prev_diff {
      curr_q
    } else {
      curr_q - 1
    }
  }

  // libaom: get_rate_correction_factor
  fn rate_factor_level(&self, update: Update) -> usize {
    update.rf_level()
  }

  // libaom: av1_rc_regulate_q
  fn regulate_q(&self, c: &Cur, target: i64, best: i32, worst: i32) -> i32 {
    let rcf = self.rate_correction_factors[self.rate_factor_level(c.update)]
      .clamp(MIN_BPB_FACTOR, MAX_BPB_FACTOR);
    let target_bits_per_mb =
      (((target.max(0) as u64) << BPER_MB_NORMBITS) / self.mbs as u64) as i32;
    self.find_closest_qindex_by_rate(
      target_bits_per_mb,
      c.update == Update::Kf,
      rcf,
      best,
      worst,
    )
  }

  // libaom: av1_compute_qdelta
  fn compute_qdelta(&self, qstart: f64, qtarget: f64) -> i32 {
    let (best, worst) = (self.best_quality, self.worst_quality);
    find_qindex(qtarget, self.bit_depth, best, worst)
      - find_qindex(qstart, self.bit_depth, best, worst)
  }

  // libaom: find_qindex_by_rate
  fn find_qindex_by_rate(&self, desired_bits_per_mb: i32, key: bool) -> i32 {
    let mut low = self.best_quality;
    let mut high = self.worst_quality;
    while low < high {
      let mid = (low + high) >> 1;
      if self.bits_per_mb(key, mid, 1.0) > desired_bits_per_mb {
        low = mid + 1;
      } else {
        high = mid;
      }
    }
    low
  }

  // libaom: av1_compute_qdelta_by_rate
  fn compute_qdelta_by_rate(&self, key: bool, qindex: i32, ratio: f64) -> i32 {
    let base_bits_per_mb = self.bits_per_mb(key, qindex, 1.0);
    let target_bits_per_mb = (ratio * f64::from(base_bits_per_mb)) as i32;
    self.find_qindex_by_rate(target_bits_per_mb, key) - qindex
  }

  // libaom: frame_type_qdelta
  fn frame_type_qdelta(&self, c: &Cur, q: i32) -> i32 {
    let rf_lvl = c.update.rf_level();
    let arf_layer = c.depth.clamp(0, MAX_ARF_LAYERS as i32) as usize;
    let rate_factor =
      if rf_lvl == INTER_NORMAL { 1.0 } else { ARF_LAYER_DELTAS[arf_layer] };
    self.compute_qdelta_by_rate(c.update == Update::Kf, q, rate_factor)
  }

  // libaom: calculate_active_area
  fn calculate_active_area(&self, f: &FirstPassStats) -> f64 {
    let active_pct = 1.0
      - (f.intra_skip_pct / 2.0
        + (f.inactive_zone_rows * 2.0) / f64::from(self.mb_rows));
    active_pct.clamp(MIN_ACTIVE_AREA, MAX_ACTIVE_AREA)
  }

  // libaom: calculate_modified_err_new
  fn calculate_modified_err(&self, f: &FirstPassStats) -> f64 {
    let av_weight = self.tot.weight / self.count;
    let av_err = (self.tot.coded_error * av_weight) / self.count;
    let mut modified_error = av_err
      * (f.coded_error * f.weight / double_divide_check(av_err))
        .powf(VBR_BIAS / 100.0);
    modified_error *= self.calculate_active_area(f).powf(ACT_AREA_CORRECTION);
    modified_error.clamp(self.modified_error_min, self.modified_error_max)
  }

  // libaom: baseline_err_per_mb
  fn baseline_err_per_mb(&self) -> f64 {
    if self.frame_width * self.frame_height <= 640 * 360 {
      500.0
    } else {
      1000.0
    }
  }

  // libaom: read_frame_stats
  fn read_frame_stats(&self, offset: isize) -> Option<&FirstPassStats> {
    let idx = self.stats_in as isize + offset;
    if idx < 0 || idx >= self.stats.len() as isize {
      None
    } else {
      Some(&self.stats[idx as usize])
    }
  }

  // libaom: input_stats
  fn input_stats(&mut self) -> Option<FirstPassStats> {
    let f = *self.stats.get(self.stats_in)?;
    self.stats_in += 1;
    Some(f)
  }

  // libaom: av1_firstpass_info_peek
  fn peek(&self, offset: i32) -> Option<&FirstPassStats> {
    let idx = self.cur_index as i64 + i64::from(offset);
    if idx < 0 {
      return None;
    }
    self.stats.get(idx as usize)
  }

  // libaom: detect_flash
  fn detect_flash(&self, offset: isize) -> bool {
    self.read_frame_stats(offset).map_or(false, |f| {
      f.pcnt_second_ref > f.pcnt_inter && f.pcnt_second_ref >= 0.5
    })
  }

  // libaom: calc_frame_boost
  fn calc_frame_boost(
    &self, f: &FirstPassStats, this_frame_mv_in_out: f64, max_boost: f64,
    scale_max_boost: bool,
  ) -> f64 {
    let lq = self.q(self.avg_frame_qindex[INTER]);
    let boost_q_correction = (0.5 + lq * 0.015).min(1.5);
    let active_area = self.calculate_active_area(f);
    let mut max_boost = max_boost;
    let mut frame_boost = (self.baseline_err_per_mb() * active_area)
      .max(f.intra_error * active_area)
      / double_divide_check(f.coded_error);
    frame_boost = frame_boost * BOOST_FACTOR * boost_q_correction;
    if this_frame_mv_in_out > 0.0 {
      frame_boost += frame_boost * (this_frame_mv_in_out * 2.0);
      if scale_max_boost {
        max_boost += max_boost * (this_frame_mv_in_out * 2.0);
      }
    } else {
      frame_boost += frame_boost * (this_frame_mv_in_out / 2.0);
    }
    frame_boost.min(max_boost * boost_q_correction)
  }

  // libaom: calc_kf_frame_boost
  fn calc_kf_frame_boost(
    &self, f: &FirstPassStats, sr_accumulator: &mut f64, max_boost: f64,
  ) -> f64 {
    let lq = self.q(self.avg_frame_qindex[INTER]);
    let boost_q_correction = (0.50 + lq * 0.015).min(2.00);
    let active_area = self.calculate_active_area(f);
    let mut frame_boost = (self.baseline_err_per_mb() * active_area)
      .max(f.intra_error * active_area)
      / double_divide_check((f.coded_error + *sr_accumulator) * active_area);
    *sr_accumulator += f.sr_coded_error - f.coded_error;
    *sr_accumulator = sr_accumulator.max(0.0);
    frame_boost = (frame_boost + 40.0) * boost_q_correction;
    frame_boost.min(max_boost * boost_q_correction)
  }

  // libaom: av1_calc_arf_boost, accumulate_frame_motion_stats
  fn calc_arf_boost(
    &self, offset: isize, f_frames: i32, b_frames: i32, scale_max_boost: bool,
  ) -> i32 {
    let mut boost_score = NORMAL_BOOST;
    let mut decay_accumulator = 1.0f64;
    for i in 0..f_frames.max(0) as isize {
      let Some(f) = self.read_frame_stats(i + offset) else { break };
      let this_frame_mv_in_out = f.mv_in_out_count * f.pcnt_motion;
      let flash =
        self.detect_flash(i + offset) || self.detect_flash(i + offset + 1);
      if !flash {
        decay_accumulator *= get_prediction_decay_rate(f);
        decay_accumulator = decay_accumulator.max(MIN_DECAY_FACTOR);
      }
      boost_score += decay_accumulator
        * self.calc_frame_boost(
          f,
          this_frame_mv_in_out,
          GF_MAX_BOOST,
          scale_max_boost,
        );
    }
    let mut arf_boost = boost_score as i32;
    boost_score = 0.0;
    decay_accumulator = 1.0;
    let mut i: isize = -1;
    while i >= -(b_frames as isize) {
      let Some(f) = self.read_frame_stats(i + offset) else { break };
      let this_frame_mv_in_out = f.mv_in_out_count * f.pcnt_motion;
      let flash =
        self.detect_flash(i + offset) || self.detect_flash(i + offset + 1);
      if !flash {
        decay_accumulator *= get_prediction_decay_rate(f);
        decay_accumulator = decay_accumulator.max(MIN_DECAY_FACTOR);
      }
      boost_score += decay_accumulator
        * self.calc_frame_boost(
          f,
          this_frame_mv_in_out,
          GF_MAX_BOOST,
          scale_max_boost,
        );
      i -= 1;
    }
    arf_boost += boost_score as i32;
    arf_boost.max((b_frames + f_frames) * GF_MIN_BOOST)
  }

  // libaom: twopass_update_bpm_factor
  fn twopass_update_bpm_factor(&mut self, rate_err_tol: i32) {
    let damp_fac = 5.0f64.max(f64::from(rate_err_tol) / 10.0);
    let mut rate_err_factor = 1.0;
    let err_estimate = self.rate_error_estimate;
    let bits_left = self.bits_left;
    let total_actual_bits = self.total_actual_bits;
    let bits_off_target = self.vbr_bits_off_target;
    let adj_limit_cap = if rate_err_tol != 0 {
      let initial_adj_limit = 0.0626;
      let abs_err_tol = 0.6 * f64::from(rate_err_tol);
      let step_size =
        (0.2 - initial_adj_limit) / (f64::from(rate_err_tol) - abs_err_tol);
      let abs_err_till_now = 100.0
        * (bits_off_target as f64 / total_actual_bits.max(bits_left) as f64)
          .abs();
      if abs_err_till_now >= abs_err_tol {
        (initial_adj_limit + (abs_err_till_now - abs_err_tol) * step_size)
          .min(0.2)
      } else {
        initial_adj_limit
      }
    } else {
      0.2
    };
    let adj_limit = adj_limit_cap.max(f64::from(100 - rate_err_tol) / 200.0);
    let min_fac = 1.0 - adj_limit;
    let max_fac = 1.0 + adj_limit;
    // libaom: p_rc->bits_off_target, the buffer level, taken as nonzero
    if total_actual_bits > 0 {
      rate_err_factor =
        1.0 - bits_off_target as f64 / total_actual_bits.max(bits_left) as f64;
      if self.bpm_factor != 1.0 {
        rate_err_factor = 1.0 + (rate_err_factor - 1.0) / damp_fac;
      }
      rate_err_factor = rate_err_factor.min(max_fac).max(min_fac);
    }
    if (rate_err_factor < 1.0 && err_estimate >= 0)
      || (rate_err_factor > 1.0 && err_estimate <= 0)
    {
      self.bpm_factor *= rate_err_factor;
      if rate_err_tol >= 100 {
        self.bpm_factor = self.bpm_factor.min(max_fac).max(min_fac);
      } else {
        self.bpm_factor = self.bpm_factor.min(10.0).max(0.1);
      }
    }
  }

  // libaom: get_twopass_worst_quality, find_qindex_by_rate_with_correction
  fn get_twopass_worst_quality(
    &mut self, av_frame_err: f64, inactive_zone: f64, av_target_bandwidth: i32,
  ) -> i32 {
    let inactive_zone = inactive_zone.clamp(0.0, 0.9999);
    let use_smaller_enumerator = self.total_actual_bits == 0;
    if av_target_bandwidth <= 0 {
      return self.worst_quality;
    }
    let num_mbs = self.mbs;
    let active_mbs =
      (num_mbs - (f64::from(num_mbs) * inactive_zone) as i32).max(1);
    let av_err_per_mb = av_frame_err / (1.0 - inactive_zone);
    let target_norm_bits_per_mb =
      ((av_target_bandwidth as u64) << BPER_MB_NORMBITS) / active_mbs as u64;
    let rate_err_tol = RATE_ERR_TOL;
    self.twopass_update_bpm_factor(rate_err_tol);
    let lower_qindex_on_static_frame = self
      .peek(self.baseline_gf_interval - 1)
      .map_or(false, |f| f.coded_error < 2.0 * av_err_per_mb);
    let enumerator =
      f64::from(qbpm_enumerator(rate_err_tol, use_smaller_enumerator));
    let mut low = self.best_quality;
    let mut high = self.worst_quality;
    while low < high {
      let mid = (low + high) >> 1;
      let mid_factor = calc_correction_factor(
        av_err_per_mb,
        mid,
        inactive_zone,
        lower_qindex_on_static_frame,
      );
      let mid_bits_per_mb =
        ((enumerator * mid_factor * self.bpm_factor) / self.q(mid)) as u64;
      if mid_bits_per_mb > target_norm_bits_per_mb {
        low = mid + 1;
      } else {
        high = mid;
      }
    }
    low
  }

  // libaom: process_first_pass_stats
  fn process_first_pass_stats(&mut self) -> FirstPassStats {
    if self.frame_number == 0 && self.gf_frame_index == 0 {
      // libaom: get_section_target_bandwidth
      let frames_left = (self.count - f64::from(self.frame_number)) as i64;
      let section_target_bandwidth =
        (self.bits_left / frames_left.max(1)).min(i64::from(i32::MAX)) as i32;
      let section_length = self.count;
      let section_error = self.tot.coded_error / section_length;
      let section_intra_skip = self.tot.intra_skip_pct / section_length;
      let section_inactive_zone = (self.tot.inactive_zone_rows * 2.0)
        / (f64::from(self.mb_rows) * section_length);
      let tmp_q = self.get_twopass_worst_quality(
        section_error,
        section_intra_skip + section_inactive_zone,
        section_target_bandwidth,
      );
      self.active_worst_quality = tmp_q;
      self.last_q[INTER] = tmp_q;
      self.avg_frame_qindex[INTER] = tmp_q;
      self.last_q[KEY] = (tmp_q + self.best_quality) / 2;
      self.avg_frame_qindex[KEY] = self.last_q[KEY];
    }
    self.input_stats().unwrap_or_default()
  }

  // libaom: get_kf_boost_score
  fn get_kf_boost_score(
    &mut self, kf_raw_err: f64, zero_motion_accumulator: &mut f64,
    sr_accumulator: &mut f64,
  ) -> f64 {
    let mut boost_score = 0.0;
    for i in 0..(self.frames_to_key - 1).max(0) {
      let Some(f) = self.input_stats() else { break };
      let cur_zm = get_zero_motion_factor(&f);
      if i > 0 {
        *zero_motion_accumulator = zero_motion_accumulator.min(cur_zm);
      } else {
        *zero_motion_accumulator = f.pcnt_inter - f.pcnt_motion;
      }
      if *sr_accumulator < kf_raw_err * 1.50 && i <= self.max_gf_interval * 2 {
        let zm_factor = 0.75 + *zero_motion_accumulator / 2.0;
        if i < 2 {
          *sr_accumulator = 0.0;
        }
        let frame_boost =
          self.calc_kf_frame_boost(&f, sr_accumulator, KF_MAX_FRAME_BOOST);
        boost_score += frame_boost * zm_factor;
      }
    }
    boost_score
  }

  // libaom: find_next_key_frame
  fn find_next_key_frame(&mut self, g: usize, this_frame: &FirstPassStats) {
    self.frames_since_key = 0;
    self.gf_frame_index = 0;
    self.gf_size = 0;
    self.gf_group = None;
    self.bit_allocation.clear();
    let start_position = self.stats_in;
    self.this_key_frame_forced = self.next_key_frame_forced;
    self.kf_group_bits = 0;
    self.kf_group_error_left = 0.0;
    let kf_raw_err = this_frame.intra_error;
    let kf_mod_err = self.calculate_modified_err(this_frame);
    // rav1e decides the key frame interval.
    let (ftk, intervals) =
      self.groups[g].kf.clone().unwrap_or((1, vec![self.groups[g].interval]));
    self.frames_to_key = ftk;
    self.kf_intervals = intervals;
    self.next_key_frame_forced = self.stats_in == self.stats.len()
      || self.frames_to_key >= self.key_freq_max;
    let mut kf_group_err = 0.0;
    for i in 0..self.frames_to_key {
      if let Some(f) = self.peek(i) {
        kf_group_err += self.calculate_modified_err(f);
      }
    }
    if self.bits_left > 0 && self.modified_error_left > 0.0 {
      let max_bits =
        frame_max_bits(self.avg_frame_bandwidth, self.max_frame_bandwidth);
      // libaom: get_kf_group_bits
      self.kf_group_bits = (self.bits_left as f64
        * (kf_group_err / self.modified_error_left))
        as i64;
      let max_grp_bits = max_bits * i64::from(self.frames_to_key);
      if self.kf_group_bits > max_grp_bits {
        self.kf_group_bits = max_grp_bits;
      }
    } else {
      self.kf_group_bits = 0;
    }
    self.kf_group_bits = self.kf_group_bits.max(0);
    self.stats_in = start_position;
    let mut zero_motion_accumulator = 1.0;
    let mut sr_accumulator = 0.0;
    let boost_score = self.get_kf_boost_score(
      kf_raw_err,
      &mut zero_motion_accumulator,
      &mut sr_accumulator,
    );
    self.stats_in = start_position;
    self.kf_zeromotion_pct = (zero_motion_accumulator * 100.0) as i32;
    self.kf_boost = boost_score as i32;
    if zero_motion_accumulator > STATIC_KF_GROUP_FLOAT_THRESH
      && self.frames_to_key > 8
    {
      self.kf_boost = self.kf_boost.max(MIN_STATIC_KF_BOOST);
    } else {
      self.kf_boost = self.kf_boost.max(self.frames_to_key * 3);
      self.kf_boost = self.kf_boost.max(MIN_KF_BOOST);
    }
    let kf_bits = calculate_boost_bits(
      self.frames_to_key - 1,
      self.kf_boost,
      self.kf_group_bits,
    );
    self.kf_group_bits -= kf_bits;
    self.kf_bits = kf_bits;
    self.kf_group_error_left = kf_group_err - kf_mod_err;
    self.modified_error_left -= kf_group_err;
  }

  // libaom: define_gf_group, accumulate_gop_stats, update_gop_length,
  //  set_gop_bits_boost, av1_gop_bit_allocation
  fn define_gf_group(&mut self, g: usize) {
    let is_intra_only = self.frames_since_key == 0;
    if !is_intra_only {
      self.gf_frame_index = 0;
    }
    let start_pos = self.stats_in;
    let interval = self.groups[g].interval;
    let use_alt_ref = self.groups[g].use_arf;

    // libaom: accumulate_gop_stats
    let mut gf_group_err = 0.0;
    let mut gf_group_raw_error = 0.0;
    let mut gf_group_skip_pct = 0.0;
    let mut gf_group_inactive_zone_rows = 0.0;
    let mut i = i32::from(is_intra_only);
    while i < interval {
      let Some(f) = self.input_stats() else { break };
      gf_group_err += self.calculate_modified_err(&f);
      gf_group_raw_error += f.coded_error;
      gf_group_skip_pct += f.intra_skip_pct;
      gf_group_inactive_zone_rows += f.inactive_zone_rows;
      i += 1;
    }
    self.stats_in = start_pos;
    i = i32::from(is_intra_only);
    let _ = self.input_stats();
    while i < interval {
      if self.input_stats().is_none() {
        break;
      }
      i += 1;
    }
    let i = interval;

    // libaom: update_gop_length
    self.constrained_gf_group = i >= self.frames_to_key;
    self.baseline_gf_interval = i;

    // libaom: set_gop_bits_boost
    let alt_offset: isize = 0;
    if self.frames_since_key == 0 {
      let stats_in_backup = self.stats_in;
      let mut gfu_boost_sum = 0;
      let mut gfu_count = 0;
      let mut accumulate_i = 0;
      let intervals = self.kf_intervals.clone();
      for (k, &new_i) in intervals.iter().enumerate() {
        let ext_len_new =
          new_i - if k == 0 { i32::from(is_intra_only) } else { 0 };
        if use_alt_ref {
          if accumulate_i >= self.frames_to_key {
            break;
          }
          let forward_frames =
            if self.frames_to_key - accumulate_i - new_i >= ext_len_new {
              ext_len_new
            } else {
              (self.frames_to_key - accumulate_i - new_i).max(0)
            };
          if k > 0 {
            self.stats_in =
              (self.stats_in + new_i as usize).min(self.stats.len());
          }
          gfu_boost_sum += self.calc_arf_boost(
            alt_offset,
            forward_frames,
            ext_len_new,
            false,
          );
        }
        gfu_count += 1;
        accumulate_i += new_i;
      }
      self.gfu_boost_average = gfu_boost_sum / gfu_count.max(1);
      self.stats_in = stats_in_backup;
    }
    let ext_len = i - i32::from(is_intra_only);
    if use_alt_ref {
      let forward_frames = if self.frames_to_key - i >= ext_len {
        ext_len
      } else {
        (self.frames_to_key - i).max(0)
      };
      self.gfu_boost =
        self.calc_arf_boost(alt_offset, forward_frames, ext_len, true);
    } else {
      self.stats_in = start_pos;
      self.gfu_boost =
        MAX_GF_BOOST.min(self.calc_arf_boost(alt_offset, ext_len, 0, true));
    }
    self.arf_boost_factor = 1.0;
    if use_alt_ref
      && (self.frames_to_key - ext_len == REDUCE_GF_LENGTH_BY
        || self.frames_to_key - ext_len == 0)
    {
      self.arf_boost_factor = f64::from(LAST_ALR_BOOST_FACTOR);
    }
    self.stats_in = start_pos;
    let max_bits =
      frame_max_bits(self.avg_frame_bandwidth, self.max_frame_bandwidth);
    let gf_group_bits = calculate_total_gf_group_bits(
      self.kf_group_bits,
      self.kf_group_error_left,
      gf_group_err,
      max_bits,
      self.baseline_gf_interval,
    );
    // libaom: GROUP_ADAPTIVE_MAXQ
    if self.baseline_gf_interval > 1 {
      let bgi = self.baseline_gf_interval;
      let vbr_group_bits_per_frame = (gf_group_bits / i64::from(bgi)) as i32;
      let group_av_err = gf_group_raw_error / f64::from(bgi);
      let group_av_skip_pct = gf_group_skip_pct / f64::from(bgi);
      let group_av_inactive_zone = (gf_group_inactive_zone_rows * 2.0)
        / (f64::from(bgi) * f64::from(self.mb_rows));
      let tmp_q = self.get_twopass_worst_quality(
        group_av_err,
        group_av_skip_pct + group_av_inactive_zone,
        vbr_group_bits_per_frame,
      );
      self.active_worst_quality = tmp_q.max(self.active_worst_quality >> 1);
    }
    self.kf_group_error_left -= gf_group_err;
    self.stats_in = start_pos;

    // libaom: av1_gop_bit_allocation
    let gf_arf_bits = calculate_boost_bits(
      self.baseline_gf_interval - i32::from(self.frames_since_key == 0),
      self.gfu_boost,
      gf_group_bits,
    );
    self.allocate_gf_group_bits(g, gf_group_bits, gf_arf_bits, is_intra_only);
    self.rolling_arf_group_target_bits = 1;
    self.rolling_arf_group_actual_bits = 1;
    self.gf_group = Some(g);
    self.gf_size = self.groups[g].entries.len();
  }

  // libaom: allocate_gf_group_bits
  fn allocate_gf_group_bits(
    &mut self, g: usize, gf_group_bits: i64, gf_arf_bits: i64, key_frame: bool,
  ) {
    let grp = &self.groups[g];
    let mut total_group_bits = gf_group_bits;
    let mut gf_arf_bits = gf_arf_bits;
    let frame_index = usize::from(key_frame);
    if grp.use_arf {
      total_group_bits -= gf_arf_bits;
    }
    let num_frames = (self.baseline_gf_interval
      - i32::from(self.frames_since_key == 0))
    .max(1);
    let base_frame_bits =
      (total_group_bits / i64::from(num_frames)).clamp(0, i64::from(i32::MAX));
    let max_arf_layer = (grp.max_layer_depth - 1) as usize;
    let mut layer_frames = [0i64; MAX_ARF_LAYERS + 1];
    for &(update, depth) in &grp.entries[frame_index.min(grp.entries.len())..]
    {
      if update.is_arf() {
        layer_frames[depth as usize] += 1;
      }
    }
    let mut layer_extra_bits = [0i64; MAX_ARF_LAYERS + 1];
    for i in 1..=max_arf_layer.min(MAX_ARF_LAYERS) {
      let fraction = if i == max_arf_layer { 1.0 } else { LAYER_FRACTION[i] };
      layer_extra_bits[i] = ((gf_arf_bits as f64 * fraction)
        / layer_frames[i].max(1) as f64) as i64;
      gf_arf_bits -= (gf_arf_bits as f64 * fraction) as i64;
    }
    let mut alloc = vec![0i64; grp.entries.len()];
    for (idx, &(update, depth)) in grp.entries.iter().enumerate() {
      if idx < frame_index {
        continue;
      }
      alloc[idx] = match update {
        Update::Arf | Update::IntnlArf => {
          let extra = layer_extra_bits[depth as usize];
          if base_frame_bits > i64::from(i32::MAX) - extra {
            i64::from(i32::MAX)
          } else {
            base_frame_bits + extra
          }
        }
        Update::Overlay | Update::IntnlOverlay => 0,
        _ => base_frame_bits,
      };
    }
    if key_frame && !alloc.is_empty() {
      alloc[0] = self.kf_bits;
    }
    self.bit_allocation = alloc;
  }

  // libaom: av1_get_second_pass_params, av1_setup_target_rate
  fn second_pass_params(&mut self, pos: usize) -> Option<(Update, i32)> {
    let g = *self.rec_group.get(pos)?;
    let (update, depth) = self.groups[g].entries[self.rec_index[pos]];
    let start_pos = self.stats_in;
    let key = update == Update::Kf;
    // rav1e places key frames: each is forced by the application.
    if key {
      self.frames_to_key = 0;
    }
    if self.gf_frame_index < self.gf_size && !key {
      if update.is_arf() {
        return Some((update, depth));
      }
    }
    let mut this_frame = FirstPassStats::default();
    if self.gf_frame_index < self.gf_size || self.frames_to_key == 0 {
      this_frame = self.process_first_pass_stats();
    }
    if self.frames_to_key <= 0 {
      self.find_next_key_frame(g, &this_frame);
    }
    if self.gf_frame_index >= self.gf_size {
      if self.groups[g].entries[0].0 != Update::Arf
        && self.frames_since_key > 0
      {
        let _ = self.process_first_pass_stats();
      }
      self.define_gf_group(g);
      self.gf_frame_index = 0;
    }
    if update.is_arf() {
      self.stats_in = start_pos;
    }
    Some((update, depth))
  }

  // libaom: vbr_rate_correction
  fn vbr_rate_correction(
    &self, update: Update, base: i64,
  ) -> (i64, i64, bool) {
    let mut frame_target = base;
    let frame_window =
      16.0f64.min(self.count - f64::from(self.frame_number)) as i32;
    if frame_window > 0 {
      let max_delta = (self.vbr_bits_off_target / i64::from(frame_window))
        .abs()
        .min((frame_target * VBR_PCT_ADJUSTMENT_LIMIT) / 100);
      frame_target +=
        if self.vbr_bits_off_target >= 0 { max_delta } else { -max_delta };
    }
    let mut fast_extra_bits = 0;
    let mut do_update = false;
    if !update.kf_gf_arf()
      && self.vbr_bits_off_target_fast != 0
      && !update.src_alt_ref()
    {
      let one_frame_bits = self.avg_frame_bandwidth.max(frame_target);
      fast_extra_bits = self.vbr_bits_off_target_fast.min(one_frame_bits);
      fast_extra_bits = fast_extra_bits
        .min((one_frame_bits / 8).max(self.vbr_bits_off_target_fast / 8));
      fast_extra_bits = fast_extra_bits.min(i64::from(i32::MAX));
      if fast_extra_bits > 0 {
        frame_target += fast_extra_bits;
      }
      do_update = true;
    }
    (frame_target.min(i64::from(i32::MAX)), fast_extra_bits, do_update)
  }

  // libaom: get_gf_active_quality
  fn get_gf_active_quality(&self, q: i32) -> i32 {
    let low_high = if self.gfu_boost_average < GFBOOST_THRESH[self.res_idx] {
      (GF_LOW_1, GF_HIGH_1)
    } else {
      (GF_LOW_2, GF_HIGH_2)
    };
    get_active_quality(
      q,
      self.gfu_boost,
      low_high.0,
      low_high.1,
      &self.luts.arfgf_low,
      &self.luts.arfgf_high,
    )
  }

  // libaom: get_active_best_quality
  fn get_active_best_quality(
    &self, c: &Cur, active_worst_quality: i32,
  ) -> i32 {
    let is_intrl_arf_boost = c.update == Update::IntnlArf;
    let is_leaf_frame = !(c.update == Update::Arf
      || c.update == Update::Gf
      || is_intrl_arf_boost);
    let is_overlay_frame = c.update.src_alt_ref();
    if is_leaf_frame || is_overlay_frame {
      return self.luts.inter[active_worst_quality.clamp(0, 255) as usize];
    }
    let mut q = active_worst_quality;
    if self.frames_since_key > 1
      && self.avg_frame_qindex[INTER] < active_worst_quality
    {
      q = self.avg_frame_qindex[INTER];
    }
    let mut active_best_quality = self.get_gf_active_quality(q);
    let min_boost = self.luts.arfgf_high[q.clamp(0, 255) as usize];
    let boost = min_boost - active_best_quality;
    active_best_quality =
      min_boost - (f64::from(boost) * self.arf_boost_factor) as i32;
    if !is_intrl_arf_boost {
      return active_best_quality;
    }
    let mut this_height = c.depth;
    while this_height > 1 {
      active_best_quality =
        (active_best_quality + active_worst_quality + 1) / 2;
      this_height -= 1;
    }
    active_best_quality
  }

  // libaom: rc_pick_q_and_bounds, get_intra_q_and_bounds,
  //  adjust_active_best_and_worst_quality, get_q
  fn pick_q_and_bounds(&self, c: &Cur, target: i64) -> (i32, i32, i32) {
    let intra = c.update == Update::Kf;
    let mut active_best_quality;
    let mut active_worst_quality = self.active_worst_quality;
    if intra {
      if self.this_key_frame_forced {
        if self.last_kfgroup_zeromotion_pct >= STATIC_MOTION_THRESH {
          let qindex = self.last_kf_qindex.min(self.last_boosted_qindex);
          active_best_quality = qindex;
          let last_boosted_q = self.q(qindex);
          let delta_qindex =
            self.compute_qdelta(last_boosted_q, last_boosted_q * 1.25);
          active_worst_quality =
            (qindex + delta_qindex).min(active_worst_quality);
        } else {
          let qindex = self.last_boosted_qindex;
          let last_boosted_q = self.q(qindex);
          let delta_qindex =
            self.compute_qdelta(last_boosted_q, last_boosted_q * 0.50);
          active_best_quality = (qindex + delta_qindex).max(self.best_quality);
        }
      } else {
        let mut q_adj_factor = 1.0;
        active_best_quality = get_active_quality(
          active_worst_quality,
          self.kf_boost,
          KF_LOW,
          KF_HIGH,
          &self.luts.kf_low,
          &self.luts.kf_high,
        );
        if self.kf_zeromotion_pct >= STATIC_KF_GROUP_THRESH {
          active_best_quality /= 3;
        }
        if self.frame_width * self.frame_height <= 352 * 288 {
          q_adj_factor -= 0.25;
        }
        q_adj_factor += 0.05 - 0.001 * f64::from(self.kf_zeromotion_pct);
        let q_val = self.q(active_best_quality);
        active_best_quality +=
          self.compute_qdelta(q_val, q_val * q_adj_factor);
      }
    } else {
      let pyramid_level = c.depth;
      if pyramid_level <= 1 || pyramid_level > MAX_ARF_LAYERS as i32 {
        active_best_quality =
          self.get_active_best_quality(c, active_worst_quality);
      } else {
        active_best_quality =
          self.active_best_quality[(pyramid_level - 1) as usize] + 1;
        active_best_quality = active_best_quality.min(active_worst_quality);
        active_best_quality +=
          (active_worst_quality - active_best_quality) / 2;
      }
      if !c.update.src_alt_ref()
        && (c.update.golden()
          || c.update.alt_ref()
          || c.update == Update::IntnlArf)
      {
        active_worst_quality =
          (active_best_quality + 3 * active_worst_quality + 2) / 4;
      }
    }
    // libaom: adjust_active_best_and_worst_quality
    active_best_quality -= self.extend_minq / 4;
    active_worst_quality += self.extend_maxq;
    if !intra
      || !self.this_key_frame_forced
      || self.last_kfgroup_zeromotion_pct < STATIC_MOTION_THRESH
    {
      let qdelta = self.frame_type_qdelta(c, active_worst_quality);
      active_worst_quality =
        (active_worst_quality + qdelta).max(active_best_quality);
    }
    active_best_quality =
      active_best_quality.clamp(self.best_quality, self.worst_quality);
    active_worst_quality =
      active_worst_quality.clamp(active_best_quality, self.worst_quality);
    // libaom: get_q
    let q = if intra
      && !self.this_key_frame_forced
      && self.kf_zeromotion_pct >= STATIC_KF_GROUP_THRESH
      && self.frames_to_key > 1
    {
      active_best_quality
    } else if intra && self.this_key_frame_forced {
      let q = if self.last_kfgroup_zeromotion_pct >= STATIC_MOTION_THRESH {
        self.last_kf_qindex.min(self.last_boosted_qindex)
      } else {
        self
          .last_boosted_qindex
          .min((active_best_quality + active_worst_quality) / 2)
      };
      q.clamp(active_best_quality, active_worst_quality)
    } else {
      let mut q =
        self.regulate_q(c, target, active_best_quality, active_worst_quality);
      if q > active_worst_quality && target < self.max_frame_bandwidth {
        q = active_worst_quality;
      }
      q.max(active_best_quality)
    };
    if target >= self.max_frame_bandwidth && q > active_worst_quality {
      active_worst_quality = q;
    }
    (q, active_best_quality, active_worst_quality)
  }

  /// Runs the second-pass decisions for the record at `pos` before it is
  ///  coded, and picks its quantizer.
  pub(crate) fn begin_frame(&mut self, pos: usize, show: bool) {
    self.cur = None;
    let Some((update, depth)) = self.second_pass_params(pos) else { return };
    let base =
      self.bit_allocation.get(self.gf_frame_index).copied().unwrap_or(0);
    let (target, fast_extra, do_update_fast) =
      self.vbr_rate_correction(update, base);
    let mut c = Cur {
      update,
      depth,
      pick: AomPick {
        q: self.last_coded_q,
        bottom: self.best_quality,
        top: self.worst_quality,
        active_worst: self.active_worst_quality,
        base,
        target,
        fast_extra,
      },
      do_update_fast,
      show,
    };
    if !update.src_alt_ref() {
      let (q, bottom, top) = self.pick_q_and_bounds(&c, target);
      c.pick.q = q;
      c.pick.bottom = bottom;
      c.pick.top = top;
    }
    self.cur = Some(c);
  }

  /// The pick for the frame being coded.
  pub(crate) fn current_pick(&self) -> Option<AomPick> {
    self.cur.map(|c| c.pick)
  }

  /// The quantizer index for a frame looked at ahead of its coding.
  // libaom: avg_frame_qindex
  pub(crate) fn lookahead_q(&self, fti: usize) -> i32 {
    let q = if fti == FRAME_SUBTYPE_I {
      self.avg_frame_qindex[KEY]
    } else {
      self.avg_frame_qindex[INTER]
    };
    q.clamp(self.best_quality, self.worst_quality)
  }

  // libaom: av1_rc_update_rate_correction_factors
  fn update_rate_correction_factors(&mut self, c: &Cur, q: i32, bits: i64) {
    if c.update.src_alt_ref() {
      return;
    }
    let key = c.update == Update::Kf;
    let level = self.rate_factor_level(c.update);
    let mut rate_correction_factor = self.rate_correction_factors[level]
      .clamp(MIN_BPB_FACTOR, MAX_BPB_FACTOR);
    let projected_size_based_on_q =
      self.estimate_bits_at_q(key, q, rate_correction_factor);
    let mut correction_factor = 1.0;
    if projected_size_based_on_q > FRAME_OVERHEAD_BITS {
      correction_factor = bits as f64 / projected_size_based_on_q as f64;
    }
    correction_factor = correction_factor.max(0.25);
    let adjustment_limit =
      0.25 + 0.75 * 0.5f64.min(correction_factor.log10().abs());
    if correction_factor > 1.01 {
      correction_factor = 1.0 + (correction_factor - 1.0) * adjustment_limit;
      rate_correction_factor *= correction_factor;
      rate_correction_factor = rate_correction_factor.min(MAX_BPB_FACTOR);
    } else if correction_factor < 0.99 {
      correction_factor = 1.0 / correction_factor;
      correction_factor = 1.0 + (correction_factor - 1.0) * adjustment_limit;
      correction_factor = 1.0 / correction_factor;
      rate_correction_factor *= correction_factor;
      rate_correction_factor = rate_correction_factor.max(MIN_BPB_FACTOR);
    }
    // libaom: set_rate_correction_factor
    self.rate_correction_factors[level] =
      rate_correction_factor.clamp(MIN_BPB_FACTOR, MAX_BPB_FACTOR);
  }

  // libaom: get_regulated_q_overshoot
  fn regulated_q_overshoot(
    &mut self, c: &Cur, q: i32, bits: i64, q_low: i32, q_high: i32,
  ) -> i32 {
    self.update_rate_correction_factors(c, q, bits);
    let top = q_high.max(c.pick.top);
    let mut q_regulated =
      self.regulate_q(c, c.pick.target, c.pick.bottom, top);
    let mut retries = 0;
    while q_regulated < q_low && retries < 10 {
      self.update_rate_correction_factors(c, q, bits);
      q_regulated = self.regulate_q(c, c.pick.target, c.pick.bottom, top);
      retries += 1;
    }
    q_regulated
  }

  // libaom: get_regulated_q_undershoot
  fn regulated_q_undershoot(
    &mut self, c: &Cur, q: i32, bits: i64, q_high: i32,
  ) -> i32 {
    self.update_rate_correction_factors(c, q, bits);
    let mut q_regulated =
      self.regulate_q(c, c.pick.target, c.pick.bottom, c.pick.top);
    let mut retries = 0;
    while q_regulated > q_high && retries < 10 {
      self.update_rate_correction_factors(c, q, bits);
      q_regulated =
        self.regulate_q(c, c.pick.target, c.pick.bottom, c.pick.top);
      retries += 1;
    }
    q_regulated
  }

  /// Decides whether the frame coded at `q` to `bits` bits is coded again,
  ///  and returns the quantizer index for that attempt.
  // libaom: recode_loop_update_q, av1_rc_compute_frame_size_bounds,
  //  recode_loop_test
  pub(crate) fn recode(
    &mut self, q: i32, bits: i64, state: &mut RecodeLoop,
  ) -> Option<i32> {
    let c = self.cur?;
    if c.update.src_alt_ref() && bits < self.max_frame_bandwidth {
      return None;
    }
    if state.loop_count == 0 {
      state.q_low = c.pick.bottom;
      state.q_high = c.pick.top;
    }
    let last_q = q;
    let mut q = q;
    let target = c.pick.target;
    let tolerance = (self.recode_tolerance * target / 100).max(100);
    let under = (target - tolerance).max(0);
    let mut over = (target + tolerance).min(self.max_frame_bandwidth);
    if over == 0 {
      over = 1;
    }
    let intra = c.update == Update::Kf;
    let maxq = state.q_high.max(c.pick.top);
    let minq = c.pick.bottom;
    let test = (bits >= self.max_frame_bandwidth || c.update.kf_gf_arf())
      && ((bits > over && q < maxq) || (bits < under && q > minq));
    if test {
      if bits > target {
        if q == state.q_high && bits >= self.max_frame_bandwidth {
          let q_val_high_current = self.q(state.q_high);
          let q_val_high_new = q_val_high_current
            * (bits as f64 / self.max_frame_bandwidth as f64);
          state.q_high = find_qindex(
            q_val_high_new,
            self.bit_depth,
            self.best_quality,
            self.worst_quality,
          );
        }
        state.q_low = (q + 1).min(state.q_high);
        if state.undershoot_seen
          || state.loop_count > 2
          || (state.loop_count == 2 && !intra)
        {
          self.update_rate_correction_factors(&c, q, bits);
          q = (state.q_high + state.q_low + 1) / 2;
        } else if state.loop_count == 2 && intra {
          let q_mid = (state.q_high + state.q_low + 1) / 2;
          let q_regulated =
            self.regulated_q_overshoot(&c, q, bits, state.q_low, state.q_high);
          q = (q_mid + q_regulated + 1) / 2;
        } else {
          q =
            self.regulated_q_overshoot(&c, q, bits, state.q_low, state.q_high);
        }
        state.overshoot_seen = true;
      } else {
        state.q_high = (q - 1).max(state.q_low);
        if state.overshoot_seen
          || state.loop_count > 2
          || (state.loop_count == 2 && !intra)
        {
          self.update_rate_correction_factors(&c, q, bits);
          q = (state.q_high + state.q_low) / 2;
        } else if state.loop_count == 2 && intra {
          let q_mid = (state.q_high + state.q_low) / 2;
          let q_regulated =
            self.regulated_q_undershoot(&c, q, bits, state.q_high);
          q = (q_mid + q_regulated) / 2;
        } else {
          q = self.regulated_q_undershoot(&c, q, bits, state.q_high);
        }
        state.undershoot_seen = true;
      }
    }
    q = q.clamp(state.q_low, state.q_high.max(state.q_low));
    if q == last_q {
      return None;
    }
    state.loop_count += 1;
    Some(q)
  }

  /// Updates the state after the final encode of the frame at `q` to
  ///  `bits` bits.
  // libaom: av1_rc_postencode_update, av1_twopass_postencode_update,
  //  update_rc_counts
  pub(crate) fn postencode(&mut self, q: i32, bits: i64) {
    let Some(c) = self.cur.take() else { return };
    let key = c.update == Update::Kf;
    let is_intrnl_arf = c.update == Update::IntnlArf;
    let src_alt_ref = c.update.src_alt_ref();
    // A show-existing frame keeps the last coded quantizer.
    let qindex = if src_alt_ref { self.last_coded_q } else { q };

    // libaom: av1_rc_postencode_update
    self.update_rate_correction_factors(&c, qindex, bits);
    if key {
      self.last_q[KEY] = qindex;
      self.avg_frame_qindex[KEY] =
        (3 * self.avg_frame_qindex[KEY] + qindex + 2) >> 2;
    } else if !src_alt_ref
      && !(c.update.golden() || is_intrnl_arf || c.update.alt_ref())
    {
      self.last_q[INTER] = qindex;
      self.avg_frame_qindex[INTER] =
        (3 * self.avg_frame_qindex[INTER] + qindex + 2) >> 2;
    }
    if qindex < self.last_boosted_qindex
      || key
      || (!self.constrained_gf_group
        && (c.update.alt_ref()
          || is_intrnl_arf
          || (c.update.golden() && !src_alt_ref)))
    {
      self.last_boosted_qindex = qindex;
    }
    if key {
      self.last_kf_qindex = qindex;
    }
    if !key {
      self.rolling_target_bits =
        (self.rolling_target_bits * 3 + c.pick.target + 2) >> 2;
      self.rolling_actual_bits =
        (self.rolling_actual_bits * 3 + bits + 2) >> 2;
    }
    self.total_actual_bits += bits;
    if !src_alt_ref {
      self.last_coded_q = qindex;
    }

    // libaom: av1_twopass_postencode_update
    let base = c.pick.base;
    self.vbr_bits_off_target += base - bits;
    self.bits_left = (self.bits_left - base).max(0);
    if c.do_update_fast {
      self.vbr_bits_off_target_fast -= c.pick.fast_extra;
    }
    if self.rolling_arf_group_target_bits > i64::from(i32::MAX) - base {
      self.rolling_arf_group_target_bits = i64::from(i32::MAX);
    } else {
      self.rolling_arf_group_target_bits += base;
    }
    self.rolling_arf_group_actual_bits += bits;
    self.rate_error_estimate = if self.total_actual_bits != 0 {
      ((self.vbr_bits_off_target * 100) / self.total_actual_bits)
        .clamp(-100, 100) as i32
    } else {
      0
    };
    if !src_alt_ref {
      let pyramid_level = c.depth.clamp(0, MAX_ARF_LAYERS as i32) as usize;
      for abq in &mut self.active_best_quality[pyramid_level..] {
        *abq = qindex;
      }
    }
    if !key {
      self.kf_group_bits -= base;
      self.last_kfgroup_zeromotion_pct = self.kf_zeromotion_pct;
    }
    self.kf_group_bits = self.kf_group_bits.max(0);
    if !src_alt_ref && self.rolling_target_bits > 0 {
      let minq_adj_limit = MINQ_ADJ_LIMIT;
      let maxq_adj_limit = self.worst_quality - self.active_worst_quality;
      if self.rolling_actual_bits < self.rolling_target_bits {
        let pct_error =
          ((self.rolling_target_bits - self.rolling_actual_bits) * 100)
            / self.rolling_target_bits;
        if pct_error >= i64::from(RATE_ERR_TOL) && self.rate_error_estimate > 0
        {
          self.extend_minq += 1;
        }
        self.extend_maxq -= 1;
      } else if self.rolling_actual_bits > self.rolling_target_bits {
        let pct_error =
          ((self.rolling_actual_bits - self.rolling_target_bits) * 100)
            / self.rolling_target_bits;
        if pct_error >= i64::from(RATE_ERR_TOL) && self.rate_error_estimate < 0
        {
          self.extend_maxq += 1;
        }
        self.extend_minq -= 1;
      } else if bits > 2 * base && bits > 2 * self.avg_frame_bandwidth {
        self.extend_maxq += 1;
      } else if self.rolling_target_bits > self.rolling_actual_bits {
        self.extend_maxq -= 1;
      }
      self.extend_minq =
        self.extend_minq.clamp(-minq_adj_limit, minq_adj_limit);
      self.extend_maxq = self.extend_maxq.clamp(0, maxq_adj_limit.max(0));
      if !c.update.kf_gf_arf() && !src_alt_ref {
        let fast_extra_thresh = base / HIGH_UNDERSHOOT_RATIO;
        if bits < fast_extra_thresh {
          self.vbr_bits_off_target_fast += fast_extra_thresh - bits;
          self.vbr_bits_off_target_fast =
            self.vbr_bits_off_target_fast.min(4 * self.avg_frame_bandwidth);
        }
      }
    }

    // libaom: update_rc_counts
    if c.show && self.frames_to_key != 0 {
      self.cur_index += 1;
      self.frames_since_key += 1;
      self.frames_to_key -= 1;
    }
    self.gf_frame_index += 1;
    if c.show {
      self.frame_number += 1;
    }
  }

  /// Runs a show-existing frame at `pos` of `bits` bits through the
  ///  second-pass flow.
  pub(crate) fn show_existing(&mut self, pos: usize, bits: i64) {
    self.begin_frame(pos, true);
    let q = self.last_coded_q;
    self.postencode(q, bits);
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn fp(coded: f64) -> FirstPassStats {
    FirstPassStats {
      weight: 1.0,
      intra_error: coded * 4.0,
      coded_error: coded,
      sr_coded_error: coded * 1.2,
      pcnt_inter: 0.9,
      pcnt_motion: 0.5,
      ..Default::default()
    }
  }

  fn record(n: usize) -> Vec<RCFrameMetrics> {
    // I, then groups of hidden P, hidden B0, B1, SEF, B1, SEF.
    let mut r = vec![RCFrameMetrics {
      log_scale_q24: 0,
      fti: FRAME_SUBTYPE_I,
      show_frame: true,
      fp: Some(fp(100.0)),
    }];
    let mut shown = 1;
    while shown + 4 <= n {
      for &(fti, show) in &[
        (FRAME_SUBTYPE_P, false),
        (FRAME_SUBTYPE_B0, false),
        (FRAME_SUBTYPE_B1, true),
        (FRAME_SUBTYPE_SEF, true),
        (FRAME_SUBTYPE_B1, true),
        (FRAME_SUBTYPE_SEF, true),
      ] {
        r.push(RCFrameMetrics {
          log_scale_q24: 0,
          fti,
          show_frame: show,
          fp: if fti == FRAME_SUBTYPE_SEF { None } else { Some(fp(50.0)) },
        });
      }
      shown += 4;
    }
    r
  }

  #[test]
  fn aom_minq_luts_monotonic() {
    let l = MinqLuts::new(8, false);
    for i in 1..256 {
      assert!(l.inter[i] >= l.inter[i - 1]);
      assert!(l.kf_low[i] <= i as i32);
    }
    assert_eq!(l.inter[0], 0);
  }

  #[test]
  fn aom_groups_map_to_libaom_entries() {
    let r = record(9);
    let a = AomPass2::new(&r, 640, 360, 8, 20000, 240, 1, 255).unwrap();
    assert_eq!(a.stats.len(), 9);
    assert_eq!(a.groups.len(), 2);
    let e: Vec<Update> = a.groups[0].entries.iter().map(|e| e.0).collect();
    assert_eq!(
      e,
      [
        Update::Kf,
        Update::Arf,
        Update::IntnlArf,
        Update::Lf,
        Update::IntnlOverlay,
        Update::Lf,
        Update::Overlay
      ]
    );
    assert_eq!(a.groups[0].interval, 5);
    assert_eq!(a.groups[1].interval, 4);
    assert_eq!(a.groups[0].max_layer_depth, 3);
    assert_eq!(a.groups[0].kf.as_ref().unwrap().0, 9);
  }

  #[test]
  fn aom_closest_qindex_brackets_target() {
    let r = record(5);
    let a = AomPass2::new(&r, 640, 360, 8, 20000, 240, 1, 255).unwrap();
    let c = Cur {
      update: Update::Lf,
      depth: 6,
      pick: AomPick {
        q: 0,
        bottom: 1,
        top: 255,
        active_worst: 255,
        base: 0,
        target: 0,
        fast_extra: 0,
      },
      do_update_fast: false,
      show: true,
    };
    for target in [1000i64, 10_000, 100_000] {
      let q = a.regulate_q(&c, target, 1, 255);
      let desired = ((target as u64) << 9) / a.mbs as u64;
      let bpm = |q| a.bits_per_mb(false, q, 0.7) as u64;
      assert!(q == 255 || bpm(q) <= desired || bpm(q + 1) <= desired);
      assert!(q == 1 || bpm(q - 1) >= desired || bpm(q) >= desired);
    }
  }

  #[test]
  fn aom_rate_correction_factor_moves_toward_actual() {
    let r = record(5);
    let mut a = AomPass2::new(&r, 640, 360, 8, 20000, 240, 1, 255).unwrap();
    let c = Cur {
      update: Update::Lf,
      depth: 6,
      pick: AomPick {
        q: 100,
        bottom: 1,
        top: 255,
        active_worst: 255,
        base: 0,
        target: 0,
        fast_extra: 0,
      },
      do_update_fast: false,
      show: true,
    };
    let proj = a.estimate_bits_at_q(false, 100, 0.7);
    a.update_rate_correction_factors(&c, 100, proj * 4);
    let up = a.rate_correction_factors[INTER_NORMAL];
    assert!(up > 0.7 && up < 2.8);
    a.rate_correction_factors[INTER_NORMAL] = 0.7;
    a.update_rate_correction_factors(&c, 100, proj / 4);
    let down = a.rate_correction_factors[INTER_NORMAL];
    assert!(down < 0.7 && down > 0.175);
  }

  #[test]
  fn aom_whole_record_spends_by_targets() {
    let r = record(33);
    let mut a = AomPass2::new(&r, 640, 360, 8, 20000, 240, 1, 255).unwrap();
    let mut total_base = 0;
    for (pos, m) in r.iter().enumerate() {
      if m.fti == FRAME_SUBTYPE_SEF {
        a.show_existing(pos, SEF_BITS);
        continue;
      }
      a.begin_frame(pos, m.show_frame);
      let p = a.current_pick().unwrap();
      assert!(p.bottom <= p.q && p.q <= p.top.max(p.q));
      total_base += p.base;
      a.postencode(p.q, p.target.max(1));
    }
    // Every frame's allocation comes out of the bits of the record.
    assert!(total_base <= 20000 * 33);
    assert!(total_base > 20000 * 33 / 2);
  }
}
