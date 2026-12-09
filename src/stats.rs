// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::partition::BlockSize;
use crate::predict::PREDICTION_MODES;
use crate::serialize::{Deserialize, Serialize};
use crate::transform::TX_TYPES;

#[cfg(feature = "serialize")]
use serde_big_array::BigArray;

use std::ops::{Add, AddAssign};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncoderStats {
  /// Switchable filter selections on axes with fractional motion in any plane.
  #[serde(default)]
  pub interp_filter_counts: [usize; 3],
  /// Switchable inter blocks with integer or fractional luma motion, respectively.
  #[serde(default)]
  pub interp_motion_counts: [usize; 2],
  /// Coded inter frames using regular, smooth, sharp, or switchable filters.
  /// Packet statistics cover the displayed frame. A show-existing packet
  /// contributes no new frame header choice.
  #[serde(default)]
  pub interp_frame_counts: [usize; 4],
  #[cfg(test)]
  #[serde(skip)]
  pub(crate) interp_filter_masks: [u16; 2],
  #[cfg(test)]
  #[serde(skip)]
  pub(crate) inferred_global_modes: u8,
  /// Stores count of pixels belonging to each block size in this frame
  pub block_size_counts: [usize; BlockSize::BLOCK_SIZES_ALL],
  /// Stores count of pixels belonging to skip blocks in this frame
  pub skip_block_count: usize,
  /// Stores count of pixels belonging to each transform type in this frame
  pub tx_type_counts: [usize; TX_TYPES],
  /// Stores count of pixels belonging to each luma prediction mode in this frame
  #[serde(with = "BigArray")]
  pub luma_pred_mode_counts: [usize; PREDICTION_MODES],
  /// Stores count of pixels belonging to each chroma prediction mode in this frame
  #[serde(with = "BigArray")]
  pub chroma_pred_mode_counts: [usize; PREDICTION_MODES],
  #[cfg(test)]
  #[serde(skip)]
  pub(crate) cdef_indices_used: u8,
  #[cfg(test)]
  #[serde(skip)]
  pub(crate) perceptual_distortion: u64,
  #[cfg(test)]
  #[serde(skip)]
  pub(crate) filter_intra_blocks: [usize; 5],
  #[cfg(test)]
  #[serde(skip)]
  pub(crate) filter_intra_split_blocks: usize,
  #[cfg(test)]
  #[serde(skip)]
  pub(crate) filter_intra_cfl_blocks: usize,
}

impl Default for EncoderStats {
  fn default() -> Self {
    let luma_pred_mode_counts = [0; PREDICTION_MODES];
    let chroma_pred_mode_counts = [0; PREDICTION_MODES];
    EncoderStats {
      interp_filter_counts: [0; 3],
      interp_motion_counts: [0; 2],
      interp_frame_counts: [0; 4],
      #[cfg(test)]
      interp_filter_masks: [0; 2],
      #[cfg(test)]
      inferred_global_modes: 0,
      block_size_counts: [0; BlockSize::BLOCK_SIZES_ALL],
      skip_block_count: 0,
      tx_type_counts: [0; TX_TYPES],
      luma_pred_mode_counts,
      chroma_pred_mode_counts,
      #[cfg(test)]
      cdef_indices_used: 0,
      #[cfg(test)]
      perceptual_distortion: 0,
      #[cfg(test)]
      filter_intra_blocks: [0; 5],
      #[cfg(test)]
      filter_intra_split_blocks: 0,
      #[cfg(test)]
      filter_intra_cfl_blocks: 0,
    }
  }
}

impl Add<&Self> for EncoderStats {
  type Output = Self;

  fn add(self, rhs: &EncoderStats) -> Self::Output {
    let mut lhs = self;
    lhs += rhs;
    lhs
  }
}

impl AddAssign<&Self> for EncoderStats {
  fn add_assign(&mut self, rhs: &EncoderStats) {
    for (s, v) in
      self.block_size_counts.iter_mut().zip(rhs.block_size_counts.iter())
    {
      *s += v;
    }
    for (s, v) in self
      .chroma_pred_mode_counts
      .iter_mut()
      .zip(rhs.chroma_pred_mode_counts.iter())
    {
      *s += v;
    }
    for (s, v) in self
      .luma_pred_mode_counts
      .iter_mut()
      .zip(rhs.luma_pred_mode_counts.iter())
    {
      *s += v;
    }
    for (s, v) in self.tx_type_counts.iter_mut().zip(rhs.tx_type_counts.iter())
    {
      *s += v;
    }
    self.skip_block_count += rhs.skip_block_count;
    for (s, v) in
      self.interp_motion_counts.iter_mut().zip(rhs.interp_motion_counts)
    {
      *s += v;
    }
    for (s, v) in
      self.interp_filter_counts.iter_mut().zip(rhs.interp_filter_counts)
    {
      *s += v;
    }
    for (s, v) in
      self.interp_frame_counts.iter_mut().zip(rhs.interp_frame_counts)
    {
      *s += v;
    }
    #[cfg(test)]
    {
      self.inferred_global_modes |= rhs.inferred_global_modes;
      for (mask, other) in
        self.interp_filter_masks.iter_mut().zip(rhs.interp_filter_masks)
      {
        *mask |= other;
      }
      self.cdef_indices_used |= rhs.cdef_indices_used;
      self.perceptual_distortion += rhs.perceptual_distortion;
    }
    #[cfg(test)]
    {
      self.filter_intra_split_blocks += rhs.filter_intra_split_blocks;
      self.filter_intra_cfl_blocks += rhs.filter_intra_cfl_blocks;
    }
    #[cfg(test)]
    for (count, extra) in
      self.filter_intra_blocks.iter_mut().zip(rhs.filter_intra_blocks)
    {
      *count += extra;
    }
  }
}
