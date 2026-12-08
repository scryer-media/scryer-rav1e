// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::*;
use std::marker::PhantomData;

pub const CDF_LEN_MAX: usize = 16;

#[derive(Clone)]
pub struct CDFContextCheckpoint {
  small: usize,
  large: usize,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CDFContext {
  pub comp_bwd_ref_cdf: [[[u16; 2]; BWD_REFS - 1]; REF_CONTEXTS],
  pub comp_mode_cdf: [[u16; 2]; COMP_INTER_CONTEXTS],
  pub comp_ref_cdf: [[[u16; 2]; FWD_REFS - 1]; REF_CONTEXTS],
  pub comp_ref_type_cdf: [[u16; 2]; COMP_REF_TYPE_CONTEXTS],
  pub compound_idx_cdf: [[u16; 2]; COMP_INDEX_CONTEXTS],
  pub comp_group_idx_cdf: [[u16; 2]; COMP_GROUP_IDX_CONTEXTS],
  pub compound_type_cdf: [[u16; 2]; BlockSize::BLOCK_SIZES_ALL],
  pub interintra_cdf: [[u16; 2]; BLOCK_SIZE_GROUPS],
  pub wedge_interintra_cdf: [[u16; 2]; BlockSize::BLOCK_SIZES_ALL],
  pub dc_sign_cdf: [[[u16; 2]; DC_SIGN_CONTEXTS]; PLANE_TYPES],
  pub drl_cdfs: [[u16; 2]; DRL_MODE_CONTEXTS],
  pub eob_extra_cdf:
    [[[[u16; 2]; EOB_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub filter_intra_cdfs: [[u16; 2]; BlockSize::BLOCK_SIZES_ALL],
  pub intra_inter_cdfs: [[u16; 2]; INTRA_INTER_CONTEXTS],
  pub lrf_sgrproj_cdf: [u16; 2],
  pub lrf_wiener_cdf: [u16; 2],
  pub newmv_cdf: [[u16; 2]; NEWMV_MODE_CONTEXTS],
  pub obmc_cdf: [[u16; 2]; BlockSize::BLOCK_SIZES_ALL],
  pub palette_uv_mode_cdfs: [[u16; 2]; PALETTE_UV_MODE_CONTEXTS],
  pub palette_y_mode_cdfs:
    [[[u16; 2]; PALETTE_Y_MODE_CONTEXTS]; PALETTE_BSIZE_CTXS],
  pub refmv_cdf: [[u16; 2]; REFMV_MODE_CONTEXTS],
  pub single_ref_cdfs: [[[u16; 2]; SINGLE_REFS - 1]; REF_CONTEXTS],
  pub skip_mode_cdfs: [[u16; 2]; SKIP_MODE_CONTEXTS],
  pub skip_cdfs: [[u16; 2]; SKIP_CONTEXTS],
  pub txb_skip_cdf: [[[u16; 2]; TXB_SKIP_CONTEXTS]; TxSize::TX_SIZES],
  pub txfm_partition_cdf: [[u16; 2]; TXFM_PARTITION_CONTEXTS],
  pub zeromv_cdf: [[u16; 2]; GLOBALMV_MODE_CONTEXTS],
  pub tx_size_8x8_cdf: [[u16; MAX_TX_DEPTH]; TX_SIZE_CONTEXTS],
  pub inter_tx_3_cdf: [[u16; 2]; TX_SIZE_SQR_CONTEXTS],
  pub palette_color_2_cdf:
    [[[u16; 2]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],
  pub palette_color_3_cdf:
    [[[u16; 3]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],
  pub palette_color_4_cdf:
    [[[u16; 4]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],

  pub coeff_base_eob_cdf:
    [[[[u16; 3]; SIG_COEF_CONTEXTS_EOB]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub lrf_switchable_cdf: [u16; 3],
  pub motion_mode_cdf: [[u16; 3]; BlockSize::BLOCK_SIZES_ALL],
  pub switchable_interp_cdf:
    [[u16; SWITCHABLE_FILTERS]; SWITCHABLE_FILTER_CONTEXTS],
  pub tx_size_cdf: [[[u16; MAX_TX_DEPTH + 1]; TX_SIZE_CONTEXTS]; BIG_TX_CATS],

  pub coeff_base_cdf:
    [[[[u16; 4]; SIG_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub coeff_br_cdf:
    [[[[u16; BR_CDF_SIZE]; LEVEL_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  pub deblock_delta_cdf: [u16; DELTA_LF_PROBS + 1],
  pub deblock_delta_multi_cdf: [[u16; DELTA_LF_PROBS + 1]; FRAME_LF_COUNT],
  pub partition_w8_cdf: [[u16; 4]; PARTITION_TYPES],
  // Small-log CDFs (len <= 4) must precede the large ones: a large-log
  // entry copies CDF_LEN_MAX values and would overwrite a following small CDF.
  pub interintra_mode_cdf: [[u16;
    crate::predict::InterIntraMode::INTERINTRA_MODES as usize];
    BLOCK_SIZE_GROUPS],

  pub filter_intra_mode_cdf: [u16; crate::predict::FilterIntraMode::ALL.len()],
  pub eob_flag_cdf16: [[[u16; 5]; 2]; PLANE_TYPES],
  pub intra_tx_2_cdf: [[[u16; 5]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],

  pub eob_flag_cdf32: [[[u16; 6]; 2]; PLANE_TYPES],

  pub angle_delta_cdf: [[u16; 2 * MAX_ANGLE_DELTA + 1]; DIRECTIONAL_MODES],
  pub eob_flag_cdf64: [[[u16; 7]; 2]; PLANE_TYPES],
  pub intra_tx_1_cdf: [[[u16; 7]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],

  pub cfl_sign_cdf: [u16; CFL_JOINT_SIGNS],
  pub compound_mode_cdf: [[u16; INTER_COMPOUND_MODES]; INTER_MODE_CONTEXTS],
  pub eob_flag_cdf128: [[[u16; 8]; 2]; PLANE_TYPES],
  pub spatial_segmentation_cdfs: [[u16; 8]; 3],
  pub partition_w128_cdf: [[u16; 8]; PARTITION_TYPES],

  pub eob_flag_cdf256: [[[u16; 9]; 2]; PLANE_TYPES],

  pub eob_flag_cdf512: [[[u16; 10]; 2]; PLANE_TYPES],
  pub partition_cdf: [[u16; EXT_PARTITION_TYPES]; 3 * PARTITION_TYPES],

  pub eob_flag_cdf1024: [[[u16; 11]; 2]; PLANE_TYPES],

  pub inter_tx_2_cdf: [[u16; 12]; TX_SIZE_SQR_CONTEXTS],

  pub palette_size_cdf:
    [[[u16; PALETTE_SIZES]; PALETTE_BSIZE_CTXS]; PLANE_TYPES],
  pub palette_color_5_cdf:
    [[[u16; 5]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],
  pub palette_color_6_cdf:
    [[[u16; 6]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],
  pub palette_color_7_cdf:
    [[[u16; 7]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],
  pub palette_color_8_cdf:
    [[[u16; 8]; PALETTE_COLOR_INDEX_CONTEXTS]; PLANE_TYPES],

  pub kf_y_cdf: [[[u16; INTRA_MODES]; KF_MODE_CONTEXTS]; KF_MODE_CONTEXTS],
  pub y_mode_cdf: [[u16; INTRA_MODES]; BLOCK_SIZE_GROUPS],
  pub uv_mode_cdf: [[u16; INTRA_MODES]; INTRA_MODES],

  pub uv_mode_cfl_cdf: [[u16; UV_INTRA_MODES]; INTRA_MODES],

  pub cfl_alpha_cdf: [[u16; CFL_ALPHABET_SIZE]; CFL_ALPHA_CONTEXTS],
  pub inter_tx_1_cdf: [[u16; TX_TYPES]; TX_SIZE_SQR_CONTEXTS],
  pub wedge_idx_cdf: [[u16; 16]; BlockSize::BLOCK_SIZES_ALL],

  pub nmv_context: NMVContext,

  // Appended last so the offsets of every other CDF stay unchanged.
  pub delta_q_cdf: [u16; DELTA_Q_PROBS + 1],
}

pub struct CDFOffset<const CDF_LEN: usize> {
  offset: usize,
  phantom: PhantomData<[u16; CDF_LEN]>,
}

impl CDFContext {
  pub fn new(quantizer: u8) -> CDFContext {
    let qctx = match quantizer {
      0..=20 => 0,
      21..=60 => 1,
      61..=120 => 2,
      _ => 3,
    };
    CDFContext {
      partition_w8_cdf: default_partition_w8_cdf,
      partition_w128_cdf: default_partition_w128_cdf,
      partition_cdf: default_partition_cdf,
      kf_y_cdf: default_kf_y_mode_cdf,
      y_mode_cdf: default_if_y_mode_cdf,
      uv_mode_cdf: default_uv_mode_cdf,
      uv_mode_cfl_cdf: default_uv_mode_cfl_cdf,
      cfl_sign_cdf: default_cfl_sign_cdf,
      cfl_alpha_cdf: default_cfl_alpha_cdf,
      newmv_cdf: default_newmv_cdf,
      obmc_cdf: default_obmc_cdf,
      motion_mode_cdf: default_motion_mode_cdf,
      zeromv_cdf: default_zeromv_cdf,
      refmv_cdf: default_refmv_cdf,
      intra_tx_2_cdf: default_intra_tx_2_cdf,
      intra_tx_1_cdf: default_intra_tx_1_cdf,
      inter_tx_3_cdf: default_inter_tx_3_cdf,
      inter_tx_2_cdf: default_inter_tx_2_cdf,
      inter_tx_1_cdf: default_inter_tx_1_cdf,
      tx_size_8x8_cdf: default_tx_size_8x8_cdf,
      tx_size_cdf: default_tx_size_cdf,
      txfm_partition_cdf: default_txfm_partition_cdf,
      skip_mode_cdfs: default_skip_mode_cdfs,
      skip_cdfs: default_skip_cdfs,
      intra_inter_cdfs: default_intra_inter_cdf,
      angle_delta_cdf: default_angle_delta_cdf,
      filter_intra_cdfs: default_filter_intra_cdfs,
      filter_intra_mode_cdf: default_filter_intra_mode_cdf,
      palette_y_mode_cdfs: default_palette_y_mode_cdfs,
      palette_uv_mode_cdfs: default_palette_uv_mode_cdfs,
      palette_size_cdf: default_palette_size_cdf,
      palette_color_2_cdf: default_palette_color_2_cdf,
      palette_color_3_cdf: default_palette_color_3_cdf,
      palette_color_4_cdf: default_palette_color_4_cdf,
      palette_color_5_cdf: default_palette_color_5_cdf,
      palette_color_6_cdf: default_palette_color_6_cdf,
      palette_color_7_cdf: default_palette_color_7_cdf,
      palette_color_8_cdf: default_palette_color_8_cdf,
      comp_mode_cdf: default_comp_mode_cdf,
      comp_ref_type_cdf: default_comp_ref_type_cdf,
      comp_ref_cdf: default_comp_ref_cdf,
      comp_bwd_ref_cdf: default_comp_bwdref_cdf,
      single_ref_cdfs: default_single_ref_cdf,
      drl_cdfs: default_drl_cdf,
      switchable_interp_cdf: default_switchable_interp_cdf,
      compound_mode_cdf: default_compound_mode_cdf,
      compound_idx_cdf: default_compound_idx_cdfs,
      comp_group_idx_cdf: default_comp_group_idx_cdfs,
      compound_type_cdf: default_compound_type_cdf,
      wedge_idx_cdf: default_wedge_idx_cdf,
      interintra_cdf: default_interintra_cdf,
      interintra_mode_cdf: default_interintra_mode_cdf,
      wedge_interintra_cdf: default_wedge_interintra_cdf,
      nmv_context: default_nmv_context,
      deblock_delta_multi_cdf: default_delta_lf_multi_cdf,
      deblock_delta_cdf: default_delta_lf_cdf,
      delta_q_cdf: default_delta_q_cdf,
      spatial_segmentation_cdfs: default_spatial_pred_seg_tree_cdf,
      lrf_switchable_cdf: default_switchable_restore_cdf,
      lrf_sgrproj_cdf: default_sgrproj_restore_cdf,
      lrf_wiener_cdf: default_wiener_restore_cdf,

      // lv_map
      txb_skip_cdf: av1_default_txb_skip_cdfs[qctx],
      dc_sign_cdf: av1_default_dc_sign_cdfs[qctx],
      eob_extra_cdf: av1_default_eob_extra_cdfs[qctx],

      eob_flag_cdf16: av1_default_eob_multi16_cdfs[qctx],
      eob_flag_cdf32: av1_default_eob_multi32_cdfs[qctx],
      eob_flag_cdf64: av1_default_eob_multi64_cdfs[qctx],
      eob_flag_cdf128: av1_default_eob_multi128_cdfs[qctx],
      eob_flag_cdf256: av1_default_eob_multi256_cdfs[qctx],
      eob_flag_cdf512: av1_default_eob_multi512_cdfs[qctx],
      eob_flag_cdf1024: av1_default_eob_multi1024_cdfs[qctx],

      coeff_base_eob_cdf: av1_default_coeff_base_eob_multi_cdfs[qctx],
      coeff_base_cdf: av1_default_coeff_base_multi_cdfs[qctx],
      coeff_br_cdf: av1_default_coeff_lps_multi_cdfs[qctx],
    }
  }

  pub fn reset_counts(&mut self) {
    macro_rules! reset_1d {
      ($field:expr) => {
        let r = $field.last_mut().unwrap();
        *r = 0;
      };
    }
    macro_rules! reset_2d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_1d!(x);
        }
      };
    }
    macro_rules! reset_3d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_2d!(x);
        }
      };
    }
    macro_rules! reset_4d {
      ($field:expr) => {
        for x in $field.iter_mut() {
          reset_3d!(x);
        }
      };
    }

    reset_2d!(self.partition_w8_cdf);
    reset_2d!(self.partition_w128_cdf);
    reset_2d!(self.partition_cdf);

    reset_3d!(self.kf_y_cdf);
    reset_2d!(self.y_mode_cdf);

    reset_2d!(self.uv_mode_cdf);
    reset_2d!(self.uv_mode_cfl_cdf);
    reset_1d!(self.cfl_sign_cdf);
    reset_2d!(self.cfl_alpha_cdf);
    reset_2d!(self.newmv_cdf);
    reset_2d!(self.obmc_cdf);
    reset_2d!(self.motion_mode_cdf);
    reset_2d!(self.zeromv_cdf);
    reset_2d!(self.refmv_cdf);

    reset_3d!(self.intra_tx_2_cdf);
    reset_3d!(self.intra_tx_1_cdf);

    reset_2d!(self.inter_tx_3_cdf);
    reset_2d!(self.inter_tx_2_cdf);
    reset_2d!(self.inter_tx_1_cdf);

    reset_2d!(self.tx_size_8x8_cdf);
    reset_3d!(self.tx_size_cdf);

    reset_2d!(self.txfm_partition_cdf);

    reset_2d!(self.skip_mode_cdfs);
    reset_2d!(self.skip_cdfs);
    reset_2d!(self.intra_inter_cdfs);
    reset_2d!(self.angle_delta_cdf);
    reset_2d!(self.filter_intra_cdfs);
    reset_1d!(self.filter_intra_mode_cdf);
    reset_3d!(self.palette_y_mode_cdfs);
    reset_2d!(self.palette_uv_mode_cdfs);
    reset_3d!(self.palette_size_cdf);
    reset_3d!(self.palette_color_2_cdf);
    reset_3d!(self.palette_color_3_cdf);
    reset_3d!(self.palette_color_4_cdf);
    reset_3d!(self.palette_color_5_cdf);
    reset_3d!(self.palette_color_6_cdf);
    reset_3d!(self.palette_color_7_cdf);
    reset_3d!(self.palette_color_8_cdf);
    reset_2d!(self.comp_mode_cdf);
    reset_2d!(self.comp_ref_type_cdf);
    reset_3d!(self.comp_ref_cdf);
    reset_3d!(self.comp_bwd_ref_cdf);
    reset_3d!(self.single_ref_cdfs);
    reset_2d!(self.drl_cdfs);
    reset_2d!(self.switchable_interp_cdf);
    reset_2d!(self.compound_mode_cdf);
    reset_2d!(self.compound_idx_cdf);
    reset_2d!(self.comp_group_idx_cdf);
    reset_2d!(self.compound_type_cdf);
    reset_2d!(self.wedge_idx_cdf);
    reset_2d!(self.interintra_cdf);
    reset_2d!(self.interintra_mode_cdf);
    reset_2d!(self.wedge_interintra_cdf);
    reset_2d!(self.deblock_delta_multi_cdf);
    reset_1d!(self.deblock_delta_cdf);
    reset_1d!(self.delta_q_cdf);
    reset_2d!(self.spatial_segmentation_cdfs);
    reset_1d!(self.lrf_switchable_cdf);
    reset_1d!(self.lrf_sgrproj_cdf);
    reset_1d!(self.lrf_wiener_cdf);

    reset_1d!(self.nmv_context.joints_cdf);
    for i in 0..2 {
      reset_1d!(self.nmv_context.comps[i].classes_cdf);
      reset_2d!(self.nmv_context.comps[i].class0_fp_cdf);
      reset_1d!(self.nmv_context.comps[i].fp_cdf);
      reset_1d!(self.nmv_context.comps[i].sign_cdf);
      reset_1d!(self.nmv_context.comps[i].class0_hp_cdf);
      reset_1d!(self.nmv_context.comps[i].hp_cdf);
      reset_1d!(self.nmv_context.comps[i].class0_cdf);
      reset_2d!(self.nmv_context.comps[i].bits_cdf);
    }

    // lv_map
    reset_3d!(self.txb_skip_cdf);
    reset_3d!(self.dc_sign_cdf);
    reset_4d!(self.eob_extra_cdf);

    reset_3d!(self.eob_flag_cdf16);
    reset_3d!(self.eob_flag_cdf32);
    reset_3d!(self.eob_flag_cdf64);
    reset_3d!(self.eob_flag_cdf128);
    reset_3d!(self.eob_flag_cdf256);
    reset_3d!(self.eob_flag_cdf512);
    reset_3d!(self.eob_flag_cdf1024);

    reset_4d!(self.coeff_base_eob_cdf);
    reset_4d!(self.coeff_base_cdf);
    reset_4d!(self.coeff_br_cdf);
  }

  /// # Panics
  ///
  /// - If any of the CDF arrays are uninitialized.
  ///   This should never happen and indicates a development error.
  pub fn build_map(&self) -> Vec<(&'static str, usize, usize)> {
    use std::mem::size_of_val;

    let partition_w8_cdf_start =
      self.partition_w8_cdf.first().unwrap().as_ptr() as usize;
    let partition_w8_cdf_end =
      partition_w8_cdf_start + size_of_val(&self.partition_w8_cdf);
    let partition_w128_cdf_start =
      self.partition_w128_cdf.first().unwrap().as_ptr() as usize;
    let partition_w128_cdf_end =
      partition_w128_cdf_start + size_of_val(&self.partition_w128_cdf);
    let partition_cdf_start =
      self.partition_cdf.first().unwrap().as_ptr() as usize;
    let partition_cdf_end =
      partition_cdf_start + size_of_val(&self.partition_cdf);
    let kf_y_cdf_start = self.kf_y_cdf.first().unwrap().as_ptr() as usize;
    let kf_y_cdf_end = kf_y_cdf_start + size_of_val(&self.kf_y_cdf);
    let y_mode_cdf_start = self.y_mode_cdf.first().unwrap().as_ptr() as usize;
    let y_mode_cdf_end = y_mode_cdf_start + size_of_val(&self.y_mode_cdf);
    let uv_mode_cdf_start =
      self.uv_mode_cdf.first().unwrap().as_ptr() as usize;
    let uv_mode_cdf_end = uv_mode_cdf_start + size_of_val(&self.uv_mode_cdf);
    let uv_mode_cfl_cdf_start =
      self.uv_mode_cfl_cdf.first().unwrap().as_ptr() as usize;
    let uv_mode_cfl_cdf_end =
      uv_mode_cfl_cdf_start + size_of_val(&self.uv_mode_cfl_cdf);
    let cfl_sign_cdf_start = self.cfl_sign_cdf.as_ptr() as usize;
    let cfl_sign_cdf_end =
      cfl_sign_cdf_start + size_of_val(&self.cfl_sign_cdf);
    let cfl_alpha_cdf_start =
      self.cfl_alpha_cdf.first().unwrap().as_ptr() as usize;
    let cfl_alpha_cdf_end =
      cfl_alpha_cdf_start + size_of_val(&self.cfl_alpha_cdf);
    let newmv_cdf_start = self.newmv_cdf.first().unwrap().as_ptr() as usize;
    let newmv_cdf_end = newmv_cdf_start + size_of_val(&self.newmv_cdf);
    let zeromv_cdf_start = self.zeromv_cdf.first().unwrap().as_ptr() as usize;
    let zeromv_cdf_end = zeromv_cdf_start + size_of_val(&self.zeromv_cdf);
    let refmv_cdf_start = self.refmv_cdf.first().unwrap().as_ptr() as usize;
    let refmv_cdf_end = refmv_cdf_start + size_of_val(&self.refmv_cdf);
    let intra_tx_2_cdf_start =
      self.intra_tx_2_cdf.first().unwrap().as_ptr() as usize;
    let intra_tx_2_cdf_end =
      intra_tx_2_cdf_start + size_of_val(&self.intra_tx_2_cdf);
    let intra_tx_1_cdf_start =
      self.intra_tx_1_cdf.first().unwrap().as_ptr() as usize;
    let intra_tx_1_cdf_end =
      intra_tx_1_cdf_start + size_of_val(&self.intra_tx_1_cdf);
    let inter_tx_3_cdf_start =
      self.inter_tx_3_cdf.first().unwrap().as_ptr() as usize;
    let inter_tx_3_cdf_end =
      inter_tx_3_cdf_start + size_of_val(&self.inter_tx_3_cdf);
    let inter_tx_2_cdf_start =
      self.inter_tx_2_cdf.first().unwrap().as_ptr() as usize;
    let inter_tx_2_cdf_end =
      inter_tx_2_cdf_start + size_of_val(&self.inter_tx_2_cdf);
    let inter_tx_1_cdf_start =
      self.inter_tx_1_cdf.first().unwrap().as_ptr() as usize;
    let inter_tx_1_cdf_end =
      inter_tx_1_cdf_start + size_of_val(&self.inter_tx_1_cdf);
    let tx_size_8x8_cdf_start =
      self.tx_size_8x8_cdf.first().unwrap().as_ptr() as usize;
    let tx_size_8x8_cdf_end =
      tx_size_8x8_cdf_start + size_of_val(&self.tx_size_8x8_cdf);
    let tx_size_cdf_start =
      self.tx_size_cdf.first().unwrap().as_ptr() as usize;
    let tx_size_cdf_end = tx_size_cdf_start + size_of_val(&self.tx_size_cdf);
    let txfm_partition_cdf_start =
      self.txfm_partition_cdf.first().unwrap().as_ptr() as usize;
    let txfm_partition_cdf_end =
      txfm_partition_cdf_start + size_of_val(&self.txfm_partition_cdf);
    let skip_cdfs_start = self.skip_cdfs.first().unwrap().as_ptr() as usize;
    let skip_cdfs_end = skip_cdfs_start + size_of_val(&self.skip_cdfs);
    let intra_inter_cdfs_start =
      self.intra_inter_cdfs.first().unwrap().as_ptr() as usize;
    let intra_inter_cdfs_end =
      intra_inter_cdfs_start + size_of_val(&self.intra_inter_cdfs);
    let angle_delta_cdf_start =
      self.angle_delta_cdf.first().unwrap().as_ptr() as usize;
    let angle_delta_cdf_end =
      angle_delta_cdf_start + size_of_val(&self.angle_delta_cdf);
    let filter_intra_cdfs_start =
      self.filter_intra_cdfs.first().unwrap().as_ptr() as usize;
    let filter_intra_cdfs_end =
      filter_intra_cdfs_start + size_of_val(&self.filter_intra_cdfs);
    let filter_intra_mode_cdf_start =
      self.filter_intra_mode_cdf.as_ptr() as usize;
    let filter_intra_mode_cdf_end =
      filter_intra_mode_cdf_start + size_of_val(&self.filter_intra_mode_cdf);
    let palette_y_mode_cdfs_start =
      self.palette_y_mode_cdfs.first().unwrap().as_ptr() as usize;
    let palette_y_mode_cdfs_end =
      palette_y_mode_cdfs_start + size_of_val(&self.palette_y_mode_cdfs);
    let palette_uv_mode_cdfs_start =
      self.palette_uv_mode_cdfs.first().unwrap().as_ptr() as usize;
    let palette_uv_mode_cdfs_end =
      palette_uv_mode_cdfs_start + size_of_val(&self.palette_uv_mode_cdfs);
    let comp_mode_cdf_start =
      self.comp_mode_cdf.first().unwrap().as_ptr() as usize;
    let comp_mode_cdf_end =
      comp_mode_cdf_start + size_of_val(&self.comp_mode_cdf);
    let comp_ref_type_cdf_start =
      self.comp_ref_type_cdf.first().unwrap().as_ptr() as usize;
    let comp_ref_type_cdf_end =
      comp_ref_type_cdf_start + size_of_val(&self.comp_ref_type_cdf);
    let comp_ref_cdf_start =
      self.comp_ref_cdf.first().unwrap().as_ptr() as usize;
    let comp_ref_cdf_end =
      comp_ref_cdf_start + size_of_val(&self.comp_ref_cdf);
    let comp_bwd_ref_cdf_start =
      self.comp_bwd_ref_cdf.first().unwrap().as_ptr() as usize;
    let comp_bwd_ref_cdf_end =
      comp_bwd_ref_cdf_start + size_of_val(&self.comp_bwd_ref_cdf);
    let single_ref_cdfs_start =
      self.single_ref_cdfs.first().unwrap().as_ptr() as usize;
    let single_ref_cdfs_end =
      single_ref_cdfs_start + size_of_val(&self.single_ref_cdfs);
    let drl_cdfs_start = self.drl_cdfs.first().unwrap().as_ptr() as usize;
    let drl_cdfs_end = drl_cdfs_start + size_of_val(&self.drl_cdfs);
    let obmc_start = self.obmc_cdf.as_ptr() as usize;
    let obmc_end = obmc_start + size_of_val(&self.obmc_cdf);
    let motion_mode_start = self.motion_mode_cdf.as_ptr() as usize;
    let motion_mode_end =
      motion_mode_start + size_of_val(&self.motion_mode_cdf);
    let interp_start = self.switchable_interp_cdf.as_ptr() as usize;
    let interp_end = interp_start + size_of_val(&self.switchable_interp_cdf);
    let compound_mode_cdf_start =
      self.compound_mode_cdf.first().unwrap().as_ptr() as usize;
    let compound_mode_cdf_end =
      compound_mode_cdf_start + size_of_val(&self.compound_mode_cdf);
    macro_rules! span {
      ($field:ident) => {{
        let start = self.$field.first().unwrap().as_ptr() as usize;
        (stringify!($field), start, start + size_of_val(&self.$field))
      }};
    }
    let nmv_context_start = &self.nmv_context as *const NMVContext as usize;
    let nmv_context_end = nmv_context_start + size_of_val(&self.nmv_context);
    let deblock_delta_multi_cdf_start =
      self.deblock_delta_multi_cdf.first().unwrap().as_ptr() as usize;
    let deblock_delta_multi_cdf_end = deblock_delta_multi_cdf_start
      + size_of_val(&self.deblock_delta_multi_cdf);
    let deblock_delta_cdf_start = self.deblock_delta_cdf.as_ptr() as usize;
    let deblock_delta_cdf_end =
      deblock_delta_cdf_start + size_of_val(&self.deblock_delta_cdf);
    let delta_q_cdf_start = self.delta_q_cdf.as_ptr() as usize;
    let delta_q_cdf_end = delta_q_cdf_start + size_of_val(&self.delta_q_cdf);
    let spatial_segmentation_cdfs_start =
      self.spatial_segmentation_cdfs.first().unwrap().as_ptr() as usize;
    let spatial_segmentation_cdfs_end = spatial_segmentation_cdfs_start
      + size_of_val(&self.spatial_segmentation_cdfs);
    let lrf_switchable_cdf_start = self.lrf_switchable_cdf.as_ptr() as usize;
    let lrf_switchable_cdf_end =
      lrf_switchable_cdf_start + size_of_val(&self.lrf_switchable_cdf);
    let lrf_sgrproj_cdf_start = self.lrf_sgrproj_cdf.as_ptr() as usize;
    let lrf_sgrproj_cdf_end =
      lrf_sgrproj_cdf_start + size_of_val(&self.lrf_sgrproj_cdf);
    let lrf_wiener_cdf_start = self.lrf_wiener_cdf.as_ptr() as usize;
    let lrf_wiener_cdf_end =
      lrf_wiener_cdf_start + size_of_val(&self.lrf_wiener_cdf);

    let txb_skip_cdf_start =
      self.txb_skip_cdf.first().unwrap().as_ptr() as usize;
    let txb_skip_cdf_end =
      txb_skip_cdf_start + size_of_val(&self.txb_skip_cdf);
    let dc_sign_cdf_start =
      self.dc_sign_cdf.first().unwrap().as_ptr() as usize;
    let dc_sign_cdf_end = dc_sign_cdf_start + size_of_val(&self.dc_sign_cdf);
    let eob_extra_cdf_start =
      self.eob_extra_cdf.first().unwrap().as_ptr() as usize;
    let eob_extra_cdf_end =
      eob_extra_cdf_start + size_of_val(&self.eob_extra_cdf);
    let eob_flag_cdf16_start =
      self.eob_flag_cdf16.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf16_end =
      eob_flag_cdf16_start + size_of_val(&self.eob_flag_cdf16);
    let eob_flag_cdf32_start =
      self.eob_flag_cdf32.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf32_end =
      eob_flag_cdf32_start + size_of_val(&self.eob_flag_cdf32);
    let eob_flag_cdf64_start =
      self.eob_flag_cdf64.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf64_end =
      eob_flag_cdf64_start + size_of_val(&self.eob_flag_cdf64);
    let eob_flag_cdf128_start =
      self.eob_flag_cdf128.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf128_end =
      eob_flag_cdf128_start + size_of_val(&self.eob_flag_cdf128);
    let eob_flag_cdf256_start =
      self.eob_flag_cdf256.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf256_end =
      eob_flag_cdf256_start + size_of_val(&self.eob_flag_cdf256);
    let eob_flag_cdf512_start =
      self.eob_flag_cdf512.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf512_end =
      eob_flag_cdf512_start + size_of_val(&self.eob_flag_cdf512);
    let eob_flag_cdf1024_start =
      self.eob_flag_cdf1024.first().unwrap().as_ptr() as usize;
    let eob_flag_cdf1024_end =
      eob_flag_cdf1024_start + size_of_val(&self.eob_flag_cdf1024);
    let coeff_base_eob_cdf_start =
      self.coeff_base_eob_cdf.first().unwrap().as_ptr() as usize;
    let coeff_base_eob_cdf_end =
      coeff_base_eob_cdf_start + size_of_val(&self.coeff_base_eob_cdf);
    let coeff_base_cdf_start =
      self.coeff_base_cdf.first().unwrap().as_ptr() as usize;
    let coeff_base_cdf_end =
      coeff_base_cdf_start + size_of_val(&self.coeff_base_cdf);
    let coeff_br_cdf_start =
      self.coeff_br_cdf.first().unwrap().as_ptr() as usize;
    let coeff_br_cdf_end =
      coeff_br_cdf_start + size_of_val(&self.coeff_br_cdf);

    vec![
      ("partition_w8_cdf", partition_w8_cdf_start, partition_w8_cdf_end),
      ("partition_w128_cdf", partition_w128_cdf_start, partition_w128_cdf_end),
      ("partition_cdf", partition_cdf_start, partition_cdf_end),
      ("kf_y_cdf", kf_y_cdf_start, kf_y_cdf_end),
      ("y_mode_cdf", y_mode_cdf_start, y_mode_cdf_end),
      ("uv_mode_cdf", uv_mode_cdf_start, uv_mode_cdf_end),
      ("uv_mode_cfl_cdf", uv_mode_cfl_cdf_start, uv_mode_cfl_cdf_end),
      ("cfl_sign_cdf", cfl_sign_cdf_start, cfl_sign_cdf_end),
      ("cfl_alpha_cdf", cfl_alpha_cdf_start, cfl_alpha_cdf_end),
      ("newmv_cdf", newmv_cdf_start, newmv_cdf_end),
      ("zeromv_cdf", zeromv_cdf_start, zeromv_cdf_end),
      ("refmv_cdf", refmv_cdf_start, refmv_cdf_end),
      ("intra_tx_2_cdf", intra_tx_2_cdf_start, intra_tx_2_cdf_end),
      ("intra_tx_1_cdf", intra_tx_1_cdf_start, intra_tx_1_cdf_end),
      ("inter_tx_3_cdf", inter_tx_3_cdf_start, inter_tx_3_cdf_end),
      ("inter_tx_2_cdf", inter_tx_2_cdf_start, inter_tx_2_cdf_end),
      ("inter_tx_1_cdf", inter_tx_1_cdf_start, inter_tx_1_cdf_end),
      ("tx_size_8x8_cdf", tx_size_8x8_cdf_start, tx_size_8x8_cdf_end),
      ("tx_size_cdf", tx_size_cdf_start, tx_size_cdf_end),
      ("txfm_partition_cdf", txfm_partition_cdf_start, txfm_partition_cdf_end),
      ("skip_cdfs", skip_cdfs_start, skip_cdfs_end),
      ("intra_inter_cdfs", intra_inter_cdfs_start, intra_inter_cdfs_end),
      ("angle_delta_cdf", angle_delta_cdf_start, angle_delta_cdf_end),
      ("filter_intra_cdfs", filter_intra_cdfs_start, filter_intra_cdfs_end),
      (
        "filter_intra_mode_cdf",
        filter_intra_mode_cdf_start,
        filter_intra_mode_cdf_end,
      ),
      (
        "palette_y_mode_cdfs",
        palette_y_mode_cdfs_start,
        palette_y_mode_cdfs_end,
      ),
      (
        "palette_uv_mode_cdfs",
        palette_uv_mode_cdfs_start,
        palette_uv_mode_cdfs_end,
      ),
      ("comp_mode_cdf", comp_mode_cdf_start, comp_mode_cdf_end),
      ("comp_ref_type_cdf", comp_ref_type_cdf_start, comp_ref_type_cdf_end),
      ("comp_ref_cdf", comp_ref_cdf_start, comp_ref_cdf_end),
      ("comp_bwd_ref_cdf", comp_bwd_ref_cdf_start, comp_bwd_ref_cdf_end),
      ("single_ref_cdfs", single_ref_cdfs_start, single_ref_cdfs_end),
      ("drl_cdfs", drl_cdfs_start, drl_cdfs_end),
      ("switchable_interp_cdf", interp_start, interp_end),
      ("obmc_cdf", obmc_start, obmc_end),
      ("motion_mode_cdf", motion_mode_start, motion_mode_end),
      ("compound_mode_cdf", compound_mode_cdf_start, compound_mode_cdf_end),
      span!(compound_idx_cdf),
      span!(comp_group_idx_cdf),
      span!(compound_type_cdf),
      span!(wedge_idx_cdf),
      span!(interintra_cdf),
      span!(interintra_mode_cdf),
      span!(wedge_interintra_cdf),
      span!(palette_size_cdf),
      span!(palette_color_2_cdf),
      span!(palette_color_3_cdf),
      span!(palette_color_4_cdf),
      span!(palette_color_5_cdf),
      span!(palette_color_6_cdf),
      span!(palette_color_7_cdf),
      span!(palette_color_8_cdf),
      ("nmv_context", nmv_context_start, nmv_context_end),
      (
        "deblock_delta_multi_cdf",
        deblock_delta_multi_cdf_start,
        deblock_delta_multi_cdf_end,
      ),
      ("deblock_delta_cdf", deblock_delta_cdf_start, deblock_delta_cdf_end),
      ("delta_q_cdf", delta_q_cdf_start, delta_q_cdf_end),
      (
        "spatial_segmentation_cdfs",
        spatial_segmentation_cdfs_start,
        spatial_segmentation_cdfs_end,
      ),
      ("lrf_switchable_cdf", lrf_switchable_cdf_start, lrf_switchable_cdf_end),
      ("lrf_sgrproj_cdf", lrf_sgrproj_cdf_start, lrf_sgrproj_cdf_end),
      ("lrf_wiener_cdf", lrf_wiener_cdf_start, lrf_wiener_cdf_end),
      ("txb_skip_cdf", txb_skip_cdf_start, txb_skip_cdf_end),
      ("dc_sign_cdf", dc_sign_cdf_start, dc_sign_cdf_end),
      ("eob_extra_cdf", eob_extra_cdf_start, eob_extra_cdf_end),
      ("eob_flag_cdf16", eob_flag_cdf16_start, eob_flag_cdf16_end),
      ("eob_flag_cdf32", eob_flag_cdf32_start, eob_flag_cdf32_end),
      ("eob_flag_cdf64", eob_flag_cdf64_start, eob_flag_cdf64_end),
      ("eob_flag_cdf128", eob_flag_cdf128_start, eob_flag_cdf128_end),
      ("eob_flag_cdf256", eob_flag_cdf256_start, eob_flag_cdf256_end),
      ("eob_flag_cdf512", eob_flag_cdf512_start, eob_flag_cdf512_end),
      ("eob_flag_cdf1024", eob_flag_cdf1024_start, eob_flag_cdf1024_end),
      ("coeff_base_eob_cdf", coeff_base_eob_cdf_start, coeff_base_eob_cdf_end),
      ("coeff_base_cdf", coeff_base_cdf_start, coeff_base_cdf_end),
      ("coeff_br_cdf", coeff_br_cdf_start, coeff_br_cdf_end),
    ]
  }

  pub fn offset<const CDF_LEN: usize>(
    &self, cdf: *const [u16; CDF_LEN],
  ) -> CDFOffset<CDF_LEN> {
    CDFOffset {
      offset: cdf as usize - self as *const _ as usize,
      phantom: PhantomData,
    }
  }
}

impl fmt::Debug for CDFContext {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "CDFContext contains too many numbers to print :-(")
  }
}

macro_rules! symbol_with_update {
  ($self:ident, $w:ident, $s:expr, $cdf:expr) => {
    let cdf = $self.fc.offset($cdf);
    $w.symbol_with_update($s, cdf, &mut $self.fc_log, &mut $self.fc);
    symbol_with_update!($self, $cdf);
  };
  ($self:ident, $cdf:expr) => {
    #[cfg(feature = "desync_finder")]
    {
      let cdf: &[_] = $cdf;
      if let Some(map) = $self.fc_map.as_ref() {
        map.lookup(cdf.as_ptr() as usize);
      }
    }
  };
}

#[derive(Clone)]
pub struct ContextWriterCheckpoint {
  pub fc: CDFContextCheckpoint,
  pub bc: BlockContextCheckpoint,
}

struct CDFContextLogPartition<const CDF_LEN_MAX_PLUS_1: usize> {
  pub data: Vec<[u16; CDF_LEN_MAX_PLUS_1]>,
}

impl<const CDF_LEN_MAX_PLUS_1: usize>
  CDFContextLogPartition<CDF_LEN_MAX_PLUS_1>
{
  fn new(capacity: usize) -> Self {
    Self { data: Vec::with_capacity(capacity) }
  }
  #[inline(always)]
  fn push<const CDF_LEN: usize>(
    &mut self, fc: &mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &mut [u16; CDF_LEN] {
    debug_assert!(CDF_LEN < CDF_LEN_MAX_PLUS_1);
    debug_assert!(cdf.offset <= u16::MAX.into());
    // SAFETY: Maintain an invariant of non-zero spare capacity, so that
    // branching may be deferred until writes are issued. Benchmarks indicate
    // this is faster than first testing capacity and possibly reallocating.
    unsafe {
      let len = self.data.len();
      let new_len = len + 1;
      let capacity = self.data.capacity();
      debug_assert!(new_len <= capacity);
      let dst = self.data.as_mut_ptr().add(len) as *mut u16;
      let base = fc as *mut _ as *mut u8;
      let src = base.add(cdf.offset) as *const u16;
      dst.copy_from_nonoverlapping(src, CDF_LEN_MAX_PLUS_1 - 1);
      *dst.add(CDF_LEN_MAX_PLUS_1 - 1) = cdf.offset as u16;
      self.data.set_len(new_len);
      if CDF_LEN_MAX_PLUS_1 > capacity.wrapping_sub(new_len) {
        self.data.reserve(CDF_LEN_MAX_PLUS_1);
      }
      let cdf = base.add(cdf.offset) as *mut [u16; CDF_LEN];
      &mut *cdf
    }
  }
  #[inline(always)]
  fn rollback(&mut self, fc: &mut CDFContext, checkpoint: usize) {
    let base = fc as *mut _ as *mut u8;
    let mut len = self.data.len();
    // SAFETY: We use unchecked pointers here for performance.
    // Since we know the length, we can ensure not to go OOB.
    unsafe {
      let mut src = self.data.as_mut_ptr().add(len);
      while len > checkpoint {
        len -= 1;
        src = src.sub(1);
        let src = src as *mut u16;
        let offset = *src.add(CDF_LEN_MAX_PLUS_1 - 1) as usize;
        let dst = base.add(offset) as *mut u16;
        dst.copy_from_nonoverlapping(src, CDF_LEN_MAX_PLUS_1 - 1);
      }
      self.data.set_len(len);
    }
  }
}

const CDF_LEN_SMALL: usize = 4;

pub struct CDFContextLog {
  small: CDFContextLogPartition<{ CDF_LEN_SMALL + 1 }>,
  large: CDFContextLogPartition<{ CDF_LEN_MAX + 1 }>,
}

impl Default for CDFContextLog {
  fn default() -> Self {
    Self {
      small: CDFContextLogPartition::new(1 << 16),
      large: CDFContextLogPartition::new(1 << 9),
    }
  }
}

impl CDFContextLog {
  fn checkpoint(&self) -> CDFContextCheckpoint {
    CDFContextCheckpoint {
      small: self.small.data.len(),
      large: self.large.data.len(),
    }
  }
  #[inline(always)]
  pub fn push<const CDF_LEN: usize>(
    &mut self, fc: &mut CDFContext, cdf: CDFOffset<CDF_LEN>,
  ) -> &mut [u16; CDF_LEN] {
    if CDF_LEN <= CDF_LEN_SMALL {
      self.small.push(fc, cdf)
    } else {
      self.large.push(fc, cdf)
    }
  }
  #[inline(always)]
  pub fn rollback(
    &mut self, fc: &mut CDFContext, checkpoint: &CDFContextCheckpoint,
  ) {
    self.small.rollback(fc, checkpoint.small);
    self.large.rollback(fc, checkpoint.large);
  }
  pub fn clear(&mut self) {
    self.small.data.clear();
    self.large.data.clear();
  }
}

pub struct ContextWriter<'a> {
  pub bc: BlockContext<'a>,
  pub fc: &'a mut CDFContext,
  pub fc_log: CDFContextLog,
  /// Coefficient rate tables, refreshed from `fc` once per superblock.
  pub(crate) coeff_costs: Option<Box<CoeffCosts>>,
  #[cfg(feature = "desync_finder")]
  pub fc_map: Option<FieldMap>, // For debugging purposes
}

impl<'a> ContextWriter<'a> {
  #[allow(clippy::let_and_return)]
  pub fn new(fc: &'a mut CDFContext, bc: BlockContext<'a>) -> Self {
    let fc_log = CDFContextLog::default();
    #[allow(unused_mut)]
    let mut cw = ContextWriter {
      bc,
      fc,
      fc_log,
      coeff_costs: None,
      #[cfg(feature = "desync_finder")]
      fc_map: Default::default(),
    };
    #[cfg(feature = "desync_finder")]
    {
      if std::env::var_os("RAV1E_DEBUG").is_some() {
        cw.fc_map = Some(FieldMap { map: cw.fc.build_map() });
      }
    }

    cw
  }

  pub const fn cdf_element_prob(cdf: &[u16], element: usize) -> u16 {
    (if element > 0 { cdf[element - 1] } else { 32768 })
      - (if element + 1 < cdf.len() { cdf[element] } else { 0 })
  }

  pub fn checkpoint(
    &self, tile_bo: &TileBlockOffset, chroma_sampling: ChromaSampling,
  ) -> ContextWriterCheckpoint {
    ContextWriterCheckpoint {
      fc: self.fc_log.checkpoint(),
      bc: self.bc.checkpoint(tile_bo, chroma_sampling),
    }
  }

  pub fn rollback(&mut self, checkpoint: &ContextWriterCheckpoint) {
    self.fc_log.rollback(self.fc, &checkpoint.fc);
    self.bc.rollback(&checkpoint.bc);
    #[cfg(feature = "desync_finder")]
    {
      if self.fc_map.is_some() {
        self.fc_map = Some(FieldMap { map: self.fc.build_map() });
      }
    }
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use std::mem::size_of;

  /// Every CDF in the context as (name, offset in u16, length).
  fn cdf_layout(fc: &CDFContext) -> Vec<(&'static str, usize, usize)> {
    fn add<const N: usize>(
      out: &mut Vec<(&'static str, usize, usize)>, fc: &CDFContext,
      name: &'static str, cdfs: &[[u16; N]],
    ) {
      let base = fc as *const CDFContext as usize;
      for cdf in cdfs {
        out.push((name, (cdf.as_ptr() as usize - base) / 2, N));
      }
    }
    let mut out = Vec::new();
    let o = &mut out;
    add(o, fc, "comp_bwd_ref_cdf", fc.comp_bwd_ref_cdf.as_flattened());
    add(o, fc, "comp_mode_cdf", &fc.comp_mode_cdf);
    add(o, fc, "comp_ref_cdf", fc.comp_ref_cdf.as_flattened());
    add(o, fc, "comp_ref_type_cdf", &fc.comp_ref_type_cdf);
    add(o, fc, "dc_sign_cdf", fc.dc_sign_cdf.as_flattened());
    add(o, fc, "drl_cdfs", &fc.drl_cdfs);
    add(
      o,
      fc,
      "eob_extra_cdf",
      fc.eob_extra_cdf.as_flattened().as_flattened(),
    );
    add(o, fc, "filter_intra_cdfs", &fc.filter_intra_cdfs);
    add(o, fc, "intra_inter_cdfs", &fc.intra_inter_cdfs);
    add(o, fc, "lrf_sgrproj_cdf", std::slice::from_ref(&fc.lrf_sgrproj_cdf));
    add(o, fc, "lrf_wiener_cdf", std::slice::from_ref(&fc.lrf_wiener_cdf));
    add(o, fc, "newmv_cdf", &fc.newmv_cdf);
    add(o, fc, "obmc_cdf", &fc.obmc_cdf);
    add(o, fc, "palette_uv_mode_cdfs", &fc.palette_uv_mode_cdfs);
    add(o, fc, "palette_y_mode_cdfs", fc.palette_y_mode_cdfs.as_flattened());
    add(o, fc, "palette_size_cdf", fc.palette_size_cdf.as_flattened());
    add(o, fc, "palette_color_2_cdf", fc.palette_color_2_cdf.as_flattened());
    add(o, fc, "palette_color_3_cdf", fc.palette_color_3_cdf.as_flattened());
    add(o, fc, "palette_color_4_cdf", fc.palette_color_4_cdf.as_flattened());
    add(o, fc, "palette_color_5_cdf", fc.palette_color_5_cdf.as_flattened());
    add(o, fc, "palette_color_6_cdf", fc.palette_color_6_cdf.as_flattened());
    add(o, fc, "palette_color_7_cdf", fc.palette_color_7_cdf.as_flattened());
    add(o, fc, "palette_color_8_cdf", fc.palette_color_8_cdf.as_flattened());
    add(o, fc, "refmv_cdf", &fc.refmv_cdf);
    add(o, fc, "single_ref_cdfs", fc.single_ref_cdfs.as_flattened());
    add(o, fc, "skip_mode_cdfs", &fc.skip_mode_cdfs);
    add(o, fc, "skip_cdfs", &fc.skip_cdfs);
    add(o, fc, "txb_skip_cdf", fc.txb_skip_cdf.as_flattened());
    add(o, fc, "txfm_partition_cdf", &fc.txfm_partition_cdf);
    add(o, fc, "zeromv_cdf", &fc.zeromv_cdf);
    add(o, fc, "tx_size_8x8_cdf", &fc.tx_size_8x8_cdf);
    add(o, fc, "inter_tx_3_cdf", &fc.inter_tx_3_cdf);
    add(
      o,
      fc,
      "coeff_base_eob_cdf",
      fc.coeff_base_eob_cdf.as_flattened().as_flattened(),
    );
    add(
      o,
      fc,
      "lrf_switchable_cdf",
      std::slice::from_ref(&fc.lrf_switchable_cdf),
    );
    add(o, fc, "motion_mode_cdf", &fc.motion_mode_cdf);
    add(o, fc, "switchable_interp_cdf", &fc.switchable_interp_cdf);
    add(o, fc, "tx_size_cdf", fc.tx_size_cdf.as_flattened());
    add(
      o,
      fc,
      "coeff_base_cdf",
      fc.coeff_base_cdf.as_flattened().as_flattened(),
    );
    add(o, fc, "coeff_br_cdf", fc.coeff_br_cdf.as_flattened().as_flattened());
    add(
      o,
      fc,
      "deblock_delta_cdf",
      std::slice::from_ref(&fc.deblock_delta_cdf),
    );
    add(o, fc, "deblock_delta_multi_cdf", &fc.deblock_delta_multi_cdf);
    add(o, fc, "partition_w8_cdf", &fc.partition_w8_cdf);
    add(o, fc, "eob_flag_cdf16", fc.eob_flag_cdf16.as_flattened());
    add(
      o,
      fc,
      "filter_intra_mode_cdf",
      std::slice::from_ref(&fc.filter_intra_mode_cdf),
    );
    add(o, fc, "intra_tx_2_cdf", fc.intra_tx_2_cdf.as_flattened());
    add(o, fc, "eob_flag_cdf32", fc.eob_flag_cdf32.as_flattened());
    add(o, fc, "angle_delta_cdf", &fc.angle_delta_cdf);
    add(o, fc, "eob_flag_cdf64", fc.eob_flag_cdf64.as_flattened());
    add(o, fc, "intra_tx_1_cdf", fc.intra_tx_1_cdf.as_flattened());
    add(o, fc, "cfl_sign_cdf", std::slice::from_ref(&fc.cfl_sign_cdf));
    add(o, fc, "compound_mode_cdf", &fc.compound_mode_cdf);
    add(o, fc, "compound_idx_cdf", &fc.compound_idx_cdf);
    add(o, fc, "comp_group_idx_cdf", &fc.comp_group_idx_cdf);
    add(o, fc, "compound_type_cdf", &fc.compound_type_cdf);
    add(o, fc, "interintra_cdf", &fc.interintra_cdf);
    add(o, fc, "wedge_interintra_cdf", &fc.wedge_interintra_cdf);
    add(o, fc, "interintra_mode_cdf", &fc.interintra_mode_cdf);
    add(o, fc, "wedge_idx_cdf", &fc.wedge_idx_cdf);
    add(o, fc, "eob_flag_cdf128", fc.eob_flag_cdf128.as_flattened());
    add(o, fc, "spatial_segmentation_cdfs", &fc.spatial_segmentation_cdfs);
    add(o, fc, "partition_w128_cdf", &fc.partition_w128_cdf);
    add(o, fc, "eob_flag_cdf256", fc.eob_flag_cdf256.as_flattened());
    add(o, fc, "eob_flag_cdf512", fc.eob_flag_cdf512.as_flattened());
    add(o, fc, "partition_cdf", &fc.partition_cdf);
    add(o, fc, "eob_flag_cdf1024", fc.eob_flag_cdf1024.as_flattened());
    add(o, fc, "inter_tx_2_cdf", &fc.inter_tx_2_cdf);
    add(o, fc, "kf_y_cdf", fc.kf_y_cdf.as_flattened());
    add(o, fc, "y_mode_cdf", &fc.y_mode_cdf);
    add(o, fc, "uv_mode_cdf", &fc.uv_mode_cdf);
    add(o, fc, "uv_mode_cfl_cdf", &fc.uv_mode_cfl_cdf);
    add(o, fc, "cfl_alpha_cdf", &fc.cfl_alpha_cdf);
    add(o, fc, "inter_tx_1_cdf", &fc.inter_tx_1_cdf);
    let nmv = &fc.nmv_context;
    add(o, fc, "nmv.joints_cdf", std::slice::from_ref(&nmv.joints_cdf));
    for c in &nmv.comps {
      add(o, fc, "nmv.sign_cdf", std::slice::from_ref(&c.sign_cdf));
      add(o, fc, "nmv.class0_hp_cdf", std::slice::from_ref(&c.class0_hp_cdf));
      add(o, fc, "nmv.hp_cdf", std::slice::from_ref(&c.hp_cdf));
      add(o, fc, "nmv.class0_cdf", std::slice::from_ref(&c.class0_cdf));
      add(o, fc, "nmv.bits_cdf", &c.bits_cdf);
      add(o, fc, "nmv.class0_fp_cdf", &c.class0_fp_cdf);
      add(o, fc, "nmv.fp_cdf", std::slice::from_ref(&c.fp_cdf));
      add(o, fc, "nmv.classes_cdf", std::slice::from_ref(&c.classes_cdf));
    }
    add(o, fc, "delta_q_cdf", std::slice::from_ref(&fc.delta_q_cdf));
    out.sort_by_key(|&(_, offset, _)| offset);
    out
  }

  // The small log restores before the large one, so a large CDF's
  // CDF_LEN_MAX window must never cover a small CDF: the large restore
  // would put back that small CDF's value from the large CDF's log time.
  #[test]
  fn cdf_rollback_windows() {
    let fc = CDFContext::new(0);
    let layout = cdf_layout(&fc);
    let total = size_of::<CDFContext>() / 2;
    // The NMV padding keeps the last window of each classes_cdf and of
    // joints_cdf inside the context.
    let padding = (CDF_LEN_MAX - MV_JOINTS) + 2 * (CDF_LEN_MAX - MV_CLASSES);
    let listed: usize = layout.iter().map(|&(_, _, len)| len).sum();
    assert!(listed + padding == total, "a CDF is missing from the layout");
    for pair in layout.windows(2) {
      let ((a, ao, al), (b, bo, _)) = (pair[0], pair[1]);
      assert!(ao + al <= bo, "{a} overlaps {b}");
    }
    for &(name, offset, len) in &layout {
      let window =
        if len <= CDF_LEN_SMALL { CDF_LEN_SMALL } else { CDF_LEN_MAX };
      assert!(offset + window <= total, "{name} window passes the end");
      if len > CDF_LEN_SMALL {
        for &(small, s, _) in layout.iter().filter(|&&(_, s, l)| {
          l <= CDF_LEN_SMALL && s > offset && s < offset + CDF_LEN_MAX
        }) {
          panic!(
            "small {small} at {s} lies in the window of {name} at {offset}"
          );
        }
      }
    }
  }

  // A small CDF next to a large one returns to its checkpoint value after
  // both are updated in either order and rolled back.
  #[test]
  fn cdf_rollback_restores_mixed_sizes() {
    let mut fc = CDFContext::new(0);
    let before = fc;
    let mut log = CDFContextLog::default();
    let checkpoint = log.checkpoint();
    let nmv = &fc.nmv_context as *const NMVContext as usize;
    let base = &fc as *const CDFContext as usize;
    let classes = CDFOffset::<MV_CLASSES> {
      offset: nmv - base
        + std::mem::offset_of!(NMVContext, comps)
        + std::mem::offset_of!(NMVComponent, classes_cdf),
      phantom: PhantomData,
    };
    let sign = || CDFOffset::<2> {
      offset: nmv - base
        + std::mem::offset_of!(NMVContext, comps)
        + size_of::<NMVComponent>(),
      phantom: PhantomData,
    };
    log.push(&mut fc, sign())[0] ^= 0x55;
    log.push(&mut fc, classes)[0] ^= 0x55;
    log.push(&mut fc, sign())[0] ^= 0x2a;
    log.rollback(&mut fc, &checkpoint);
    let as_u16 = |c: &CDFContext| unsafe {
      std::slice::from_raw_parts(
        c as *const CDFContext as *const u16,
        size_of::<CDFContext>() / 2,
      )
      .to_vec()
    };
    assert!(as_u16(&fc) == as_u16(&before));
  }
}
