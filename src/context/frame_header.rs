// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use super::*;

impl CDFContext {
  // rather than test writing and rolling back the cdf, we just count Q8 bits using the current cdf
  pub fn count_lrf_switchable<W: Writer>(
    &self, w: &W, rs: &TileRestorationState, filter: RestorationFilter,
    pli: usize,
  ) -> u32 {
    match filter {
      RestorationFilter::None => w.symbol_bits(0, &self.lrf_switchable_cdf),
      RestorationFilter::Wiener { coeffs } => {
        // Does *not* use 'RESTORE_WIENER' but rather just '1'
        let rp = &rs.planes[pli];
        let mut bits = w.symbol_bits(1, &self.lrf_switchable_cdf);
        let first_coeff = if pli == 0 { 0 } else { 1 };
        for pass in 0..2 {
          for i in first_coeff..3 {
            bits += w.count_signed_subexp_with_ref(
              coeffs[pass][i] as i32,
              WIENER_TAPS_MIN[i] as i32,
              WIENER_TAPS_MAX[i] as i32 + 1,
              WIENER_TAPS_K[i] as u8,
              rp.wiener_ref[pass][i] as i32,
            );
          }
        }
        bits
      }
      RestorationFilter::Sgrproj { set, xqd } => {
        // Does *not* use 'RESTORE_SGRPROJ' but rather just '2'
        let rp = &rs.planes[pli];
        let mut bits = w.symbol_bits(2, &self.lrf_switchable_cdf)
          + ((SGRPROJ_PARAMS_BITS as u32) << OD_BITRES);
        for i in 0..2 {
          let s = SGRPROJ_PARAMS_S[set as usize][i];
          let min = SGRPROJ_XQD_MIN[i] as i32;
          let max = SGRPROJ_XQD_MAX[i] as i32;
          if s > 0 {
            bits += w.count_signed_subexp_with_ref(
              xqd[i] as i32,
              min,
              max + 1,
              SGRPROJ_PRJ_SUBEXP_K,
              rp.sgrproj_ref[i] as i32,
            );
          }
        }
        bits
      }
    }
  }
}

impl ContextWriter<'_> {
  fn get_ref_frame_ctx_b0(&self, bo: TileBlockOffset) -> usize {
    let ref_counts = self.bc.blocks[bo].neighbors_ref_counts;

    let fwd_cnt = ref_counts[LAST_FRAME.to_index()]
      + ref_counts[LAST2_FRAME.to_index()]
      + ref_counts[LAST3_FRAME.to_index()]
      + ref_counts[GOLDEN_FRAME.to_index()];

    let bwd_cnt = ref_counts[BWDREF_FRAME.to_index()]
      + ref_counts[ALTREF2_FRAME.to_index()]
      + ref_counts[ALTREF_FRAME.to_index()];

    ContextWriter::ref_count_ctx(fwd_cnt, bwd_cnt)
  }

  /// # Panics
  ///
  /// - If the `comp_mode` setting does not match the reference mode and size.
  pub fn write_ref_frames<T: Pixel, W: Writer>(
    &mut self, w: &mut W, fi: &FrameInvariants<T>, bo: TileBlockOffset,
  ) {
    let rf = self.bc.blocks[bo].ref_frames;
    let sz = self.bc.blocks[bo].n4_w.min(self.bc.blocks[bo].n4_h);

    /* TODO: Handle multiple references */
    let comp_mode = self.bc.blocks[bo].has_second_ref();

    if fi.reference_mode != ReferenceMode::SINGLE && sz >= 2 {
      let ctx = self.get_comp_mode_ctx(bo);
      let cdf = &self.fc.comp_mode_cdf[ctx];
      symbol_with_update!(self, w, comp_mode as u32, cdf);
    } else {
      assert!(!comp_mode);
    }

    if comp_mode {
      let comp_ref_type: u32 = 1; // bidir
      let ctx = self.get_comp_ref_type_ctx(bo);
      let cdf = &self.fc.comp_ref_type_cdf[ctx];
      symbol_with_update!(self, w, comp_ref_type, cdf);

      if comp_ref_type == 0 {
        unimplemented!();
      } else {
        let compref = rf[0] == GOLDEN_FRAME || rf[0] == LAST3_FRAME;
        let ctx = self.get_pred_ctx_ll2_or_l3gld(bo);
        let cdf = &self.fc.comp_ref_cdf[ctx][0];
        symbol_with_update!(self, w, compref as u32, cdf);
        if !compref {
          let compref_p1 = rf[0] == LAST2_FRAME;
          let ctx = self.get_pred_ctx_last_or_last2(bo);
          let cdf = &self.fc.comp_ref_cdf[ctx][1];
          symbol_with_update!(self, w, compref_p1 as u32, cdf);
        } else {
          let compref_p2 = rf[0] == GOLDEN_FRAME;
          let ctx = self.get_pred_ctx_last3_or_gold(bo);
          let cdf = &self.fc.comp_ref_cdf[ctx][2];
          symbol_with_update!(self, w, compref_p2 as u32, cdf);
        }
        let comp_bwdref = rf[1] == ALTREF_FRAME;
        let ctx = self.get_pred_ctx_brfarf2_or_arf(bo);
        let cdf = &self.fc.comp_bwd_ref_cdf[ctx][0];
        symbol_with_update!(self, w, comp_bwdref as u32, cdf);
        if !comp_bwdref {
          let comp_bwdref_p1 = rf[1] == ALTREF2_FRAME;
          let ctx = self.get_pred_ctx_brf_or_arf2(bo);
          let cdf = &self.fc.comp_bwd_ref_cdf[ctx][1];
          symbol_with_update!(self, w, comp_bwdref_p1 as u32, cdf);
        }
      }
    } else {
      let b0_ctx = self.get_ref_frame_ctx_b0(bo);
      let b0 = rf[0] != NONE_FRAME && rf[0].is_bwd_ref();

      let cdf = &self.fc.single_ref_cdfs[b0_ctx][0];
      symbol_with_update!(self, w, b0 as u32, cdf);
      if b0 {
        let b1_ctx = self.get_pred_ctx_brfarf2_or_arf(bo);
        let b1 = rf[0] == ALTREF_FRAME;

        let cdf = &self.fc.single_ref_cdfs[b1_ctx][1];
        symbol_with_update!(self, w, b1 as u32, cdf);
        if !b1 {
          let b5_ctx = self.get_pred_ctx_brf_or_arf2(bo);
          let b5 = rf[0] == ALTREF2_FRAME;

          let cdf = &self.fc.single_ref_cdfs[b5_ctx][5];
          symbol_with_update!(self, w, b5 as u32, cdf);
        }
      } else {
        let b2_ctx = self.get_pred_ctx_ll2_or_l3gld(bo);
        let b2 = rf[0] == LAST3_FRAME || rf[0] == GOLDEN_FRAME;

        let cdf = &self.fc.single_ref_cdfs[b2_ctx][2];
        symbol_with_update!(self, w, b2 as u32, cdf);
        if !b2 {
          let b3_ctx = self.get_pred_ctx_last_or_last2(bo);
          let b3 = rf[0] != LAST_FRAME;

          let cdf = &self.fc.single_ref_cdfs[b3_ctx][3];
          symbol_with_update!(self, w, b3 as u32, cdf);
        } else {
          let b4_ctx = self.get_pred_ctx_last3_or_gold(bo);
          let b4 = rf[0] != LAST3_FRAME;

          let cdf = &self.fc.single_ref_cdfs[b4_ctx][4];
          symbol_with_update!(self, w, b4 as u32, cdf);
        }
      }
    }
  }

  pub fn count_lrf_switchable<W: Writer>(
    &self, w: &W, rs: &TileRestorationState, filter: RestorationFilter,
    pli: usize,
  ) -> u32 {
    self.fc.count_lrf_switchable(w, rs, filter, pli)
  }

  /// # Panics
  ///
  /// - If the LRF has already been written for this superblock
  pub fn write_lrf<W: Writer>(
    &mut self, w: &mut W, rs: &mut TileRestorationStateMut,
    sbo: TileSuperBlockOffset, pli: usize,
  ) {
    let rp = &mut rs.planes[pli];
    if let Some(filter) = rp.restoration_unit(sbo, true).map(|ru| ru.filter) {
      match filter {
        RestorationFilter::None => match rp.rp_cfg.lrf_type {
          RESTORE_WIENER => {
            let cdf = &self.fc.lrf_wiener_cdf;
            symbol_with_update!(self, w, 0, cdf);
          }
          RESTORE_SGRPROJ => {
            let cdf = &self.fc.lrf_sgrproj_cdf;
            symbol_with_update!(self, w, 0, cdf);
          }
          RESTORE_SWITCHABLE => {
            let cdf = &self.fc.lrf_switchable_cdf;
            symbol_with_update!(self, w, 0, cdf);
          }
          RESTORE_NONE => {}
          _ => unreachable!(),
        },
        RestorationFilter::Sgrproj { set, xqd } => {
          match rp.rp_cfg.lrf_type {
            RESTORE_SGRPROJ => {
              let cdf = &self.fc.lrf_sgrproj_cdf;
              symbol_with_update!(self, w, 1, cdf);
            }
            RESTORE_SWITCHABLE => {
              // Does *not* write 'RESTORE_SGRPROJ'
              let cdf = &self.fc.lrf_switchable_cdf;
              symbol_with_update!(self, w, 2, cdf);
            }
            _ => unreachable!(),
          }
          w.literal(SGRPROJ_PARAMS_BITS, set as u32);
          for i in 0..2 {
            let s = SGRPROJ_PARAMS_S[set as usize][i];
            let min = SGRPROJ_XQD_MIN[i] as i32;
            let max = SGRPROJ_XQD_MAX[i] as i32;
            if s > 0 {
              w.write_signed_subexp_with_ref(
                xqd[i] as i32,
                min,
                max + 1,
                SGRPROJ_PRJ_SUBEXP_K,
                rp.sgrproj_ref[i] as i32,
              );
              rp.sgrproj_ref[i] = xqd[i];
            } else {
              // Nothing written, just update the reference
              if i == 0 {
                assert!(xqd[i] == 0);
                rp.sgrproj_ref[0] = 0;
              } else {
                rp.sgrproj_ref[1] = 95; // LOL at spec.  The result is always 95.
              }
            }
          }
        }
        RestorationFilter::Wiener { coeffs } => {
          match rp.rp_cfg.lrf_type {
            RESTORE_WIENER => {
              let cdf = &self.fc.lrf_wiener_cdf;
              symbol_with_update!(self, w, 1, cdf);
            }
            RESTORE_SWITCHABLE => {
              // Does *not* write 'RESTORE_WIENER'
              let cdf = &self.fc.lrf_switchable_cdf;
              symbol_with_update!(self, w, 1, cdf);
            }
            _ => unreachable!(),
          }
          for pass in 0..2 {
            let first_coeff = if pli == 0 {
              0
            } else {
              assert!(coeffs[pass][0] == 0);
              1
            };
            for i in first_coeff..3 {
              let min = WIENER_TAPS_MIN[i] as i32;
              let max = WIENER_TAPS_MAX[i] as i32;
              w.write_signed_subexp_with_ref(
                coeffs[pass][i] as i32,
                min,
                max + 1,
                (i + 1) as u8,
                rp.wiener_ref[pass][i] as i32,
              );
              rp.wiener_ref[pass][i] = coeffs[pass][i];
            }
          }
        }
      }
    }
  }

  pub fn write_cdef<W: Writer>(
    &mut self, w: &mut W, strength_index: u8, bits: u8,
  ) {
    w.literal(bits, strength_index as u32);
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::ec::{WriterCounter, WriterEncoder};

  // Vertical taps then horizontal taps per unit; `None` codes no filter.
  const UNITS: [Option<[i8; 6]>; 6] = [
    Some([3, -7, 15, 3, -7, 15]),
    Some([10, -23, 46, -5, 8, -17]),
    None,
    Some([0, 2, 30, 1, -12, 20]),
    Some([-5, 8, -17, 10, -23, 46]),
    Some([4, -6, 14, 2, -9, 18]),
  ];

  fn filter(u: Option<[i8; 6]>, chroma: bool) -> RestorationFilter {
    match u {
      None => RestorationFilter::None,
      Some(t) => {
        let mut coeffs = [[t[0], t[1], t[2]], [t[3], t[4], t[5]]];
        if chroma {
          coeffs[0][0] = 0;
          coeffs[1][0] = 0;
        }
        RestorationFilter::Wiener { coeffs }
      }
    }
  }

  fn write_units(lrf_type: u8, pli: usize) -> (Vec<u8>, u32) {
    let plane = |t| RestorationPlane::new(t, 64, 0, 0, 6, 1, 0, 6, 1);
    let mut rs = RestorationState {
      planes: [plane(lrf_type), plane(lrf_type), plane(lrf_type)],
    };
    for (u, &unit) in UNITS.iter().enumerate() {
      rs.planes[pli].units[0][u].filter = filter(unit, pli > 0);
    }
    let mut frame = FrameBlocks::new(1, 1);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(100);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    let mut w = WriterEncoder::new();
    let mut counted = 0;
    {
      let mut trs = TileRestorationStateMut::new(
        &mut rs,
        PlaneSuperBlockOffset(SuperBlockOffset { x: 0, y: 0 }),
        6,
        1,
      );
      for u in 0..UNITS.len() {
        if lrf_type == RESTORE_SWITCHABLE {
          let f = filter(UNITS[u], pli > 0);
          counted += cw.count_lrf_switchable(
            &WriterCounter::new(),
            &trs.as_const(),
            f,
            pli,
          );
        }
        cw.write_lrf(
          &mut w,
          &mut trs,
          TileSuperBlockOffset(SuperBlockOffset { x: u, y: 0 }),
          pli,
        );
      }
    }
    (w.done(), counted)
  }

  // Bytes from libaom's aom_write_symbol and
  // aom_write_primitive_refsubexpfin over the same units.
  #[test]
  fn lrf_wiener_writer_matches_libaom() {
    let expect: [(u8, usize, &[u8]); 4] = [
      (
        RESTORE_WIENER,
        0,
        &[
          90, 120, 41, 19, 123, 34, 241, 18, 225, 1, 171, 124, 125, 67, 142,
          57, 251, 94, 72, 9, 106, 150, 166, 128,
        ],
      ),
      (
        RESTORE_WIENER,
        1,
        &[
          90, 122, 152, 28, 132, 242, 235, 171, 69, 105, 112, 241, 175, 34,
          33, 72, 164,
        ],
      ),
      (
        RESTORE_SWITCHABLE,
        0,
        &[
          73, 240, 18, 20, 221, 165, 121, 41, 142, 121, 225, 122, 50, 130, 97,
          62, 127, 61, 72, 38, 209, 211, 185, 112,
        ],
      ),
      (
        RESTORE_SWITCHABLE,
        1,
        &[
          73, 241, 36, 32, 147, 25, 144, 234, 117, 243, 246, 224, 158, 163,
          216, 121, 57, 128,
        ],
      ),
    ];
    for (lrf_type, pli, bytes) in expect {
      let (out, _) = write_units(lrf_type, pli);
      std::assert_eq!(out, bytes, "lrf_type {lrf_type} plane {pli}");
    }
  }

  // The switchable count follows the coded references the writer updates.
  #[test]
  fn lrf_wiener_switchable_count_is_positive() {
    for pli in 0..2 {
      let (_, counted) = write_units(RESTORE_SWITCHABLE, pli);
      assert!(counted > 0);
    }
  }

  #[test]
  fn lrf_cdfs_roll_back() {
    let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    let mut frame = FrameBlocks::new(1, 1);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(100);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    let mut w = WriterCounter::new();
    let checkpoint = cw.checkpoint(&bo, ChromaSampling::Cs420);
    let wiener = cw.fc.lrf_wiener_cdf;
    let sgrproj = cw.fc.lrf_sgrproj_cdf;
    let switchable = cw.fc.lrf_switchable_cdf;
    for s in 0..6 {
      symbol_with_update!(cw, w, s & 1, &cw.fc.lrf_wiener_cdf);
      symbol_with_update!(cw, w, (s + 1) & 1, &cw.fc.lrf_sgrproj_cdf);
      symbol_with_update!(cw, w, s % 3, &cw.fc.lrf_switchable_cdf);
    }
    for s in 0..8 {
      symbol_with_update!(cw, w, s, &cw.fc.cfl_sign_cdf);
      symbol_with_update!(cw, w, s, &cw.fc.compound_mode_cdf[0]);
    }
    std::assert_ne!(cw.fc.lrf_switchable_cdf, switchable);
    cw.rollback(&checkpoint);
    std::assert_eq!(cw.fc.lrf_wiener_cdf, wiener);
    std::assert_eq!(cw.fc.lrf_sgrproj_cdf, sgrproj);
    std::assert_eq!(cw.fc.lrf_switchable_cdf, switchable);
  }
}
