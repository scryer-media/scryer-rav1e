use super::*;
use crate::ec::OD_BITRES;
use crate::predict::PredictionMode;

/// Fractional bits used for coefficient decisions, as in AV1_PROB_COST_SHIFT.
pub(crate) const COEFF_RATE_BITS: u8 = 9;

// libaom: av1_cost_symbol, av1_prob_cost (1/512 bit).
const PROB_COST: [u16; 128] = [
  512, 506, 501, 495, 489, 484, 478, 473, 467, 462, 456, 451, 446, 441, 435,
  430, 425, 420, 415, 410, 405, 400, 395, 390, 385, 380, 375, 371, 366, 361,
  356, 352, 347, 343, 338, 333, 329, 324, 320, 316, 311, 307, 302, 298, 294,
  289, 285, 281, 277, 273, 268, 264, 260, 256, 252, 248, 244, 240, 236, 232,
  228, 224, 220, 216, 212, 209, 205, 201, 197, 194, 190, 186, 182, 179, 175,
  171, 168, 164, 161, 157, 153, 150, 146, 143, 139, 136, 132, 129, 125, 122,
  119, 115, 112, 109, 105, 102, 99, 95, 92, 89, 86, 82, 79, 76, 73, 70, 66,
  63, 60, 57, 54, 51, 48, 45, 42, 38, 35, 32, 29, 26, 23, 20, 18, 15, 12, 9,
  6, 3,
];

fn symbol_cost(cdf: &[u16], symbol: usize) -> u32 {
  // libaom: av1_cost_tokens_from_cdf. rav1e stores its adaptation counter in
  // the last entry; the last symbol ends at zero.
  let hi = if symbol == 0 { 32768 } else { cdf[symbol - 1] };
  let lo = if symbol + 1 == cdf.len() { 0 } else { cdf[symbol] };
  probability_cost(u32::from(hi - lo))
}

/// libaom: av1_cost_symbol_clamped, after the EC_MIN_PROB clamp of
/// av1_cost_tokens_from_cdf.
#[inline]
fn probability_cost(probability: u32) -> u32 {
  let probability = probability.clamp(4, 32767);
  let shift = 14 - probability.ilog2();
  let normalized = (((probability << shift) + 64) >> 7).min(255);
  u32::from(PROB_COST[normalized as usize - 128]) + (shift << COEFF_RATE_BITS)
}

/// libaom: av1_cost_tokens_from_cdf
fn cdf_costs<const N: usize>(cdf: &[u16; N]) -> [u32; N] {
  std::array::from_fn(|s| symbol_cost(cdf, s))
}

/// libaom: av1_fill_coeff_costs, lps_cost. Entry `i` prices base range `i`,
/// the last entry the full range before the Golomb suffix.
fn lps_costs(cdf: &[u16; BR_CDF_SIZE]) -> [u32; COEFF_BASE_RANGE + 1] {
  let br_rate = cdf_costs(cdf);
  let mut lps = [0; COEFF_BASE_RANGE + 1];
  let mut prev_cost = 0;
  for i in (0..COEFF_BASE_RANGE).step_by(BR_CDF_SIZE - 1) {
    for j in 0..BR_CDF_SIZE - 1 {
      lps[i + j] = prev_cost + br_rate[j];
    }
    prev_cost += br_rate[BR_CDF_SIZE - 1];
  }
  lps[COEFF_BASE_RANGE] = prev_cost;
  lps
}

/// libaom: get_golomb_cost
fn golomb_cost(level: usize) -> u32 {
  if level >= 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE {
    let r = level - COEFF_BASE_RANGE - NUM_BASE_LEVELS;
    (2 * r.ilog2() + 1) << COEFF_RATE_BITS
  } else {
    0
  }
}

/// libaom: get_br_cost
fn br_cost(level: usize, lps: &[u32; COEFF_BASE_RANGE + 1]) -> u32 {
  if level < 1 + NUM_BASE_LEVELS + COEFF_BASE_RANGE {
    lps[level - 1 - NUM_BASE_LEVELS]
  } else {
    lps[COEFF_BASE_RANGE] + golomb_cost(level)
  }
}

/// libaom: CoeffCosts, LV_MAP_COEFF_COST, and the transform type costs of
/// ModeCosts. Filled from the CDFs once per superblock, as libaom does at
/// INTERNAL_COST_UPD_SB.
pub(crate) struct CoeffCosts {
  txb_skip: [[[u32; 2]; TXB_SKIP_CONTEXTS]; TxSize::TX_SIZES],
  // [plane][class][eob_multi_size]
  eob: [[[[u32; 11]; 7]; 2]; PLANE_TYPES],
  eob_extra: [[[[u32; 2]; EOB_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  base_eob:
    [[[[u32; 3]; SIG_COEF_CONTEXTS_EOB]; PLANE_TYPES]; TxSize::TX_SIZES],
  base: [[[[u32; 4]; SIG_COEF_CONTEXTS]; PLANE_TYPES]; TxSize::TX_SIZES],
  lps: [[[[u32; COEFF_BASE_RANGE + 1]; LEVEL_CONTEXTS]; PLANE_TYPES];
    TxSize::TX_SIZES],
  dc_sign: [[[u32; 2]; DC_SIGN_CONTEXTS]; PLANE_TYPES],
  // Transform type costs are kept by symbol. av1_tx_ind gives the symbol of
  // a type, as the inverse map does when libaom fills them by type.
  intra_tx_1: [[[u32; 7]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
  intra_tx_2: [[[u32; 5]; INTRA_MODES]; TX_SIZE_SQR_CONTEXTS],
  inter_tx_1: [[u32; TX_TYPES]; TX_SIZE_SQR_CONTEXTS],
  inter_tx_2: [[u32; 12]; TX_SIZE_SQR_CONTEXTS],
  inter_tx_3: [[u32; 2]; TX_SIZE_SQR_CONTEXTS],
}

impl CoeffCosts {
  /// libaom: av1_fill_coeff_costs, and the transform type part of
  /// av1_fill_mode_rates.
  fn new(fc: &CDFContext) -> Self {
    fn eob_row<const N: usize>(cdf: &[u16; N]) -> [u32; 11] {
      let costs = cdf_costs(cdf);
      std::array::from_fn(|i| costs.get(i).copied().unwrap_or(0))
    }
    // Sizes above 32x32 share the 32x32 range costs.
    let br_size = |txs: usize| txs.min(TxSize::TX_32X32 as usize);
    Self {
      txb_skip: fc
        .txb_skip_cdf
        .each_ref()
        .map(|t| t.each_ref().map(cdf_costs)),
      eob: std::array::from_fn(|p| {
        std::array::from_fn(|c| {
          [
            eob_row(&fc.eob_flag_cdf16[p][c]),
            eob_row(&fc.eob_flag_cdf32[p][c]),
            eob_row(&fc.eob_flag_cdf64[p][c]),
            eob_row(&fc.eob_flag_cdf128[p][c]),
            eob_row(&fc.eob_flag_cdf256[p][c]),
            eob_row(&fc.eob_flag_cdf512[p][c]),
            eob_row(&fc.eob_flag_cdf1024[p][c]),
          ]
        })
      }),
      eob_extra: fc
        .eob_extra_cdf
        .each_ref()
        .map(|t| t.each_ref().map(|p| p.each_ref().map(cdf_costs))),
      base_eob: fc
        .coeff_base_eob_cdf
        .each_ref()
        .map(|t| t.each_ref().map(|p| p.each_ref().map(cdf_costs))),
      base: fc
        .coeff_base_cdf
        .each_ref()
        .map(|t| t.each_ref().map(|p| p.each_ref().map(cdf_costs))),
      lps: std::array::from_fn(|txs| {
        fc.coeff_br_cdf[br_size(txs)]
          .each_ref()
          .map(|p| p.each_ref().map(lps_costs))
      }),
      dc_sign: fc.dc_sign_cdf.each_ref().map(|p| p.each_ref().map(cdf_costs)),
      intra_tx_1: fc
        .intra_tx_1_cdf
        .each_ref()
        .map(|s| s.each_ref().map(cdf_costs)),
      intra_tx_2: fc
        .intra_tx_2_cdf
        .each_ref()
        .map(|s| s.each_ref().map(cdf_costs)),
      inter_tx_1: fc.inter_tx_1_cdf.each_ref().map(cdf_costs),
      inter_tx_2: fc.inter_tx_2_cdf.each_ref().map(cdf_costs),
      inter_tx_3: fc.inter_tx_3_cdf.each_ref().map(cdf_costs),
    }
  }

  /// libaom: get_tx_type_cost, for luma. The type is priced whenever
  /// `write_tx_type` codes it.
  fn tx_type_cost(
    &self, tx_size: TxSize, tx_type: TxType, pred_mode: PredictionMode,
    use_reduced_tx_set: bool,
  ) -> u32 {
    let is_inter = !pred_mode.is_intra();
    let tx_set = get_tx_set(tx_size, is_inter, use_reduced_tx_set);
    if num_tx_set[tx_set as usize] <= 1 {
      return 0;
    }
    let square = tx_size.sqr() as usize;
    let s = av1_tx_ind[tx_set as usize][tx_type as usize];
    match (is_inter, get_tx_set_index(tx_size, is_inter, use_reduced_tx_set)) {
      (true, 1) => self.inter_tx_1[square][s],
      (true, 2) => self.inter_tx_2[square][s],
      (true, 3) => self.inter_tx_3[square][s],
      (false, 1) => self.intra_tx_1[square][pred_mode as usize][s],
      (false, 2) => self.intra_tx_2[square][pred_mode as usize][s],
      _ => unreachable!(),
    }
  }
}

#[derive(Clone, Copy)]
struct CoeffSyntax {
  tx_size: TxSize,
  tx_class: TxClass,
  bhl: usize,
  area: usize,
  scan: &'static [u16],
}

/// The superblock's coefficient costs for one transform block.
pub(crate) struct CoeffRateModel {
  syntax: CoeffSyntax,
  skip: [u32; 2],
  tx_type: u32,
  eob: [u32; 11],
  eob_extra: [[u32; 2]; EOB_COEF_CONTEXTS],
  dc_sign: [u32; 2],
  base_eob: [[u32; 3]; SIG_COEF_CONTEXTS_EOB],
  base: [[u32; 4]; SIG_COEF_CONTEXTS],
  lps: [[u32; COEFF_BASE_RANGE + 1]; LEVEL_CONTEXTS],
}

impl ContextWriter<'_> {
  /// libaom: av1_fill_coeff_costs and av1_fill_mode_rates at
  /// INTERNAL_COST_UPD_SB, from the CDFs as they stand at the start of the
  /// superblock.
  pub(crate) fn refresh_coeff_costs(&mut self) {
    let costs = CoeffCosts::new(self.fc);
    match &mut self.coeff_costs {
      Some(table) => **table = costs,
      None => self.coeff_costs = Some(Box::new(costs)),
    }
  }

  pub(crate) fn coeff_rate_model(
    &self, plane: usize, bo: TileBlockOffset, pred_mode: PredictionMode,
    tx_size: TxSize, tx_type: TxType, plane_bsize: BlockSize, xdec: usize,
    ydec: usize, use_reduced_tx_set: bool, frame_clipped_txw: usize,
    frame_clipped_txh: usize,
  ) -> CoeffRateModel {
    let costs = self
      .coeff_costs
      .as_deref()
      .expect("coefficient costs are refreshed at each superblock");
    let txs = Self::get_txsize_entropy_ctx(tx_size);
    let ctx = self.bc.get_txb_ctx(
      plane_bsize,
      tx_size,
      plane,
      bo,
      xdec,
      ydec,
      frame_clipped_txw,
      frame_clipped_txh,
    );
    let p = usize::from(plane != 0);
    let tx_class = tx_type_to_class[tx_type as usize];
    CoeffRateModel {
      syntax: CoeffSyntax {
        tx_size,
        tx_class,
        bhl: Self::get_txb_bhl(tx_size),
        area: av1_get_coded_tx_size(tx_size).area(),
        scan: av1_scan_orders[tx_size as usize][tx_type as usize].scan,
      },
      skip: costs.txb_skip[txs][ctx.txb_skip_ctx],
      tx_type: if plane == 0 {
        costs.tx_type_cost(tx_size, tx_type, pred_mode, use_reduced_tx_set)
      } else {
        0
      },
      eob: costs.eob[p][usize::from(tx_class != TX_CLASS_2D)]
        [eob_multi_size(tx_size)],
      eob_extra: costs.eob_extra[txs][p],
      dc_sign: costs.dc_sign[p][ctx.dc_sign_ctx],
      base_eob: costs.base_eob[txs][p],
      base: costs.base[txs][p],
      lps: costs.lps[txs][p],
    }
  }

  /// Price a transform block from the superblock's tables in place of
  /// writing it. Adds the rate to `w` and updates the neighbour contexts as
  /// `write_coeffs_lv_map` would, without coding symbols or adapting CDFs.
  pub(crate) fn count_coeffs_lv_map<T: Coefficient, W: Writer>(
    &mut self, w: &mut W, plane: usize, bo: TileBlockOffset, qcoeffs: &[T],
    eob: u16, pred_mode: PredictionMode, tx_size: TxSize, tx_type: TxType,
    plane_bsize: BlockSize, xdec: usize, ydec: usize,
    use_reduced_tx_set: bool, frame_clipped_txw: usize,
    frame_clipped_txh: usize,
  ) -> bool {
    let model = self.coeff_rate_model(
      plane,
      bo,
      pred_mode,
      tx_size,
      tx_type,
      plane_bsize,
      xdec,
      ydec,
      use_reduced_tx_set,
      frame_clipped_txw,
      frame_clipped_txh,
    );
    let cost = model.txb_cost(qcoeffs, eob);
    // The counter keeps 1/8 bit (OD_BITRES); round the 1/512 sum once.
    const SHIFT: u8 = COEFF_RATE_BITS - OD_BITRES;
    w.add_bits_frac((cost + (1 << (SHIFT - 1))) >> SHIFT);
    let cul_level = if eob == 0 {
      0
    } else {
      let sum: u32 = model.syntax.scan[..usize::from(eob)]
        .iter()
        .map(|&pos| u32::cast_from(qcoeffs[usize::from(pos)].abs()))
        .sum();
      let mut cul_level = sum.min(COEFF_CONTEXT_MASK as u32);
      BlockContext::set_dc_sign(&mut cul_level, i32::cast_from(qcoeffs[0]));
      cul_level
    };
    self.bc.set_coeff_context(plane, bo, tx_size, xdec, ydec, cul_level as u8);
    eob != 0
  }
}

impl CoeffRateModel {
  pub(crate) const fn skip_cost(&self, skip: bool) -> u32 {
    self.skip[skip as usize]
  }

  /// libaom: get_eob_cost
  pub(crate) fn eob_cost(&self, eob: u16) -> u32 {
    let eob = u32::from(eob);
    if eob < 3 {
      return self.eob[eob as usize - 1];
    }
    let d = eob - 1;
    let k = d.ilog2();
    let bit = (d >> (k - 1)) & 1;
    self.eob[k as usize + 1]
      + self.eob_extra[k as usize - 1][bit as usize]
      + ((k - 1) << COEFF_RATE_BITS)
  }

  /// libaom: get_coeff_cost_general
  pub(crate) fn coeff_cost(
    &self, si: usize, pos: usize, signed_level: i32, is_last: bool,
    levels: &[u8],
  ) -> u32 {
    let level = signed_level.unsigned_abs() as usize;
    let syntax = self.syntax;
    let ctx = ContextWriter::get_nz_map_ctx(
      levels,
      pos,
      syntax.bhl,
      syntax.area,
      si,
      is_last,
      syntax.tx_size,
      syntax.tx_class,
    );
    let mut cost = if is_last {
      self.base_eob[ctx][level.min(3) - 1]
    } else {
      self.base[ctx][level.min(3)]
    };
    if level != 0 {
      cost += if si == 0 {
        self.dc_sign[usize::from(signed_level < 0)]
      } else {
        1 << COEFF_RATE_BITS
      };
      if level > NUM_BASE_LEVELS {
        let ctx =
          ContextWriter::get_br_ctx(levels, pos, syntax.bhl, syntax.tx_class);
        cost += br_cost(level, &self.lps[ctx]);
      }
    }
    cost
  }

  /// libaom: av1_cost_coeffs_txb, in 1/512 bit.
  pub(crate) fn txb_cost<T: Coefficient>(
    &self, qcoeffs: &[T], eob: u16,
  ) -> u32 {
    if eob == 0 {
      return self.skip_cost(true);
    }
    let mut cost = self.skip_cost(false) + self.tx_type + self.eob_cost(eob);
    let scan = &self.syntax.scan[..usize::from(eob)];
    let mut levels = [0u8; TX_PAD_2D];
    for &pos in scan {
      let pos = usize::from(pos);
      levels[pos + (pos >> self.syntax.bhl) * TX_PAD_HOR] =
        i32::cast_from(qcoeffs[pos]).unsigned_abs().min(127) as u8;
    }
    for (si, &pos) in scan.iter().enumerate().rev() {
      let pos = usize::from(pos);
      cost += self.coeff_cost(
        si,
        pos,
        i32::cast_from(qcoeffs[pos]),
        si + 1 == scan.len(),
        &levels,
      );
    }
    cost
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::cpu_features::CpuFeatureLevel;
  use crate::ec::{update_cdf, WriterCounter, WriterEncoder, WriterRecorder};
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;
  use std::mem::MaybeUninit;
  use std::{assert_eq, assert_ne};

  const TX_TYPE_LIST: [TxType; TX_TYPES] = [
    TxType::DCT_DCT,
    TxType::ADST_DCT,
    TxType::DCT_ADST,
    TxType::ADST_ADST,
    TxType::FLIPADST_DCT,
    TxType::DCT_FLIPADST,
    TxType::FLIPADST_FLIPADST,
    TxType::ADST_FLIPADST,
    TxType::FLIPADST_ADST,
    TxType::IDTX,
    TxType::V_DCT,
    TxType::H_DCT,
    TxType::V_ADST,
    TxType::H_ADST,
    TxType::V_FLIPADST,
    TxType::H_FLIPADST,
  ];

  const INTRA_MODE_LIST: [PredictionMode; INTRA_MODES] = [
    PredictionMode::DC_PRED,
    PredictionMode::V_PRED,
    PredictionMode::H_PRED,
    PredictionMode::D45_PRED,
    PredictionMode::D135_PRED,
    PredictionMode::D113_PRED,
    PredictionMode::D157_PRED,
    PredictionMode::D203_PRED,
    PredictionMode::D67_PRED,
    PredictionMode::SMOOTH_PRED,
    PredictionMode::SMOOTH_V_PRED,
    PredictionMode::SMOOTH_H_PRED,
    PredictionMode::PAETH_PRED,
  ];

  // libaom: golomb_bits_cost
  const GOLOMB_BITS_COST: [u32; 32] = [
    0,
    512,
    512 * 3,
    512 * 3,
    512 * 5,
    512 * 5,
    512 * 5,
    512 * 5,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 7,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
    512 * 9,
  ];

  /// libaom: av1_cost_symbol_clamped, with its 129-entry av1_prob_cost.
  fn aom_cost_symbol(p15: u32) -> u32 {
    assert!(0 < p15 && p15 < 32768);
    let shift = 14 - p15.ilog2();
    let prob_idx = (((p15 << shift) - 16320) >> 7) as usize;
    let prob_cost = if prob_idx == 128 { 3 } else { PROB_COST[prob_idx] };
    u32::from(prob_cost) + (shift << 9)
  }

  /// libaom: av1_cost_tokens_from_cdf. libaom ends a CDF with zero where
  /// rav1e keeps its adaptation counter.
  fn aom_cost_tokens(cdf: &[u16]) -> Vec<u32> {
    let mut icdf = cdf.to_vec();
    *icdf.last_mut().unwrap() = 0;
    let mut costs = Vec::new();
    let mut prev_icdf = 32768u32;
    for cur_icdf in icdf.into_iter().map(u32::from) {
      let p15 = (prev_icdf - cur_icdf).clamp(4, 32767);
      prev_icdf = cur_icdf;
      costs.push(aom_cost_symbol(p15));
      if cur_icdf == 0 {
        break;
      }
    }
    costs
  }

  /// libaom: av1_fill_coeff_costs, lps_cost.
  fn aom_lps_cost(cdf: &[u16]) -> Vec<u32> {
    let br_rate = aom_cost_tokens(cdf);
    let mut lps = vec![0; COEFF_BASE_RANGE + 1];
    let mut prev_cost = 0;
    let mut i = 0;
    while i < COEFF_BASE_RANGE {
      let mut j = 0;
      while j < BR_CDF_SIZE - 1 {
        lps[i + j] = prev_cost + br_rate[j];
        j += 1;
      }
      prev_cost += br_rate[j];
      i += BR_CDF_SIZE - 1;
    }
    lps[i] = prev_cost;
    lps
  }

  /// libaom: get_tx_type_cost, which fills costs by type through
  /// av1_ext_tx_inv; the type's coded symbol is av1_tx_ind.
  fn aom_tx_type_cost(
    fc: &CDFContext, tx: TxSize, ty: TxType, mode: PredictionMode,
    reduced: bool,
  ) -> u32 {
    let is_inter = !mode.is_intra();
    let set = get_tx_set(tx, is_inter, reduced);
    if num_tx_set[set as usize] <= 1 {
      return 0;
    }
    let sq = tx.sqr() as usize;
    let m = mode as usize;
    let costs = match (is_inter, get_tx_set_index(tx, is_inter, reduced)) {
      (true, 1) => aom_cost_tokens(&fc.inter_tx_1_cdf[sq]),
      (true, 2) => aom_cost_tokens(&fc.inter_tx_2_cdf[sq]),
      (true, 3) => aom_cost_tokens(&fc.inter_tx_3_cdf[sq]),
      (false, 1) => aom_cost_tokens(&fc.intra_tx_1_cdf[sq][m]),
      (false, 2) => aom_cost_tokens(&fc.intra_tx_2_cdf[sq][m]),
      _ => unreachable!(),
    };
    costs[av1_tx_ind[set as usize][ty as usize]]
  }

  /// libaom: get_eob_cost, as written there.
  fn aom_eob_cost(row: &[u32; 11], extra: &[[u32; 2]], eob: u32) -> u32 {
    if eob < 3 {
      return row[eob as usize - 1];
    }
    let d = eob - 1;
    let k = 31 - d.leading_zeros();
    let bit = (d >> (k - 1)) & 1;
    row[k as usize + 1] + extra[k as usize - 1][bit as usize] + (k - 1) * 512
  }

  fn adapt<const N: usize>(cdf: &mut [u16; N], rng: &mut ChaChaRng) {
    // Some rows run to one symbol, as long runs of one value do.
    let skewed = rng.random_ratio(1, 4);
    let s = rng.random_range(0..N as u32);
    for _ in 0..rng.random_range(1..300) {
      update_cdf(cdf, if skewed { s } else { rng.random_range(0..N as u32) });
    }
  }

  fn adapt_coeff_cdfs(fc: &mut CDFContext, rng: &mut ChaChaRng) {
    fc.txb_skip_cdf.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_extra_cdf
      .iter_mut()
      .flatten()
      .flatten()
      .for_each(|c| adapt(c, rng));
    fc.coeff_base_eob_cdf
      .iter_mut()
      .flatten()
      .flatten()
      .for_each(|c| adapt(c, rng));
    fc.coeff_base_cdf
      .iter_mut()
      .flatten()
      .flatten()
      .for_each(|c| adapt(c, rng));
    fc.coeff_br_cdf.iter_mut().flatten().flatten().for_each(|c| adapt(c, rng));
    fc.dc_sign_cdf.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf16.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf32.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf64.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf128.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf256.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf512.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.eob_flag_cdf1024.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.intra_tx_1_cdf.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.intra_tx_2_cdf.iter_mut().flatten().for_each(|c| adapt(c, rng));
    fc.inter_tx_1_cdf.iter_mut().for_each(|c| adapt(c, rng));
    fc.inter_tx_2_cdf.iter_mut().for_each(|c| adapt(c, rng));
    fc.inter_tx_3_cdf.iter_mut().for_each(|c| adapt(c, rng));
  }

  /// Fresh CDFs of every quantizer context, then the same CDFs adapted.
  fn cdf_sets() -> Vec<CDFContext> {
    let mut rng = ChaChaRng::from_seed([7; 32]);
    let fresh: Vec<_> =
      [0, 60, 100, 200].into_iter().map(CDFContext::new).collect();
    let mut sets = fresh.clone();
    for mut fc in fresh {
      adapt_coeff_cdfs(&mut fc, &mut rng);
      sets.push(fc);
    }
    sets
  }

  fn all_tx_sizes() -> Vec<TxSize> {
    let mut sizes = Vec::new();
    for w in [4, 8, 16, 32, 64] {
      for h in [4, 8, 16, 32, 64] {
        if h <= w * 4 && w <= h * 4 {
          sizes.push(TxSize::by_dims(w, h));
        }
      }
    }
    assert_eq!(sizes.len(), TxSize::TX_SIZES_ALL);
    sizes
  }

  #[test]
  fn coeff_costs_symbol_cost() {
    // Hand-worked from av1_cost_symbol_clamped: shift, prob_idx, entry.
    for (p15, cost) in [
      (1, 512 + 12 * 512),
      (4, 512 + 12 * 512),
      (10000, 366 + 512),
      (16384, 512),
      (24576, 212),
      (32767, 3),
      (32768, 3),
    ] {
      assert_eq!(probability_cost(p15), cost, "p15={p15}");
    }
    for p15 in 1..=32768 {
      assert_eq!(probability_cost(p15), aom_cost_symbol(p15.clamp(4, 32767)));
    }
  }

  #[test]
  fn coeff_costs_golomb_and_range() {
    let lps: [u32; COEFF_BASE_RANGE + 1] =
      std::array::from_fn(|i| 1000 * (i as u32 + 1));
    for level in 0..15 {
      assert_eq!(golomb_cost(level), 0);
    }
    for level in 3..15 {
      assert_eq!(br_cost(level, &lps), lps[level - 3]);
    }
    for r in 1..32 {
      assert_eq!(golomb_cost(r + 14), GOLOMB_BITS_COST[r], "r={r}");
      assert_eq!(br_cost(r + 14, &lps), lps[12] + GOLOMB_BITS_COST[r]);
    }
    // Past the table: 2 * length - 1 literal bits for length = msb + 1.
    for (level, bits) in
      [(46, 11), (77, 11), (78, 13), (1 << 20, 39), ((1 << 20) + 14, 41)]
    {
      assert_eq!(golomb_cost(level), bits << 9, "level={level}");
      assert_eq!(br_cost(level, &lps), lps[12] + (bits << 9));
    }
    // lps rows step through BR_CDF_SIZE - 1 symbols per continuation.
    let cdf = [24000u16, 12000, 4000, 0];
    let [b0, b1, b2, b3] = cdf_costs(&cdf);
    assert_eq!(
      lps_costs(&cdf),
      [
        b0,
        b1,
        b2,
        b3 + b0,
        b3 + b1,
        b3 + b2,
        2 * b3 + b0,
        2 * b3 + b1,
        2 * b3 + b2,
        3 * b3 + b0,
        3 * b3 + b1,
        3 * b3 + b2,
        4 * b3
      ]
    );
  }

  #[test]
  fn coeff_costs_follow_fill_coeff_costs() {
    for fc in cdf_sets() {
      let costs = CoeffCosts::new(&fc);
      for txs in 0..TxSize::TX_SIZES {
        for ctx in 0..TXB_SKIP_CONTEXTS {
          assert_eq!(
            costs.txb_skip[txs][ctx].to_vec(),
            aom_cost_tokens(&fc.txb_skip_cdf[txs][ctx])
          );
        }
        for p in 0..PLANE_TYPES {
          for ctx in 0..EOB_COEF_CONTEXTS {
            assert_eq!(
              costs.eob_extra[txs][p][ctx].to_vec(),
              aom_cost_tokens(&fc.eob_extra_cdf[txs][p][ctx])
            );
          }
          for ctx in 0..SIG_COEF_CONTEXTS_EOB {
            assert_eq!(
              costs.base_eob[txs][p][ctx].to_vec(),
              aom_cost_tokens(&fc.coeff_base_eob_cdf[txs][p][ctx])
            );
          }
          for ctx in 0..SIG_COEF_CONTEXTS {
            assert_eq!(
              costs.base[txs][p][ctx].to_vec(),
              aom_cost_tokens(&fc.coeff_base_cdf[txs][p][ctx])
            );
          }
          for ctx in 0..LEVEL_CONTEXTS {
            // Above 32x32 libaom copies the 32x32 row.
            let br = &fc.coeff_br_cdf[txs.min(3)][p][ctx];
            assert_eq!(costs.lps[txs][p][ctx].to_vec(), aom_lps_cost(br));
          }
        }
      }
      for p in 0..PLANE_TYPES {
        for ctx in 0..DC_SIGN_CONTEXTS {
          assert_eq!(
            costs.dc_sign[p][ctx].to_vec(),
            aom_cost_tokens(&fc.dc_sign_cdf[p][ctx])
          );
        }
        for class in 0..2 {
          let flags: [&[u16]; 7] = [
            &fc.eob_flag_cdf16[p][class],
            &fc.eob_flag_cdf32[p][class],
            &fc.eob_flag_cdf64[p][class],
            &fc.eob_flag_cdf128[p][class],
            &fc.eob_flag_cdf256[p][class],
            &fc.eob_flag_cdf512[p][class],
            &fc.eob_flag_cdf1024[p][class],
          ];
          for (size, cdf) in flags.into_iter().enumerate() {
            let row = costs.eob[p][class][size];
            assert_eq!(row[..cdf.len()].to_vec(), aom_cost_tokens(cdf));
            assert!(row[cdf.len()..].iter().all(|&c| c == 0));
          }
        }
      }
      for tx in all_tx_sizes() {
        for reduced in [false, true] {
          for mode in INTRA_MODE_LIST
            .into_iter()
            .chain([PredictionMode::NEARESTMV, PredictionMode::GLOBALMV])
          {
            let set = get_tx_set(tx, !mode.is_intra(), reduced);
            for ty in TX_TYPE_LIST {
              if av1_tx_used[set as usize][ty as usize] == 0 {
                continue;
              }
              assert_eq!(
                costs.tx_type_cost(tx, ty, mode, reduced),
                aom_tx_type_cost(&fc, tx, ty, mode, reduced),
                "{tx:?} {ty:?} {mode:?} reduced={reduced}"
              );
            }
          }
        }
      }
    }
  }

  #[test]
  fn coeff_costs_eob_cost() {
    let mut fc = CDFContext::new(100);
    adapt_coeff_cdfs(&mut fc, &mut ChaChaRng::from_seed([3; 32]));
    let mut frame = FrameBlocks::new(16, 16);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    cw.refresh_coeff_costs();
    let costs = cw.coeff_costs.as_deref().unwrap();
    let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    for tx in all_tx_sizes() {
      let txs = ContextWriter::get_txsize_entropy_ctx(tx);
      let area = av1_get_coded_tx_size(tx).area() as u32;
      for (ty, class) in [(TxType::DCT_DCT, 0), (TxType::V_DCT, 1)] {
        if tx.sqr_up() > TxSize::TX_16X16 && ty == TxType::V_DCT {
          continue;
        }
        for plane in 0..2 {
          let model = cw.coeff_rate_model(
            plane,
            bo,
            PredictionMode::NEARESTMV,
            tx,
            ty,
            tx.block_size(),
            0,
            0,
            false,
            tx.width(),
            tx.height(),
          );
          let row = &costs.eob[plane][class][eob_multi_size(tx)];
          let extra = &costs.eob_extra[txs][plane];
          for eob in 1..=area {
            assert_eq!(
              model.eob_cost(eob as u16),
              aom_eob_cost(row, extra, eob),
              "{tx:?} {ty:?} plane={plane} eob={eob}"
            );
          }
          // Hand-worked groups: 3..4, 5..8, 9..16 and the last of 1024.
          assert_eq!(model.eob_cost(3), row[2] + extra[0][0]);
          assert_eq!(model.eob_cost(4), row[2] + extra[0][1]);
          assert_eq!(model.eob_cost(5), row[3] + extra[1][0] + 512);
          assert_eq!(model.eob_cost(8), row[3] + extra[1][1] + 512);
          assert_eq!(model.eob_cost(9), row[4] + extra[2][0] + 1024);
          if area == 1024 {
            assert_eq!(model.eob_cost(1024), row[10] + extra[8][1] + 8 * 512);
          }
        }
      }
    }
    // The strip transforms code the EOB of their 32x16 rectangle.
    for tx in [TxSize::TX_16X64, TxSize::TX_64X16] {
      let model = cw.coeff_rate_model(
        1,
        bo,
        PredictionMode::NEARESTMV,
        tx,
        TxType::DCT_DCT,
        tx.block_size(),
        0,
        0,
        false,
        tx.width(),
        tx.height(),
      );
      assert_eq!(
        model.eob_cost(512),
        costs.eob[1][0][5][9] + costs.eob_extra[3][1][7][1] + 7 * 512
      );
    }
  }

  #[test]
  fn coeff_costs_hand_worked_blocks() {
    let mut fc = CDFContext::new(117);
    adapt_coeff_cdfs(&mut fc, &mut ChaChaRng::from_seed([5; 32]));
    let mut frame = FrameBlocks::new(4, 4);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    cw.refresh_coeff_costs();
    let c = cw.coeff_costs.as_deref().unwrap();
    let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    let tx = TxSize::TX_4X4;
    let ty = TxType::DCT_DCT;
    let mode = PredictionMode::DC_PRED;
    let model =
      cw.coeff_rate_model(0, bo, mode, tx, ty, BLOCK_4X4, 0, 0, false, 4, 4);
    // With zero neighbours, luma at its block size uses skip and DC sign
    // context 0.
    let tx_cost = aom_tx_type_cost(cw.fc, tx, ty, mode, false);
    let head = c.txb_skip[0][0][0] + tx_cost;
    let scan = av1_scan_orders[tx as usize][ty as usize].scan;
    let lps = &c.lps[0][0];

    let q = [0i16; 16];
    assert_eq!(model.txb_cost(&q, 0), c.txb_skip[0][0][1]);

    // libaom: av1_cost_coeffs_txb, eob == 1.
    let mut q = [0i16; 16];
    q[0] = -1;
    assert_eq!(
      model.txb_cost(&q, 1),
      head + c.eob[0][0][0][0] + c.base_eob[0][0][0][0] + c.dc_sign[0][0][1]
    );
    q[0] = 20;
    assert_eq!(
      model.txb_cost(&q, 1),
      head
        + c.eob[0][0][0][0]
        + c.base_eob[0][0][0][2]
        + lps[0][12]
        + GOLOMB_BITS_COST[6]
        + c.dc_sign[0][0][0]
    );

    // libaom: av1_cost_coeffs_txb, eob == 2 in 2D: the last coefficient
    // uses base context 1 and range context 7, DC base context 0 and range
    // context min((level1 + 1) >> 1, 6).
    let mut q = [0i16; 16];
    q[usize::from(scan[1])] = 4;
    q[0] = -5;
    assert_eq!(
      model.txb_cost(&q, 2),
      head
        + c.eob[0][0][0][1]
        + c.base_eob[0][0][1][2]
        + 512
        + lps[7][1]
        + c.base[0][0][0][3]
        + c.dc_sign[0][0][1]
        + lps[2][2]
    );
    q[0] = 0;
    q[usize::from(scan[1])] = -1;
    assert_eq!(
      model.txb_cost(&q, 2),
      head
        + c.eob[0][0][0][1]
        + c.base_eob[0][0][1][0]
        + 512
        + c.base[0][0][0][0]
    );

    // A full block at the extreme level: every coefficient takes the
    // Golomb suffix.
    let q = [i16::MAX; 16];
    let level = i16::MAX as usize;
    assert_eq!(golomb_cost(level), 29 << 9);
    let full = model.txb_cost(&q, 16);
    let mut expected =
      head + c.eob[0][0][0][4] + c.eob_extra[0][0][2][1] + 2 * 512;
    let mut levels = [0u8; TX_PAD_2D];
    for &pos in scan {
      let pos = usize::from(pos);
      levels[pos + (pos >> 2) * TX_PAD_HOR] = 127;
    }
    for (si, &pos) in scan.iter().enumerate() {
      let pos = usize::from(pos);
      let last = si == 15;
      let ctx = ContextWriter::get_nz_map_ctx(
        &levels,
        pos,
        2,
        16,
        si,
        last,
        tx,
        TX_CLASS_2D,
      );
      let br = ContextWriter::get_br_ctx(&levels, pos, 2, TX_CLASS_2D);
      expected +=
        if last { c.base_eob[0][0][ctx][2] } else { c.base[0][0][ctx][3] };
      expected += lps[br][12] + golomb_cost(level);
      expected += if si == 0 { c.dc_sign[0][0][0] } else { 512 };
    }
    assert_eq!(full, expected);
  }

  /// libaom: av1_cost_coeffs_txb in its general form, with levels and
  /// contexts derived as the writer derives them.
  fn aom_txb_cost<T: Coefficient>(
    cw: &ContextWriter, costs: &CoeffCosts, plane: usize, bo: TileBlockOffset,
    q: &[T], eob: u16, mode: PredictionMode, tx: TxSize, ty: TxType,
    bsize: BlockSize, dec: usize, reduced: bool, clipped: (usize, usize),
  ) -> u32 {
    let txs = ContextWriter::get_txsize_entropy_ctx(tx);
    let ctx =
      cw.bc.get_txb_ctx(bsize, tx, plane, bo, dec, dec, clipped.0, clipped.1);
    if eob == 0 {
      return costs.txb_skip[txs][ctx.txb_skip_ctx][1];
    }
    let p = usize::from(plane != 0);
    let class = tx_type_to_class[ty as usize];
    let mut cost = costs.txb_skip[txs][ctx.txb_skip_ctx][0];
    if plane == 0 {
      cost += aom_tx_type_cost(cw.fc, tx, ty, mode, reduced);
    }
    cost += aom_eob_cost(
      &costs.eob[p][usize::from(class != TX_CLASS_2D)][eob_multi_size(tx)],
      &costs.eob_extra[txs][p],
      u32::from(eob),
    );
    let height = av1_get_coded_tx_size(tx).height();
    let mut buf = [0u8; TX_PAD_2D];
    let levels = &mut buf[TX_PAD_TOP * (height + TX_PAD_HOR)..];
    ContextWriter::txb_init_levels(
      q,
      height,
      levels,
      height + TX_PAD_HOR,
      CpuFeatureLevel::default(),
    );
    let scan =
      &av1_scan_orders[tx as usize][ty as usize].scan[..usize::from(eob)];
    let mut contexts =
      Aligned::<[MaybeUninit<i8>; MAX_CODED_TX_SQUARE]>::uninit_array();
    let contexts = cw.get_nz_map_contexts(
      levels,
      scan,
      eob,
      tx,
      class,
      &mut contexts.data,
      CpuFeatureLevel::default(),
    );
    let bhl = ContextWriter::get_txb_bhl(tx);
    for (c, &pos) in scan.iter().enumerate() {
      let pos = usize::from(pos);
      let v = i32::cast_from(q[pos]);
      let level = v.unsigned_abs() as usize;
      let coeff_ctx = contexts[c] as usize;
      cost += if c + 1 == scan.len() {
        costs.base_eob[txs][p][coeff_ctx][level.min(3) - 1]
      } else {
        costs.base[txs][p][coeff_ctx][level.min(3)]
      };
      if level != 0 {
        cost += if c == 0 {
          costs.dc_sign[p][ctx.dc_sign_ctx][usize::from(v < 0)]
        } else {
          512
        };
        if level > NUM_BASE_LEVELS {
          let br = ContextWriter::get_br_ctx(levels, pos, bhl, class);
          let lps = &costs.lps[txs][p][br];
          cost += if level < 15 {
            lps[level - 3]
          } else {
            let r = (level - 14) as u32;
            lps[12]
              + if r < 32 {
                GOLOMB_BITS_COST[r as usize]
              } else {
                (2 * (31 - r.leading_zeros() + 1) - 1) << 9
              }
          };
        }
      }
    }
    cost
  }

  /// Price and count random blocks of every size, type, class and plane,
  /// next to a writer coding the same blocks, from fresh and adapted CDFs.
  fn compare_blocks<T: Coefficient>(depth: usize) {
    for (set, start) in cdf_sets().into_iter().enumerate() {
      let mut rng = ChaChaRng::from_seed([(depth + set) as u8; 32]);
      let mut frame_c = FrameBlocks::new(32, 32);
      let mut blocks_c = frame_c.as_tile_blocks_mut();
      let mut fc_c = start;
      let mut cw =
        ContextWriter::new(&mut fc_c, BlockContext::new(&mut blocks_c));
      cw.refresh_coeff_costs();
      let mut frame_w = FrameBlocks::new(32, 32);
      let mut blocks_w = frame_w.as_tile_blocks_mut();
      let mut fc_w = start;
      let mut cw_w =
        ContextWriter::new(&mut fc_w, BlockContext::new(&mut blocks_w));
      let mut writer = WriterCounter::new();
      let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
      for tx in all_tx_sizes() {
        let area = av1_get_coded_tx_size(tx).area();
        let (w, h) = (tx.width(), tx.height());
        for mode in [PredictionMode::V_PRED, PredictionMode::NEARESTMV] {
          for reduced in [false, true] {
            let tx_set = get_tx_set(tx, !mode.is_intra(), reduced);
            for ty in TX_TYPE_LIST {
              if av1_tx_used[tx_set as usize][ty as usize] == 0 {
                continue;
              }
              let scan = av1_scan_orders[tx as usize][ty as usize].scan;
              for plane in 0..3 {
                let dec = usize::from(plane != 0);
                let bsize =
                  if plane == 1 { tx.block_size() } else { BLOCK_64X64 };
                let clipped =
                  (w.saturating_sub(4).max(4), h.saturating_sub(4).max(4));
                for eob in [0, 1, 2, 3, rng.random_range(4..=area), area] {
                  let mut q = vec![T::cast_from(0); area];
                  for (si, &pos) in scan[..eob].iter().enumerate() {
                    let mag = if si + 1 != eob && rng.random_ratio(1, 3) {
                      0
                    } else if rng.random_ratio(1, 10) {
                      rng.random_range(15..(1 << (depth - 2)))
                    } else {
                      rng.random_range(1..=15)
                    };
                    q[usize::from(pos)] =
                      T::cast_from(if rng.random() { mag } else { -mag });
                  }
                  let eob = eob as u16;
                  let label =
                    format!("depth={depth} set={set} plane={plane} {tx:?} {ty:?} {mode:?} eob={eob}");
                  let expected = aom_txb_cost(
                    &cw,
                    cw.coeff_costs.as_deref().unwrap(),
                    plane,
                    bo,
                    &q,
                    eob,
                    mode,
                    tx,
                    ty,
                    bsize,
                    dec,
                    reduced,
                    clipped,
                  );
                  let model = cw.coeff_rate_model(
                    plane, bo, mode, tx, ty, bsize, dec, dec, reduced,
                    clipped.0, clipped.1,
                  );
                  assert_eq!(model.txb_cost(&q, eob), expected, "{label}");
                  let mut counter = WriterCounter::new();
                  let before = counter.tell_frac();
                  let counted = cw.count_coeffs_lv_map(
                    &mut counter,
                    plane,
                    bo,
                    &q,
                    eob,
                    mode,
                    tx,
                    ty,
                    bsize,
                    dec,
                    dec,
                    reduced,
                    clipped.0,
                    clipped.1,
                  );
                  assert_eq!(
                    counter.tell_frac() - before,
                    (expected + 32) >> 6,
                    "{label}"
                  );
                  let written = cw_w.write_coeffs_lv_map(
                    &mut writer,
                    plane,
                    bo,
                    &q,
                    eob,
                    mode,
                    tx,
                    ty,
                    bsize,
                    dec,
                    dec,
                    reduced,
                    clipped.0,
                    clipped.1,
                    CpuFeatureLevel::default(),
                  );
                  assert_eq!(counted, written, "{label}");
                  assert_eq!(
                    cw.bc.above_coeff_context, cw_w.bc.above_coeff_context,
                    "{label}"
                  );
                  assert_eq!(
                    cw.bc.left_coeff_context, cw_w.bc.left_coeff_context,
                    "{label}"
                  );
                }
              }
            }
          }
        }
      }
      // Counting codes no symbol, so no coefficient CDF moved.
      assert_eq!(cw.fc.txb_skip_cdf, start.txb_skip_cdf);
      assert_eq!(cw.fc.eob_flag_cdf16, start.eob_flag_cdf16);
      assert_eq!(cw.fc.eob_flag_cdf1024, start.eob_flag_cdf1024);
      assert_eq!(cw.fc.eob_extra_cdf, start.eob_extra_cdf);
      assert_eq!(cw.fc.coeff_base_eob_cdf, start.coeff_base_eob_cdf);
      assert_eq!(cw.fc.coeff_base_cdf, start.coeff_base_cdf);
      assert_eq!(cw.fc.coeff_br_cdf, start.coeff_br_cdf);
      assert_eq!(cw.fc.dc_sign_cdf, start.dc_sign_cdf);
      assert_eq!(cw.fc.intra_tx_1_cdf, start.intra_tx_1_cdf);
      assert_eq!(cw.fc.inter_tx_1_cdf, start.inter_tx_1_cdf);
      assert_ne!(cw_w.fc.coeff_base_cdf, start.coeff_base_cdf);
    }
  }

  #[test]
  fn coeff_costs_price_blocks_as_cost_coeffs_txb() {
    compare_blocks::<i16>(8);
    compare_blocks::<i32>(10);
  }

  #[test]
  fn coeff_costs_only_counters_count() {
    assert!(WriterCounter::new().counts_only());
    assert!(!WriterRecorder::new().counts_only());
    assert!(!WriterEncoder::new().counts_only());
  }

  #[test]
  fn coeff_costs_refresh_follows_cdfs() {
    let mut frame = FrameBlocks::new(4, 4);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(100);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    cw.refresh_coeff_costs();
    let before = cw.coeff_costs.as_deref().unwrap().base[0][0][1];
    for _ in 0..20 {
      update_cdf(&mut cw.fc.coeff_base_cdf[0][0][1], 0);
    }
    // Tables hold until the next superblock refresh.
    assert_eq!(cw.coeff_costs.as_deref().unwrap().base[0][0][1], before);
    cw.refresh_coeff_costs();
    let after = cw.coeff_costs.as_deref().unwrap().base[0][0][1];
    assert_ne!(after, before);
    assert_eq!(
      after.to_vec(),
      aom_cost_tokens(&cw.fc.coeff_base_cdf[0][0][1])
    );
  }
}
