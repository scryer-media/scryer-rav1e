use super::*;
use crate::ec::{update_cdf, StorageBackend, WriterBase, WriterCounter};
use crate::predict::PredictionMode;

/// Fractional bits used for coefficient decisions, as in AV1_PROB_COST_SHIFT.
pub(crate) const COEFF_RATE_BITS: u8 = 9;

type Counter = WriterBase<WriterCounter>;

// SAH: av1_cost_symbol, av1_prob_cost (1/512 bit).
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
  // SAH: svt_aom_get_syntax_rate_from_cdf. rav1e stores its adaptation
  // counter in the last entry; the last symbol ends at zero.
  let hi = if symbol == 0 { 32768 } else { cdf[symbol - 1] };
  let lo = if symbol + 1 == cdf.len() { 0 } else { cdf[symbol] };
  probability_cost(u32::from(hi - lo))
}

#[inline]
fn probability_cost(probability: u32) -> u32 {
  let probability = probability.clamp(4, 32767);
  let shift = 14 - probability.ilog2();
  let normalized = (((probability << shift) + 64) >> 7).min(255);
  u32::from(PROB_COST[normalized as usize - 128]) + (shift << COEFF_RATE_BITS)
}

// Header CDFs are each visited at most once per block. Keep the interval for
// exact range counting and the block-start cost for the local search.
#[derive(Default)]
struct HeaderSymbol {
  fl: u16,
  fh: u16,
  nms: u16,
}

impl HeaderSymbol {
  fn new(cdf: &[u16], s: usize) -> Self {
    let fl = if s == 0 { 32768 } else { cdf[s - 1] };
    let fh = cdf[s];
    let nms = (cdf.len() - s) as u16;
    Self { fl, fh, nms }
  }

  /// The same cost as `symbol_cost` on the CDF this symbol was taken from.
  /// Most header symbols of a block are never priced, so price on demand.
  #[inline]
  fn cost(&self) -> u32 {
    // The last symbol of a CDF (nms == 1) ends at zero.
    let lo = if self.nms == 1 { 0 } else { self.fh };
    probability_cost(u32::from(self.fl - lo))
  }

  fn write(&self, w: &mut Counter) {
    w.store(self.fl, self.fh, self.nms);
  }
}

#[derive(Clone)]
struct MagnitudeCdfs {
  base: [[u16; 4]; SIG_COEF_CONTEXTS],
  last: [[u16; 3]; SIG_COEF_CONTEXTS_EOB],
  br: [[u16; BR_CDF_SIZE]; LEVEL_CONTEXTS],
}

// Cache the row on its first visit. The exact verifier instead updates a
// private copy of the CDFs in symbol order, as the arithmetic writer does.
struct MagnitudeCosts {
  base: [Option<[u32; 4]>; SIG_COEF_CONTEXTS],
  last: [Option<[u32; 3]>; SIG_COEF_CONTEXTS_EOB],
  br: [Option<[u32; BR_CDF_SIZE]>; LEVEL_CONTEXTS],
}

#[derive(Clone, Copy)]
enum MagnitudeSymbol {
  Base(usize),
  Last(usize),
  Br(usize),
}

impl MagnitudeCdfs {
  fn write(&mut self, w: &mut Counter, kind: MagnitudeSymbol, s: usize) {
    fn write_row<const N: usize>(
      w: &mut Counter, cdf: &mut [u16; N], s: usize,
    ) {
      w.symbol(s as u32, cdf);
      update_cdf(cdf, s as u32);
    }
    match kind {
      MagnitudeSymbol::Base(c) => write_row(w, &mut self.base[c], s),
      MagnitudeSymbol::Last(c) => write_row(w, &mut self.last[c], s),
      MagnitudeSymbol::Br(c) => write_row(w, &mut self.br[c], s),
    }
  }
}

impl MagnitudeCosts {
  fn cost(
    &mut self, cdf: &MagnitudeCdfs, kind: MagnitudeSymbol, s: usize,
  ) -> u32 {
    fn row<const N: usize>(
      cache: &mut Option<[u32; N]>, cdf: &[u16; N], s: usize,
    ) -> u32 {
      cache.get_or_insert_with(|| std::array::from_fn(|i| symbol_cost(cdf, i)))
        [s]
    }
    match kind {
      MagnitudeSymbol::Base(c) => row(&mut self.base[c], &cdf.base[c], s),
      MagnitudeSymbol::Last(c) => row(&mut self.last[c], &cdf.last[c], s),
      MagnitudeSymbol::Br(c) => row(&mut self.br[c], &cdf.br[c], s),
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

impl CoeffSyntax {
  fn magnitude(
    self, si: usize, pos: usize, level: usize, last: bool, levels: &[u8],
    mut emit: impl FnMut(MagnitudeSymbol, usize),
  ) {
    let ctx = ContextWriter::get_nz_map_ctx(
      levels,
      pos,
      self.bhl,
      self.area,
      si,
      last,
      self.tx_size,
      self.tx_class,
    );
    if last {
      emit(MagnitudeSymbol::Last(ctx), level.min(3) - 1);
    } else {
      emit(MagnitudeSymbol::Base(ctx), level.min(3));
    }
    if level > NUM_BASE_LEVELS {
      let ctx =
        ContextWriter::get_br_ctx(levels, pos, self.bhl, self.tx_class);
      let base_range = level - NUM_BASE_LEVELS - 1;
      for offset in (0..COEFF_BASE_RANGE).step_by(BR_CDF_SIZE - 1) {
        let s = (base_range - offset).min(BR_CDF_SIZE - 1);
        emit(MagnitudeSymbol::Br(ctx), s);
        if s < BR_CDF_SIZE - 1 {
          break;
        }
      }
    }
  }
}

pub(crate) struct CoeffRateModel {
  start: Counter,
  syntax: CoeffSyntax,
  skip: [HeaderSymbol; 2],
  tx_type: Option<HeaderSymbol>,
  eob_flag: [HeaderSymbol; 11],
  eob_extra: [[HeaderSymbol; 2]; EOB_COEF_CONTEXTS],
  dc_sign: [HeaderSymbol; 2],
  cdfs: MagnitudeCdfs,
  costs: MagnitudeCosts,
}

impl ContextWriter<'_> {
  pub(crate) fn coeff_rate_model<W: Writer>(
    &self, w: &W, plane: usize, bo: TileBlockOffset,
    pred_mode: PredictionMode, tx_size: TxSize, tx_type: TxType,
    plane_bsize: BlockSize, xdec: usize, ydec: usize,
    use_reduced_tx_set: bool, frame_clipped_txw: usize,
    frame_clipped_txh: usize,
  ) -> CoeffRateModel {
    let w = w.fork_counter();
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
    let class = usize::from(tx_class != TX_CLASS_2D);
    let flags: &[u16] = match eob_multi_size(tx_size) {
      0 => &self.fc.eob_flag_cdf16[p][class],
      1 => &self.fc.eob_flag_cdf32[p][class],
      2 => &self.fc.eob_flag_cdf64[p][class],
      3 => &self.fc.eob_flag_cdf128[p][class],
      4 => &self.fc.eob_flag_cdf256[p][class],
      5 => &self.fc.eob_flag_cdf512[p][class],
      _ => &self.fc.eob_flag_cdf1024[p][class],
    };
    let mut eob_flag: [HeaderSymbol; 11] = Default::default();
    for (s, entry) in eob_flag.iter_mut().take(flags.len()).enumerate() {
      *entry = HeaderSymbol::new(flags, s);
    }
    let is_inter = !pred_mode.is_intra();
    let tx_set = get_tx_set(tx_size, is_inter, use_reduced_tx_set);
    let type_symbol = if plane == 0 && num_tx_set[tx_set as usize] > 1 {
      let square = tx_size.sqr() as usize;
      let index = get_tx_set_index(tx_size, is_inter, use_reduced_tx_set);
      let cdf: &[u16] = match (is_inter, index) {
        (true, 1) => &self.fc.inter_tx_1_cdf[square],
        (true, 2) => &self.fc.inter_tx_2_cdf[square],
        (true, 3) => &self.fc.inter_tx_3_cdf[square],
        (false, 1) => &self.fc.intra_tx_1_cdf[square][pred_mode as usize],
        (false, 2) => &self.fc.intra_tx_2_cdf[square][pred_mode as usize],
        _ => unreachable!(),
      };
      Some(HeaderSymbol::new(
        cdf,
        av1_tx_ind[tx_set as usize][tx_type as usize],
      ))
    } else {
      None
    };
    let pair =
      |cdf: &[u16; 2]| std::array::from_fn(|i| HeaderSymbol::new(cdf, i));
    CoeffRateModel {
      skip: pair(&self.fc.txb_skip_cdf[txs][ctx.txb_skip_ctx]),
      tx_type: type_symbol,
      eob_flag,
      eob_extra: self.fc.eob_extra_cdf[txs][p].each_ref().map(pair),
      dc_sign: pair(&self.fc.dc_sign_cdf[p][ctx.dc_sign_ctx]),
      syntax: CoeffSyntax {
        tx_size,
        tx_class,
        bhl: Self::get_txb_bhl(tx_size),
        area: av1_get_coded_tx_size(tx_size).area(),
        scan: av1_scan_orders[tx_size as usize][tx_type as usize].scan,
      },
      cdfs: MagnitudeCdfs {
        base: self.fc.coeff_base_cdf[txs][p],
        last: self.fc.coeff_base_eob_cdf[txs][p],
        br: self.fc.coeff_br_cdf[txs.min(TxSize::TX_32X32 as usize)][p],
      },
      costs: MagnitudeCosts {
        base: [None; SIG_COEF_CONTEXTS],
        last: [None; SIG_COEF_CONTEXTS_EOB],
        br: [None; LEVEL_CONTEXTS],
      },
      start: w,
    }
  }
}

enum HeaderEvent<'a> {
  Symbol(&'a HeaderSymbol),
  Literal(u8, u32),
}

impl CoeffRateModel {
  fn header(&self, eob: u16, mut emit: impl FnMut(HeaderEvent)) {
    emit(HeaderEvent::Symbol(&self.skip[usize::from(eob == 0)]));
    if eob == 0 {
      return;
    }
    if let Some(s) = &self.tx_type {
      emit(HeaderEvent::Symbol(s));
    }
    let (pt, extra) = ContextWriter::get_eob_pos_token(eob);
    emit(HeaderEvent::Symbol(&self.eob_flag[pt as usize - 1]));
    let bits = k_eob_offset_bits[pt as usize] as u8;
    if bits != 0 {
      emit(HeaderEvent::Symbol(
        &self.eob_extra[pt as usize - 3][(extra >> (bits - 1)) as usize],
      ));
      emit(HeaderEvent::Literal(bits - 1, extra));
    }
  }

  pub(crate) fn skip_cost(&self, skip: bool) -> u32 {
    self.skip[usize::from(skip)].cost()
  }

  pub(crate) fn eob_cost(&self, eob: u16) -> u32 {
    // SAH: get_eob_cost. Skip and transform type are separate syntax.
    self.header_cost(eob)
      - self.skip_cost(false)
      - self.tx_type.as_ref().map_or(0, |s| s.cost())
  }

  pub(crate) fn header_cost(&self, eob: u16) -> u32 {
    let mut cost = 0;
    self.header(eob, |event| {
      cost += match event {
        HeaderEvent::Symbol(s) => s.cost(),
        HeaderEvent::Literal(n, _) => u32::from(n) << COEFF_RATE_BITS,
      }
    });
    cost
  }

  pub(crate) fn coeff_cost(
    &mut self, si: usize, pos: usize, signed_level: i32, is_last: bool,
    levels: &[u8],
  ) -> u32 {
    let level = signed_level.unsigned_abs() as usize;
    let mut cost = 0;
    self.syntax.magnitude(si, pos, level, is_last, levels, |kind, s| {
      cost += self.costs.cost(&self.cdfs, kind, s);
    });
    if level > 0 {
      cost += if si == 0 {
        self.dc_sign[usize::from(signed_level < 0)].cost()
      } else {
        1 << COEFF_RATE_BITS
      };
      if let Some(golomb) =
        level.checked_sub(COEFF_BASE_RANGE + NUM_BASE_LEVELS + 1)
      {
        cost += (2 * (golomb as u32 + 1).ilog2() + 1) << COEFF_RATE_BITS;
      }
    }
    cost
  }

  /// Adaptive cost of a complete block in 1/512-bit units. Repeated symbols
  /// share private CDF state and the same arithmetic range in syntax order.
  pub(crate) fn total_cost<T: Coefficient>(
    &self, qcoeffs: &[T], eob: u16,
  ) -> u32 {
    let mut w = self.start.clone();
    let before = w.position::<COEFF_RATE_BITS>();
    self.header(eob, |event| match event {
      HeaderEvent::Symbol(s) => s.write(&mut w),
      HeaderEvent::Literal(n, value) => w.literal(n, value),
    });
    if eob != 0 {
      let mut cdfs = self.cdfs.clone();
      let mut levels = [0u8; TX_PAD_2D];
      let scan = &self.syntax.scan[..usize::from(eob)];
      for &pos in scan {
        let pos = usize::from(pos);
        levels[pos + (pos >> self.syntax.bhl) * TX_PAD_HOR] =
          i32::cast_from(qcoeffs[pos]).unsigned_abs().min(127) as u8;
      }
      for (si, &pos) in scan.iter().enumerate().rev() {
        let pos = usize::from(pos);
        let level = i32::cast_from(qcoeffs[pos]).unsigned_abs() as usize;
        self.syntax.magnitude(
          si,
          pos,
          level,
          si + 1 == scan.len(),
          &levels,
          |kind, s| cdfs.write(&mut w, kind, s),
        );
      }
      for (si, &pos) in scan.iter().enumerate() {
        let val = i32::cast_from(qcoeffs[usize::from(pos)]);
        if val == 0 {
          continue;
        }
        if si == 0 {
          self.dc_sign[usize::from(val < 0)].write(&mut w);
        } else {
          w.bit(u16::from(val < 0));
        }
        if let Some(golomb) = val
          .unsigned_abs()
          .checked_sub((COEFF_BASE_RANGE + NUM_BASE_LEVELS + 1) as u32)
        {
          w.write_golomb(golomb);
        }
      }
    }
    (w.position::<COEFF_RATE_BITS>() - before) as u32
  }
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::cpu_features::CpuFeatureLevel;
  use rand::{Rng, SeedableRng};
  use rand_chacha::ChaChaRng;
  use std::{assert_eq, assert_ne};

  fn compare_blocks<T: Coefficient>(depth: usize) {
    let mut rng = ChaChaRng::from_seed([depth as u8; 32]);
    let mut frame = FrameBlocks::new(32, 32);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(117);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    let mut writer = WriterCounter::new();
    let mut sizes = 0;
    // Continue with each previous block's arithmetic range, adapted CDFs,
    // and updated neighbour contexts.
    for w in [4, 8, 16, 32, 64] {
      for h in [4, 8, 16, 32, 64] {
        if h > w * 4 || w > h * 4 {
          continue;
        }
        sizes += 1;
        let tx = TxSize::by_dims(w, h);
        let area = av1_get_coded_tx_size(tx).area();
        for mode in [PredictionMode::V_PRED, PredictionMode::NEARESTMV] {
          for reduced in [false, true] {
            let tx_set = get_tx_set(tx, !mode.is_intra(), reduced);
            for ty in [
              TxType::DCT_DCT,
              TxType::ADST_DCT,
              TxType::V_DCT,
              TxType::H_DCT,
              TxType::IDTX,
            ] {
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
                for eob in [0, 1, rng.random_range(2..area), area] {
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
                  let model = cw.coeff_rate_model(
                    &writer, plane, bo, mode, tx, ty, bsize, dec, dec,
                    reduced, clipped.0, clipped.1,
                  );
                  let modeled = model.total_cost(&q, eob);
                  let initial = writer.position::<COEFF_RATE_BITS>();
                  cw.write_coeffs_lv_map(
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
                  assert_eq!(
                    modeled,
                    (writer.position::<COEFF_RATE_BITS>() - initial) as u32,
                    "depth={depth} plane={plane} {tx:?} {ty:?} eob={eob}"
                  );
                }
              }
            }
          }
        }
      }
    }
    assert_eq!(sizes, TxSize::TX_SIZES_ALL);
  }

  fn symbol<const N: usize>(_: &Counter, cdf: &[u16; N], s: usize) -> u32 {
    let upper = if s == 0 { 32768 } else { cdf[s - 1] };
    let lower = if s + 1 == N { 0 } else { cdf[s] };
    let mut p = u32::from(upper - lower).clamp(4, 32767);
    let mut bits = 0;
    while p < 16384 {
      p *= 2;
      bits += 512;
    }
    let normalized = ((p + 64) / 128).min(255);
    bits + (-512.0 * (f64::from(normalized) / 256.0).log2()).round() as u32
  }

  #[test]
  fn coeff_opt_rectangular_eob_family() {
    let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    for tx in [TX_16X64, TX_64X16] {
      {
        let mut frame = FrameBlocks::new(16, 16);
        let mut blocks = frame.as_tile_blocks_mut();
        let mut fc = CDFContext::new(100);
        for _ in 0..20 {
          update_cdf(&mut fc.eob_flag_cdf512[1][0], 9);
          update_cdf(&mut fc.eob_flag_cdf1024[1][0], 0);
        }
        let small = fc.eob_flag_cdf512[1][0];
        let large = fc.eob_flag_cdf1024[1][0];
        let mut w = WriterCounter::new();
        // With zero neighbours the nonempty chroma skip symbol uses context 7.
        // EOB 512 uses flag symbol 9, a one in extra context 7, and seven raw bits.
        let expected = symbol(&w, &fc.txb_skip_cdf[3][7], 0)
          + symbol(&w, &small, 9)
          + symbol(&w, &fc.eob_extra_cdf[3][1][7], 1)
          + (7 << COEFF_RATE_BITS);
        assert_ne!(symbol(&w, &small, 9), symbol(&w, &large, 9));
        let mut cw =
          ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
        let model = cw.coeff_rate_model(
          &w,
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
        assert_eq!(model.header_cost(512), expected);
        let mut q = [0i16; 512];
        let last =
          av1_scan_orders[tx as usize][TxType::DCT_DCT as usize].scan[511];
        q[usize::from(last)] = 1;
        cw.write_coeffs_lv_map(
          &mut w,
          1,
          bo,
          &q,
          512,
          PredictionMode::NEARESTMV,
          tx,
          TxType::DCT_DCT,
          tx.block_size(),
          0,
          0,
          false,
          tx.width(),
          tx.height(),
          CpuFeatureLevel::default(),
        );
        // The strip transforms code the EOB of their 32x16 rectangle.
        assert_ne!(fc.eob_flag_cdf512[1][0], small);
        assert_eq!(fc.eob_flag_cdf1024[1][0], large);
      }
    }
  }

  #[test]
  fn coeff_opt_cached_level_costs() {
    let tx = TX_4X4;
    let mut frame = FrameBlocks::new(1, 1);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(100);
    let mut bc = BlockContext::new(&mut blocks);
    // A negative neighbouring DC selects sign context 1.
    bc.left_coeff_context[0][0] = 1 << COEFF_CONTEXT_BITS;
    let cw = ContextWriter::new(&mut fc, bc);
    let mut w = WriterCounter::new();
    w.bool(true, 19443);
    let mut model = cw.coeff_rate_model(
      &w,
      0,
      TileBlockOffset(BlockOffset { x: 0, y: 0 }),
      PredictionMode::DC_PRED,
      tx,
      TxType::DCT_DCT,
      BLOCK_4X4,
      0,
      0,
      false,
      4,
      4,
    );
    let levels = [0u8; TX_PAD_2D];
    for val in [1i32, -2, 3, -5, 6, 14, -15, 23, -269] {
      let mag = val.unsigned_abs() as usize;
      let mut expected =
        symbol(&w, &cw.fc.coeff_base_eob_cdf[0][0][0], mag.min(3) - 1);
      if mag >= 3 {
        let br = &cw.fc.coeff_br_cdf[0][0][0];
        let continuations = ((mag - 3) / 3).min(4);
        expected += continuations as u32 * symbol(&w, br, 3);
        if continuations < 4 {
          expected += symbol(&w, br, (mag - 3) % 3);
        }
      }
      expected += symbol(&w, &cw.fc.dc_sign_cdf[0][1], usize::from(val < 0));
      if mag >= 15 {
        let bits = (mag - 14).ilog2() * 2 + 1;
        expected += bits << COEFF_RATE_BITS;
      }
      assert_eq!(model.coeff_cost(0, 0, val, true, &levels), expected);
    }
    assert_eq!(model.header_cost(0), symbol(&w, &cw.fc.txb_skip_cdf[0][0], 1));
  }

  #[test]
  fn coeff_opt_uncoded_eob() {
    let mut frame = FrameBlocks::new(4, 4);
    let mut blocks = frame.as_tile_blocks_mut();
    let mut fc = CDFContext::new(117);
    let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
    let mut w = WriterCounter::new();
    let bo = TileBlockOffset(BlockOffset { x: 0, y: 0 });
    let tx = TX_8X8;
    let mode = PredictionMode::NEARESTMV;
    let ty = TxType::DCT_DCT;
    let q = [0i16; 64];
    for _ in 0..2 {
      let m = cw.coeff_rate_model(
        &w,
        0,
        bo,
        mode,
        tx,
        ty,
        tx.block_size(),
        0,
        0,
        false,
        8,
        8,
      );
      let before = w.position::<COEFF_RATE_BITS>();
      let eob_cdfs = cw.fc.eob_flag_cdf64;
      assert!(!cw.write_coeffs_lv_map(
        &mut w,
        0,
        bo,
        &q,
        0,
        mode,
        tx,
        ty,
        tx.block_size(),
        0,
        0,
        false,
        8,
        8,
        CpuFeatureLevel::default(),
      ));
      assert_eq!(cw.fc.eob_flag_cdf64, eob_cdfs);
      assert_eq!(
        u64::from(m.total_cost(&q, 0)),
        w.position::<COEFF_RATE_BITS>() - before
      );
    }
  }

  #[test]
  fn coeff_opt_rate_matches_adaptive_writer() {
    compare_blocks::<i16>(8);
    compare_blocks::<i32>(10);
  }
}
