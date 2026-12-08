use super::*;
use crate::rdo::{sse_wxh, DistortionScale};
use rayon::prelude::*;
use std::cmp::Reverse;

// SAH: set_cdef_search_controls, search level 2 (the preset 2 level). Luma
// tries the primaries below with every secondary; chroma tries the primaries
// with secondary 0 only.
const PRIMARIES: [u8; 12] = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14];
const LUMA: usize = PRIMARIES.len() * CDEF_SEC_STRENGTHS as usize;
const CHROMA: usize = PRIMARIES.len();
const ZERO_SB: TileSuperBlockOffset =
  TileSuperBlockOffset(SuperBlockOffset { x: 0, y: 0 });

/// Combined strengths in search order: the first pass (secondary 0) for every
/// primary, then secondaries 1 to 3 for each primary in turn. Ties resolve to
/// the earlier entry, so the order is part of the selection.
const fn luma_candidates() -> [u8; LUMA] {
  let mut list = [0; LUMA];
  let mut i = 0;
  while i < CHROMA {
    let pf = PRIMARIES[i] * CDEF_SEC_STRENGTHS;
    list[i] = pf;
    let mut j = 1;
    while j < CDEF_SEC_STRENGTHS {
      list[CHROMA + 3 * i + (j as usize - 1)] = pf + j;
      j += 1;
    }
    i += 1;
  }
  list
}

const LUMA_CANDIDATES: [u8; LUMA] = luma_candidates();

/// The frame's full RD multiplier, in the units of SAH's `RDCOST`.
///
/// SAH: svt_aom_compute_rd_mult, svt_aom_compute_rd_mult_based_on_qindex and
/// update_lambda. The key frame takes the key-frame multiplier, the base
/// layer the altref one, every other layer the inter one; the frame-type
/// factor is 180/128 (144/128 above 8 bits) on the top layer and 150/128
/// (128/128) elsewhere. The lambda scale factors default to 128 and the SB
/// lambda modulation is neutral at the frame quantizer, so neither appears.
fn rd_mult(
  key: bool, level: u64, depth: u64, qindex: u8, bit_depth: usize,
) -> u64 {
  // SAH: def_kf_rd_multiplier, def_arf_rd_multiplier,
  // def_inter_rd_multiplier, which take the dc quantizer step.
  let base = if key {
    3.3
  } else if level == 0 {
    3.25
  } else {
    3.2
  };
  let q = i64::from(crate::quantize::dc_q(qindex, 0, bit_depth).get());
  let q_f = q as f64;
  // Unfused, as the C computes it, so the truncation matches.
  #[allow(clippy::suboptimal_flops)]
  let mut rdmult = ((base + 0.0015 * q_f) * q_f * q_f) as i64;
  // SAH: ROUND_POWER_OF_TWO by 4 at 10 bits and 8 at 12 bits.
  let shift = 2 * (bit_depth - 8);
  if shift > 0 {
    rdmult = (rdmult + (1 << (shift - 1))) >> shift;
  }
  let rdmult = rdmult.clamp(1, i64::from(i32::MAX));
  let top = !key && level != 0 && level >= depth;
  let factor = match (bit_depth == 8, top) {
    (true, true) => 180,
    (true, false) => 150,
    (false, true) => 144,
    (false, false) => 128,
  };
  ((rdmult * factor) >> 7) as u64
}

pub(crate) struct CdefDecision {
  pub(crate) damping: u8,
  pub(crate) bits: u8,
  pub(crate) y_strengths: [u8; 8],
  pub(crate) uv_strengths: [u8; 8],
  directions: Vec<(TileSuperBlockOffset, CdefDirections)>,
}

impl CdefDecision {
  /// Apply the chosen strengths to a full-frame copy of the deblocked input.
  pub(crate) fn filter_frame<T: Pixel>(
    &self, fi: &FrameInvariants<T>, input: &Frame<T>, tb: &TileBlocks<'_>,
    output: &mut TileMut<'_, T>,
  ) {
    for (sbo, dirs) in &self.directions {
      cdef_filter_superblock(
        fi,
        input,
        output,
        tb,
        *sbo,
        tb.get_cdef(*sbo),
        dirs,
      );
    }
  }
}

struct MeasuredBlock {
  sbo: TileSuperBlockOffset,
  directions: CdefDirections,
  errors: StrengthErrors,
}

/// Squared error per candidate, indexed like `LUMA_CANDIDATES` and
/// `PRIMARIES`. Chroma holds the sum of both chroma planes.
struct StrengthErrors {
  y: [u64; LUMA],
  uv: [u64; CHROMA],
}

type Pair = (u8, u8);

impl StrengthErrors {
  fn closest(&self, pairs: &[Pair]) -> (usize, u64) {
    pairs
      .iter()
      .enumerate()
      .map(|(index, &(y, uv))| {
        (index, self.y[usize::from(y)] + self.uv[usize::from(uv)])
      })
      .min_by_key(|&(_, error)| error)
      .unwrap()
  }
}

/// Plain squared error over the listed 8×8 luma units, scaled to 8 bits.
// SAH: svt_aom_compute_cdef_dist_8bit_c, svt_aom_compute_cdef_dist_16bit_c
fn units_sse<T: Pixel>(
  src: &PlaneRegion<'_, T>, filtered: &PlaneRegion<'_, T>,
  units: &[(usize, usize)], bit_depth: usize, cpu: CpuFeatureLevel,
) -> u64 {
  let PlaneConfig { xdec, ydec, .. } = *src.plane_cfg;
  let (w, h) = (8 >> xdec, 8 >> ydec);
  let one = DistortionScale::default();
  let sum: u64 = units
    .iter()
    .map(|&(bx, by)| {
      let area = Area::Rect {
        x: (bx * w) as isize,
        y: (by * h) as isize,
        width: w,
        height: h,
      };
      sse_wxh(
        &src.subregion(area),
        &filtered.subregion(area),
        w,
        h,
        |_, _| one,
        bit_depth,
        cpu,
      )
      .0
    })
    .sum();
  sum >> (2 * (bit_depth - 8))
}

// SAH: cdef_seg_search
fn measure_block<T: Pixel>(
  fi: &FrameInvariants<T>, input: &Frame<T>, source: &Frame<T>,
  frame_blocks: &FrameBlocks, sbo: TileSuperBlockOffset, damping: u8,
) -> Option<MeasuredBlock> {
  let bo = sbo.block_offset(0, 0).0;
  let cols = (frame_blocks.cols - bo.x).min(MIB_SIZE);
  let rows = (frame_blocks.rows - bo.y).min(MIB_SIZE);
  let blocks = TileBlocks::new(frame_blocks, bo.x, bo.y, cols, rows);
  // SAH: svt_sb_compute_cdef_list. Only 8×8 units with a coded block are
  // filtered, so only they are measured.
  let units: Vec<_> = (0..8)
    .flat_map(|by| (0..8).map(move |bx| (bx, by)))
    .filter(|&(bx, by)| {
      let b = ZERO_SB.block_offset(2 * bx, 2 * by);
      b.0.x < blocks.cols()
        && b.0.y < blocks.rows()
        && !(blocks[b].skip
          & blocks[ZERO_SB.block_offset(2 * bx + 1, 2 * by)].skip
          & blocks[ZERO_SB.block_offset(2 * bx, 2 * by + 1)].skip
          & blocks[ZERO_SB.block_offset(2 * bx + 1, 2 * by + 1)].skip)
    })
    .collect();
  if units.is_empty() {
    return None;
  }

  let directions =
    cdef_analyze_superblock(fi, input, &frame_blocks.as_tile_blocks(), sbo);
  let origin = sbo.plane_offset(&input.planes[0].cfg);
  let rect = TileRect {
    x: origin.x as usize,
    y: origin.y as usize,
    width: cols * MI_SIZE,
    height: rows * MI_SIZE,
  };
  let src = Tile::new(source, rect).home();
  let mut filtered = Frame::new_with_padding(
    rect.width,
    rect.height,
    fi.sequence.chroma_sampling,
    0,
  );
  let chroma = fi.sequence.chroma_sampling != Cs400;
  let bit_depth = fi.sequence.bit_depth;
  let mut errors = StrengthErrors { y: [0; LUMA], uv: [0; CHROMA] };
  for (i, &y) in LUMA_CANDIDATES.iter().enumerate() {
    // The first pass entries share their strength with the chroma list.
    let uv = if i < CHROMA { y } else { 0 };
    // Read the halo from the same deblocked frame used by the final filter.
    filter_superblock_with_strengths(
      fi,
      input,
      &mut filtered.as_tile_mut(),
      &blocks,
      ZERO_SB,
      &directions,
      origin,
      damping,
      y,
      uv,
    );
    let error = |pli: usize| {
      units_sse(
        &src.planes[pli],
        &filtered.planes[pli].region(Area::Rect {
          x: 0,
          y: 0,
          width: rect.width >> filtered.planes[pli].cfg.xdec,
          height: rect.height >> filtered.planes[pli].cfg.ydec,
        }),
        &units,
        bit_depth,
        fi.cpu_feature_level,
      )
    };
    errors.y[i] = error(0);
    if chroma && i < CHROMA {
      errors.uv[i] = error(1) + error(2);
    }
  }
  Some(MeasuredBlock { sbo, directions, errors })
}

// Add the pair giving the greatest reduction from the current block minima.
// Ties keep the earliest pair in luma-major candidate order.
// SAH: svt_search_one_dual_c
fn best_addition(
  blocks: &[&StrengthErrors], existing: &[Pair], chroma: bool,
) -> Pair {
  let uv_count = if chroma { CHROMA } else { 1 };
  if existing.is_empty() {
    // With one pair all blocks use the same two strengths. The two sums
    // separate exactly, without evaluating every combination.
    let (_, y) = (0..LUMA)
      .into_par_iter()
      .map(|i| (blocks.iter().map(|b| b.y[i]).sum::<u64>(), i))
      .min()
      .unwrap();
    let (_, uv) = (0..uv_count)
      .into_par_iter()
      .map(|i| (blocks.iter().map(|b| b.uv[i]).sum::<u64>(), i))
      .min()
      .unwrap();
    return (y as u8, uv as u8);
  }

  let bounds: Vec<_> = blocks
    .iter()
    .map(|&block| {
      let (_, current) = block.closest(existing);
      let uv_min = *block.uv[..uv_count].iter().min().unwrap();
      (block, current, current.saturating_sub(uv_min))
    })
    .collect();

  // Each job owns contiguous luma rows. Keep the chroma loop contiguous so
  // every candidate in a row reuses the same per-block bounds and UV errors.
  const ROWS: usize = 4;
  let (_, y, uv) = (0..LUMA / ROWS)
    .into_par_iter()
    .map(|group| {
      let first = group * ROWS;
      let mut gains = [[0u64; CHROMA]; ROWS];
      for &(block, current, max_y) in &bounds {
        for (row, &y) in gains.iter_mut().zip(&block.y[first..first + ROWS]) {
          if y < max_y {
            let threshold = current - y;
            for (gain, &uv) in row[..uv_count].iter_mut().zip(&block.uv) {
              *gain += threshold.saturating_sub(uv);
            }
          }
        }
      }
      gains
        .iter()
        .enumerate()
        .flat_map(|(row, gains)| {
          gains[..uv_count].iter().enumerate().map(move |(uv, &gain)| {
            (Reverse(gain), (first + row) as u8, uv as u8)
          })
        })
        .min()
        .unwrap()
    })
    .min()
    .unwrap();
  (y, uv)
}

/// Choose the number of strength bits and the pairs, as candidate indices.
// SAH: finish_cdef_search, joint_strength_search_dual
fn select_table(
  blocks: &[&StrengthErrors], lambda: f64, chroma: bool,
) -> (f64, u8, [Pair; 8]) {
  let mut best = (f64::INFINITY, 0, [(0, 0); 8]);
  // Every size starts with the same greedy prefix before its refinement.
  let mut seed = [(0, 0); 8];
  let mut seed_len = 0;
  for bits in 0..=3 {
    let n = 1 << bits;
    for i in seed_len..n {
      seed[i] = best_addition(blocks, &seed[..i], chroma);
    }
    seed_len = n;
    let mut pairs = seed;
    // The refinement cycles through the table four times. An unchanged
    // pass is a fixed point since every replacement has a deterministic tie.
    if n > 1 {
      for _ in 0..4 {
        let previous = pairs;
        for _ in 0..n {
          pairs[..n].rotate_left(1);
          pairs[n - 1] = best_addition(blocks, &pairs[..n - 1], chroma);
        }
        if pairs == previous {
          break;
        }
      }
    }
    let distortion: u64 =
      blocks.iter().map(|b| b.closest(&pairs[..n]).1).sum();
    // An index per measured block plus a luma and a chroma strength per
    // entry; libaom: av1_cdef_search signals no chroma strength in 4:0:0.
    let strength_bits = 6 * if chroma { 2 } else { 1 };
    let rate = blocks.len() * bits + n * strength_bits;
    let cost = lambda.mul_add(rate as f64, distortion as f64);
    if cost < best.0 {
      best = (cost, bits as u8, pairs);
    }
  }
  best
}

pub(crate) fn search_frame_cdef<T: Pixel>(
  fi: &FrameInvariants<T>, deblocked: &Frame<T>, source: &Frame<T>,
  blocks: &mut FrameBlocks,
) -> CdefDecision {
  // A 128×128 superblock signals an index for each of its four 64×64 units.
  // Split measurement, index storage and filter application by unit before enabling it.
  debug_assert!(!fi.sequence.use_128x128_superblock);
  // SAH: cdef_seg_search fixes the damping from the base quantizer.
  let damping = 3 + (fi.base_q_idx >> 6);
  let sb_cols = blocks.cols.div_ceil(MIB_SIZE);
  let sb_rows = blocks.rows.div_ceil(MIB_SIZE);
  let measured: Vec<_> = (0..sb_cols * sb_rows)
    .into_par_iter()
    .filter_map(|i| {
      let sbo = TileSuperBlockOffset(SuperBlockOffset {
        x: i % sb_cols,
        y: i / sb_cols,
      });
      measure_block(fi, deblocked, source, blocks, sbo, damping)
    })
    .collect();
  let chroma = fi.sequence.chroma_sampling != Cs400;
  // SAH: finish_cdef_search costs RDCOST(rdmult, bits << 9, sse * 16), which
  // is bits * rdmult + 2048 * sse, so one bit costs rdmult / 2048 of SSE. The
  // division is by a power of two and the cost stays exact in f64.
  let depth = crate::api::internal::InterConfig::new(&fi.config).pyramid_depth;
  let lambda = rd_mult(
    fi.frame_type == crate::api::FrameType::KEY,
    fi.pyramid_level,
    depth,
    fi.base_q_idx,
    fi.sequence.bit_depth,
  ) as f64
    / 2048.0;
  let errors: Vec<_> = measured.iter().map(|b| &b.errors).collect();
  let (_, bits, pairs) = select_table(&errors, lambda, chroma);
  let mut tb = blocks.as_tile_blocks_mut();
  let mut directions = Vec::with_capacity(measured.len());
  for block in measured {
    let (index, _) = block.errors.closest(&pairs[..1 << bits]);
    tb.set_cdef(block.sbo, index as u8);
    directions.push((block.sbo, block.directions));
  }
  CdefDecision {
    damping,
    bits,
    y_strengths: pairs.map(|p| LUMA_CANDIDATES[usize::from(p.0)]),
    uv_strengths: pairs
      .map(|p| PRIMARIES[usize::from(p.1)] * CDEF_SEC_STRENGTHS),
    directions,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn preferred(y: usize, uv: usize) -> StrengthErrors {
    let mut errors = StrengthErrors { y: [1000; LUMA], uv: [1000; CHROMA] };
    errors.y[y] = 0;
    errors.uv[uv] = 0;
    errors
  }

  #[test]
  fn cdef_candidates_follow_reference_level_two() {
    let expected: [u8; LUMA] = [
      0, 4, 8, 16, 20, 24, 32, 36, 40, 48, 52, 56, // first pass
      1, 2, 3, 5, 6, 7, 9, 10, 11, 17, 18, 19, 21, 22, 23, 25, 26, 27, 33, 34,
      35, 37, 38, 39, 41, 42, 43, 49, 50, 51, 53, 54, 55, 57, 58, 59,
    ];
    assert_eq!(LUMA_CANDIDATES, expected);
  }

  fn planes<T: Pixel>(
    size: usize, dec: usize, error: impl Fn(usize, usize) -> u16,
  ) -> (Plane<T>, Plane<T>) {
    let mut a = Plane::<T>::new(size, size, dec, dec, 0, 0);
    let mut b = Plane::<T>::new(size, size, dec, dec, 0, 0);
    let stride = a.cfg.stride;
    for y in 0..size {
      for x in 0..size {
        a.data[y * stride + x] = T::cast_from(100u16);
        b.data[y * stride + x] = T::cast_from(100 + error(x, y));
      }
    }
    (a, b)
  }

  fn sse<T: Pixel>(
    (a, b): &(Plane<T>, Plane<T>), units: &[(usize, usize)], depth: usize,
  ) -> u64 {
    let full =
      Area::Rect { x: 0, y: 0, width: a.cfg.width, height: a.cfg.height };
    let cpu = CpuFeatureLevel::default();
    units_sse(&a.region(full), &b.region(full), units, depth, cpu)
  }

  #[test]
  fn cdef_units_sse_is_plain_and_bit_depth_scaled() {
    // 16×16 luma: unit (0, 0) differs by 3, unit (1, 1) by 5, others by 7.
    let error = |x: usize, y: usize| match (x / 8, y / 8) {
      (0, 0) => 3,
      (1, 1) => 5,
      _ => 7,
    };
    let luma8 = planes::<u8>(16, 0, error);
    // 64 samples × 3² and 64 × 5²; the units with error 7 are not listed.
    assert_eq!(sse(&luma8, &[(0, 0), (1, 1)], 8), 576 + 1600);
    assert_eq!(sse(&luma8, &[], 8), 0);
    // At 10 bits the sum drops two bits per extra depth bit: 2176 >> 4.
    let luma10 = planes::<u16>(16, 0, error);
    assert_eq!(sse(&luma10, &[(0, 0), (1, 1)], 10), 136);

    // 4:2:0 chroma units are 4×4: only unit (1, 0) differs, by 2.
    let chroma = planes::<u8>(8, 1, |x, y| u16::from(x >= 4 && y < 4) * 2);
    assert_eq!(sse(&chroma, &[(1, 0)], 8), 16 * 4);
    assert_eq!(sse(&chroma, &[(0, 0), (0, 1), (1, 1)], 8), 0);
  }

  #[test]
  fn cdef_one_pair_is_best_everywhere() {
    let block = preferred(13, 7);
    let (cost, bits, pairs) = select_table(&[&block; 10], 1.0, true);
    // No index bits; one luma and one chroma strength of 6 bits each.
    assert_eq!(cost, 12.0);
    assert_eq!(bits, 0);
    assert_eq!(pairs[0], (13, 7));
  }

  #[test]
  fn cdef_rd_mult_matches_reference_values() {
    // 8-bit values are the full lambdas finish_cdef_search printed in an SAH
    // preset 2 encode; 10-bit values are svt_aom_compute_rd_mult by hand
    // (dc step 369 at qindex 100).
    assert_eq!(rd_mult(true, 0, 2, 30, 8), 4017);
    assert_eq!(rd_mult(false, 0, 2, 28, 8), 3711);
    assert_eq!(rd_mult(false, 0, 2, 111, 8), 48423);
    assert_eq!(rd_mult(false, 1, 2, 35, 8), 5221);
    assert_eq!(rd_mult(false, 2, 2, 60, 8), 15010);
    assert_eq!(rd_mult(true, 0, 2, 100, 10), 32794);
    assert_eq!(rd_mult(false, 2, 2, 100, 10), 35935);
    // Without a pyramid every inter frame is on the base layer.
    assert_eq!(rd_mult(false, 0, 0, 28, 8), 3711);
  }

  #[test]
  fn cdef_lambda_decides_index_bits() {
    // Two populations of 2 blocks each. One shared pair misses both strengths
    // of one population, 1000 + 1000 per block: distortion 4000 for 12 bits.
    // Two pairs reach zero distortion for 4 × 1 + 2 × 12 = 28 bits.
    let first = preferred(6, 3);
    let second = preferred(40, 9);
    let blocks = [&first, &second, &second, &first];
    // λ = 1: 4000 + 12 against 0 + 28, so two pairs win.
    let (cost, bits, pairs) = select_table(&blocks, 1.0, true);
    assert_eq!((cost, bits), (28.0, 1));
    let table = &pairs[..2];
    assert!(table.contains(&(6, 3)) && table.contains(&(40, 9)));
    for block in blocks {
      assert_eq!(block.closest(table).1, 0);
    }
    // λ = 250: 4000 + 12 × 250 = 7000 equals 28 × 250; the tie keeps the
    // smaller table. Just below it, two pairs win.
    let (cost, bits, pairs) = select_table(&blocks, 250.0, true);
    assert_eq!((cost, bits, pairs[0]), (7000.0, 0, (6, 3)));
    let (_, bits, _) = select_table(&blocks, 249.0, true);
    assert_eq!(bits, 1);
  }

  #[test]
  fn cdef_monochrome_rate_has_no_chroma_strengths() {
    let block = preferred(20, 0);
    let (cost, bits, pairs) = select_table(&[&block; 3], 2.0, false);
    assert_eq!((cost, bits, pairs[0]), (12.0, 0, (20, 0)));
  }

  #[test]
  fn cdef_greedy_search_matches_reference_sums() {
    // Block errors chosen by hand. One pair: luma sums 10, 7, 9 and chroma
    // sums 5, 6, so (1, 0). Adding a second pair to {(1, 0)}: block minima
    // are 8 and 4; the best gain is (2, 1) reaching 1 + 1 on the first block.
    let mut a = StrengthErrors { y: [100; LUMA], uv: [100; CHROMA] };
    let mut b = StrengthErrors { y: [100; LUMA], uv: [100; CHROMA] };
    a.y[..3].copy_from_slice(&[4, 5, 1]);
    b.y[..3].copy_from_slice(&[6, 2, 8]);
    a.uv[..2].copy_from_slice(&[3, 1]);
    b.uv[..2].copy_from_slice(&[2, 5]);
    let blocks = [&a, &b];
    assert_eq!(best_addition(&blocks, &[], true), (1, 0));
    assert_eq!(a.closest(&[(1, 0)]), (0, 8));
    assert_eq!(b.closest(&[(1, 0)]), (0, 4));
    assert_eq!(best_addition(&blocks, &[(1, 0)], true), (2, 1));
  }

  #[test]
  fn cdef_parallel_selection_matches_serial_candidates() {
    // Nonuniform errors with repeated minima across row groups and UV indices.
    let measured: Vec<_> = (0..21)
      .map(|i| StrengthErrors {
        y: std::array::from_fn(|y| ((i * 3 + y % 23) % 17 * 3) as u64),
        uv: std::array::from_fn(|uv| ((i * 7 + uv % 29) % 19 * 2) as u64),
      })
      .collect();
    let blocks: Vec<_> = measured.iter().collect();
    let existing = [(11, 4), (22, 7)];
    let expected = |chroma: bool| {
      let uv_count = if chroma { CHROMA } else { 1 };
      (0..LUMA)
        .flat_map(|y| (0..uv_count).map(move |uv| (y, uv)))
        .map(|(y, uv)| {
          let distortion = blocks
            .iter()
            .map(|b| {
              let next = b.y[y] + b.uv[uv];
              existing
                .iter()
                .map(|&(a, c)| b.y[a as usize] + b.uv[c as usize])
                .fold(next, u64::min)
            })
            .sum::<u64>();
          (distortion, (y as u8, uv as u8))
        })
        .min()
        .unwrap()
        .1
    };
    let mut first_table = None;
    for threads in [1, 2, 4] {
      let pool =
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
      for chroma in [false, true] {
        let pair = pool.install(|| best_addition(&blocks, &existing, chroma));
        assert_eq!(pair, expected(chroma));
      }
      let table = pool.install(|| select_table(&blocks, 0.25, true));
      assert_eq!(*first_table.get_or_insert(table), table);
    }
  }

  #[test]
  fn cdef_ties_and_all_skipped_choose_zero() {
    let tied = StrengthErrors { y: [2; LUMA], uv: [3; CHROMA] };
    for blocks in [&[&tied][..], &[]] {
      for chroma in [false, true] {
        let (_, bits, pairs) = select_table(blocks, 1.0, chroma);
        assert_eq!(bits, 0);
        assert_eq!(pairs[0], (0, 0));
      }
    }
  }
}
