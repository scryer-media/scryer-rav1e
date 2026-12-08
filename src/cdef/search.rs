use super::*;
use crate::rdo::frame_loop_plane_error;
use rayon::prelude::*;
use std::cmp::Reverse;

const STRENGTHS: usize = 64;
const DAMPINGS: usize = 4;
const ZERO_SB: TileSuperBlockOffset =
  TileSuperBlockOffset(SuperBlockOffset { x: 0, y: 0 });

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
  errors: [StrengthErrors; DAMPINGS],
}

struct StrengthErrors {
  y: [u64; STRENGTHS],
  uv: [u64; STRENGTHS],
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

fn measure_block<T: Pixel>(
  fi: &FrameInvariants<T>, input: &Frame<T>, source: &Frame<T>,
  frame_blocks: &FrameBlocks, sbo: TileSuperBlockOffset,
) -> Option<MeasuredBlock> {
  let bo = sbo.block_offset(0, 0).0;
  let cols = (frame_blocks.cols - bo.x).min(MIB_SIZE);
  let rows = (frame_blocks.rows - bo.y).min(MIB_SIZE);
  let blocks = TileBlocks::new(frame_blocks, bo.x, bo.y, cols, rows);
  if (0..rows).all(|y| blocks[y].iter().all(|b| b.skip)) {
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
  let planes = if fi.sequence.chroma_sampling == Cs400 { 1 } else { 3 };
  let errors = std::array::from_fn(|d| {
    let mut errors = StrengthErrors { y: [0; STRENGTHS], uv: [0; STRENGTHS] };
    for strength in 0..STRENGTHS {
      // Each plane filters independently, so the diagonal of the Cartesian
      // product supplies every luma and chroma error for joint selection.
      // Read the halo from the same deblocked frame used by the final filter.
      filter_superblock_with_strengths(
        fi,
        input,
        &mut filtered.as_tile_mut(),
        &blocks,
        ZERO_SB,
        &directions,
        origin,
        3 + d as u8,
        strength as u8,
        strength as u8,
      );
      let error = |pli| {
        frame_loop_plane_error(
          PlaneBlockOffset(bo),
          ZERO_SB,
          1,
          1,
          fi,
          &blocks,
          &filtered,
          &src,
          pli,
        )
      };
      errors.y[strength] = error(0);
      errors.uv[strength] = (1..planes).map(error).sum();
    }
    errors
  });
  Some(MeasuredBlock { sbo, directions, errors })
}

// Add the pair giving the greatest reduction from the current block minima.
// Ties use the first pair in luma-major order, as in the reference search.
fn best_addition(
  blocks: &[&StrengthErrors], existing: &[Pair], chroma: bool,
) -> Pair {
  let uv_count = if chroma { STRENGTHS } else { 1 };
  if existing.is_empty() {
    // With one pair all blocks use the same two strengths. The two sums
    // separate exactly, without evaluating 4096 combinations.
    let (_, y) = (0..STRENGTHS)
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
  let (_, y, uv) = (0..STRENGTHS / ROWS)
    .into_par_iter()
    .map(|group| {
      let first = group * ROWS;
      let mut gains = [[0u64; STRENGTHS]; ROWS];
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
    // Full joint search cycles through the table four times. An unchanged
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
    let rate = 4 + n * if chroma { 12 } else { 6 } + blocks.len() * bits;
    let cost = lambda.mul_add(rate as f64, distortion as f64);
    if cost < best.0 {
      best = (cost, bits as u8, pairs);
    }
  }
  best
}

fn select_damping(
  measured: &[MeasuredBlock], lambda: f64, chroma: bool,
) -> (f64, usize, u8, [Pair; 8]) {
  (0..DAMPINGS)
    .into_par_iter()
    .map(|d| {
      let errors: Vec<_> = measured.iter().map(|b| &b.errors[d]).collect();
      let (cost, bits, pairs) = select_table(&errors, lambda, chroma);
      (cost, d, bits, pairs)
    })
    .min_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
    .unwrap()
}

pub(crate) fn search_frame_cdef<T: Pixel>(
  fi: &FrameInvariants<T>, deblocked: &Frame<T>, source: &Frame<T>,
  blocks: &mut FrameBlocks,
) -> CdefDecision {
  // A 128×128 superblock signals an index for each of its four 64×64 units.
  // Split measurement, index storage and filter application by unit before enabling it.
  debug_assert!(!fi.sequence.use_128x128_superblock);
  let sb_cols = blocks.cols.div_ceil(MIB_SIZE);
  let sb_rows = blocks.rows.div_ceil(MIB_SIZE);
  let measured: Vec<_> = (0..sb_cols * sb_rows)
    .into_par_iter()
    .filter_map(|i| {
      let sbo = TileSuperBlockOffset(SuperBlockOffset {
        x: i % sb_cols,
        y: i / sb_cols,
      });
      measure_block(fi, deblocked, source, blocks, sbo)
    })
    .collect();
  let chroma = fi.sequence.chroma_sampling != Cs400;
  let (_, d, bits, pairs) = select_damping(&measured, fi.lambda, chroma);
  let mut tb = blocks.as_tile_blocks_mut();
  let mut directions = Vec::with_capacity(measured.len());
  for block in measured {
    let (index, _) = block.errors[d].closest(&pairs[..1 << bits]);
    tb.set_cdef(block.sbo, index as u8);
    directions.push((block.sbo, block.directions));
  }
  CdefDecision {
    damping: 3 + d as u8,
    bits,
    y_strengths: pairs.map(|p| p.0),
    uv_strengths: pairs.map(|p| p.1),
    directions,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn preferred(y: usize, uv: usize) -> StrengthErrors {
    let mut errors =
      StrengthErrors { y: [1000; STRENGTHS], uv: [1000; STRENGTHS] };
    errors.y[y] = 0;
    errors.uv[uv] = 0;
    errors
  }

  #[test]
  fn cdef_one_pair_is_best_everywhere() {
    let block = preferred(13, 28);
    let (cost, bits, pairs) = select_table(&[&block; 10], 1.0, true);
    assert_eq!(cost, 16.0);
    assert_eq!(bits, 0);
    assert_eq!(pairs[0], (13, 28));
  }

  #[test]
  fn cdef_joint_pairs_separate_populations() {
    let first = preferred(6, 41);
    let second = preferred(53, 2);
    let blocks = [&first, &second, &second, &first];
    let (cost, bits, pairs) = select_table(&blocks, 1.0, true);
    assert_eq!(cost, 32.0);
    assert_eq!(bits, 1);
    let table = &pairs[..1 << bits];
    assert!(table.contains(&(6, 41)) && table.contains(&(53, 2)));
    for block in blocks {
      let (index, error) = block.closest(table);
      assert!(index < 1 << bits);
      assert_eq!(error, 0);
    }
    let (_, bits, _) = select_table(&blocks, 1000.0, true);
    assert_eq!(bits, 0);
  }

  #[test]
  fn cdef_table_rate_matches_header_and_index_literals() {
    for chroma in [false, true] {
      for bits in 0..=3 {
        let n = 1 << bits;
        let blocks: Vec<_> =
          (0..n).map(|i| preferred(i, if chroma { i } else { 0 })).collect();
        let blocks: Vec<_> = blocks.iter().collect();
        let (cost, chosen, _) = select_table(&blocks, 1.0, chroma);
        assert_eq!(chosen, bits as u8);
        // Every block can reach zero distortion, so only literal bits remain.
        let header = 2 + 2 + n * 6 * if chroma { 2 } else { 1 };
        assert_eq!(cost, (header + blocks.len() * bits) as f64);
      }
    }
  }

  #[test]
  fn cdef_parallel_selection_matches_serial_candidates() {
    // Nonuniform errors with repeated minima across row groups and UV indices.
    let measured: Vec<_> = (0..21)
      .map(|i| MeasuredBlock {
        sbo: ZERO_SB,
        directions: CdefDirections { dir: [[0; 8]; 8], var: [[0; 8]; 8] },
        errors: std::array::from_fn(|d| StrengthErrors {
          y: std::array::from_fn(|y| {
            ((i * 3 + y % 23) % 17 * 3 + usize::from(d == 0)) as u64
          }),
          uv: std::array::from_fn(|uv| ((i * 7 + uv % 29) % 19 * 2) as u64),
        }),
      })
      .collect();
    let blocks: Vec<_> = measured.iter().map(|b| &b.errors[1]).collect();
    let existing = [(11, 14), (22, 7)];
    let expected = |chroma: bool| {
      let uv_count = if chroma { STRENGTHS } else { 1 };
      (0..STRENGTHS)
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
      let table = pool.install(|| select_damping(&measured, 0.25, true));
      assert_eq!(table.1, 1); // Dampings 4, 5 and 6 have identical error.
      assert_eq!(*first_table.get_or_insert(table), table);
    }
  }

  #[test]
  fn cdef_ties_and_all_skipped_choose_zero() {
    let tied = StrengthErrors { y: [2; STRENGTHS], uv: [3; STRENGTHS] };
    for blocks in [&[&tied][..], &[]] {
      for chroma in [false, true] {
        let (_, bits, pairs) = select_table(blocks, 1.0, chroma);
        assert_eq!(bits, 0);
        assert_eq!(pairs[0], (0, 0));
      }
    }
  }
}
