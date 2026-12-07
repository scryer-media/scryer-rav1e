use super::*;
use crate::rdo::frame_loop_plane_error;
use rayon::prelude::*;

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
    let y = (0..STRENGTHS)
      .min_by_key(|&i| blocks.iter().map(|b| b.y[i]).sum::<u64>())
      .unwrap();
    let uv = (0..uv_count)
      .min_by_key(|&i| blocks.iter().map(|b| b.uv[i]).sum::<u64>())
      .unwrap();
    return (y as u8, uv as u8);
  }

  let mut gains = [[0u64; STRENGTHS]; STRENGTHS];
  for block in blocks {
    let (_, current) = block.closest(existing);
    let uv_min = *block.uv[..uv_count].iter().min().unwrap();
    for (&y, row) in block.y.iter().zip(&mut gains) {
      if y + uv_min < current {
        let threshold = current - y;
        for (gain, &uv) in row.iter_mut().zip(&block.uv[..uv_count]) {
          *gain += threshold.saturating_sub(uv);
        }
      }
    }
  }
  let mut best = (0, 0);
  let mut max_gain = 0;
  for (y, row) in gains.iter().enumerate() {
    for (uv, &gain) in row[..uv_count].iter().enumerate() {
      if gain > max_gain {
        max_gain = gain;
        best = (y as u8, uv as u8);
      }
    }
  }
  best
}

fn select_table(
  blocks: &[&StrengthErrors], lambda: f64, chroma: bool,
) -> (f64, u8, [Pair; 8]) {
  let mut best = (f64::INFINITY, 0, [(0, 0); 8]);
  for bits in 0..=3 {
    let n = 1 << bits;
    let mut pairs = [(0, 0); 8];
    for i in 0..n {
      pairs[i] = best_addition(blocks, &pairs[..i], chroma);
    }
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

pub(crate) fn search_frame_cdef<T: Pixel>(
  fi: &FrameInvariants<T>, deblocked: &Frame<T>, source: &Frame<T>,
  blocks: &mut FrameBlocks,
) -> CdefDecision {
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
  let mut best = (f64::INFINITY, 0, 0, [(0, 0); 8]);
  for d in 0..DAMPINGS {
    let errors: Vec<_> = measured.iter().map(|b| &b.errors[d]).collect();
    let (cost, bits, pairs) = select_table(&errors, fi.lambda, chroma);
    if cost < best.0 {
      best = (cost, d, bits, pairs);
    }
  }
  let (_, d, bits, pairs) = best;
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
