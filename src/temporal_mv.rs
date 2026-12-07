// Copyright (c) 2026, The rav1e contributors. All rights reserved
// SPDX-License-Identifier: BSD-2-Clause

use crate::context::FrameBlocks;
use crate::encoder::{FrameInvariants, Sequence};
use crate::mc::MotionVector;
use crate::partition::{RefType, ALL_INTER_REFS};
use crate::util::Pixel;

#[derive(Clone, Copy, Debug, Default)]
struct SavedVector {
  mv: MotionVector,
  reference: Option<RefType>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SavedField {
  width: usize,
  height: usize,
  hints: [u32; 7],
  vectors: Vec<SavedVector>,
}

fn hints<T: Pixel>(fi: &FrameInvariants<T>) -> [u32; 7] {
  fi.ref_frames.map(|slot| {
    fi.rec_buffer.frames[slot as usize].as_ref().map_or(0, |r| r.order_hint)
  })
}

impl SavedField {
  // libaom: av1_copy_frame_mvs retains the last eligible reference in each 8x8 cell.
  pub(crate) fn save<T: Pixel>(
    fi: &FrameInvariants<T>, blocks: &FrameBlocks,
  ) -> Self {
    let hints = hints(fi);
    let width = blocks.cols.div_ceil(2);
    let height = blocks.rows.div_ceil(2);
    let mut vectors =
      Vec::with_capacity(if fi.intra_only { 0 } else { width * height });
    if !fi.intra_only {
      for y in 0..height {
        for x in 0..width {
          // Sub-8x8 partitions overwrite this cell in decode order.
          let block = &blocks[(2 * y + 1).min(blocks.rows - 1)]
            [(2 * x + 1).min(blocks.cols - 1)];
          let mut saved = SavedVector::default();
          for (&rf, &mv) in block.ref_frames.iter().zip(&block.mv) {
            if rf != RefType::INTRA_FRAME
              && rf != RefType::NONE_FRAME
              && fi
                .sequence
                .get_relative_dist(hints[rf.to_index()], fi.order_hint)
                < 0
              && mv.row.unsigned_abs() <= 4095
              && mv.col.unsigned_abs() <= 4095
            {
              saved = SavedVector { mv, reference: Some(rf) };
            }
          }
          vectors.push(saved);
        }
      }
    }
    Self { width, height, hints, vectors }
  }
}

#[derive(Clone, Copy, Debug, Default)]
struct ProjectedVector {
  mv: MotionVector,
  distance: u8,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ProjectedField {
  width: usize,
  vectors: Vec<ProjectedVector>,
}

fn project(
  mv: MotionVector, numerator: i32, denominator: i32,
) -> MotionVector {
  // SAH: get_mv_projection uses a truncated Q14 reciprocal and signed rounding.
  const DIV_MULT: [i32; 32] = {
    let mut table = [0; 32];
    let mut d = 1;
    while d < 32 {
      table[d] = 16384 / d as i32;
      d += 1;
    }
    table
  };
  let reciprocal = DIV_MULT[denominator.min(31) as usize];
  let component = |v: i16| {
    let product = i32::from(v) * numerator.clamp(-31, 31) * reciprocal;
    let magnitude = (product.abs() + 8192) >> 14;
    (product.signum() * magnitude.min(16383)) as i16
  };
  MotionVector { row: component(mv.row), col: component(mv.col) }
}

impl ProjectedField {
  // SAH: av1_setup_motion_field applies the overlay check and reference budget.
  pub(crate) fn build<T: Pixel>(fi: &FrameInvariants<T>) -> Self {
    use RefType::*;
    let width = fi.w_in_b.div_ceil(2);
    let height = fi.h_in_b.div_ceil(2);
    let mut field = Self {
      width,
      vectors: vec![ProjectedVector::default(); width * height],
    };
    let reference = |rf: RefType| {
      fi.rec_buffer.frames[fi.ref_frames[rf.to_index()] as usize].as_deref()
    };
    let mut stamp = 2;
    if let Some(last) = reference(LAST_FRAME) {
      let golden = reference(GOLDEN_FRAME).map_or(0, |r| r.order_hint);
      if let Some(saved) = &last.saved_field {
        if saved.hints[ALTREF_FRAME.to_index()] != golden {
          field.add(saved, &fi.sequence, last.order_hint, fi.order_hint, true);
        }
      }
      stamp -= 1;
    }
    for rf in [BWDREF_FRAME, ALTREF2_FRAME, ALTREF_FRAME, LAST2_FRAME] {
      if matches!(rf, ALTREF_FRAME | LAST2_FRAME) && stamp < 0 {
        break;
      }
      if let Some(r) = reference(rf) {
        let Some(saved) = &r.saved_field else {
          continue;
        };
        if (rf == LAST2_FRAME
          || fi.sequence.get_relative_dist(r.order_hint, fi.order_hint) > 0)
          && field.add(
            saved,
            &fi.sequence,
            r.order_hint,
            fi.order_hint,
            rf == LAST2_FRAME,
          )
        {
          stamp -= 1;
        }
      }
    }
    field
  }

  // SAH: motion_field_projection stores the original vector and reference distance.
  fn add(
    &mut self, saved: &SavedField, seq: &Sequence, start: u32, current: u32,
    backwards: bool,
  ) -> bool {
    if saved.vectors.is_empty()
      || self.width != saved.width
      || self.vectors.len() != saved.vectors.len()
    {
      return false;
    }
    let offset = seq.get_relative_dist(start, current);
    if offset.abs() <= 31 {
      for (index, v) in saved.vectors.iter().enumerate() {
        let Some(reference) = v.reference else {
          continue;
        };
        let distance =
          seq.get_relative_dist(start, saved.hints[reference.to_index()]);
        if !(1..=31).contains(&distance) {
          continue;
        }
        let sign = if backwards { -1 } else { 1 };
        let displacement = project(v.mv, sign * offset, distance);
        let x = (index % self.width) as i32;
        let y = (index / self.width) as i32;
        // SAH: get_block_position clips the destination to the local 64x64 row.
        let px = x + sign * (i32::from(displacement.col) / 64);
        let py = y + sign * (i32::from(displacement.row) / 64);
        if (0..self.width as i32).contains(&px)
          && (0..saved.height as i32).contains(&py)
          && py / 8 == y / 8
          && ((x & !7) - 8..(x & !7) + 16).contains(&px)
        {
          self.vectors[py as usize * self.width + px as usize] =
            ProjectedVector { mv: v.mv, distance: distance as u8 };
        }
      }
    }
    true
  }

  // SAH: tpl_mv_project projects the saved sample onto each requested reference.
  pub(crate) fn sample<T: Pixel>(
    &self, fi: &FrameInvariants<T>, refs: [RefType; 2], x: usize, y: usize,
  ) -> Option<[MotionVector; 2]> {
    let entry = self.vectors.get(y / 2 * self.width + x / 2)?;
    if entry.distance == 0 {
      return None;
    }
    Some(refs.map(|rf| {
      if rf == RefType::NONE_FRAME {
        return MotionVector::default();
      }
      let hint = fi.rec_buffer.frames[fi.ref_frames[rf.to_index()] as usize]
        .as_ref()
        .unwrap()
        .order_hint;
      let distance = fi.sequence.get_relative_dist(fi.order_hint, hint);
      let mv = project(entry.mv, distance, i32::from(entry.distance));
      // SAH: integer_mv_precision and lower_mv_precision define the rounding.
      let round = |v: i16| {
        if fi.force_integer_mv != 0 {
          ((v.abs() + 3) / 8) * 8 * v.signum()
        } else if !fi.allow_high_precision_mv {
          v / 2 * 2
        } else {
          v
        }
      };
      MotionVector { row: round(mv.row), col: round(mv.col) }
    }))
  }
}

// SAH: svt_av1_setup_skip_mode_allowed selects the closest past and future hints.
pub(crate) fn skip_refs(
  seq: &Sequence, current: u32, hints: [Option<u32>; 7], refs: &[RefType],
) -> Option<[RefType; 2]> {
  let references =
    refs.iter().copied().filter(|r| hints[r.to_index()].is_some());
  let hint = |r: RefType| hints[r.to_index()].unwrap();
  let distance = |r: RefType| seq.get_relative_dist(hint(r), current);
  let mut past = None;
  let mut future = None;
  for r in references.clone() {
    let d = distance(r);
    if d < 0 && past.map_or(true, |p| distance(p) < d) {
      past = Some(r);
    }
    if d > 0 && future.map_or(true, |p| distance(p) > d) {
      future = Some(r);
    }
  }
  let first = past?;
  let second = future.or_else(|| {
    let mut previous = None;
    for r in references.clone() {
      if seq.get_relative_dist(hint(r), hint(first)) < 0
        && previous.map_or(true, |p: RefType| {
          seq.get_relative_dist(hint(r), hint(p)) > 0
        })
      {
        previous = Some(r);
      }
    }
    previous
  })?;
  Some(if first < second { [first, second] } else { [second, first] })
}

pub(crate) fn frame_skip_refs<T: Pixel>(
  fi: &FrameInvariants<T>,
) -> Option<[RefType; 2]> {
  skip_refs_for_frame(fi, &ALL_INTER_REFS)
}

pub(crate) fn skip_refs_for_frame<T: Pixel>(
  fi: &FrameInvariants<T>, refs: &[RefType],
) -> Option<[RefType; 2]> {
  if fi.intra_only
    || fi.reference_mode == crate::header::ReferenceMode::SINGLE
    || !fi.sequence.enable_order_hint
  {
    return None;
  }
  skip_refs(
    &fi.sequence,
    fi.order_hint,
    fi.ref_frames.map(|s| {
      fi.rec_buffer.frames[s as usize].as_ref().map(|r| r.order_hint)
    }),
    refs,
  )
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::api::EncoderConfig;
  use RefType::*;

  #[test]
  fn temporal_projection_distances_and_limits() {
    let mv = MotionVector { row: -15, col: 33 };
    assert_eq!(
      project(MotionVector { row: 3, col: -3 }, 1, 6),
      MotionVector::default()
    );
    assert_eq!(project(mv, 1, 2), MotionVector { row: -8, col: 17 });
    assert_eq!(project(mv, -1, 2), MotionVector { row: 8, col: -17 });
    assert_eq!(project(mv, 1, 63), MotionVector { row: 0, col: 1 });
    assert_eq!(project(mv, 45, 1), MotionVector { row: -465, col: 1023 });
    assert_eq!(
      project(MotionVector { row: 4095, col: -4095 }, 31, 1),
      MotionVector { row: 16383, col: -16383 }
    );
    let seq = Sequence::new(&EncoderConfig::default());
    assert_eq!(seq.get_relative_dist(2, 63), 3);
    let saved = SavedField {
      width: 1,
      height: 1,
      hints: [63; 7],
      vectors: vec![SavedVector { mv, reference: Some(LAST_FRAME) }],
    };
    let mut field =
      ProjectedField { width: 1, vectors: vec![ProjectedVector::default()] };
    assert!(field.add(&saved, &seq, 2, 34, false));
    assert_eq!(field.vectors[0].distance, 0);
    assert!(field.add(&saved, &seq, 2, 1, false));
    assert_eq!(field.vectors[0].distance, 3);
  }

  #[test]
  fn temporal_projection_superblock_borders() {
    let seq = Sequence::new(&EncoderConfig::default());
    let mut saved = SavedField {
      width: 32,
      height: 16,
      hints: [0; 7],
      vectors: vec![SavedVector::default(); 512],
    };
    let mut field = ProjectedField {
      width: 32,
      vectors: vec![ProjectedVector::default(); 512],
    };
    // Starting at (8,7), an 8x8 step down crosses the superblock row.
    let index = 7 * 32 + 8;
    for (row, col, expected) in [
      (64, 0, None),
      (0, -512, Some(7 * 32)),
      (0, 960, Some(7 * 32 + 23)),
      (0, 1024, None),
    ] {
      saved.vectors[index] = SavedVector {
        mv: MotionVector { row, col },
        reference: Some(LAST_FRAME),
      };
      field.vectors.fill(ProjectedVector::default());
      assert!(field.add(&saved, &seq, 1, 0, false));
      assert_eq!(field.vectors.iter().position(|v| v.distance != 0), expected);
    }
  }

  #[test]
  fn skip_mode_frame_selection() {
    let seq = Sequence::new(&EncoderConfig::default());
    let refs = |h| skip_refs(&seq, 1, h, &ALL_INTER_REFS);
    assert_eq!(
      refs([Some(62), Some(0), None, None, Some(4), Some(2), None]),
      Some([LAST2_FRAME, ALTREF2_FRAME])
    );
    assert_eq!(
      refs([Some(62), Some(0), Some(0), None, None, None, None]),
      Some([LAST_FRAME, LAST2_FRAME])
    );
    assert_eq!(refs([None, None, None, None, Some(2), Some(3), None]), None);
    assert_eq!(refs([Some(0); 7]), None);
  }
}
