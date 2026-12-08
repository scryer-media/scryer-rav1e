// Copyright (c) 2017-2023, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(non_upper_case_globals)]
#![allow(dead_code)]
#![allow(non_camel_case_types)]

use crate::color::ChromaSampling;
use crate::ec::{Writer, OD_BITRES};
use crate::encoder::FrameInvariants;
use crate::entropymode::*;
use crate::frame::*;
use crate::header::ReferenceMode;
use crate::lrf::*;
use crate::mc::MotionVector;
use crate::partition::BlockSize::*;
use crate::partition::RefType::*;
use crate::partition::*;
use crate::scan_order::*;
use crate::tiling::*;
use crate::token_cdfs::*;
use crate::transform::TxSize::*;

use crate::transform::*;
use crate::util::*;

use arrayvec::*;
use std::default::Default;
use std::ops::{Add, Index, IndexMut};
use std::*;

const MAX_REF_MV_STACK_SIZE: usize = 8;
pub const REF_CAT_LEVEL: u32 = 640;

pub const FRAME_LF_COUNT: usize = 4;
pub const MAX_LOOP_FILTER: usize = 63;
const DELTA_LF_SMALL: u32 = 3;
pub const DELTA_LF_PROBS: usize = DELTA_LF_SMALL as usize;

const DELTA_Q_SMALL: u32 = 3;
pub const DELTA_Q_PROBS: usize = DELTA_Q_SMALL as usize;

static size_group_lookup: [u8; BlockSize::BLOCK_SIZES_ALL] =
  [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 0, 0, 1, 1, 2, 2];

static num_pels_log2_lookup: [u8; BlockSize::BLOCK_SIZES_ALL] =
  [4, 5, 5, 6, 7, 7, 8, 9, 9, 10, 11, 11, 12, 13, 13, 14, 6, 6, 8, 8, 10, 10];

#[macro_use]
mod cdf_context;
pub use cdf_context::*;

mod partition_unit;
pub use partition_unit::*;

mod superblock_unit;
pub use superblock_unit::*;

mod coeff_rate;
pub(crate) use coeff_rate::{CoeffCosts, CoeffRateModel};
#[cfg(test)]
pub(crate) use coeff_rate::COEFF_RATE_BITS;

mod transform_unit;
pub use transform_unit::TxClass::*;
pub use transform_unit::*;

mod block_unit;
pub use block_unit::*;

mod frame_header;

mod motion_mode;
pub use motion_mode::*;

#[derive(Debug, Default)]
pub struct FieldMap {
  map: Vec<(&'static str, usize, usize)>,
}

impl FieldMap {
  /// Print the field the address belong to
  fn lookup(&self, addr: usize) {
    for (name, start, end) in &self.map {
      if addr >= *start && addr < *end {
        println!(" CDF {name}");
        println!();
        return;
      }
    }

    println!("  CDF address not found: {addr}");
  }
}

#[inline]
pub const fn av1_get_coded_tx_size(tx_size: TxSize) -> TxSize {
  match tx_size {
    TX_64X64 | TX_64X32 | TX_32X64 => TX_32X32,
    TX_16X64 => TX_16X32,
    TX_64X16 => TX_32X16,
    _ => tx_size,
  }
}

// AV1 selects the EOB alphabet from the coded coefficient count. Preserve the
// pre-optimizer EOB table choice for legacy encodes of 16×64 and 64×16.
// The 64x16 and 16x64 strip transforms code a 32x16 or 16x32 rectangle.
fn eob_multi_size(tx_size: TxSize) -> usize {
  av1_get_coded_tx_size(tx_size).area_log2() - 4
}

/* Symbols for coding magnitude class of nonzero components */
const MV_CLASSES: usize = 11;

// MV Class Types
const MV_CLASS_0: usize = 0; /* (0, 2]     integer pel */
const MV_CLASS_1: usize = 1; /* (2, 4]     integer pel */
const MV_CLASS_2: usize = 2; /* (4, 8]     integer pel */
const MV_CLASS_3: usize = 3; /* (8, 16]    integer pel */
const MV_CLASS_4: usize = 4; /* (16, 32]   integer pel */
const MV_CLASS_5: usize = 5; /* (32, 64]   integer pel */
const MV_CLASS_6: usize = 6; /* (64, 128]  integer pel */
const MV_CLASS_7: usize = 7; /* (128, 256] integer pel */
const MV_CLASS_8: usize = 8; /* (256, 512] integer pel */
const MV_CLASS_9: usize = 9; /* (512, 1024] integer pel */
const MV_CLASS_10: usize = 10; /* (1024,2048] integer pel */

const CLASS0_BITS: usize = 1; /* bits at integer precision for class 0 */
const CLASS0_SIZE: usize = 1 << CLASS0_BITS;
const MV_OFFSET_BITS: usize = MV_CLASSES + CLASS0_BITS - 2;
const MV_BITS_CONTEXTS: usize = 6;
const MV_FP_SIZE: usize = 4;

const MV_MAX_BITS: usize = MV_CLASSES + CLASS0_BITS + 2;
const MV_MAX: usize = (1 << MV_MAX_BITS) - 1;
const MV_VALS: usize = (MV_MAX << 1) + 1;

const MV_IN_USE_BITS: usize = 14;
pub const MV_UPP: i32 = 1 << MV_IN_USE_BITS;
pub const MV_LOW: i32 = -(1 << MV_IN_USE_BITS);

#[inline(always)]
pub const fn av1_get_mv_joint(mv: MotionVector) -> MvJointType {
  match (mv.row, mv.col) {
    (0, 0) => MvJointType::MV_JOINT_ZERO,
    (0, _) => MvJointType::MV_JOINT_HNZVZ,
    (_, 0) => MvJointType::MV_JOINT_HZVNZ,
    (_, _) => MvJointType::MV_JOINT_HNZVNZ,
  }
}
#[inline(always)]
pub fn mv_joint_vertical(joint_type: MvJointType) -> bool {
  joint_type == MvJointType::MV_JOINT_HZVNZ
    || joint_type == MvJointType::MV_JOINT_HNZVNZ
}
#[inline(always)]
pub fn mv_joint_horizontal(joint_type: MvJointType) -> bool {
  joint_type == MvJointType::MV_JOINT_HNZVZ
    || joint_type == MvJointType::MV_JOINT_HNZVNZ
}
#[inline(always)]
pub const fn mv_class_base(mv_class: usize) -> u32 {
  if mv_class != MV_CLASS_0 {
    (CLASS0_SIZE << (mv_class + 2)) as u32
  } else {
    0
  }
}
#[inline(always)]
// If n != 0, returns the floor of log base 2 of n. If n == 0, returns 0.
pub fn log_in_base_2(n: u32) -> u8 {
  31 - cmp::min(31, n.leading_zeros() as u8)
}

/// Returns `(mv_class, offset)`
#[inline(always)]
pub fn get_mv_class(z: u32) -> (usize, u32) {
  let c = if z >= CLASS0_SIZE as u32 * 4096 {
    MV_CLASS_10
  } else {
    log_in_base_2(z >> 3) as usize
  };

  let offset = z - mv_class_base(c);
  (c, offset)
}

impl MvSubpelPrecision {
  // libaom: lower_mv_precision.
  pub(crate) fn lower(self, mv: MotionVector) -> MotionVector {
    let round = |v: i16| match self {
      Self::MV_SUBPEL_HIGH_PRECISION => v,
      Self::MV_SUBPEL_LOW_PRECISION => v / 2 * 2,
      Self::MV_SUBPEL_NONE => {
        ((i32::from(v) + 3 * i32::from(v.signum())) / 8 * 8) as i16
      }
    };
    MotionVector { row: round(mv.row), col: round(mv.col) }
  }
}

// SAH: svt_av1_encode_mv, encode_mv_component.
// Both entropy coding and motion estimation visit the same CDFs in coding
// order. Each component uses each CDF at most once per vector.
macro_rules! mv_component_symbols {
  ($comp:expr, $precision:expr, $model:expr, $emit:ident) => {{
    let comp = $comp;
    assert!(comp != 0 && (MV_LOW..=MV_UPP).contains(&comp));
    let (class, offset) = get_mv_class(comp.unsigned_abs() - 1);
    let integer = offset >> 3;
    $emit!(u32::from(comp < 0), &$model.sign_cdf);
    $emit!(class as u32, &$model.classes_cdf);
    if class == MV_CLASS_0 {
      $emit!(integer, &$model.class0_cdf);
    } else {
      for bit in 0..class + CLASS0_BITS - 1 {
        $emit!((integer >> bit) & 1, &$model.bits_cdf[bit]);
      }
    }
    if $precision > MvSubpelPrecision::MV_SUBPEL_NONE {
      let cdf = if class == MV_CLASS_0 {
        &$model.class0_fp_cdf[integer as usize]
      } else {
        &$model.fp_cdf
      };
      $emit!((offset >> 1) & 3, cdf);
    }
    if $precision == MvSubpelPrecision::MV_SUBPEL_HIGH_PRECISION {
      let cdf = if class == MV_CLASS_0 {
        &$model.class0_hp_cdf
      } else {
        &$model.hp_cdf
      };
      $emit!(offset & 1, cdf);
    }
  }};
}

impl ContextWriter<'_> {
  pub fn encode_mv_component<W: Writer>(
    &mut self, w: &mut W, comp: i32, axis: usize, precision: MvSubpelPrecision,
  ) {
    macro_rules! emit {
      ($value:expr, $cdf:expr) => {{
        let cdf = $cdf;
        symbol_with_update!(self, w, $value, cdf);
      }};
    }
    mv_component_symbols!(
      comp,
      precision,
      self.fc.nmv_context.comps[axis],
      emit
    );
  }
}

// SAH: av1_cost_symbol, svt_aom_get_syntax_rate_from_cdf.
const MV_PROB_COST: [u16; 128] = [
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

fn mv_symbol_cost(cdf: &[u16], symbol: usize) -> u32 {
  let upper = if symbol == 0 { 32768 } else { cdf[symbol - 1] };
  let lower = if symbol + 1 == cdf.len() { 0 } else { cdf[symbol] };
  let probability = u32::from(upper - lower).clamp(4, 32767);
  let shift = 14 - probability.ilog2();
  let normalized = (((probability << shift) + 64) >> 7).min(255);
  (shift << 9) + u32::from(MV_PROB_COST[(normalized - 128) as usize])
}

impl NMVContext {
  #[cfg(test)]
  pub(crate) fn mv_rate(
    &self, mv: MotionVector, predictor: MotionVector,
    precision: MvSubpelPrecision,
  ) -> Option<u32> {
    let row = i32::from(mv.row) - i32::from(predictor.row);
    let col = i32::from(mv.col) - i32::from(predictor.col);
    if !mv.is_valid()
      || !(MV_LOW..=MV_UPP).contains(&row)
      || !(MV_LOW..=MV_UPP).contains(&col)
    {
      return None;
    }
    let diff = MotionVector { row: row as i16, col: col as i16 };
    let mut w = crate::ec::WriterCounter::new();
    let start = w.tell_frac();
    w.symbol(av1_get_mv_joint(diff) as u32, &self.joints_cdf);
    for (axis, comp) in [row, col].into_iter().enumerate() {
      if comp != 0 {
        macro_rules! emit {
          ($value:expr, $cdf:expr) => {
            w.symbol($value, $cdf)
          };
        }
        mv_component_symbols!(comp, precision, self.comps[axis], emit);
      }
    }
    Some(w.tell_frac() - start)
  }

  #[cfg(test)]
  pub(crate) fn mv_cost_q9(
    &self, mv: MotionVector, predictor: MotionVector,
    precision: MvSubpelPrecision,
  ) -> Option<u32> {
    let row = i32::from(mv.row) - i32::from(predictor.row);
    let col = i32::from(mv.col) - i32::from(predictor.col);
    if !mv.is_valid()
      || !(MV_LOW..=MV_UPP).contains(&row)
      || !(MV_LOW..=MV_UPP).contains(&col)
    {
      return None;
    }
    let diff = MotionVector { row: row as i16, col: col as i16 };
    // SAH: svt_mv_cost, svt_aom_estimate_mv_rate.
    let mut rate =
      mv_symbol_cost(&self.joints_cdf, av1_get_mv_joint(diff) as usize);
    for (axis, comp) in [row, col].into_iter().enumerate() {
      if comp != 0 {
        macro_rules! emit {
          ($value:expr, $cdf:expr) => {
            rate += mv_symbol_cost($cdf, $value as usize)
          };
        }
        mv_component_symbols!(comp, precision, self.comps[axis], emit);
      }
    }
    Some(rate)
  }
}

fn symbol_costs<const N: usize>(cdf: &[u16; N]) -> [u32; N] {
  std::array::from_fn(|symbol| mv_symbol_cost(cdf, symbol))
}

/// Symbol costs of one motion vector component model, in 1/512 bit.
/// Fields mirror `NMVComponent` so the coding order is shared.
struct MvComponentCosts {
  sign_cdf: [u32; 2],
  class0_hp_cdf: [u32; 2],
  hp_cdf: [u32; 2],
  class0_cdf: [u32; CLASS0_SIZE],
  bits_cdf: [[u32; 2]; MV_OFFSET_BITS],
  class0_fp_cdf: [[u32; MV_FP_SIZE]; CLASS0_SIZE],
  fp_cdf: [u32; MV_FP_SIZE],
  classes_cdf: [u32; MV_CLASSES],
}

/// Motion vector rate tables built once from the live tile probabilities.
pub(crate) struct MvCosts {
  joints_cdf: [u32; MV_JOINTS],
  comps: [MvComponentCosts; 2],
  precision: MvSubpelPrecision,
}

impl MvCosts {
  // libaom: av1_build_nmv_cost_table, av1_fill_mv_costs.
  pub(crate) fn new(model: &NMVContext, precision: MvSubpelPrecision) -> Self {
    let comp = |m: &NMVComponent| MvComponentCosts {
      sign_cdf: symbol_costs(&m.sign_cdf),
      class0_hp_cdf: symbol_costs(&m.class0_hp_cdf),
      hp_cdf: symbol_costs(&m.hp_cdf),
      class0_cdf: symbol_costs(&m.class0_cdf),
      bits_cdf: std::array::from_fn(|i| symbol_costs(&m.bits_cdf[i])),
      class0_fp_cdf: std::array::from_fn(|i| {
        symbol_costs(&m.class0_fp_cdf[i])
      }),
      fp_cdf: symbol_costs(&m.fp_cdf),
      classes_cdf: symbol_costs(&m.classes_cdf),
    };
    MvCosts {
      joints_cdf: symbol_costs(&model.joints_cdf),
      comps: [comp(&model.comps[0]), comp(&model.comps[1])],
      precision,
    }
  }

  /// Rate of coding `mv` against `predictor`, in 1/512 bit.
  // SAH: svt_mv_cost, svt_aom_estimate_mv_rate. libaom: mv_cost.
  pub(crate) fn cost(
    &self, mv: MotionVector, predictor: MotionVector,
  ) -> Option<u32> {
    let row = i32::from(mv.row) - i32::from(predictor.row);
    let col = i32::from(mv.col) - i32::from(predictor.col);
    if !mv.is_valid()
      || !(MV_LOW..=MV_UPP).contains(&row)
      || !(MV_LOW..=MV_UPP).contains(&col)
    {
      return None;
    }
    let diff = MotionVector { row: row as i16, col: col as i16 };
    let mut rate = self.joints_cdf[av1_get_mv_joint(diff) as usize];
    for (axis, comp) in [row, col].into_iter().enumerate() {
      if comp != 0 {
        macro_rules! emit {
          ($value:expr, $costs:expr) => {
            rate += $costs[$value as usize]
          };
        }
        mv_component_symbols!(comp, self.precision, self.comps[axis], emit);
      }
    }
    Some(rate)
  }
}

#[cfg(test)]
mod mv_tests {
  use super::{
    BlockContext, CDFContext, ContextWriter, FrameBlocks, MotionVector,
    MvSubpelPrecision, Writer,
  };
  use crate::ec::WriterEncoder;
  use MvSubpelPrecision::*;

  #[test]
  fn mv_cost_tables_match_symbol_costs() {
    let mut model = CDFContext::new(8).nmv_context;
    // Skew a few probabilities so the tables differ from the defaults.
    model.comps[1].classes_cdf[0] = 20000;
    model.comps[0].hp_cdf[0] = 9000;
    for precision in
      [MV_SUBPEL_NONE, MV_SUBPEL_LOW_PRECISION, MV_SUBPEL_HIGH_PRECISION]
    {
      let costs = super::MvCosts::new(&model, precision);
      let base = MotionVector { row: 3, col: -6 };
      for (row, col) in
        [(0, 0), (1, 0), (0, -9), (-17, 64), (400, -1023), (-4097, 2050)]
      {
        let mv = MotionVector { row: base.row + row, col: base.col + col };
        let mv = precision.lower(mv);
        assert_eq!(
          costs.cost(mv, base),
          model.mv_cost_q9(mv, base, precision)
        );
      }
    }
  }

  #[test]
  fn lower_mv_precision_signed_ties() {
    let mv = MotionVector { row: -7, col: 5 };
    assert_eq!(MV_SUBPEL_HIGH_PRECISION.lower(mv), mv);
    assert_eq!(
      MV_SUBPEL_LOW_PRECISION.lower(mv),
      MotionVector { row: -6, col: 4 }
    );
    assert_eq!(MV_SUBPEL_NONE.lower(mv), MotionVector { row: -8, col: 8 });
    assert_eq!(
      MV_SUBPEL_NONE.lower(MotionVector { row: -4, col: 4 }),
      MotionVector::default()
    );
    assert_eq!(
      MV_SUBPEL_LOW_PRECISION.lower(MotionVector { row: -1, col: 1 }),
      MotionVector::default()
    );
  }

  #[test]
  fn mv_coding_symbols_and_rate() {
    for (row, col, precision) in [
      (0, 0, MV_SUBPEL_LOW_PRECISION),
      (-4, 0, MV_SUBPEL_LOW_PRECISION),
      (0, 18, MV_SUBPEL_LOW_PRECISION),
      (-4, 18, MV_SUBPEL_LOW_PRECISION),
      (-3, 18, MV_SUBPEL_HIGH_PRECISION),
      (-4, 18, MV_SUBPEL_HIGH_PRECISION),
      (0, 0, MV_SUBPEL_HIGH_PRECISION),
    ] {
      let mut fc = CDFContext::new(8);
      let model = fc.nmv_context;
      let mut storage = FrameBlocks::new(16, 16);
      let mut blocks = storage.as_tile_blocks_mut();
      let mut cw = ContextWriter::new(&mut fc, BlockContext::new(&mut blocks));
      let base = MotionVector { row: 2, col: -8 };
      let mv = MotionVector { row: base.row + row, col: base.col + col };
      let mut actual = WriterEncoder::new();
      let start = actual.tell_frac();
      cw.write_mv(&mut actual, mv, base, precision);
      let mut expected = WriterEncoder::new();
      // read_mv joint: zero, horizontal only, vertical only, both.
      expected.symbol(
        u32::from(col != 0) + 2 * u32::from(row != 0),
        &model.joints_cdf,
      );
      if row != 0 {
        let m = &model.comps[0];
        // -3 and -4 are negative class 0 with integer 0 and fraction 1.
        expected.symbol(1, &m.sign_cdf);
        expected.symbol(0, &m.classes_cdf);
        expected.symbol(0, &m.class0_cdf);
        expected.symbol(1, &m.class0_fp_cdf[0]);
        if precision == MV_SUBPEL_HIGH_PRECISION {
          expected.symbol(u32::from(row == -4), &m.class0_hp_cdf);
        }
      }
      if col != 0 {
        let m = &model.comps[1];
        // +18 is class 1 with integer bit 0, fraction 0 and hp 1.
        expected.symbol(0, &m.sign_cdf);
        expected.symbol(1, &m.classes_cdf);
        expected.symbol(0, &m.bits_cdf[0]);
        expected.symbol(0, &m.fp_cdf);
        if precision == MV_SUBPEL_HIGH_PRECISION {
          expected.symbol(1, &m.hp_cdf);
        }
      }
      assert_eq!(actual.tell_frac(), expected.tell_frac());
      assert_eq!(
        model.mv_rate(mv, base, precision),
        Some(expected.tell_frac() - start)
      );
      assert_eq!(actual.done(), expected.done());
    }
  }
}
