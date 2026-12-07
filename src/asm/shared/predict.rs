// Copyright (c) 2020-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#[cfg(test)]
mod test {
  use interpolate_name::interpolate_test;
  use rand::random;
  use std::mem::MaybeUninit;

  use crate::context::MAX_TX_SIZE;
  use crate::cpu_features::CpuFeatureLevel;
  use crate::frame::{AsRegion, Plane};
  use crate::partition::{BlockSize, IntraEdge};
  use crate::predict::dispatch_predict_intra;
  use crate::predict::pred_cfl_ac;
  use crate::predict::rust;
  use crate::predict::{
    IntraEdgeFilterParameters, PredictionMode, PredictionVariant,
  };
  use crate::transform::TxSize;
  use crate::util::{slice_assume_init_mut, Aligned};
  use crate::Pixel;

  #[test]
  fn pred_matches() {
    for cpu in
      &CpuFeatureLevel::all()[..=CpuFeatureLevel::default().as_index()]
    {
      pred_matches_inner::<u8>(*cpu, 8);
      pred_matches_inner::<u16>(*cpu, 10);
      pred_matches_inner::<u16>(*cpu, 12);
    }
  }

  fn pred_matches_inner<T: Pixel>(cpu: CpuFeatureLevel, bit_depth: usize) {
    let tx_size = TxSize::TX_4X4;
    let ac: Aligned<[i16; 32 * 32]> = Aligned::from_fn(|i| i as i16 - 16 * 32);
    let edge_buf = Aligned::from_fn(|i| {
      T::cast_from(((i ^ 1) + 32).saturating_sub(2 * MAX_TX_SIZE))
    });
    let edge_buf = IntraEdge::mock(&edge_buf);

    let ief_params_all = [
      None,
      Some(IntraEdgeFilterParameters::default()),
      Some(IntraEdgeFilterParameters {
        above_mode: Some(PredictionMode::SMOOTH_PRED),
        left_mode: Some(PredictionMode::SMOOTH_PRED),
        ..Default::default()
      }),
    ];

    for (mode, variant) in [
      (PredictionMode::DC_PRED, PredictionVariant::BOTH),
      (PredictionMode::DC_PRED, PredictionVariant::TOP),
      (PredictionMode::DC_PRED, PredictionVariant::LEFT),
      (PredictionMode::DC_PRED, PredictionVariant::NONE),
      (PredictionMode::V_PRED, PredictionVariant::BOTH),
      (PredictionMode::H_PRED, PredictionVariant::BOTH),
      (PredictionMode::D45_PRED, PredictionVariant::BOTH),
      (PredictionMode::D135_PRED, PredictionVariant::BOTH),
      (PredictionMode::D113_PRED, PredictionVariant::BOTH),
      (PredictionMode::D157_PRED, PredictionVariant::BOTH),
      (PredictionMode::D203_PRED, PredictionVariant::BOTH),
      (PredictionMode::D67_PRED, PredictionVariant::BOTH),
      (PredictionMode::SMOOTH_PRED, PredictionVariant::BOTH),
      (PredictionMode::SMOOTH_V_PRED, PredictionVariant::BOTH),
      (PredictionMode::SMOOTH_H_PRED, PredictionVariant::BOTH),
      (PredictionMode::PAETH_PRED, PredictionVariant::BOTH),
      (PredictionMode::UV_CFL_PRED, PredictionVariant::BOTH),
      (PredictionMode::UV_CFL_PRED, PredictionVariant::TOP),
      (PredictionMode::UV_CFL_PRED, PredictionVariant::LEFT),
      (PredictionMode::UV_CFL_PRED, PredictionVariant::NONE),
    ]
    .iter()
    {
      let angles = match mode {
        PredictionMode::V_PRED => [81, 84, 87, 90, 93, 96, 99].iter(),
        PredictionMode::H_PRED => [171, 174, 177, 180, 183, 186, 189].iter(),
        PredictionMode::D45_PRED => [36, 39, 42, 45, 48, 51, 54].iter(),
        PredictionMode::D135_PRED => {
          [126, 129, 132, 135, 138, 141, 144].iter()
        }
        PredictionMode::D113_PRED => {
          [104, 107, 110, 113, 116, 119, 122].iter()
        }
        PredictionMode::D157_PRED => {
          [148, 151, 154, 157, 160, 163, 166].iter()
        }
        PredictionMode::D203_PRED => {
          [194, 197, 200, 203, 206, 209, 212].iter()
        }
        PredictionMode::D67_PRED => [58, 61, 64, 67, 70, 73, 76].iter(),
        PredictionMode::UV_CFL_PRED => [
          -15, -14, -13, -12, -11, -10, -9, -8, -7, -6, -5, -4, -3, -2, -1, 1,
          2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ]
        .iter(),
        _ => [0].iter(),
      };
      for angle in angles {
        for ief_params in match mode {
          PredictionMode::V_PRED if *angle == 90 => [None].iter(),
          PredictionMode::H_PRED if *angle == 180 => [None].iter(),
          PredictionMode::V_PRED
          | PredictionMode::H_PRED
          | PredictionMode::D45_PRED
          | PredictionMode::D135_PRED
          | PredictionMode::D113_PRED
          | PredictionMode::D157_PRED
          | PredictionMode::D203_PRED
          | PredictionMode::D67_PRED => ief_params_all.iter(),
          _ => [None].iter(),
        } {
          let expected = {
            let mut plane = Plane::from_slice(&[T::zero(); 4 * 4], 4);
            rust::dispatch_predict_intra(
              *mode,
              *variant,
              &mut plane.as_region_mut(),
              tx_size,
              bit_depth,
              &ac.data,
              *angle,
              *ief_params,
              &edge_buf,
              cpu,
            );
            let mut data = [T::zero(); 4 * 4];
            for (v, d) in data.iter_mut().zip(plane.data[..].iter()) {
              *v = *d;
            }
            data
          };

          let mut output = Plane::from_slice(&[T::zero(); 4 * 4], 4);
          dispatch_predict_intra(
            *mode,
            *variant,
            &mut output.as_region_mut(),
            tx_size,
            bit_depth,
            &ac.data,
            *angle,
            *ief_params,
            &edge_buf,
            cpu,
          );
          assert_eq!(
            expected,
            &output.data[..],
            "mode={:?} variant={:?} angle={} ief_params.use_smooth_filter={:?} bit_depth={} cpu={:?}",
            *mode,
            *variant,
            *angle,
            ief_params.map(|p| p.use_smooth_filter()),
            bit_depth,
            cpu
          );
        }
      }
    }
  }

  /// Directional prediction for every transform size and angle, with
  /// random full-range edges, at the frame corners.
  #[test]
  fn directional_matches_all_sizes() {
    for cpu in
      &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()]
    {
      let mut failures = Vec::new();
      directional_matches_inner::<u8>(*cpu, 8, &mut failures);
      directional_matches_inner::<u16>(*cpu, 10, &mut failures);
      directional_matches_inner::<u16>(*cpu, 12, &mut failures);
      assert!(
        failures.is_empty(),
        "cpu={cpu:?}: {} failures: {:?}",
        failures.len(),
        &failures[..failures.len().min(100000)]
      );
    }
  }

  fn directional_matches_inner<T: Pixel>(
    cpu: CpuFeatureLevel, bit_depth: usize, failures: &mut Vec<String>,
  ) {
    use crate::tiling::Area;
    use TxSize::*;
    const FRAME: usize = 104;
    let ac = [0i16; 32 * 32];
    let ief_params_all = [
      None,
      Some(IntraEdgeFilterParameters::default()),
      Some(IntraEdgeFilterParameters {
        above_mode: Some(PredictionMode::SMOOTH_PRED),
        left_mode: Some(PredictionMode::SMOOTH_PRED),
        ..Default::default()
      }),
    ];
    let modes = [
      (PredictionMode::V_PRED, 90),
      (PredictionMode::H_PRED, 180),
      (PredictionMode::D45_PRED, 45),
      (PredictionMode::D135_PRED, 135),
      (PredictionMode::D113_PRED, 113),
      (PredictionMode::D157_PRED, 157),
      (PredictionMode::D203_PRED, 203),
      (PredictionMode::D67_PRED, 67),
    ];
    let mut seed = 0x2545_f491_u32;
    let mut next = || {
      seed ^= seed << 13;
      seed ^= seed >> 17;
      seed ^= seed << 5;
      seed
    };
    for tx_size in [
      TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16,
      TX_16X8, TX_16X32, TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4,
      TX_8X32, TX_32X8, TX_16X64, TX_64X16,
    ] {
      let (w, h) = (tx_size.width(), tx_size.height());
      // Blocks are aligned to their size; the last one in a row or column
      // may extend past the frame.
      let (x_end, y_end) = ((FRAME - 1) / w * w, (FRAME - 1) / h * h);
      for (x, y) in [(0, 0), (x_end, 0), (0, y_end), (x_end, y_end)] {
        let mut edge_buf: Aligned<[T; 4 * MAX_TX_SIZE + 1]> =
          Aligned::from_fn(|_| {
            T::cast_from(next() as u16 >> (16 - bit_depth))
          });
        // Replicate past the available pixels as get_intra_edges does: at
        // most one block size beyond the block, and never past the frame.
        let above_avail =
          (w + (next() as usize % (w + 1))).min(FRAME - x).max(1);
        let left_avail =
          (h + (next() as usize % (h + 1))).min(FRAME - y).max(1);
        let (left, above) = edge_buf.data.split_at_mut(2 * MAX_TX_SIZE);
        let above = &mut above[1..];
        let v = above[above_avail - 1];
        above[above_avail..].fill(v);
        let v = left[2 * MAX_TX_SIZE - left_avail];
        left[..2 * MAX_TX_SIZE - left_avail].fill(v);
        let edge_buf = IntraEdge::mock(&edge_buf);
        for &(mode, base) in modes.iter() {
          for delta in -3..=3 {
            let angle = base + 3 * delta;
            for ief_params in ief_params_all.iter() {
              let area = Area::Rect {
                x: x as isize,
                y: y as isize,
                width: w,
                height: h,
              };
              let mut expected = Plane::new(FRAME, FRAME, 0, 0, 64, 64);
              rust::dispatch_predict_intra(
                mode,
                PredictionVariant::BOTH,
                &mut expected.region_mut(area),
                tx_size,
                bit_depth,
                &ac,
                angle,
                *ief_params,
                &edge_buf,
                cpu,
              );
              let mut output = Plane::new(FRAME, FRAME, 0, 0, 64, 64);
              dispatch_predict_intra(
                mode,
                PredictionVariant::BOTH,
                &mut output.region_mut(area),
                tx_size,
                bit_depth,
                &ac,
                angle,
                *ief_params,
                &edge_buf,
                cpu,
              );
              let (e, o) = (expected.region(area), output.region(area));
              if (0..h).any(|row| e[row][..w] != o[row][..w]) {
                failures.push(format!(
                  "{bit_depth}|{tx_size:?}|{x},{y}|{mode:?}|{angle}|{:?}",
                  ief_params.map(|p| p.use_smooth_filter()),
                ));
              }
            }
          }
        }
      }
    }
  }

  #[interpolate_test(444, 0, 0)]
  #[interpolate_test(422, 1, 0)]
  #[interpolate_test(420, 1, 1)]
  fn pred_cfl_ac_matches(xdec: usize, ydec: usize) {
    pred_cfl_ac_matches_inner::<u8>(xdec, ydec, 8);
    pred_cfl_ac_matches_inner::<u16>(xdec, ydec, 10);
    pred_cfl_ac_matches_inner::<u16>(xdec, ydec, 12);
  }

  fn pred_cfl_ac_matches_inner<T: Pixel>(
    xdec: usize, ydec: usize, bit_depth: usize,
  ) {
    let h_pad = 0;
    let w_pad = 0;
    let plane_bsize = BlockSize::BLOCK_16X16;

    let mut plane = Plane::from_slice(&[T::zero(); 32 * 32], 32);
    for p in plane.data_origin_mut() {
      *p = T::cast_from(random::<u16>() >> (16 - bit_depth));
    }
    let luma = &plane.as_region();

    let mut ac_ref = Aligned::new([MaybeUninit::new(0x3333i16); 32 * 32]);
    let ac_ref = &mut ac_ref.data[..plane_bsize.area()];

    let cpu = CpuFeatureLevel::RUST;
    (match (xdec, ydec) {
      (0, 0) => rust::pred_cfl_ac::<T, 0, 0>,
      (1, 0) => rust::pred_cfl_ac::<T, 1, 0>,
      (_, _) => rust::pred_cfl_ac::<T, 1, 1>,
    })(ac_ref, luma, plane_bsize, w_pad, h_pad, cpu);

    for &cpu in
      &CpuFeatureLevel::all()[..=CpuFeatureLevel::default().as_index()]
    {
      let mut ac = Aligned::new([MaybeUninit::new(0x7FFFi16); 32 * 32]);
      let ac = &mut ac.data[..plane_bsize.area()];

      (match (xdec, ydec) {
        (0, 0) => pred_cfl_ac::<T, 0, 0>,
        (1, 0) => pred_cfl_ac::<T, 1, 0>,
        (_, _) => pred_cfl_ac::<T, 1, 1>,
      })(ac, luma, plane_bsize, w_pad, h_pad, cpu);

      unsafe {
        let ac_ref = slice_assume_init_mut(ac_ref);
        let ac = slice_assume_init_mut(ac);

        assert_eq!(&ac_ref, &ac);
      }
    }
  }
}
