// Copyright (c) 2026, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#[cfg(test)]
mod test {
  use crate::cpu_features::CpuFeatureLevel;
  use crate::frame::{AsRegion, Plane, PlaneOffset};
  use crate::mc::FilterMode::{self, *};
  use crate::mc::{mc_avg, prep_8tap, put_8tap};
  use crate::util::Aligned;
  use crate::Pixel;

  const MODES: [FilterMode; 4] = [REGULAR, SMOOTH, SHARP, BILINEAR];
  const SIZES: [usize; 7] = [2, 4, 8, 16, 32, 64, 128];
  const FRACS: [i32; 5] = [0, 1, 5, 8, 15];
  // The filters read 3 pixels before and 4 after the block, and the vector
  // loads read further; frames carry padding, so the test source does too.
  const PAD: usize = 32;
  const STRIDE: usize = 128 + 2 * PAD;

  /// Every tier this machine runs, from the lowest assembly tier up.
  fn tiers() -> &'static [CpuFeatureLevel] {
    &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()]
  }

  fn source<T: Pixel>(
    bit_depth: usize, seed: u32, extremes: bool,
  ) -> Plane<T> {
    let max = (1u32 << bit_depth) - 1;
    let mut state = seed;
    let data: Vec<T> = (0..STRIDE * STRIDE)
      .map(|_| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let v = if extremes {
          if state & 1 == 0 {
            0
          } else {
            max
          }
        } else {
          state & max
        };
        T::cast_from(v as u16)
      })
      .collect();
    Plane::from_slice(&data, STRIDE)
  }

  /// Compound prediction (prep and avg) runs on blocks of at least 4x4
  /// whose sides differ by at most 4:1; the assembly assumes this.
  const fn compound_size(w: usize, h: usize) -> bool {
    w >= 4 && h >= 4 && w <= 4 * h && h <= 4 * w
  }

  fn check_tiers<T: Pixel>(bit_depth: usize) {
    for (seed, extremes) in [(0x1234_5678, false), (0x9abc_def1, true)] {
      let src_plane = source::<T>(bit_depth, seed, extremes);
      let src =
        src_plane.slice(PlaneOffset { x: PAD as isize, y: PAD as isize });
      for &cpu in tiers() {
        for &w in &SIZES {
          for &h in &SIZES {
            for &mode_x in &MODES {
              for &mode_y in &MODES {
                for &col_frac in &FRACS {
                  for &row_frac in &FRACS {
                    let mut got = Plane::from_slice(
                      &vec![T::cast_from(0u16); 128 * 128],
                      128,
                    );
                    let mut want = got.clone();
                    put_8tap(
                      &mut got.as_region_mut(),
                      src,
                      w,
                      h,
                      col_frac,
                      row_frac,
                      mode_x,
                      mode_y,
                      bit_depth,
                      cpu,
                    );
                    put_8tap(
                      &mut want.as_region_mut(),
                      src,
                      w,
                      h,
                      col_frac,
                      row_frac,
                      mode_x,
                      mode_y,
                      bit_depth,
                      CpuFeatureLevel::RUST,
                    );
                    assert!(got.data == want.data, "put {cpu:?} {bit_depth}-bit {w}x{h} {mode_x:?}/{mode_y:?} frac {col_frac}/{row_frac}");

                    if !compound_size(w, h) {
                      continue;
                    }
                    // The tail past the block must stay untouched. The
                    // assembly stores to aligned intermediate buffers, as
                    // the encoder's are.
                    let mut got = Aligned::new([i16::MIN; 128 * 128]);
                    let mut want = Aligned::new([i16::MIN; 128 * 128]);
                    prep_8tap(
                      &mut got.data,
                      src,
                      w,
                      h,
                      col_frac,
                      row_frac,
                      mode_x,
                      mode_y,
                      bit_depth,
                      cpu,
                    );
                    prep_8tap(
                      &mut want.data,
                      src,
                      w,
                      h,
                      col_frac,
                      row_frac,
                      mode_x,
                      mode_y,
                      bit_depth,
                      CpuFeatureLevel::RUST,
                    );
                    assert!(got.data == want.data, "prep {cpu:?} {bit_depth}-bit {w}x{h} {mode_x:?}/{mode_y:?} frac {col_frac}/{row_frac}");
                  }
                }
              }
            }
            if !compound_size(w, h) {
              continue;
            }
            let mut tmp1 = Aligned::new([0i16; 128 * 128]);
            let mut tmp2 = Aligned::new([0i16; 128 * 128]);
            prep_8tap(
              &mut tmp1.data,
              src,
              w,
              h,
              5,
              11,
              SHARP,
              REGULAR,
              bit_depth,
              CpuFeatureLevel::RUST,
            );
            prep_8tap(
              &mut tmp2.data,
              src,
              w,
              h,
              15,
              1,
              SMOOTH,
              SHARP,
              bit_depth,
              CpuFeatureLevel::RUST,
            );
            let mut got =
              Plane::from_slice(&vec![T::cast_from(0u16); 128 * 128], 128);
            let mut want = got.clone();
            mc_avg(
              &mut got.as_region_mut(),
              &tmp1.data,
              &tmp2.data,
              w,
              h,
              bit_depth,
              cpu,
            );
            mc_avg(
              &mut want.as_region_mut(),
              &tmp1.data,
              &tmp2.data,
              w,
              h,
              bit_depth,
              CpuFeatureLevel::RUST,
            );
            let first =
              got.data.iter().zip(want.data.iter()).position(|(a, b)| a != b);
            assert!(first.is_none(), "avg {cpu:?} {bit_depth}-bit {w}x{h} first difference at {first:?}");
          }
        }
      }
    }
  }

  #[test]
  fn put_prep_avg_match_rust_8bit() {
    check_tiers::<u8>(8);
  }

  #[test]
  fn put_prep_avg_match_rust_10bit() {
    check_tiers::<u16>(10);
  }

  #[test]
  fn put_prep_avg_match_rust_12bit() {
    check_tiers::<u16>(12);
  }
}
