// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Warp filter kernels. dav1d: warp_affine_8x8_8bpc_{ssse3,sse4,avx2,
//! avx512icl} and warp_affine_8x8_16bpc_{ssse3,avx2,avx512icl}.
//!
//! The encoder warps into pixels only, so the `8x8t` kernels, which write
//! the 16-bit intermediate for compound prediction, have no caller.

use crate::cpu_features::CpuFeatureLevel;
use crate::tiling::*;
use crate::util::*;
use crate::warp::{WarpWindow, WARP_WINDOW_STRIDE};

/// dav1d: decl_warp8x8_fn.
type WarpFn = unsafe extern fn(
  dst: *mut u8,
  dst_stride: libc::ptrdiff_t,
  src: *const u8,
  src_stride: libc::ptrdiff_t,
  abcd: *const i16,
  mx: i32,
  my: i32,
);

/// dav1d: decl_warp8x8_fn with HIGHBD_DECL_SUFFIX.
type WarpHBDFn = unsafe extern fn(
  dst: *mut u16,
  dst_stride: libc::ptrdiff_t,
  src: *const u16,
  src_stride: libc::ptrdiff_t,
  abcd: *const i16,
  mx: i32,
  my: i32,
  bitdepth_max: i32,
);

extern {
  fn rav1e_warp_affine_8x8_8bpc_ssse3(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, src: *const u8,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
  );
  fn rav1e_warp_affine_8x8_8bpc_sse4(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, src: *const u8,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
  );
  fn rav1e_warp_affine_8x8_8bpc_avx2(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, src: *const u8,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
  );
  fn rav1e_warp_affine_8x8_8bpc_avx512icl(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, src: *const u8,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
  );
  fn rav1e_warp_affine_8x8_16bpc_ssse3(
    dst: *mut u16, dst_stride: libc::ptrdiff_t, src: *const u16,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
    bitdepth_max: i32,
  );
  fn rav1e_warp_affine_8x8_16bpc_avx2(
    dst: *mut u16, dst_stride: libc::ptrdiff_t, src: *const u16,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
    bitdepth_max: i32,
  );
  fn rav1e_warp_affine_8x8_16bpc_avx512icl(
    dst: *mut u16, dst_stride: libc::ptrdiff_t, src: *const u16,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
    bitdepth_max: i32,
  );
}

cpu_function_lookup_table!(
  WARP_FNS: [Option<WarpFn>],
  default: None,
  [
    (SSSE3, Some(rav1e_warp_affine_8x8_8bpc_ssse3)),
    (SSE4_1, Some(rav1e_warp_affine_8x8_8bpc_sse4)),
    (AVX2, Some(rav1e_warp_affine_8x8_8bpc_avx2)),
    (AVX512ICL, Some(rav1e_warp_affine_8x8_8bpc_avx512icl))
  ]
);

cpu_function_lookup_table!(
  WARP_HBD_FNS: [Option<WarpHBDFn>],
  default: None,
  [
    (SSSE3, Some(rav1e_warp_affine_8x8_16bpc_ssse3)),
    (AVX2, Some(rav1e_warp_affine_8x8_16bpc_avx2)),
    (AVX512ICL, Some(rav1e_warp_affine_8x8_16bpc_avx512icl))
  ]
);

/// dav1d: warp_affine_8x8_8bpc_avx2. Returns false when no kernel applies.
pub fn warp_8x8<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, win: &WarpWindow<T>, abcd: &[i16; 4],
  mx: i32, my: i32, bit_depth: usize, cpu: CpuFeatureLevel,
) -> bool {
  assert!(dst.rect().width >= 8 && dst.rect().height >= 8);
  let dst_stride = T::to_asm_stride(dst.plane_cfg.stride);
  let src_stride = T::to_asm_stride(WARP_WINDOW_STRIDE);
  let origin = 3 * WARP_WINDOW_STRIDE + 3;
  let dst_ptr = dst.data_ptr_mut();
  // The kernels read rows -3..12 and columns -3..13 around the origin,
  // inside the window.
  match T::type_enum() {
    PixelType::U8 => {
      let Some(f) = WARP_FNS[cpu.as_index()] else { return false };
      // SAFETY: dst holds 8 x 8 samples at its stride; the window surrounds
      // the origin by the filter taps.
      unsafe {
        f(
          dst_ptr as *mut u8,
          dst_stride,
          win.as_ptr().add(origin) as *const u8,
          src_stride,
          abcd.as_ptr(),
          mx,
          my,
        );
      }
    }
    PixelType::U16 => {
      let Some(f) = WARP_HBD_FNS[cpu.as_index()] else { return false };
      // The 16 bpc kernels store each 8-sample row with an aligned 16-byte
      // move. Plane rows are 64-byte aligned and warp blocks sit at a
      // multiple of 8 samples, so this holds for every warp; anything else
      // takes the scalar path.
      if (dst_ptr as usize) % 16 != 0 || dst_stride % 16 != 0 {
        return false;
      }
      // SAFETY: As above, with dst aligned as checked.
      unsafe {
        f(
          dst_ptr as *mut u16,
          dst_stride,
          win.as_ptr().add(origin) as *const u16,
          src_stride,
          abcd.as_ptr(),
          mx,
          my,
          (1 << bit_depth) - 1,
        );
      }
    }
  }
  true
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};

  fn levels() -> Vec<CpuFeatureLevel> {
    let top = CpuFeatureLevel::default();
    CpuFeatureLevel::all()
      .iter()
      .copied()
      .filter(|&l| l != CpuFeatureLevel::RUST && l <= top)
      .filter(|l| WARP_FNS[l.as_index()].is_some())
      .collect()
  }

  struct Rng(u32);
  impl Rng {
    fn next(&mut self) -> u32 {
      self.0 ^= self.0 << 13;
      self.0 ^= self.0 >> 17;
      self.0 ^= self.0 << 5;
      self.0
    }
  }

  /// The warp parameters of one case: random within the shear limits, or
  /// at one of their corners.
  fn params(rng: &mut Rng, case: usize) -> ([i16; 4], i32, i32) {
    let abcd = if case % 4 == 3 {
      // Extremes of the range the kernels see: 4|a| + 7|b| and
      // 4|g| + 4|d| just under 65536.
      let s = |v: u32| if v & 1 == 0 { 1 } else { -1 };
      let (a, b, g, d) = (
        s(rng.next()) * 64 * 140,
        s(rng.next()) * 64 * 64,
        s(rng.next()) * 64 * 127,
        s(rng.next()) * 64 * 128,
      );
      [a, b, g, d].map(|v| v as i16)
    } else {
      let mut p = || ((rng.next() % 129) as i32 - 64) * 64;
      [p(), p(), p(), p()].map(|v| v as i16)
    };
    let [a, b, g, d] = abcd.map(i32::from);
    assert!(
      4 * a.abs() + 7 * b.abs() < 1 << 16
        && 4 * g.abs() + 4 * d.abs() < 1 << 16
    );
    let mx = ((rng.next() % 65536) as i32 - 4 * a - 7 * b) & !0x3f;
    let my = ((rng.next() % 65536) as i32 - 4 * g - 4 * d) & !0x3f;
    (abcd, mx, my)
  }

  fn window(rng: &mut Rng, case: usize, max: u32) -> [u16; 32 * 16] {
    let mut win = [0u16; WARP_WINDOW_STRIDE * 16];
    for (i, v) in win.iter_mut().enumerate() {
      *v = match case % 5 {
        0 => 0,
        1 => max,
        2 => ((i + i / WARP_WINDOW_STRIDE) as u32 & 1) * max,
        _ => rng.next() % (max + 1),
      } as u16;
    }
    win
  }

  // Each kernel matches the scalar warp across the shear range, with
  // random and extreme samples at 8, 10 and 12 bits. dst is larger than the
  // block, so a write outside it shows up as a mismatch.
  #[test]
  fn warp_kernels_match_scalar() {
    let mut rng = Rng(0x9e37_79b9);
    let mut runs = 0;
    for cpu in levels() {
      for depth in [8usize, 10, 12] {
        let max = (1u32 << depth) - 1;
        for case in 0..400 {
          let (abcd, mx, my) = params(&mut rng, case);
          let win = window(&mut rng, case, max);
          let rust = CpuFeatureLevel::RUST;
          let label = format!("{cpu:?} {depth}-bit {abcd:?} {mx} {my}");
          if depth == 8 {
            if WARP_FNS[cpu.as_index()].is_none() {
              continue;
            }
            let w8 = win.map(|v| v as u8);
            let mut want = Plane::<u8>::new(16, 10, 0, 0, 0, 0);
            want.data_origin_mut().fill(0x5a);
            let mut got = want.clone();
            crate::warp::warp_8x8(
              &mut want.as_region_mut(),
              &w8,
              &abcd,
              mx,
              my,
              8,
              rust,
            );
            assert!(warp_8x8(
              &mut got.as_region_mut(),
              &w8,
              &abcd,
              mx,
              my,
              8,
              cpu
            ));
            assert_eq!(want.data_origin(), got.data_origin(), "{label}");
          } else {
            if WARP_HBD_FNS[cpu.as_index()].is_none() {
              continue;
            }
            let mut want = Plane::<u16>::new(16, 10, 0, 0, 0, 0);
            want.data_origin_mut().fill(0x5a5);
            let mut got = want.clone();
            crate::warp::warp_8x8(
              &mut want.as_region_mut(),
              &win,
              &abcd,
              mx,
              my,
              depth,
              rust,
            );
            assert!(warp_8x8(
              &mut got.as_region_mut(),
              &win,
              &abcd,
              mx,
              my,
              depth,
              cpu
            ));
            assert_eq!(want.data_origin(), got.data_origin(), "{label}");
          }
          runs += 1;
        }
      }
    }
    eprintln!("{runs} warp comparisons over {:?}", levels());
  }

  #[cfg(any(windows, target_os = "linux"))]
  #[test]
  fn warp_win64_abi() {
    use crate::asm::x86::abi::{check, levels};
    let mut dst = Aligned::new([0u16; 8 * 16]);
    let win = Aligned::new([0u16; WARP_WINDOW_STRIDE * 16]);
    let abcd = [64i16, -64, 128, -128];
    let d = dst.data.as_mut_ptr() as usize;
    let a = abcd.as_ptr() as usize;
    for cpu in levels() {
      let l = cpu.as_index();
      // SAFETY: dst holds 8 rows at a stride of 32 bytes for either pixel
      // width, and the window surrounds the origin by the filter taps.
      unsafe {
        if let Some(f) = WARP_FNS[l] {
          let s = win.data.as_ptr() as usize + 3 * WARP_WINDOW_STRIDE + 3;
          check(
            f as *const (),
            [d, 32, s, WARP_WINDOW_STRIDE, a, 0, 0, 0, 0, 0],
            &format!("{cpu:?} warp 8bpc"),
          );
        }
        if let Some(f) = WARP_HBD_FNS[l] {
          let s =
            win.data.as_ptr() as usize + 2 * (3 * WARP_WINDOW_STRIDE + 3);
          for bitdepth_max in [1023, 4095] {
            check(
              f as *const (),
              [d, 32, s, 2 * WARP_WINDOW_STRIDE, a, 0, 0, bitdepth_max, 0, 0],
              &format!("{cpu:?} warp 16bpc {bitdepth_max}"),
            );
          }
        }
      }
    }
  }
}
