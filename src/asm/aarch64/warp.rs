// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! Warp filter kernels. dav1d: warp_affine_8x8_8bpc_neon and the 16 bpc
//! version.

use crate::cpu_features::CpuFeatureLevel;
use crate::tiling::*;
use crate::util::*;
use crate::warp::{WarpWindow, WARP_WINDOW_STRIDE};

extern {
  fn rav1e_warp_affine_8x8_8bpc_neon(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, src: *const u8,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
  );
  fn rav1e_warp_affine_8x8_16bpc_neon(
    dst: *mut u16, dst_stride: libc::ptrdiff_t, src: *const u16,
    src_stride: libc::ptrdiff_t, abcd: *const i16, mx: i32, my: i32,
    bitdepth_max: i32,
  );
}

/// dav1d: warp_affine_8x8_8bpc_neon. Returns false when no kernel applies.
pub fn warp_8x8<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, win: &WarpWindow<T>, abcd: &[i16; 4],
  mx: i32, my: i32, bit_depth: usize, cpu: CpuFeatureLevel,
) -> bool {
  if cpu < CpuFeatureLevel::NEON {
    return false;
  }
  assert!(dst.rect().width >= 8 && dst.rect().height >= 8);
  let dst_stride = T::to_asm_stride(dst.plane_cfg.stride);
  let src_stride = T::to_asm_stride(WARP_WINDOW_STRIDE);
  let origin = 3 * WARP_WINDOW_STRIDE + 3;
  // SAFETY: dst holds 8 x 8 samples at its stride. The kernel reads rows
  // -3..12 and columns -3..13 around the origin, inside the window.
  unsafe {
    match T::type_enum() {
      PixelType::U8 => rav1e_warp_affine_8x8_8bpc_neon(
        dst.data_ptr_mut() as *mut u8,
        dst_stride,
        win.as_ptr().add(origin) as *const u8,
        src_stride,
        abcd.as_ptr(),
        mx,
        my,
      ),
      PixelType::U16 => rav1e_warp_affine_8x8_16bpc_neon(
        dst.data_ptr_mut() as *mut u16,
        dst_stride,
        win.as_ptr().add(origin) as *const u16,
        src_stride,
        abcd.as_ptr(),
        mx,
        my,
        (1 << bit_depth) - 1,
      ),
    }
  }
  true
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};

  // The kernels must match the scalar warp across the shear range.
  #[test]
  fn warp_kernels_match_scalar() {
    let cpu = CpuFeatureLevel::default();
    if cpu < CpuFeatureLevel::NEON {
      return;
    }
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
      seed ^= seed << 13;
      seed ^= seed >> 17;
      seed ^= seed << 5;
      seed
    };
    for depth in [8usize, 10, 12] {
      for _ in 0..200 {
        let max = (1u32 << depth) - 1;
        let mut win = [0u16; WARP_WINDOW_STRIDE * 16];
        for v in win.iter_mut() {
          *v = (next() % (max + 1)) as u16;
        }
        // Parameters inside the shear limits: 4|a| + 7|b| < 65536 and
        // 4|g| + 4|d| < 65536, multiples of 64.
        let mut p = || ((next() % 129) as i32 - 64) * 64;
        let abcd = [p(), p(), p(), p()].map(|v| v as i16);
        let mx = ((next() % 65536) as i32
          - 4 * i32::from(abcd[0])
          - 7 * i32::from(abcd[1]))
          & !0x3f;
        let my = ((next() % 65536) as i32
          - 4 * i32::from(abcd[2])
          - 4 * i32::from(abcd[3]))
          & !0x3f;
        let rust = CpuFeatureLevel::RUST;
        if depth == 8 {
          let w8: [u8; WARP_WINDOW_STRIDE * 16] = win.map(|v| v as u8);
          let mut want = Plane::<u8>::new(8, 8, 0, 0, 0, 0);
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
          assert_eq!(
            want.data_origin()[..64],
            got.data_origin()[..64],
            "{abcd:?} {mx} {my}"
          );
        } else {
          let mut want = Plane::<u16>::new(8, 8, 0, 0, 0, 0);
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
          assert_eq!(
            want.data_origin()[..64],
            got.data_origin()[..64],
            "{depth} {abcd:?} {mx} {my}"
          );
        }
      }
    }
  }

  #[test]
  fn warp_abi() {
    if CpuFeatureLevel::default() < CpuFeatureLevel::NEON {
      return;
    }
    let mut dst = [0u16; 8 * 8];
    let win = [0u16; WARP_WINDOW_STRIDE * 16];
    let abcd = [0i16; 4];
    let (d, s, a) = (
      dst.as_mut_ptr() as usize,
      win.as_ptr() as usize + 2 * (3 * WARP_WINDOW_STRIDE + 3),
      abcd.as_ptr() as usize,
    );
    // SAFETY: dst holds 8 x 8 samples at a stride of 16 bytes and the window
    // surrounds the origin, for both pixel widths.
    unsafe {
      super::super::dist::abi::check(
        rav1e_warp_affine_8x8_8bpc_neon as *const (),
        [d, 16, s, 64, a, 0, 0, 0],
        "warp 8bpc",
      );
      super::super::dist::abi::check(
        rav1e_warp_affine_8x8_16bpc_neon as *const (),
        [d, 16, s, 64, a, 0, 0, 1023],
        "warp 16bpc",
      );
    }
  }
}
