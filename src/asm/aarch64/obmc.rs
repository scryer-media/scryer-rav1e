// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! OBMC blend kernels. dav1d: blend_h_8bpc_neon, blend_v_8bpc_neon and the
//! 16 bpc versions.

use crate::cpu_features::CpuFeatureLevel;
use crate::tiling::*;
use crate::util::*;

type BlendFn = unsafe extern fn(
  dst: *mut u8,
  dst_stride: libc::ptrdiff_t,
  tmp: *const u8,
  w: i32,
  h: i32,
);

extern {
  fn rav1e_blend_h_8bpc_neon(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, tmp: *const u8, w: i32, h: i32,
  );
  fn rav1e_blend_v_8bpc_neon(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, tmp: *const u8, w: i32, h: i32,
  );
  fn rav1e_blend_h_16bpc_neon(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, tmp: *const u8, w: i32, h: i32,
  );
  fn rav1e_blend_v_16bpc_neon(
    dst: *mut u8, dst_stride: libc::ptrdiff_t, tmp: *const u8, w: i32, h: i32,
  );
}

/// The largest overlap: 64 x 32 above, 32 x 64 to the left.
const MAX_TMP: usize = 64 * 32;

fn call<T: Pixel>(
  f8: BlendFn, f16: BlendFn, dst: &mut PlaneRegionMut<'_, T>,
  tmp: &PlaneRegion<'_, T>, w: usize, h: usize, cpu: CpuFeatureLevel,
) -> bool {
  if cpu < CpuFeatureLevel::NEON || w * h > MAX_TMP {
    return false;
  }
  // The kernels read the neighbour prediction with a stride of `w`.
  let mut packed = [T::cast_from(0u8); MAX_TMP];
  for (r, row) in packed.chunks_exact_mut(w).take(h).enumerate() {
    row.copy_from_slice(&tmp[r][..w]);
  }
  assert!(dst.rect().width >= w && dst.rect().height >= h);
  let f = match T::type_enum() {
    PixelType::U8 => f8,
    PixelType::U16 => f16,
  };
  // SAFETY: dst holds w x h samples at its stride; packed holds w x h.
  unsafe {
    f(
      dst.data_ptr_mut() as *mut u8,
      T::to_asm_stride(dst.plane_cfg.stride),
      packed.as_ptr() as *const u8,
      w as i32,
      h as i32,
    );
  }
  true
}

/// dav1d: blend_h_8bpc_neon. Returns false when no kernel applies.
pub fn blend_h<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, tmp: &PlaneRegion<'_, T>, w: usize,
  h: usize, cpu: CpuFeatureLevel,
) -> bool {
  // The kernel handles widths 2 to 128 and heights with an OBMC mask.
  debug_assert!(w.is_power_of_two() && (2..=128).contains(&w));
  debug_assert!(h.is_power_of_two() && (2..=32).contains(&h));
  call(rav1e_blend_h_8bpc_neon, rav1e_blend_h_16bpc_neon, dst, tmp, w, h, cpu)
}

/// dav1d: blend_v_8bpc_neon. Returns false when no kernel applies.
pub fn blend_v<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, tmp: &PlaneRegion<'_, T>, w: usize,
  h: usize, cpu: CpuFeatureLevel,
) -> bool {
  // The kernel handles widths 2 to 32 and even heights.
  debug_assert!(w.is_power_of_two() && (2..=32).contains(&w));
  debug_assert!(h % 2 == 0);
  call(rav1e_blend_v_8bpc_neon, rav1e_blend_v_16bpc_neon, dst, tmp, w, h, cpu)
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};

  // The kernels must match the scalar blend for every size OBMC uses.
  #[test]
  fn blend_kernels_match_scalar() {
    let cpu = CpuFeatureLevel::default();
    if cpu < CpuFeatureLevel::NEON {
      return;
    }
    for (above, w, h) in [
      (true, 2, 2),
      (true, 4, 4),
      (true, 8, 4),
      (true, 16, 8),
      (true, 32, 16),
      (true, 64, 32),
      (false, 2, 4),
      (false, 4, 8),
      (false, 8, 16),
      (false, 16, 32),
      (false, 32, 64),
    ] {
      for depth in [8, 10] {
        let max = (1u32 << depth) - 1;
        let fill = |seed: u32, p: &mut Plane<u16>| {
          for (i, v) in p.data_origin_mut().iter_mut().enumerate() {
            *v = (((i as u32).wrapping_mul(2_654_435_761) ^ seed) % (max + 1))
              as u16;
          }
        };
        let mut tmp = Plane::<u16>::new(w, h, 0, 0, 0, 0);
        fill(7, &mut tmp);
        let mut want = Plane::<u16>::new(w, h, 0, 0, 0, 0);
        fill(3, &mut want);
        let mut got = want.clone();
        let rust = CpuFeatureLevel::RUST;
        if depth == 8 {
          let narrow = |p: &Plane<u16>| {
            let mut q = Plane::<u8>::new(w, h, 0, 0, 0, 0);
            for r in 0..h {
              for c in 0..w {
                q.as_region_mut()[r][c] = p.as_region()[r][c] as u8;
              }
            }
            q
          };
          let t8 = narrow(&tmp);
          let mut w8 = narrow(&want);
          let mut g8 = narrow(&got);
          if above {
            crate::obmc::blend_h(
              &mut w8.as_region_mut(),
              &t8.as_region(),
              w,
              h,
              rust,
            );
            assert!(blend_h(
              &mut g8.as_region_mut(),
              &t8.as_region(),
              w,
              h,
              cpu
            ));
          } else {
            crate::obmc::blend_v(
              &mut w8.as_region_mut(),
              &t8.as_region(),
              w,
              h,
              rust,
            );
            assert!(blend_v(
              &mut g8.as_region_mut(),
              &t8.as_region(),
              w,
              h,
              cpu
            ));
          }
          assert_eq!(
            w8.data_origin(),
            g8.data_origin(),
            "{above} {w}x{h} 8-bit"
          );
        } else {
          if above {
            crate::obmc::blend_h(
              &mut want.as_region_mut(),
              &tmp.as_region(),
              w,
              h,
              rust,
            );
            assert!(blend_h(
              &mut got.as_region_mut(),
              &tmp.as_region(),
              w,
              h,
              cpu
            ));
          } else {
            crate::obmc::blend_v(
              &mut want.as_region_mut(),
              &tmp.as_region(),
              w,
              h,
              rust,
            );
            assert!(blend_v(
              &mut got.as_region_mut(),
              &tmp.as_region(),
              w,
              h,
              cpu
            ));
          }
          assert_eq!(
            want.data_origin(),
            got.data_origin(),
            "{above} {w}x{h} 10-bit"
          );
        }
      }
    }
  }

  #[test]
  fn blend_abi() {
    if CpuFeatureLevel::default() < CpuFeatureLevel::NEON {
      return;
    }
    let mut dst = [0u16; 64 * 32];
    let tmp = [0u16; 64 * 32];
    let (d, t) = (dst.as_mut_ptr() as usize, tmp.as_ptr() as usize);
    // SAFETY: Both buffers hold the largest blend at a stride of 128 bytes.
    unsafe {
      for (f, w, h) in [
        (rav1e_blend_h_8bpc_neon as *const (), 64, 32),
        (rav1e_blend_v_8bpc_neon as *const (), 32, 32),
        (rav1e_blend_h_16bpc_neon as *const (), 64, 32),
        (rav1e_blend_v_16bpc_neon as *const (), 32, 32),
      ] {
        super::super::dist::abi::check(
          f,
          [d, 128, t, w, h, 0, 0, 0],
          "OBMC blend",
        );
      }
    }
  }
}
