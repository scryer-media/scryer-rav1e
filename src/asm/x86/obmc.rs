// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

//! OBMC blend kernels. dav1d: blend_h_8bpc_{ssse3,avx2,avx512icl},
//! blend_v_8bpc_{ssse3,avx2,avx512icl} and the 16 bpc versions.

use std::mem::MaybeUninit;

use crate::cpu_features::CpuFeatureLevel;
use crate::tiling::*;
use crate::util::*;

/// dav1d: decl_blend_dir_fn. The 16 bpc kernels take the same arguments;
/// the blend needs no bit depth.
type BlendFn = unsafe extern fn(
  dst: *mut u8,
  dst_stride: libc::ptrdiff_t,
  tmp: *const u8,
  w: i32,
  h: i32,
);

macro_rules! decl_blend_fns {
  ($($name:ident),*) => {
    extern {
      $(
        fn $name(
          dst: *mut u8, dst_stride: libc::ptrdiff_t, tmp: *const u8, w: i32,
          h: i32,
        );
      )*
    }
  };
}

decl_blend_fns!(
  rav1e_blend_h_8bpc_ssse3,
  rav1e_blend_h_8bpc_avx2,
  rav1e_blend_h_8bpc_avx512icl,
  rav1e_blend_v_8bpc_ssse3,
  rav1e_blend_v_8bpc_avx2,
  rav1e_blend_v_8bpc_avx512icl,
  rav1e_blend_h_16bpc_ssse3,
  rav1e_blend_h_16bpc_avx2,
  rav1e_blend_h_16bpc_avx512icl,
  rav1e_blend_v_16bpc_ssse3,
  rav1e_blend_v_16bpc_avx2,
  rav1e_blend_v_16bpc_avx512icl
);

cpu_function_lookup_table!(
  BLEND_H_FNS: [Option<BlendFn>],
  default: None,
  [
    (SSSE3, Some(rav1e_blend_h_8bpc_ssse3)),
    (AVX2, Some(rav1e_blend_h_8bpc_avx2)),
    (AVX512ICL, Some(rav1e_blend_h_8bpc_avx512icl))
  ]
);

cpu_function_lookup_table!(
  BLEND_H_HBD_FNS: [Option<BlendFn>],
  default: None,
  [
    (SSSE3, Some(rav1e_blend_h_16bpc_ssse3)),
    (AVX2, Some(rav1e_blend_h_16bpc_avx2)),
    (AVX512ICL, Some(rav1e_blend_h_16bpc_avx512icl))
  ]
);

cpu_function_lookup_table!(
  BLEND_V_FNS: [Option<BlendFn>],
  default: None,
  [
    (SSSE3, Some(rav1e_blend_v_8bpc_ssse3)),
    (AVX2, Some(rav1e_blend_v_8bpc_avx2)),
    (AVX512ICL, Some(rav1e_blend_v_8bpc_avx512icl))
  ]
);

cpu_function_lookup_table!(
  BLEND_V_HBD_FNS: [Option<BlendFn>],
  default: None,
  [
    (SSSE3, Some(rav1e_blend_v_16bpc_ssse3)),
    (AVX2, Some(rav1e_blend_v_16bpc_avx2)),
    (AVX512ICL, Some(rav1e_blend_v_16bpc_avx512icl))
  ]
);

/// The largest overlap the kernels take: 128 x 32 above, 32 x 128 to the
/// left.
const MAX_TMP: usize = 128 * 32;

fn call<T: Pixel>(
  f: Option<BlendFn>, dst: &mut PlaneRegionMut<'_, T>,
  tmp: &PlaneRegion<'_, T>, w: usize, h: usize,
) -> bool {
  let Some(f) = f else { return false };
  if w * h > MAX_TMP {
    return false;
  }
  assert!(dst.rect().width >= w && dst.rect().height >= h);
  // The kernels load and store dst rows with aligned vector moves of up to
  // a row, or 64 bytes. Plane rows are 64-byte aligned and blocks sit at a
  // multiple of their width, so this holds for every OBMC call; anything
  // else takes the scalar path.
  let px = std::mem::size_of::<T>();
  let align = (w * px).min(64);
  let dst_ptr = dst.data_ptr_mut();
  if (dst_ptr as usize) % align != 0
    || (dst.plane_cfg.stride * px) % align != 0
  {
    return false;
  }
  // The kernels read the neighbour prediction with a stride of `w`, with
  // aligned loads.
  let mut packed = Aligned::<[MaybeUninit<T>; MAX_TMP]>::uninit_array();
  for (r, row) in packed.data.chunks_exact_mut(w).take(h).enumerate() {
    for (p, &v) in row.iter_mut().zip(&tmp[r][..w]) {
      p.write(v);
    }
  }
  // SAFETY: dst holds w x h samples at its stride, aligned as checked
  // above. The first w * h samples of packed are written; the kernels read
  // no further than the w x h block.
  unsafe {
    f(
      dst_ptr as *mut u8,
      T::to_asm_stride(dst.plane_cfg.stride),
      packed.data.as_ptr() as *const u8,
      w as i32,
      h as i32,
    );
  }
  true
}

/// dav1d: blend_h_8bpc_avx2. Returns false when no kernel applies.
pub fn blend_h<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, tmp: &PlaneRegion<'_, T>, w: usize,
  h: usize, cpu: CpuFeatureLevel,
) -> bool {
  // dav1d: blend_h takes widths 2 to 128 and heights 2 to 32.
  if !(w.is_power_of_two() && (2..=128).contains(&w))
    || !(h.is_power_of_two() && (2..=32).contains(&h))
  {
    return false;
  }
  let f = match T::type_enum() {
    PixelType::U8 => BLEND_H_FNS[cpu.as_index()],
    PixelType::U16 => BLEND_H_HBD_FNS[cpu.as_index()],
  };
  call(f, dst, tmp, w, h)
}

/// dav1d: blend_v_8bpc_avx2. Returns false when no kernel applies.
pub fn blend_v<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, tmp: &PlaneRegion<'_, T>, w: usize,
  h: usize, cpu: CpuFeatureLevel,
) -> bool {
  // dav1d: blend_v takes widths 2 to 32 and heights 2 to 128.
  if !(w.is_power_of_two() && (2..=32).contains(&w))
    || !(h.is_power_of_two() && (2..=128).contains(&h))
  {
    return false;
  }
  let f = match T::type_enum() {
    PixelType::U8 => BLEND_V_FNS[cpu.as_index()],
    PixelType::U16 => BLEND_V_HBD_FNS[cpu.as_index()],
  };
  call(f, dst, tmp, w, h)
}

#[cfg(test)]
mod test {
  use super::*;
  use crate::frame::{AsRegion, Plane};

  /// Every level this machine runs that has a kernel, lowest first.
  fn levels() -> Vec<CpuFeatureLevel> {
    let top = CpuFeatureLevel::default();
    CpuFeatureLevel::all()
      .iter()
      .copied()
      .filter(|&l| l != CpuFeatureLevel::RUST && l <= top)
      .filter(|l| BLEND_H_FNS[l.as_index()].is_some())
      .collect()
  }

  fn sizes(above: bool) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if above {
      for w in [2, 4, 8, 16, 32, 64, 128] {
        for h in [2, 4, 8, 16, 32] {
          out.push((w, h));
        }
      }
    } else {
      for w in [2, 4, 8, 16, 32] {
        for h in [2, 4, 8, 16, 32, 64, 128] {
          out.push((w, h));
        }
      }
    }
    out
  }

  /// Fills a plane: 0 random, 1 all zero, 2 all max, 3 alternating.
  fn fill(p: &mut Plane<u16>, kind: u32, max: u32, seed: &mut u32) {
    for (i, v) in p.data_origin_mut().iter_mut().enumerate() {
      *seed ^= *seed << 13;
      *seed ^= *seed >> 17;
      *seed ^= *seed << 5;
      *v = match kind {
        0 => *seed % (max + 1),
        1 => 0,
        2 => max,
        _ => (i as u32 & 1) * max,
      } as u16;
    }
  }

  fn narrow(p: &Plane<u16>) -> Plane<u8> {
    let mut q = Plane::<u8>::new(p.cfg.width, p.cfg.height, 0, 0, 0, 0);
    for (d, &s) in q.data_origin_mut().iter_mut().zip(p.data_origin()) {
      *d = s as u8;
    }
    q
  }

  fn run<T: Pixel>(
    above: bool, want: &mut Plane<T>, got: &mut Plane<T>, tmp: &Plane<T>,
    w: usize, h: usize, cpu: CpuFeatureLevel,
  ) {
    let rust = CpuFeatureLevel::RUST;
    let t = tmp.as_region();
    if above {
      crate::obmc::blend_h(&mut want.as_region_mut(), &t, w, h, rust);
      assert!(blend_h(&mut got.as_region_mut(), &t, w, h, cpu));
    } else {
      crate::obmc::blend_v(&mut want.as_region_mut(), &t, w, h, rust);
      assert!(blend_v(&mut got.as_region_mut(), &t, w, h, cpu));
    }
  }

  // Each kernel matches the scalar blend for every size it takes, both
  // pixel widths, random and extreme samples. dst is wider and taller than
  // the block, so a write outside it shows up as a mismatch.
  #[test]
  fn blend_kernels_match_scalar() {
    let mut seed = 0x2545_f491u32;
    let mut runs = 0;
    for cpu in levels() {
      for above in [true, false] {
        for (w, h) in sizes(above) {
          for depth in [8u32, 10, 12] {
            let max = (1u32 << depth) - 1;
            for kind in 0..4 {
              let mut tmp = Plane::<u16>::new(w, h, 0, 0, 0, 0);
              fill(&mut tmp, (kind + 1) % 4, max, &mut seed);
              let mut want = Plane::<u16>::new(w + 64, h + 4, 0, 0, 0, 0);
              fill(&mut want, kind, max, &mut seed);
              let label = format!("{cpu:?} above={above} {w}x{h} {depth}-bit");
              if depth == 8 {
                let t8 = narrow(&tmp);
                let mut w8 = narrow(&want);
                let mut g8 = narrow(&want);
                run(above, &mut w8, &mut g8, &t8, w, h, cpu);
                assert_eq!(w8.data_origin(), g8.data_origin(), "{label}");
              } else {
                let mut got = want.clone();
                run(above, &mut want, &mut got, &tmp, w, h, cpu);
                assert_eq!(want.data_origin(), got.data_origin(), "{label}");
              }
              runs += 1;
            }
          }
        }
      }
    }
    eprintln!("{runs} blend comparisons over {:?}", levels());
  }

  // A block whose rows are not aligned for the kernels takes the scalar
  // path instead of faulting.
  #[test]
  fn blend_misaligned_dst_falls_back() {
    let Some(&cpu) = levels().last() else { return };
    let tmp = Plane::<u8>::new(32, 32, 0, 0, 0, 0);
    let mut dst = Plane::<u8>::new(96, 32, 0, 0, 0, 0);
    let mut region = dst.as_region_mut();
    let mut sub = region.subregion_mut(crate::tiling::Area::Rect {
      x: 8,
      y: 0,
      width: 32,
      height: 32,
    });
    assert!(!blend_h(&mut sub, &tmp.as_region(), 32, 32, cpu));
    assert!(blend_h(&mut region, &tmp.as_region(), 32, 32, cpu));
  }

  #[cfg(any(windows, target_os = "linux"))]
  #[test]
  fn obmc_blend_win64_abi() {
    use crate::asm::x86::abi::{check, levels};
    let mut dst = Aligned::new([0u16; 128 * 128]);
    let tmp = Aligned::new([0u16; MAX_TMP]);
    let (d, t) = (dst.data.as_mut_ptr() as usize, tmp.data.as_ptr() as usize);
    for cpu in levels() {
      let l = cpu.as_index();
      for (above, (w, h)) in sizes(true)
        .into_iter()
        .map(|s| (true, s))
        .chain(sizes(false).into_iter().map(|s| (false, s)))
      {
        let fns = if above {
          [BLEND_H_FNS[l], BLEND_H_HBD_FNS[l]]
        } else {
          [BLEND_V_FNS[l], BLEND_V_HBD_FNS[l]]
        };
        for (f, bits) in fns.into_iter().zip([8, 16]) {
          let Some(f) = f else { continue };
          // SAFETY: dst holds 128 x 128 samples of either width at a
          // stride of 256 bytes, and tmp holds the largest overlap.
          unsafe {
            check(
              f as *const (),
              [d, 256, t, w, h, 0, 0, 0, 0, 0],
              &format!("{cpu:?} blend above={above} {w}x{h} {bits}bpc"),
            );
          }
        }
      }
    }
  }
}
