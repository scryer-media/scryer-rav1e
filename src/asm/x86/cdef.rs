// Copyright (c) 2019-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::cdef::*;
use crate::cpu_features::CpuFeatureLevel;
use crate::frame::*;
use crate::tiling::PlaneRegionMut;
use crate::util::*;
use std::slice;

type CdefFilterFn = unsafe extern fn(
  dst: *mut u8,
  dst_stride: isize,
  tmp: *const u16,
  tmp_stride: isize,
  pri_strength: i32,
  sec_strength: i32,
  dir: i32,
  damping: i32,
);

// dav1d: decl_cdef_fn
type CdefFilterHBDFn = unsafe extern fn(
  dst: *mut u16,
  stride: isize,
  left: *const [u16; 2],
  top: *const u16,
  bottom: *const u16,
  pri_strength: i32,
  sec_strength: i32,
  dir: i32,
  damping: i32,
  edges: i32,
  bitdepth_max: i32,
);

/// Stride, in samples, of the buffer a high-bit-depth block is filtered in.
/// The widest kernel reads 16 samples from the block's left edge and two
/// samples to its left.
const HBD_STAGE_STRIDE: usize = 32;
/// Column of the block's left edge in that buffer, 16-byte aligned.
const HBD_STAGE_X: usize = 8;
/// Two rows above the block, eight rows of block, two rows below it.
const HBD_STAGE_SIZE: usize = (2 + 8 + 2) * HBD_STAGE_STRIDE;

/// Filters one 4x4, 4x8 or 8x8 block of 16-bit samples with the dav1d
/// kernel. The kernel filters `dst` in place and reads the two columns to
/// the right of the block from `dst` and the rows above and below from `top`
/// and `bottom` at the same stride, so the block, the rows around it and the
/// right columns are staged in one buffer first. The kernel applies `edges`
/// itself; only samples the edges allow are copied in.
// dav1d: cdef_filter_block_c, cdef_brow
unsafe fn cdef_filter_block_hbd<T: Pixel>(
  func: CdefFilterHBDFn, dst: &mut PlaneRegionMut<'_, T>, src: *const T,
  src_stride: isize, pri_strength: i32, sec_strength: i32, dir: usize,
  damping: i32, bit_depth: usize, xdec: usize, ydec: usize, edges: u8,
) {
  let w = 8 >> xdec;
  let h = 8 >> ydec;
  // dav1d: cdef_brow skips the filter when both strengths are zero, which
  // leaves the block as it was.
  if pri_strength == 0 && sec_strength == 0 {
    for y in 0..h {
      let row = slice::from_raw_parts(src.offset(y as isize * src_stride), w);
      dst[y][..w].copy_from_slice(row);
    }
    return;
  }

  let mut stage: Aligned<[u16; HBD_STAGE_SIZE]> =
    Aligned::new([0; HBD_STAGE_SIZE]);
  let block_at = 2 * HBD_STAGE_STRIDE + HBD_STAGE_X;
  rust::pad_into_tmp16(
    stage.data.as_mut_ptr().add(HBD_STAGE_X - 2),
    HBD_STAGE_STRIDE as isize,
    src,
    src_stride,
    w,
    h,
    edges,
  );

  let mut left: Aligned<[[u16; 2]; 8]> = Aligned::new([[0; 2]; 8]);
  if edges & CDEF_HAVE_LEFT != 0 {
    for (y, pair) in left.data[..h].iter_mut().enumerate() {
      let row = src.offset(y as isize * src_stride - 2);
      *pair = [u16::cast_from(*row), u16::cast_from(*row.add(1))];
    }
  }

  let base = stage.data.as_mut_ptr();
  (func)(
    base.add(block_at),
    (HBD_STAGE_STRIDE * std::mem::size_of::<u16>()) as isize,
    left.data.as_ptr(),
    base.add(HBD_STAGE_X),
    base.add(block_at + h * HBD_STAGE_STRIDE),
    pri_strength,
    sec_strength,
    dir as i32,
    damping,
    edges.into(),
    (1 << bit_depth) - 1,
  );

  for y in 0..h {
    let at = block_at + y * HBD_STAGE_STRIDE;
    for (d, &s) in dst[y][..w].iter_mut().zip(&stage.data[at..at + w]) {
      *d = T::cast_from(s);
    }
  }
}

#[inline(always)]
const fn decimate_index(xdec: usize, ydec: usize) -> usize {
  ((ydec << 1) | xdec) & 3
}

pub(crate) unsafe fn cdef_filter_block<T: Pixel>(
  dst: &mut PlaneRegionMut<'_, T>, src: *const T, src_stride: isize,
  pri_strength: i32, sec_strength: i32, dir: usize, damping: i32,
  bit_depth: usize, xdec: usize, ydec: usize, edges: u8, cpu: CpuFeatureLevel,
) {
  let call_rust = |dst: &mut PlaneRegionMut<T>| {
    rust::cdef_filter_block(
      dst,
      src,
      src_stride,
      pri_strength,
      sec_strength,
      dir,
      damping,
      bit_depth,
      xdec,
      ydec,
      edges,
      cpu,
    );
  };

  #[cfg(feature = "check_asm")]
  let ref_dst = {
    let mut copy = dst.scratch_copy();
    call_rust(&mut copy.as_region_mut());
    copy
  };
  match T::type_enum() {
    PixelType::U8 => {
      match CDEF_FILTER_FNS[cpu.as_index()][decimate_index(xdec, ydec)] {
        Some(func) => {
          // current cdef_filter_block asm does 16->8 for historical
          // reasons.  Copy into tmp space for now (also handling
          // padding) until asm is updated
          const TMPSTRIDE: isize =
            std::mem::align_of::<Aligned<u16>>() as isize;
          /* 256 or 512-bit alignment, greater than 2 * (8>>xdec) + 2 */
          const TMPSIZE: usize =
            ((2 + 8 + 2) * TMPSTRIDE + TMPSTRIDE) as usize;
          let mut tmp: Aligned<[u16; TMPSIZE]> =
            Aligned::new([CDEF_VERY_LARGE; TMPSIZE]);
          rust::pad_into_tmp16(
            tmp.data.as_mut_ptr().offset(TMPSTRIDE - 2), // points to
            // *padding* upper left; the -2 is to make sure the
            // block area is SIMD-aligned, not the padding
            TMPSTRIDE,
            src, // points to *block* upper left
            src_stride,
            8 >> xdec,
            8 >> ydec,
            edges,
          );
          (func)(
            dst.data_ptr_mut() as *mut _,
            T::to_asm_stride(dst.plane_cfg.stride),
            tmp.data.as_ptr().offset(3 * TMPSTRIDE),
            TMPSTRIDE,
            pri_strength,
            sec_strength,
            dir as i32,
            damping,
          );
        }
        None => call_rust(dst),
      }
    }
    PixelType::U16 => {
      match CDEF_FILTER_HBD_FNS[cpu.as_index()][decimate_index(xdec, ydec)] {
        Some(func) => cdef_filter_block_hbd(
          func,
          dst,
          src,
          src_stride,
          pri_strength,
          sec_strength,
          dir,
          damping,
          bit_depth,
          xdec,
          ydec,
          edges,
        ),
        None => call_rust(dst),
      }
    }
  }
  #[cfg(feature = "check_asm")]
  {
    for (dst_row, ref_row) in
      dst.rows_iter().zip(ref_dst.as_region().rows_iter())
    {
      for (dst, reference) in dst_row.iter().zip(ref_row) {
        assert_eq!(*dst, *reference);
      }
    }
  }
}

extern {
  fn rav1e_cdef_filter_4x4_avx2(
    dst: *mut u8, dst_stride: isize, tmp: *const u16, tmp_stride: isize,
    pri_strength: i32, sec_strength: i32, dir: i32, damping: i32,
  );

  fn rav1e_cdef_filter_4x8_avx2(
    dst: *mut u8, dst_stride: isize, tmp: *const u16, tmp_stride: isize,
    pri_strength: i32, sec_strength: i32, dir: i32, damping: i32,
  );

  fn rav1e_cdef_filter_8x8_avx2(
    dst: *mut u8, dst_stride: isize, tmp: *const u16, tmp_stride: isize,
    pri_strength: i32, sec_strength: i32, dir: i32, damping: i32,
  );
}

static CDEF_FILTER_FNS_AVX2: [Option<CdefFilterFn>; 4] = {
  let mut out: [Option<CdefFilterFn>; 4] = [None; 4];
  out[decimate_index(1, 1)] = Some(rav1e_cdef_filter_4x4_avx2);
  out[decimate_index(1, 0)] = Some(rav1e_cdef_filter_4x8_avx2);
  out[decimate_index(0, 0)] = Some(rav1e_cdef_filter_8x8_avx2);
  out
};

cpu_function_lookup_table!(
  CDEF_FILTER_FNS: [[Option<CdefFilterFn>; 4]],
  default: [None; 4],
  [AVX2]
);

extern {
  fn rav1e_cdef_filter_4x4_16bpc_ssse3(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
  fn rav1e_cdef_filter_4x8_16bpc_ssse3(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
  fn rav1e_cdef_filter_8x8_16bpc_ssse3(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
  fn rav1e_cdef_filter_4x4_16bpc_avx2(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
  fn rav1e_cdef_filter_4x8_16bpc_avx2(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
  fn rav1e_cdef_filter_8x8_16bpc_avx2(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
  fn rav1e_cdef_filter_4x4_16bpc_avx512icl(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
  fn rav1e_cdef_filter_4x8_16bpc_avx512icl(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
  fn rav1e_cdef_filter_8x8_16bpc_avx512icl(
    dst: *mut u16, stride: isize, left: *const [u16; 2], top: *const u16,
    bottom: *const u16, pri_strength: i32, sec_strength: i32, dir: i32,
    damping: i32, edges: i32, bitdepth_max: i32,
  );
}

// dav1d: cdef_dsp_init_x86 (16 bpc: SSSE3 also serves SSE4.1)
static CDEF_FILTER_HBD_FNS_SSSE3: [Option<CdefFilterHBDFn>; 4] = {
  let mut out: [Option<CdefFilterHBDFn>; 4] = [None; 4];
  out[decimate_index(1, 1)] = Some(rav1e_cdef_filter_4x4_16bpc_ssse3);
  out[decimate_index(1, 0)] = Some(rav1e_cdef_filter_4x8_16bpc_ssse3);
  out[decimate_index(0, 0)] = Some(rav1e_cdef_filter_8x8_16bpc_ssse3);
  out
};

static CDEF_FILTER_HBD_FNS_AVX2: [Option<CdefFilterHBDFn>; 4] = {
  let mut out: [Option<CdefFilterHBDFn>; 4] = [None; 4];
  out[decimate_index(1, 1)] = Some(rav1e_cdef_filter_4x4_16bpc_avx2);
  out[decimate_index(1, 0)] = Some(rav1e_cdef_filter_4x8_16bpc_avx2);
  out[decimate_index(0, 0)] = Some(rav1e_cdef_filter_8x8_16bpc_avx2);
  out
};

static CDEF_FILTER_HBD_FNS_AVX512ICL: [Option<CdefFilterHBDFn>; 4] = {
  let mut out: [Option<CdefFilterHBDFn>; 4] = [None; 4];
  out[decimate_index(1, 1)] = Some(rav1e_cdef_filter_4x4_16bpc_avx512icl);
  out[decimate_index(1, 0)] = Some(rav1e_cdef_filter_4x8_16bpc_avx512icl);
  out[decimate_index(0, 0)] = Some(rav1e_cdef_filter_8x8_16bpc_avx512icl);
  out
};

cpu_function_lookup_table!(
  CDEF_FILTER_HBD_FNS: [[Option<CdefFilterHBDFn>; 4]],
  default: [None; 4],
  [SSSE3, AVX2, AVX512ICL]
);

type CdefDirLBDFn =
  unsafe extern fn(tmp: *const u8, tmp_stride: isize, var: *mut u32) -> i32;
type CdefDirHBDFn = unsafe extern fn(
  tmp: *const u16,
  tmp_stride: isize,
  var: *mut u32,
  bitdepth_max: i32,
) -> i32;

#[inline(always)]
#[allow(clippy::let_and_return)]
pub(crate) fn cdef_find_dir<T: Pixel>(
  img: &PlaneSlice<'_, T>, var: &mut u32, coeff_shift: usize,
  cpu: CpuFeatureLevel,
) -> i32 {
  let call_rust =
    |var: &mut u32| rust::cdef_find_dir::<T>(img, var, coeff_shift, cpu);

  #[cfg(feature = "check_asm")]
  let (ref_dir, ref_var) = {
    let mut var: u32 = 0;
    let dir = call_rust(&mut var);
    (dir, var)
  };

  let dir = match T::type_enum() {
    PixelType::U8 => {
      if let Some(func) = CDEF_DIR_LBD_FNS[cpu.as_index()] {
        // SAFETY: Calls Assembly code.
        unsafe {
          (func)(
            img.as_ptr() as *const _,
            T::to_asm_stride(img.plane.cfg.stride),
            var as *mut u32,
          )
        }
      } else {
        call_rust(var)
      }
    }
    PixelType::U16 if coeff_shift > 0 => {
      if let Some(func) = CDEF_DIR_HBD_FNS[cpu.as_index()] {
        // SAFETY: Calls Assembly code.
        unsafe {
          (func)(
            img.as_ptr() as *const _,
            T::to_asm_stride(img.plane.cfg.stride),
            var as *mut u32,
            (1 << (coeff_shift + 8)) - 1,
          )
        }
      } else {
        call_rust(var)
      }
    }
    _ => call_rust(var),
  };

  #[cfg(feature = "check_asm")]
  {
    assert_eq!(dir, ref_dir);
    assert_eq!(*var, ref_var);
  }

  dir
}

extern {
  fn rav1e_cdef_dir_8bpc_ssse3(
    tmp: *const u8, tmp_stride: isize, var: *mut u32,
  ) -> i32;

  fn rav1e_cdef_dir_8bpc_sse4(
    tmp: *const u8, tmp_stride: isize, var: *mut u32,
  ) -> i32;

  fn rav1e_cdef_dir_8bpc_avx2(
    tmp: *const u8, tmp_stride: isize, var: *mut u32,
  ) -> i32;

  fn rav1e_cdef_dir_8bpc_avx512icl(
    tmp: *const u8, tmp_stride: isize, var: *mut u32,
  ) -> i32;

  fn rav1e_cdef_dir_16bpc_ssse3(
    tmp: *const u16, tmp_stride: isize, var: *mut u32, bitdepth_max: i32,
  ) -> i32;

  fn rav1e_cdef_dir_16bpc_sse4(
    tmp: *const u16, tmp_stride: isize, var: *mut u32, bitdepth_max: i32,
  ) -> i32;

  fn rav1e_cdef_dir_16bpc_avx2(
    tmp: *const u16, tmp_stride: isize, var: *mut u32, bitdepth_max: i32,
  ) -> i32;

  fn rav1e_cdef_dir_16bpc_avx512icl(
    tmp: *const u16, tmp_stride: isize, var: *mut u32, bitdepth_max: i32,
  ) -> i32;
}

cpu_function_lookup_table!(
  CDEF_DIR_LBD_FNS: [Option<CdefDirLBDFn>],
  default: None,
  [
    (SSSE3, Some(rav1e_cdef_dir_8bpc_ssse3)),
    (SSE4_1, Some(rav1e_cdef_dir_8bpc_sse4)),
    (AVX2, Some(rav1e_cdef_dir_8bpc_avx2)),
    (AVX512ICL, Some(rav1e_cdef_dir_8bpc_avx512icl))
  ]
);

cpu_function_lookup_table!(
  CDEF_DIR_HBD_FNS: [Option<CdefDirHBDFn>],
  default: None,
  [
    (SSSE3, Some(rav1e_cdef_dir_16bpc_ssse3)),
    (SSE4_1, Some(rav1e_cdef_dir_16bpc_sse4)),
    (AVX2, Some(rav1e_cdef_dir_16bpc_avx2)),
    (AVX512ICL, Some(rav1e_cdef_dir_16bpc_avx512icl))
  ]
);

#[cfg(test)]
mod test {
  pub const CDEF_HAVE_NONE: u8 = 0;
  use super::*;
  use interpolate_name::interpolate_test;
  use rand::random;
  use std::str::FromStr;

  macro_rules! test_cdef_filter_block {
    ($(($XDEC:expr, $YDEC:expr)),*, $OPT:ident, $OPTLIT:literal) => {
      $(
        paste::item! {
          #[interpolate_test(dir_0, 0)]
          #[interpolate_test(dir_1, 1)]
          #[interpolate_test(dir_2, 2)]
          #[interpolate_test(dir_3, 3)]
          #[interpolate_test(dir_4, 4)]
          #[interpolate_test(dir_5, 5)]
          #[interpolate_test(dir_6, 6)]
          #[interpolate_test(dir_7, 7)]
          fn [<cdef_filter_block_dec_ $XDEC _ $YDEC _ $OPT>](dir: usize) {
            if CpuFeatureLevel::default() < CpuFeatureLevel::from_str($OPTLIT).unwrap() {
              eprintln!("Ignoring {} test, not supported on this machine!", $OPTLIT);
              return;
            }

            let width = 8 >> $XDEC;
            let height = 8 >> $YDEC;
            let area = width * height;
            // dynamic allocation: test
            let mut src = vec![0u8; area];
            // dynamic allocation: test
            let mut dst = Plane::from_slice(&vec![0u8; area], width);
            for (s, d) in src.iter_mut().zip(dst.data.iter_mut()) {
              *s = random::<u8>();
              *d = random::<u8>();
            }
            let mut rust_dst = dst.clone();

            let src_stride = width as isize;
            let pri_strength = 1;
            let sec_strength = 0;
            let damping = 2;
            let bit_depth = 8;

            // SAFETY: Calling functions with raw pointers--we created the
            // planes above and only read from the start.
            unsafe {
              cdef_filter_block(&mut dst.as_region_mut(), src.as_ptr(), src_stride, pri_strength, sec_strength, dir, damping, bit_depth, $XDEC, $YDEC, CDEF_HAVE_NONE, CpuFeatureLevel::from_str($OPTLIT).unwrap());
              cdef_filter_block(&mut rust_dst.as_region_mut(), src.as_ptr(), src_stride, pri_strength, sec_strength, dir, damping, bit_depth, $XDEC, $YDEC, CDEF_HAVE_NONE, CpuFeatureLevel::RUST);
              assert_eq!(rust_dst.data_origin(), dst.data_origin());
            }
          }
        }
      )*
    }
  }

  macro_rules! test_cdef_filter_block_hbd {
    ($(($XDEC:expr, $YDEC:expr)),*, $OPT:ident, $OPTLIT:literal) => {
      $(
        paste::item! {
          #[interpolate_test(dir_0, 0)]
          #[interpolate_test(dir_1, 1)]
          #[interpolate_test(dir_2, 2)]
          #[interpolate_test(dir_3, 3)]
          #[interpolate_test(dir_4, 4)]
          #[interpolate_test(dir_5, 5)]
          #[interpolate_test(dir_6, 6)]
          #[interpolate_test(dir_7, 7)]
          fn [<cdef_filter_block_hbd_dec_ $XDEC _ $YDEC _ $OPT>](dir: usize) {
            if !is_x86_feature_detected!($OPTLIT) {
              eprintln!("Ignoring {} test, not supported on this machine!", $OPTLIT);
              return;
            }

            let width = 8 >> $XDEC;
            let height = 8 >> $YDEC;
            let area = width * height;
            // dynamic allocation: test
            let mut src = vec![0u16; area];
            // dynamic allocation: test
            let mut dst = Plane::from_slice(&vec![0u16; area], width);
            for (s, d) in src.iter_mut().zip(dst.data.iter_mut()) {
              *s = (random::<u8>() as u16) << 2;
              *d = (random::<u8>() as u16) << 2;
            }
            let mut rust_dst = dst.clone();

            let src_stride = width as isize;
            let pri_strength = 1;
            let sec_strength = 0;
            let damping = 2;
            let bit_depth = 10;

            // SAFETY: Calling functions with raw pointers--we created the
            // planes above and only read from the start.
            unsafe {
              cdef_filter_block(&mut dst.as_region_mut(), src.as_ptr(), src_stride, pri_strength, sec_strength, dir, damping, bit_depth, $XDEC, $YDEC, CDEF_HAVE_NONE, CpuFeatureLevel::from_str($OPTLIT).unwrap());
              cdef_filter_block(&mut rust_dst.as_region_mut(), src.as_ptr(), src_stride, pri_strength, sec_strength, dir, damping, bit_depth, $XDEC, $YDEC, CDEF_HAVE_NONE, CpuFeatureLevel::RUST);
              assert_eq!(rust_dst.data_origin(), dst.data_origin());
            }
          }
        }
      )*
    }
  }

  macro_rules! test_cdef_dir {
    ($OPT:ident, $OPTLIT:literal) => {
      paste::item! {
        #[test]
        fn [<cdef_dir_ $OPT>]() {
          use crate::context::{TileSuperBlockOffset, SuperBlockOffset};

          if !is_x86_feature_detected!($OPTLIT) {
            eprintln!("Ignoring {} test, not supported on this machine!", $OPTLIT);
            return;
          }

          let width = 8;
          let height = 8;
          let area = width * height;
          // dynamic allocation: test
          let mut src = vec![0u8; area];
          for s in src.iter_mut() {
            *s = random::<u8>();
          }
          let src = Plane::from_slice(&src, width);
          let bit_depth = 8;
          let coeff_shift = bit_depth - 8;
          let sbo = TileSuperBlockOffset(SuperBlockOffset{ x:0, y:0 });

          let mut var_asm: u32 = 0;
          let mut var_rust: u32 = 0;
          let in_po = sbo.plane_offset(&src.cfg);
          let dir_asm = cdef_find_dir::<u8>(
            &src.slice(in_po),
            &mut var_asm,
            coeff_shift,
            CpuFeatureLevel::from_str($OPTLIT).unwrap(),
          );
          let dir_rust = cdef_find_dir::<u8>(
            &src.slice(in_po),
            &mut var_rust,
            coeff_shift,
            CpuFeatureLevel::RUST,
          );
          assert_eq!(var_asm, var_rust);
          assert_eq!(dir_asm, dir_rust);
        }
      }
    }
  }

  macro_rules! test_cdef_dir_hbd {
    ($OPT:ident, $OPTLIT:literal) => {
      paste::item! {
        #[test]
        fn [<cdef_dir_ $OPT _hbd>]() {
          use crate::context::{TileSuperBlockOffset, SuperBlockOffset};

          if !is_x86_feature_detected!($OPTLIT) {
            eprintln!("Ignoring {} test, not supported on this machine!", $OPTLIT);
            return;
          }

          let width = 8;
          let height = 8;
          let area = width * height;
          // dynamic allocation: test
          let mut src = vec![0u16; area];
          for s in src.iter_mut() {
            *s = (random::<u8>() as u16) << 2;
          }
          let src = Plane::from_slice(&src, width);
          let bit_depth = 10;
          let coeff_shift = bit_depth - 8;
          let sbo = TileSuperBlockOffset(SuperBlockOffset{ x:0, y:0 });

          let mut var_asm: u32 = 0;
          let mut var_rust: u32 = 0;
          let in_po = sbo.plane_offset(&src.cfg);
          let dir_asm = cdef_find_dir::<u16>(
            &src.slice(in_po),
            &mut var_asm,
            coeff_shift,
            CpuFeatureLevel::from_str($OPTLIT).unwrap(),
          );
          let dir_rust = cdef_find_dir::<u16>(
            &src.slice(in_po),
            &mut var_rust,
            coeff_shift,
            CpuFeatureLevel::RUST,
          );
          assert_eq!(var_asm, var_rust);
          assert_eq!(dir_asm, dir_rust);
        }
      }
    }
  }

  test_cdef_filter_block!((1, 1), (1, 0), (0, 0), avx2, "avx2");
  test_cdef_filter_block_hbd!((1, 1), (1, 0), (0, 0), avx2, "avx2");
  test_cdef_dir!(ssse3, "ssse3");
  test_cdef_dir!(avx2, "avx2");
  test_cdef_dir_hbd!(ssse3, "ssse3");
  test_cdef_dir_hbd!(sse4, "sse4.1");
  test_cdef_dir_hbd!(avx2, "avx2");

  /// Every tier this machine runs, against Rust, over many blocks at each
  /// bit depth, including blocks of only the extreme values.
  fn cdef_dir_all_tiers<T: Pixel>(bit_depth: usize) {
    let max = (1u32 << bit_depth) - 1;
    let mut state = 0x2545_f491_u32;
    for block in 0..2000 {
      let data: Vec<T> = (0..64)
        .map(|_| {
          state ^= state << 13;
          state ^= state >> 17;
          state ^= state << 5;
          let v = if block % 4 == 3 {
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
      let src = Plane::from_slice(&data, 8);
      let slice = src.slice(PlaneOffset { x: 0, y: 0 });
      let mut want_var = 0;
      let want = cdef_find_dir::<T>(
        &slice,
        &mut want_var,
        bit_depth - 8,
        CpuFeatureLevel::RUST,
      );
      for &cpu in
        &CpuFeatureLevel::all()[1..=CpuFeatureLevel::default().as_index()]
      {
        let mut var = 0;
        let dir = cdef_find_dir::<T>(&slice, &mut var, bit_depth - 8, cpu);
        assert_eq!(
          (dir, var),
          (want, want_var),
          "{cpu:?} {bit_depth}-bit block {block}"
        );
      }
    }
  }

  #[test]
  fn cdef_dir_all_tiers_8bit() {
    cdef_dir_all_tiers::<u8>(8);
  }

  #[test]
  fn cdef_dir_all_tiers_10bit() {
    cdef_dir_all_tiers::<u16>(10);
  }

  #[test]
  fn cdef_dir_all_tiers_12bit() {
    cdef_dir_all_tiers::<u16>(12);
  }

  /// Every tier this machine runs, against Rust, for each block size, each
  /// of the 16 edge combinations, every direction, every primary strength
  /// the encoder can pass after variance adjustment, every secondary
  /// strength and every damping value of luma and chroma.
  fn cdef_filter_hbd_all_tiers(bit_depth: usize) {
    const STRIDE: usize = 32;
    const ROWS: usize = 16;
    // Block upper left, with room for two samples on each side.
    const AT: usize = 4 * STRIDE + 8;
    let cs = bit_depth - 8;
    let max = (1u32 << bit_depth) - 1;
    let tiers: Vec<_> = CpuFeatureLevel::all()
      [1..=CpuFeatureLevel::default().as_index()]
      .iter()
      .copied()
      .filter(|cpu| CDEF_FILTER_HBD_FNS[cpu.as_index()][0].is_some())
      .collect();
    assert!(!tiers.is_empty(), "no 16-bit CDEF kernel on this machine");
    let mut state = 0x9e37_79b9_u32;
    let mut next = move || {
      state ^= state << 13;
      state ^= state >> 17;
      state ^= state << 5;
      state
    };
    for (xdec, ydec) in [(0, 0), (1, 0), (1, 1)] {
      let (w, h) = (8 >> xdec, 8 >> ydec);
      for edges in 0..16u8 {
        for dir in 0..8 {
          for pri in 0..=(15 << cs) {
            for sec in [0, 1, 2, 4].map(|s| s << cs) {
              for damping in (2 + cs as i32)..=(6 + cs as i32) {
                let extremes = next() % 8 == 0;
                let src: Vec<u16> = (0..STRIDE * ROWS)
                  .map(|_| {
                    let v = next();
                    (if extremes {
                      if v & 1 == 0 {
                        0
                      } else {
                        max
                      }
                    } else {
                      v & max
                    }) as u16
                  })
                  .collect();
                let fill: Vec<u16> = (0..w * h).map(|_| 0xa5a5).collect();
                let mut want = Plane::from_slice(&fill, w);
                // SAFETY: src holds two samples on every side of the block.
                unsafe {
                  cdef_filter_block(
                    &mut want.as_region_mut(),
                    src[AT..].as_ptr(),
                    STRIDE as isize,
                    pri,
                    sec,
                    dir,
                    damping,
                    bit_depth,
                    xdec,
                    ydec,
                    edges,
                    CpuFeatureLevel::RUST,
                  );
                }
                for &cpu in &tiers {
                  let mut got = Plane::from_slice(&fill, w);
                  // SAFETY: As above.
                  unsafe {
                    cdef_filter_block(
                      &mut got.as_region_mut(),
                      src[AT..].as_ptr(),
                      STRIDE as isize,
                      pri,
                      sec,
                      dir,
                      damping,
                      bit_depth,
                      xdec,
                      ydec,
                      edges,
                      cpu,
                    );
                  }
                  assert_eq!(
                    got.data_origin(),
                    want.data_origin(),
                    "{cpu:?} {bit_depth}-bit {w}x{h} edges {edges:#06b} \
                     dir {dir} pri {pri} sec {sec} damping {damping}"
                  );
                }
              }
            }
          }
        }
      }
    }
  }

  #[test]
  fn cdef_filter_hbd_all_tiers_10bit() {
    cdef_filter_hbd_all_tiers(10);
  }

  #[test]
  fn cdef_filter_hbd_all_tiers_12bit() {
    cdef_filter_hbd_all_tiers(12);
  }
}

#[cfg(all(test, any(windows, target_os = "linux")))]
mod x86_abi {
  use super::*;
  use crate::asm::x86::abi::{check, levels};

  #[test]
  fn cdef_filter_and_direction_x86_abi() {
    const TMP_STRIDE: usize = 64;
    let tmp = Aligned::new([0x80u16; TMP_STRIDE * 16]);
    let mut dst = Aligned::new([0u8; 64 * 8]);
    let mut stage = Aligned::new([0x15au16; HBD_STAGE_SIZE]);
    let left = Aligned::new([[0x15au16; 2]; 8]);
    let block = Aligned::new([0x5au8; 64 * 8]);
    let block16 = Aligned::new([0x15au16; 64 * 8]);
    let mut var = 0u32;
    let tmp_ptr = tmp.data[3 * TMP_STRIDE..].as_ptr() as usize;
    let base = stage.data.as_mut_ptr();
    for level in levels() {
      let l = level.as_index();
      for (i, f) in CDEF_FILTER_FNS[l].iter().enumerate() {
        if let Some(f) = f {
          // SAFETY: The filter reads an 8x8 block with a two-sample border
          // from tmp and writes at most 8x8 samples to dst.
          unsafe {
            check(
              *f as *const (),
              [
                dst.data.as_mut_ptr() as usize,
                64,
                tmp_ptr,
                TMP_STRIDE,
                4,
                2,
                3,
                4,
              ],
              &format!("CDEF filter {level:?} entry {i}"),
            );
          }
        }
      }
      for (i, f) in CDEF_FILTER_HBD_FNS[l].iter().enumerate() {
        let Some(f) = f else { continue };
        let h = 8 >> (i >> 1);
        // Each of the kernel's primary, secondary and combined paths, with
        // and without edges, at both bit depths.
        for (edges, (pri, sec), bitdepth_max) in [0usize, 15]
          .into_iter()
          .flat_map(|e| [(4, 0), (0, 2), (4, 2)].map(|s| (e, s)))
          .flat_map(|(e, s)| [1023, 4095].map(|m| (e, s, m)))
        {
          let shift = if bitdepth_max == 4095 { 2 } else { 0 };
          // SAFETY: The filter reads and writes the staged block in place,
          // reads two rows above and below it at the same stride and two
          // samples per row from left, as in cdef_filter_block_hbd.
          unsafe {
            check(
              *f as *const (),
              [
                base.add(2 * HBD_STAGE_STRIDE + HBD_STAGE_X) as usize,
                HBD_STAGE_STRIDE * 2,
                left.data.as_ptr() as usize,
                base.add(HBD_STAGE_X) as usize,
                base.add((2 + h) * HBD_STAGE_STRIDE + HBD_STAGE_X) as usize,
                pri << shift,
                sec << shift,
                3,
                4 + shift,
                edges,
                bitdepth_max,
              ],
              &format!(
                "CDEF filter HBD {level:?} entry {i} edges {edges} \
                 pri {pri} sec {sec} max {bitdepth_max}"
              ),
            );
          }
        }
      }
      // SAFETY: The direction search reads one 8x8 block and writes var.
      unsafe {
        if let Some(f) = CDEF_DIR_LBD_FNS[l] {
          check(
            f as *const (),
            [block.data.as_ptr() as usize, 64, &mut var as *mut u32 as usize],
            &format!("CDEF direction {level:?}"),
          );
        }
        if let Some(f) = CDEF_DIR_HBD_FNS[l] {
          check(
            f as *const (),
            [
              block16.data.as_ptr() as usize,
              128,
              &mut var as *mut u32 as usize,
              1023,
            ],
            &format!("CDEF direction HBD {level:?}"),
          );
        }
      }
    }
  }
}
