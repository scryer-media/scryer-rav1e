// SPDX-License-Identifier: BSD-2-Clause

use super::{
  SAD_FNS_NEON, SAD_HBD_FNS_NEON, SATD_FNS_NEON, SATD_HBD_FNS_NEON,
};

extern {
  fn rav1e_test_kernel_abi(
    kernel: *const (), args: *const usize, expected: *const u64,
    observed: *mut u64,
  );
}

core::arch::global_asm!(include_str!("abi.S"), trampoline = sym rav1e_test_kernel_abi);

#[derive(Copy, Clone, Debug)]
pub(super) enum Kernel {
  Sad,
  Satd,
  WeightedSse,
  Cdef,
}

/// The caller supplies up to eight register arguments and one stack argument
/// matching the kernel's AArch64 C signature and keeps all argument buffers
/// live across the call.
pub(in crate::asm::aarch64) unsafe fn check<const N: usize>(
  kernel: *const (), args: [usize; N], label: &str,
) {
  assert!(N <= 9);
  let mut all = [0usize; 9];
  all[..N].copy_from_slice(&args);
  let args = all;
  // dav1d: call_new invokes each selected kernel through a register-preservation check.
  let expected: [u64; 18] = std::array::from_fn(|i| {
    0x91a5_7e3b_c146_d208u64.rotate_left(i as u32 * 3)
  });
  let mut observed = [0; 18];
  unsafe {
    rav1e_test_kernel_abi(
      kernel,
      args.as_ptr(),
      expected.as_ptr(),
      observed.as_mut_ptr(),
    );
  }
  for (i, (got, want)) in observed.into_iter().zip(expected).enumerate() {
    let (class, n) = if i < 8 { ('d', i + 8) } else { ('x', i + 11) };
    assert_eq!(got, want, "{label} changed {class}{n}");
  }
}

/// The selected kernel must belong to the given family, size and depth.
pub(super) unsafe fn check_distortion(
  kind: Kernel, index: usize, depth: usize, kernel: *const (),
) {
  const STRIDE: usize = 128;
  // The buffers cover the largest kernel. Both byte lanes of
  // each u16 make valid 8-bit samples when the low-depth kernel reads them.
  let src = vec![0x02b1u16; STRIDE * STRIDE];
  let dst = vec![0x03c7u16; STRIDE * STRIDE];
  let scales = vec![256u32; 32 * 32];
  let mut variances = [0u32; 3];
  let stride = STRIDE * if depth > 8 { 2 } else { 1 };
  let mut args =
    [src.as_ptr() as usize, stride, dst.as_ptr() as usize, stride, 0, 0, 0, 0];
  match kind {
    Kernel::WeightedSse => {
      args[4] = scales.as_ptr() as usize;
      args[5] = 32 * size_of::<u32>();
    }
    Kernel::Cdef => args[4] = variances.as_mut_ptr() as usize,
    Kernel::Sad | Kernel::Satd => {}
  }
  // SAFETY: The dispatch table supplies the function for this family and
  // depth. All of its pointer and stride arguments describe live buffers.
  unsafe {
    check(
      kernel,
      args,
      &format!("{kind:?} depth {depth} table entry {index}"),
    );
  }
}

#[test]
fn sad_satd_abi() {
  for (kind, low, high) in [
    (Kernel::Sad, &SAD_FNS_NEON, &SAD_HBD_FNS_NEON),
    (Kernel::Satd, &SATD_FNS_NEON, &SATD_HBD_FNS_NEON),
  ] {
    for i in 0..crate::partition::BlockSize::BLOCK_SIZES_ALL {
      // SAFETY: Both tables supply SAD or SATD functions for this block size.
      unsafe {
        check_distortion(kind, i, 8, low[i].unwrap() as *const ());
        check_distortion(kind, i, 12, high[i].unwrap() as *const ());
      }
    }
  }
}
