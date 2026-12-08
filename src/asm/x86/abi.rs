// SPDX-License-Identifier: BSD-2-Clause

use crate::cpu_features::CpuFeatureLevel;

extern {
  fn rav1e_test_kernel_abi(
    kernel: *const (), args: *const usize, expected: *const u64,
    observed: *mut u64, xinuse: usize,
  );
}

#[cfg(windows)]
core::arch::global_asm!(include_str!("abi.S"), trampoline = sym rav1e_test_kernel_abi);

#[cfg(not(windows))]
core::arch::global_asm!(include_str!("abi_sysv.S"), trampoline = sym rav1e_test_kernel_abi);

#[cfg(windows)]
const SLOTS: usize = 28;
#[cfg(windows)]
const GPR_NAMES: [&str; 8] =
  ["rbx", "rbp", "rdi", "rsi", "r12", "r13", "r14", "r15"];

#[cfg(not(windows))]
const SLOTS: usize = 11;
#[cfg(not(windows))]
const GPR_NAMES: [&str; 6] = ["rbx", "rbp", "r12", "r13", "r14", "r15"];

/// XINUSE bit for the upper halves of ymm0..ymm15.
#[cfg(not(windows))]
const XINUSE_YMM_HI128: u64 = 1 << 2;

/// Whether XGETBV with ECX = 1 reports which state components are in use.
#[cfg(not(windows))]
fn xinuse_supported() -> bool {
  // SAFETY: CPUID leaf 0xD is defined on every CPU that reports AVX.
  is_x86_feature_detected!("avx")
    && unsafe { core::arch::x86_64::__cpuid_count(0xd, 1) }.eax & (1 << 2) != 0
}

/// The caller supplies up to eleven argument words matching the kernel's C
/// signature and keeps all argument buffers live across the call.
pub(crate) unsafe fn check<const N: usize>(
  kernel: *const (), args: [usize; N], label: &str,
) {
  const { assert!(N <= 11) };
  let mut words = [0usize; 11];
  words[..N].copy_from_slice(&args);
  // dav1d: call_new invokes each selected kernel through a register-preservation check.
  let mut expected: [u64; SLOTS] = std::array::from_fn(|i| {
    0x91a5_7e3b_c146_d208u64.rotate_left(i as u32 * 3 + 1)
  });
  #[cfg(windows)]
  let xinuse = 0;
  #[cfg(not(windows))]
  let xinuse = {
    expected[SLOTS - 1] = 0;
    xinuse_supported() as usize
  };
  let mut observed = [0; SLOTS];
  unsafe {
    rav1e_test_kernel_abi(
      kernel,
      words.as_ptr(),
      expected.as_ptr(),
      observed.as_mut_ptr(),
      xinuse,
    );
  }
  #[cfg(windows)]
  for (i, (got, want)) in observed.into_iter().zip(expected).enumerate() {
    if i < 20 {
      assert_eq!(got, want, "{label} changed xmm{}", 6 + i / 2);
    } else {
      assert_eq!(got, want, "{label} changed {}", GPR_NAMES[i - 20]);
    }
  }
  #[cfg(not(windows))]
  {
    for (i, (got, want)) in observed.into_iter().zip(expected).enumerate() {
      if i < 6 {
        assert_eq!(got, want, "{label} changed {}", GPR_NAMES[i]);
      } else if i < 10 {
        assert_eq!(got, want, "{label} wrote above its stack arguments");
      }
    }
    assert_eq!(
      observed[SLOTS - 1] & XINUSE_YMM_HI128,
      0,
      "{label} left the upper vector state dirty"
    );
  }
}

/// Levels whose kernels this machine can run, lowest first.
pub(crate) fn levels() -> impl Iterator<Item = CpuFeatureLevel> {
  let top = CpuFeatureLevel::default();
  CpuFeatureLevel::all()
    .iter()
    .copied()
    .filter(move |&level| level != CpuFeatureLevel::RUST && level <= top)
}

extern {
  fn rav1e_test_clobber_r12();
}

core::arch::global_asm!(
  ".text",
  ".p2align 4",
  ".globl {r12}",
  "{r12}:",
  "    xor r12d, r12d",
  "    ret",
  r12 = sym rav1e_test_clobber_r12,
);

#[test]
#[should_panic(expected = "changed r12")]
fn trampoline_detects_a_clobbered_general_register_x86_abi() {
  // SAFETY: The kernel takes no arguments and only zeroes r12.
  unsafe { check(rav1e_test_clobber_r12 as *const (), [0; 10], "probe") }
}

#[cfg(windows)]
mod win64 {
  use super::check;

  extern {
    fn rav1e_test_clobber_xmm15();
  }

  core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl {xmm15}",
    "{xmm15}:",
    "    pxor xmm15, xmm15",
    "    ret",
    xmm15 = sym rav1e_test_clobber_xmm15,
  );

  #[test]
  #[should_panic(expected = "changed xmm15")]
  fn trampoline_detects_a_clobbered_vector_register_x86_abi() {
    // SAFETY: The kernel takes no arguments and only zeroes xmm15.
    unsafe { check(rav1e_test_clobber_xmm15 as *const (), [0; 10], "probe") }
  }
}

#[cfg(not(windows))]
mod sysv {
  use super::{check, xinuse_supported};

  extern {
    fn rav1e_test_dirty_ymm();
    fn rav1e_test_overwrite_canary();
  }

  core::arch::global_asm!(
    ".text",
    ".p2align 4",
    ".globl {dirty}",
    "{dirty}:",
    "    vpcmpeqd ymm0, ymm0, ymm0",
    "    ret",
    ".p2align 4",
    ".globl {canary}",
    "{canary}:",
    "    mov qword ptr [rsp + 48], 0",
    "    ret",
    dirty = sym rav1e_test_dirty_ymm,
    canary = sym rav1e_test_overwrite_canary,
  );

  #[test]
  #[should_panic(expected = "left the upper vector state dirty")]
  fn trampoline_detects_a_dirty_upper_state_x86_abi() {
    assert!(xinuse_supported(), "XINUSE is required for this probe");
    // SAFETY: The kernel takes no arguments and only sets ymm0.
    unsafe { check(rav1e_test_dirty_ymm as *const (), [0; 10], "probe") }
  }

  #[test]
  #[should_panic(expected = "wrote above its stack arguments")]
  fn trampoline_detects_a_write_above_the_arguments_x86_abi() {
    // SAFETY: The kernel writes only the first canary word of the
    // trampoline's frame.
    unsafe {
      check(rav1e_test_overwrite_canary as *const (), [0; 10], "probe")
    }
  }
}
