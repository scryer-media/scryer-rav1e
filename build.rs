// Copyright (c) 2017-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

#![allow(clippy::print_literal)]
#![allow(clippy::unused_io_amount)]

#[allow(unused_imports)]
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[allow(dead_code)]
fn rerun_dir<P: AsRef<Path>>(dir: P) {
  for entry in fs::read_dir(dir).unwrap() {
    let entry = entry.unwrap();
    let path = entry.path();
    println!("cargo:rerun-if-changed={}", path.to_string_lossy());

    if path.is_dir() {
      rerun_dir(path);
    }
  }
}

#[allow(dead_code)]
fn hash_changed(
  files: &[&str], out_dir: &str, config: &Path,
) -> Option<([u8; 8], PathBuf)> {
  use std::collections::hash_map::DefaultHasher;
  use std::hash::Hasher;

  let mut hasher = DefaultHasher::new();

  let paths = files
    .iter()
    .map(Path::new)
    .chain(std::iter::once(config))
    .chain(std::iter::once(Path::new("build.rs")));

  for path in paths {
    if let Ok(buf) = std::fs::read(path) {
      hasher.write(&buf);
    } else {
      panic!("Cannot open {}", path.display());
    }
  }

  if let Some(cmd) = strip_command() {
    hasher.write(cmd.as_bytes());
  }

  let hash = hasher.finish().to_be_bytes();

  let hash_path = Path::new(&out_dir).join("asm.hash");

  if let Ok(old_hash) = std::fs::read(&hash_path) {
    if old_hash == hash {
      return None;
    }
  }

  Some((hash, hash_path))
}

#[cfg(feature = "asm")]
fn build_nasm_files() {
  let mut config = "
%pragma preproc sane_empty_expansion true
%define private_prefix rav1e
%define ARCH_X86_32 0
%define ARCH_X86_64 1
%define PIC 1
%define STACK_ALIGNMENT 16
%define HAVE_AVX512ICL 1
"
  .to_owned();

  if env::var("CARGO_CFG_TARGET_VENDOR").unwrap() == "apple" {
    config += "%define PREFIX 1\n";
  }

  let out_dir = env::var("OUT_DIR").unwrap();
  let dest_path = Path::new(&out_dir).join("config.asm");
  std::fs::write(&dest_path, config).expect("can write config.asm");

  let asm_files = &[
    "src/x86/cdef_avx2.asm",
    "src/x86/cdef_avx512.asm",
    "src/x86/cdef_dist.asm",
    "src/x86/cdef_rav1e.asm",
    "src/x86/cdef_sse.asm",
    "src/x86/cdef16_avx2.asm",
    "src/x86/cdef16_avx512.asm",
    "src/x86/cdef16_sse.asm",
    "src/x86/ipred_avx2.asm",
    "src/x86/ipred_avx512.asm",
    "src/x86/ipred_sse.asm",
    "src/x86/ipred16_avx2.asm",
    "src/x86/ipred16_avx512.asm",
    "src/x86/ipred16_sse.asm",
    "src/x86/itx_avx2.asm",
    "src/x86/itx_avx512.asm",
    "src/x86/itx_sse.asm",
    "src/x86/itx16_avx2.asm",
    "src/x86/itx16_avx512.asm",
    "src/x86/itx16_sse.asm",
    "src/x86/looprestoration_avx2.asm",
    "src/x86/looprestoration_avx512.asm",
    "src/x86/looprestoration_sse.asm",
    "src/x86/looprestoration16_avx2.asm",
    "src/x86/looprestoration16_avx512.asm",
    "src/x86/looprestoration16_sse.asm",
    "src/x86/mc_avx2.asm",
    "src/x86/mc_avx512.asm",
    "src/x86/mc_sse.asm",
    "src/x86/mc16_avx2.asm",
    "src/x86/mc16_avx512.asm",
    "src/x86/mc16_sse.asm",
    "src/x86/me.asm",
    "src/x86/pal.asm",
    "src/x86/sad_avx.asm",
    "src/x86/sad_sse2.asm",
    "src/x86/satd.asm",
    "src/x86/satd16_avx2.asm",
    "src/x86/sse.asm",
    "src/x86/tables.asm",
  ];

  if let Some((hash, hash_path)) =
    hash_changed(asm_files, &out_dir, &dest_path)
  {
    let obj = nasm_rs::Build::new()
      .min_version(2, 15, 0)
      .include(&out_dir)
      .include("src")
      .files(asm_files)
      .compile_objects()
      .unwrap_or_else(|e| {
        panic!("NASM build failed. Make sure you have nasm installed or disable the \"asm\" feature.\n\
                You can get NASM from https://nasm.us or your system's package manager.\n\
                \n\
                error: {e}");
    });

    // cc is better at finding the correct archiver
    let mut cc = cc::Build::new();
    for o in obj {
      cc.object(o);
    }
    cc.compile("rav1easm");

    // Strip local symbols from the asm library since they
    // confuse the debugger.
    if let Some(strip) = strip_command() {
      let _ = std::process::Command::new(strip)
        .arg("-x")
        .arg(Path::new(&out_dir).join("librav1easm.a"))
        .status();
    }

    std::fs::write(hash_path, &hash[..]).unwrap();
  } else {
    println!("cargo:rustc-link-search={out_dir}");
  }
  println!("cargo:rustc-link-lib=static=rav1easm");
  rerun_dir("src/x86");
  rerun_dir("src/ext/x86");
}

fn strip_command() -> Option<String> {
  let target = env::var("TARGET").expect("TARGET");
  // follows Cargo's naming convention for the linker setting
  let normalized_target = target.replace('-', "_").to_uppercase();
  let explicit_strip =
    env::var(format!("CARGO_TARGET_{normalized_target}_STRIP"))
      .ok()
      .or_else(|| env::var("STRIP").ok());
  if explicit_strip.is_some() {
    return explicit_strip;
  }

  // strip command is target-specific, e.g. macOS's strip breaks MUSL's archives
  let host = env::var("HOST").expect("HOST");
  if host != target {
    return None;
  }

  Some("strip".into())
}

/// Whether the target assembler accepts `body` (an assembly source file).
#[cfg(feature = "asm")]
fn assembles(out_dir: &str, name: &str, body: &str) -> bool {
  let path = Path::new(out_dir).join(format!("probe_{name}.S"));
  std::fs::write(&path, body).expect("can write assembler probe");
  cc::Build::new()
    .file(&path)
    .cargo_metadata(false)
    .warnings(false)
    .cargo_warnings(false)
    .try_compile(&format!("probe_{name}"))
    .is_ok()
}

/// Assembler capabilities that dav1d's `asm.S` expects in `config.h`,
/// probed the same way as dav1d's meson build.
#[cfg(feature = "asm")]
fn aarch64_assembler_config(out_dir: &str) -> String {
  let mut config = String::new();
  let have_func = assembles(out_dir, "func", ".func probe\n.endfunc\n");
  config += &format!("#define HAVE_AS_FUNC {}\n", have_func as u8);

  let have_arch = assembles(out_dir, "arch", ".arch armv8-a\n");
  config += &format!("#define HAVE_AS_ARCH_DIRECTIVE {}\n", have_arch as u8);
  let mut arch_prefix = String::new();
  if have_arch {
    let mut level = "armv8-a".to_owned();
    for arch in ["armv8.2-a", "armv8.4-a", "armv8.6-a"] {
      if assembles(
        out_dir,
        &arch.replace('.', "_"),
        &format!(".arch {arch}\n"),
      ) {
        level = arch.to_owned();
      }
    }
    if assembles(out_dir, "arch_crc", &format!(".arch {level}+crc\n")) {
      level += "+crc";
    }
    config += &format!("#define AS_ARCH_LEVEL {level}\n");
    arch_prefix = format!(".arch {level}\n");
  }

  for (name, instr) in [
    ("dotprod", "udot v0.4s, v0.16b, v0.16b"),
    ("i8mm", "usdot v0.4s, v0.16b, v0.16b"),
    ("sve", "whilelt p0.s, x0, x1"),
    ("sve2", "sqrdmulh z0.s, z0.s, z0.s"),
  ] {
    let ext = format!(".arch_extension {name}\n");
    let have_ext = assembles(
      out_dir,
      &format!("ext_{name}"),
      &format!("{arch_prefix}{ext}"),
    );
    let enable = if have_ext { ext.as_str() } else { "" };
    let have_instr = assembles(
      out_dir,
      &format!("instr_{name}"),
      &format!("{arch_prefix}{enable}{instr}\n"),
    );
    let upper = name.to_uppercase();
    config += &format!(
      "#define HAVE_AS_ARCHEXT_{upper}_DIRECTIVE {}\n#define HAVE_{upper} {}\n",
      have_ext as u8, have_instr as u8
    );
    println!("cargo:rustc-check-cfg=cfg(asm_{name})");
    if have_instr {
      println!("cargo:rustc-cfg=asm_{name}");
    }
  }
  config
}

#[cfg(feature = "asm")]
fn build_asm_files() {
  let mut config = "
#define PRIVATE_PREFIX rav1e_
#define ARCH_AARCH64 1
#define ARCH_ARM 0
#define CONFIG_LOG 1
#define HAVE_ASM 1
"
  .to_owned();

  if env::var("CARGO_CFG_TARGET_VENDOR").unwrap() == "apple" {
    config += "#define PREFIX 1\n";
  }
  let out_dir = env::var("OUT_DIR").unwrap();
  config += &aarch64_assembler_config(&out_dir);
  let dest_path = Path::new(&out_dir).join("config.h");
  std::fs::write(&dest_path, config).expect("can write config.h");

  let asm_files = &[
    "src/arm/64/cdef.S",
    "src/arm/64/cdef16.S",
    "src/arm/64/cdef_dist.S",
    "src/arm/64/mc.S",
    "src/arm/64/mc16.S",
    "src/arm/64/mc_dotprod.S",
    "src/arm/64/mc16_sve.S",
    "src/arm/64/itx.S",
    "src/arm/64/itx16.S",
    "src/arm/64/ipred.S",
    "src/arm/64/ipred16.S",
    "src/arm/64/looprestoration.S",
    "src/arm/64/looprestoration16.S",
    "src/arm/64/looprestoration_common.S",
    "src/arm/64/sad.S",
    "src/arm/64/satd.S",
    "src/arm/64/sse.S",
    "src/arm/tables.S",
  ];

  if let Some((hash, hash_path)) =
    hash_changed(asm_files, &out_dir, &dest_path)
  {
    cc::Build::new()
      .files(asm_files)
      .include(".")
      .include(&out_dir)
      .compile("rav1e-aarch64");

    std::fs::write(hash_path, &hash[..]).unwrap();
  } else {
    println!("cargo:rustc-link-search={out_dir}");
    println!("cargo:rustc-link-lib=static=rav1e-aarch64");
  }
  rerun_dir("src/arm");
}

#[allow(unused_variables)]
fn main() {
  built::write_built_file().expect("Failed to acquire build-time information");

  let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
  let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
  // let env = env::var("CARGO_CFG_TARGET_ENV").unwrap();

  #[cfg(feature = "asm")]
  {
    if arch == "x86_64" {
      println!("cargo:rustc-cfg={}", "nasm_x86_64");
      build_nasm_files()
    }
    if arch == "aarch64" {
      println!("cargo:rustc-cfg={}", "asm_neon");
      build_asm_files()
    }
  }

  if os == "windows" && cfg!(feature = "decode_test") {
    panic!("Unsupported feature on this platform!");
  }

  println!("cargo:rustc-env=PROFILE={}", env::var("PROFILE").unwrap());
  if let Ok(value) = env::var("CARGO_CFG_TARGET_FEATURE") {
    println!("cargo:rustc-env=CARGO_CFG_TARGET_FEATURE={value}");
  }
  println!(
    "cargo:rustc-env=CARGO_ENCODED_RUSTFLAGS={}",
    env::var("CARGO_ENCODED_RUSTFLAGS").unwrap()
  );
}
