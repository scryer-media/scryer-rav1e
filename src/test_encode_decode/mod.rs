// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

// Fuzzing only uses a subset of these.
#![cfg_attr(fuzzing, allow(unused))]

use crate::color::ChromaSampling;

use crate::api::config::GrainTableSegment;
use crate::util::Pixel;
use crate::*;

use arrayvec::ArrayVec;
use interpolate_name::interpolate_test;
use log::debug;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaChaRng;
use std::collections::VecDeque;

#[cfg(test)]
mod compound;
#[cfg(test)]
mod interp;

#[cfg(feature = "decode_test")]
mod aom;
#[cfg(test)]
mod cdef;
#[cfg(feature = "decode_test_dav1d")]
mod dav1d;
#[cfg(test)]
mod motion_mode;
#[cfg(test)]
mod partition;
mod psy;
#[cfg(test)]
mod restoration;
#[cfg(test)]
mod temporal;
#[cfg(test)]
mod temporal_filter;

#[cfg(test)]
mod coeff_opt;
#[cfg(test)]
mod eighth_pel;
#[cfg(test)]
mod grain;
#[cfg(test)]
mod tx_search;

#[cfg(test)]
mod filter_intra;
#[cfg(test)]
mod palette;

#[cfg(feature = "decode_test")]
use aom::AomDecoder;
#[cfg(feature = "decode_test_dav1d")]
use dav1d::Dav1dDecoder;

fn fill_frame<T: Pixel>(ra: &mut ChaChaRng, frame: &mut Frame<T>) {
  for plane in frame.planes.iter_mut() {
    let stride = plane.cfg.stride;
    for row in plane.data.chunks_mut(stride) {
      for pixel in row {
        let v: u8 = ra.random();
        *pixel = T::cast_from(v);
      }
    }
  }
}

fn read_frame_batch<T: Pixel>(
  ctx: &mut Context<T>, ra: &mut ChaChaRng, limit: usize,
) {
  for _ in 0..limit {
    let mut input = ctx.new_frame();
    fill_frame(ra, &mut input);

    let _ = ctx.send_frame(input);
  }

  ctx.flush();
}

pub(crate) enum DecodeResult {
  Done,
  Corrupted(usize),
}

pub(crate) trait TestDecoder<T: Pixel> {
  fn setup_decoder(w: usize, h: usize, apply_grain: bool) -> Self
  where
    Self: Sized;
  fn encode_decode(
    &mut self, verify: bool, w: usize, h: usize, speed: u8, quantizer: usize,
    limit: usize, bit_depth: usize, chroma_sampling: ChromaSampling,
    min_keyint: u64, max_keyint: u64, switch_frame_interval: u64,
    low_latency: bool, error_resilient: bool, bitrate: i32,
    tile_cols_log2: usize, tile_rows_log2: usize, still_picture: bool,
    grain_table: Option<Vec<GrainTableSegment>>,
  ) {
    let mut ra = ChaChaRng::from_seed([0; 32]);

    let mut ctx: Context<T> = setup_encoder(
      w,
      h,
      EncoderConfig::with_speed_preset(speed),
      quantizer,
      bit_depth,
      chroma_sampling,
      min_keyint,
      max_keyint,
      switch_frame_interval,
      low_latency,
      error_resilient,
      bitrate,
      tile_cols_log2,
      tile_rows_log2,
      still_picture,
      grain_table,
    );

    debug!(
      "Encoding {}x{} speed {} quantizer {} bit-depth {} bitrate {}",
      w, h, speed, quantizer, bit_depth, bitrate
    );
    #[cfg(feature = "dump_ivf")]
    let mut out = std::fs::File::create(&format!(
      "out-{}x{}-s{}-q{}-r{}-{:?}.ivf",
      w, h, speed, quantizer, bitrate, chroma_sampling
    ))
    .unwrap();
    #[cfg(feature = "dump_ivf")]
    ivf::write_ivf_header(&mut out, w, h, 30, 1);

    let mut rec_fifo = VecDeque::new();
    read_frame_batch(&mut ctx, &mut ra, limit);

    for _ in 0..limit {
      let mut corrupted_count = 0;
      loop {
        let res = ctx.receive_packet();
        if let Ok(pkt) = res {
          debug!("Encoded packet {}", pkt.input_frameno);

          #[cfg(feature = "dump_ivf")]
          ivf::write_ivf_frame(&mut out, pkt.input_frameno, &pkt.data);

          if let Some(pkt_rec) = pkt.rec {
            rec_fifo.push_back((*pkt_rec).clone());
          }
          let packet = pkt.data;
          debug!("Decoding frame {}", pkt.input_frameno);
          match self.decode_packet(
            &packet,
            &mut rec_fifo,
            w,
            h,
            chroma_sampling,
            bit_depth,
            verify,
          ) {
            DecodeResult::Done => {
              break;
            }
            DecodeResult::Corrupted(corrupted) => {
              corrupted_count += corrupted;
            }
          }
        } else {
          break;
        }
      }
      assert_eq!(corrupted_count, 0);
    }
  }
  fn decode_packet(
    &mut self, packet: &[u8], rec_fifo: &mut VecDeque<Frame<T>>, w: usize,
    h: usize, chroma_sampling: ChromaSampling, bit_depth: usize, verify: bool,
  ) -> DecodeResult {
    self.decode_with_score(
      packet,
      rec_fifo,
      w,
      h,
      chroma_sampling,
      bit_depth,
      verify,
      None,
    )
  }
  fn decode_with_score(
    &mut self, packet: &[u8], rec_fifo: &mut VecDeque<Frame<T>>, w: usize,
    h: usize, chroma_sampling: ChromaSampling, bit_depth: usize, verify: bool,
    score: Option<&mut LumaScore<T>>,
  ) -> DecodeResult {
    self.decode_full(
      packet,
      rec_fifo,
      w,
      h,
      chroma_sampling,
      bit_depth,
      verify,
      score,
      None,
    )
  }
  fn decode_packet_with_luma(
    &mut self, packet: &[u8], rec_fifo: &mut VecDeque<Frame<T>>, w: usize,
    h: usize, chroma_sampling: ChromaSampling, bit_depth: usize, verify: bool,
    luma: Option<&mut Vec<u16>>,
  ) -> DecodeResult {
    self.decode_full(
      packet,
      rec_fifo,
      w,
      h,
      chroma_sampling,
      bit_depth,
      verify,
      None,
      luma,
    )
  }
  fn decode_full(
    &mut self, packet: &[u8], rec_fifo: &mut VecDeque<Frame<T>>, w: usize,
    h: usize, chroma_sampling: ChromaSampling, bit_depth: usize, verify: bool,
    score: Option<&mut LumaScore<T>>, luma: Option<&mut Vec<u16>>,
  ) -> DecodeResult;
}

// SAFETY: the decoder owns a live luma plane with h rows of at least w samples.
unsafe fn copy_luma(
  dst: &mut Vec<u16>, data: *const u8, stride_bytes: usize, w: usize,
  h: usize, high_bitdepth: bool,
) {
  for y in 0..h {
    let row = data.add(y * stride_bytes);
    if high_bitdepth {
      dst.extend_from_slice(std::slice::from_raw_parts(row.cast::<u16>(), w));
    } else {
      dst.extend(
        std::slice::from_raw_parts(row, w).iter().copied().map(u16::from),
      );
    }
  }
}

pub(crate) struct LumaScore<T: Pixel> {
  sources: VecDeque<std::sync::Arc<Frame<T>>>,
  sse: u64,
  samples: usize,
}

impl<T: Pixel> LumaScore<T> {
  fn add<P: Pixel>(
    &mut self, decoded: &[P], stride: usize, w: usize, h: usize,
  ) {
    let source = self.sources.pop_front().unwrap();
    let plane = &source.planes[0];
    for (row, original) in decoded
      .chunks(stride)
      .zip(plane.data_origin().chunks(plane.cfg.stride))
      .take(h)
    {
      for (&a, &b) in row[..w].iter().zip(&original[..w]) {
        let diff = i32::cast_from(a) - i32::cast_from(b);
        self.sse += (diff * diff) as u64;
      }
    }
    self.samples += w * h;
  }
}

pub fn compare_plane<T: Ord + std::fmt::Debug>(
  rec: &[T], rec_stride: usize, dec: &[T], dec_stride: usize, width: usize,
  height: usize, pli: usize,
) {
  for (row, line) in
    rec.chunks(rec_stride).zip(dec.chunks(dec_stride)).take(height).enumerate()
  {
    assert_eq!(
      &line.0[..width],
      &line.1[..width],
      "at row {} of plane {}",
      row,
      pli
    );
  }
}

fn setup_encoder<T: Pixel>(
  w: usize, h: usize, mut enc: EncoderConfig, quantizer: usize,
  bit_depth: usize, chroma_sampling: ChromaSampling, min_keyint: u64,
  max_keyint: u64, switch_frame_interval: u64, low_latency: bool,
  error_resilient: bool, bitrate: i32, tile_cols_log2: usize,
  tile_rows_log2: usize, still_picture: bool,
  grain_table: Option<Vec<GrainTableSegment>>,
) -> Context<T> {
  assert!(bit_depth == 8 || std::mem::size_of::<T>() > 1);
  enc.quantizer = quantizer;
  enc.min_key_frame_interval = min_keyint;
  enc.max_key_frame_interval = max_keyint;
  enc.switch_frame_interval = switch_frame_interval;
  enc.low_latency = low_latency;
  enc.error_resilient = error_resilient;
  enc.width = w;
  enc.height = h;
  enc.bit_depth = bit_depth;
  enc.chroma_sampling = chroma_sampling;
  enc.bitrate = bitrate;
  enc.tile_cols = 1 << tile_cols_log2;
  enc.tile_rows = 1 << tile_rows_log2;
  enc.still_picture = still_picture;
  enc.film_grain_params = grain_table;

  let threads = if cfg!(fuzzing) { 1 } else { 2 };

  let cfg = Config::new().with_encoder_config(enc).with_threads(threads);

  cfg.new_context().unwrap()
}

// TODO: support non-multiple-of-16 dimensions
static DIMENSION_OFFSETS: &[(usize, usize)] =
  &[(0, 0), (4, 4), (8, 8), (16, 16)];

fn speed(s: u8, decoder: &str) {
  let quantizer = 100;
  let limit = 5;
  let w = 64;
  let h = 80;

  for b in DIMENSION_OFFSETS.iter() {
    let w = w + b.0;
    let h = h + b.1;
    let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
    dec.encode_decode(
      true,
      w,
      h,
      s,
      quantizer,
      limit,
      8,
      Default::default(),
      15,
      15,
      0,
      true,
      false,
      0,
      0,
      0,
      false,
      None,
    );
  }
}

macro_rules! test_speeds {
  ($($S:expr),+) => {
    $(
        paste::item!{
            #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
            #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
            #[ignore]
            fn [<speed_ $S>](decoder: &str) {
                speed($S, decoder)
            }
        }
    )*
  }
}

test_speeds! { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }

macro_rules! test_dimensions {
  ($(($W:expr, $H:expr)),+) => {
    $(
        paste::item!{
            #[cfg_attr(feature = "decode_test", interpolate_name::interpolate_test(aom, "aom"))]
            #[cfg_attr(feature = "decode_test_dav1d", interpolate_name::interpolate_test(dav1d, "dav1d"))]
            fn [<dimension_ $W x $H>](decoder: &str) {
                super::dimension($W, $H, decoder)
            }
        }
    )*
  }
}

#[cfg(not(feature = "quick_test"))]
mod large_dimension {
  test_dimensions! {
    (512, 512),
    (1024, 1024),
    (2048, 2048)
  }
}

mod small_dimension {
  test_dimensions! {
    (256, 256),
    (258, 258),
    (260, 260),
    (262, 262),
    (264, 264),
    (265, 265)
  }
}

mod tiny_dimension {
  test_dimensions! {
    (1, 1),
    (2, 2),
    (4, 4),
    (8, 8),
    (16, 16),
    (32, 32),
    (64, 64),
    (128, 128)
  }
}

fn dimension(w: usize, h: usize, decoder: &str) {
  let quantizer = 100;
  let limit = 1;
  let speed = 10;
  let still_picture = w < 16 || h < 16;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    quantizer,
    limit,
    8,
    Default::default(),
    15,
    15,
    0,
    true,
    false,
    0,
    0,
    0,
    still_picture,
    None,
  );
}

fn quantizer(decoder: &str, q: usize) {
  let limit = 5;
  let w = 64;
  let h = 80;
  let speed = 10;

  for b in DIMENSION_OFFSETS.iter() {
    let mut dec = get_decoder::<u8>(decoder, b.0, b.1);
    dec.encode_decode(
      true,
      w + b.0,
      h + b.1,
      speed,
      q,
      limit,
      8,
      Default::default(),
      15,
      15,
      0,
      true,
      false,
      0,
      0,
      0,
      false,
      None,
    );
  }
}

macro_rules! test_quantizer {
  ($($Q:expr),+) => {
    $(
      paste::item!{
        #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
        #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
        fn [<quantizer_ $Q>](decoder: &str) {
          quantizer(decoder, $Q);
        }
      }
    )*
  }
}

test_quantizer! {60, 80, 100, 120}

fn quant_matrices<T: Pixel>(
  decoder: &str, q: usize, bit_depth: usize, sampling: ChromaSampling,
) {
  use crate::api::PartitionRange;
  use crate::partition::BlockSize::*;

  for (w, h, bsize) in [(64, 64, BLOCK_64X64), (32, 16, BLOCK_32X16)] {
    // Speed 8 uses the largest luma transform for each intra block.
    let mut enc = EncoderConfig::with_speed_preset(8);
    enc.quant_matrices = true;
    enc.speed_settings.partition.partition_range =
      PartitionRange::new(BLOCK_64X64, BLOCK_64X64);
    let mut ctx = setup_encoder::<T>(
      w, h, enc, q, bit_depth, sampling, 1, 1, 0, true, false, 0, 0, 0, true,
      None,
    );

    // Distinct horizontal and vertical frequencies expose transposed weights.
    let mut frame = ctx.new_frame();
    let planes = if sampling == ChromaSampling::Cs400 { 1 } else { 3 };
    for (pli, plane) in frame.planes[..planes].iter_mut().enumerate() {
      let cfg = &plane.cfg;
      let (width, height, stride) = (cfg.width, cfg.height, cfg.stride);
      let pi = std::f64::consts::PI;
      for (y, row) in
        plane.data_origin_mut().chunks_mut(stride).take(height).enumerate()
      {
        for (x, pixel) in row[..width].iter_mut().enumerate() {
          let horizontal =
            (pi * (x as f64 + 0.5) * (5 + pli) as f64 / width as f64).cos();
          let vertical = (pi * (y as f64 + 0.5) * 3.0 / height as f64).cos();
          let value = 0.5 + 0.35 * horizontal * vertical + 0.12 * vertical;
          *pixel = T::cast_from(
            (value * ((1 << bit_depth) - 1) as f64).round() as u16,
          );
        }
      }
    }
    ctx.send_frame(frame).unwrap();
    ctx.flush();
    let pkt = ctx.receive_packet().unwrap();
    let counts = &pkt.enc_stats.block_size_counts;
    let pixels = counts[bsize as usize];
    assert!(pixels >= w * h);
    if bsize == BLOCK_32X16 {
      // At this edge the only alternative is two 16x16s. Bottom-up RDO
      // counts trial blocks too, then recodes the rectangle if it won.
      assert!(
        counts[BLOCK_16X16 as usize] == 0 || pixels > w * h,
        "expected a 32x16 transform at Q{q}, {bit_depth}-bit {sampling:?}"
      );
    }

    verify_quant_packets(decoder, &[pkt], w, h, sampling, bit_depth);
  }
}

fn verify_quant_packets<T: Pixel>(
  decoder: &str, packets: &[Packet<T>], w: usize, h: usize,
  sampling: ChromaSampling, bit_depth: usize,
) {
  let mut dec = get_decoder::<T>(decoder, w, h);
  let mut rec = VecDeque::new();
  for pkt in packets {
    rec.push_back(pkt.rec.as_deref().unwrap().clone());
    assert!(matches!(
      dec.decode_packet(&pkt.data, &mut rec, w, h, sampling, bit_depth, true),
      DecodeResult::Done,
    ));
  }
  // A frame-threaded decoder may buffer pictures until drained.
  if !rec.is_empty() {
    assert!(matches!(
      dec.decode_packet(&[], &mut rec, w, h, sampling, bit_depth, true),
      DecodeResult::Done,
    ));
  }
  assert!(rec.is_empty(), "decoder did not return all reconstructed frames");
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn quant_matrix_reconstruction(decoder: &str) {
  for q in [32, 128, 224] {
    for sampling in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
      quant_matrices::<u8>(decoder, q, 8, sampling);
      quant_matrices::<u16>(decoder, q, 10, sampling);
    }
  }
  quant_matrices::<u8>(decoder, 128, 8, ChromaSampling::Cs400);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn quant_matrix_switch(decoder: &str) {
  let (w, h) = (32, 32);
  let sampling = ChromaSampling::Cs420;
  for (q, frame_count) in [(128, 2), (255, 1)] {
    let encode = |enabled| {
      let mut enc = EncoderConfig::with_speed_preset(8);
      enc.tune = Tune::Psnr;
      enc.quant_matrices = enabled;
      let mut ctx = setup_encoder::<u8>(
        w, h, enc, q, 8, sampling, 15, 15, 0, true, false, 0, 0, 0, false,
        None,
      );
      let mut frame = ctx.new_frame();
      fill_frame(&mut ChaChaRng::from_seed([0; 32]), &mut frame);
      ctx.send_frame(frame.clone()).unwrap();
      if frame_count == 2 {
        // A local change leaves the rest of the texture available to predict.
        for row in frame.planes[0].rows_iter_mut().take(16) {
          for pixel in &mut row[..16] {
            *pixel ^= 63;
          }
        }
        ctx.send_frame(frame).unwrap();
      }
      ctx.flush();
      (0..frame_count)
        .map(|_| ctx.receive_packet().unwrap())
        .collect::<Vec<_>>()
    };

    let disabled = encode(false);
    let enabled = encode(true);
    if q == 128 {
      assert_eq!(enabled[1].frame_type, crate::api::FrameType::INTER);
      for (off, on) in disabled.iter().zip(&enabled) {
        let off_luma = &off.rec.as_ref().unwrap().planes[0];
        let on_luma = &on.rec.as_ref().unwrap().planes[0];
        assert!(
          off_luma.iter().ne(on_luma.iter()),
          "switch had no effect on frame {}",
          on.input_frameno
        );
      }
    } else {
      // Luma levels stop at 10, so matrices stay signalled and in use at the
      // top of the quantizer range.
      assert!(enabled[0].qp >= 231);
      assert_ne!(enabled[0].data, disabled[0].data);
    }
    verify_quant_packets(decoder, &enabled, w, h, sampling, 8);
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
#[ignore]
fn bitrate(decoder: &str) {
  let limit = 5;
  let w = 64;
  let h = 80;
  let speed = 10;

  for &q in [172, 220, 252, 255].iter() {
    for &r in [100, 1000, 10_000].iter() {
      let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
      dec.encode_decode(
        true,
        w,
        h,
        speed,
        q,
        limit,
        8,
        Default::default(),
        15,
        15,
        0,
        true,
        false,
        r,
        0,
        0,
        false,
        None,
      );
    }
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn keyframes(decoder: &str) {
  let limit = 12;
  let w = 64;
  let h = 80;
  let speed = 9;
  let q = 100;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    q,
    limit,
    8,
    Default::default(),
    6,
    6,
    0,
    true,
    false,
    0,
    0,
    0,
    false,
    None,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn reordering(decoder: &str) {
  let limit = 12;
  let w = 64;
  let h = 80;
  let speed = 10;
  let q = 100;

  for keyint in &[4, 5, 6] {
    let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
    dec.encode_decode(
      true,
      w,
      h,
      speed,
      q,
      limit,
      8,
      Default::default(),
      *keyint,
      *keyint,
      0,
      false,
      false,
      0,
      0,
      0,
      false,
      None,
    );
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn reordering_short_video(decoder: &str) {
  // Regression test for https://github.com/xiph/rav1e/issues/890
  let limit = 2;
  let w = 64;
  let h = 80;
  let speed = 10;
  let q = 100;
  let keyint = 12;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    q,
    limit,
    8,
    Default::default(),
    keyint,
    keyint,
    0,
    false,
    false,
    0,
    0,
    0,
    false,
    None,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn error_resilient(decoder: &str) {
  let limit = 2;
  let w = 64;
  let h = 80;
  let speed = 10;
  let q = 100;
  let keyint = 12;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    q,
    limit,
    8,
    Default::default(),
    keyint,
    keyint,
    0,
    true,
    true,
    0,
    0,
    0,
    false,
    None,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn error_resilient_reordering(decoder: &str) {
  let limit = 6;
  let w = 64;
  let h = 80;
  let speed = 10;
  let q = 100;

  for keyint in &[4, 5, 6] {
    let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
    dec.encode_decode(
      true,
      w,
      h,
      speed,
      q,
      limit,
      8,
      Default::default(),
      *keyint,
      *keyint,
      0,
      false,
      true,
      0,
      0,
      0,
      false,
      None,
    );
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn switch_frame(decoder: &str) {
  let limit = 3;
  let w = 64;
  let h = 80;
  let speed = 10;
  let q = 100;
  let keyint = 12;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    q,
    limit,
    8,
    Default::default(),
    keyint,
    keyint,
    1,
    true,
    true,
    0,
    0,
    0,
    false,
    None,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
#[ignore]
fn odd_size_frame_with_full_rdo(decoder: &str) {
  let limit = 3;
  let w = 64 + 1;
  let h = 128 - 1;
  let speed = 0;
  let qindex = 100;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    qindex,
    limit,
    8,
    Default::default(),
    15,
    15,
    0,
    true,
    false,
    0,
    0,
    0,
    false,
    None,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
#[ignore]
fn low_bit_depth(decoder: &str) {
  let quantizer = 100;
  let limit = 3; // Include inter frames
  let speed = 0; // Test as many tools as possible
  let w = 64;
  let h = 80;

  // 8-bit
  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    quantizer,
    limit,
    8,
    Default::default(),
    15,
    15,
    0,
    true,
    false,
    0,
    0,
    0,
    false,
    None,
  );
}

fn high_bit_depth(decoder: &str, depth: usize) {
  let quantizer = 100;
  let limit = 3; // Include inter frames
  let speed = 0; // Test as many tools as possible
  let w = 64;
  let h = 80;

  let mut dec = get_decoder::<u16>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    quantizer,
    limit,
    depth,
    Default::default(),
    15,
    15,
    0,
    true,
    false,
    0,
    0,
    0,
    false,
    None,
  );
}

macro_rules! test_high_bit_depth {
  ($($B:expr),+) => {
    $(
      paste::item!{
        #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
        #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
        #[ignore]
        fn [<high_bit_depth_ $B>](decoder: &str) {
          high_bit_depth(decoder, $B);
        }
      }
    )*
  }
}

test_high_bit_depth! {10, 12}

fn chroma_sampling(decoder: &str, cs: ChromaSampling) {
  let quantizer = 100;
  let limit = 3; // Include inter frames
  let speed = 0; // Test as many tools as possible
  let w = 64;
  let h = 80;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true, w, h, speed, quantizer, limit, 8, cs, 15, 15, 0, true, false, 0, 0,
    0, false, None,
  );
}

macro_rules! test_chroma_sampling {
  ($(($S:expr, $I:expr)),+) => {
    $(
      paste::item!{
        #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
        #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
        #[ignore]
        fn [<chroma_sampling_ $S>](decoder: &str) {
          chroma_sampling(decoder, $I);
        }
      }
    )*
  }
}

test_chroma_sampling! {(400, ChromaSampling::Cs400), (420, ChromaSampling::Cs420),
(422, ChromaSampling::Cs422), (444, ChromaSampling::Cs444)}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn tile_encoding_with_stretched_restoration_units(decoder: &str) {
  let limit = 5;
  let w = 256;
  // the bottom tiles are small (their height is 140-128=12), so they will use stretched
  // restoration units from their above neighbours
  let h = 140;
  let speed = 10;
  let q = 100;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    q,
    limit,
    8,
    Default::default(),
    15,
    15,
    0,
    true,
    false,
    0,
    2,
    2,
    false,
    None,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn still_picture_mode(decoder: &str) {
  let limit = 1;
  let w = 480;
  let h = 304;
  let speed = 6;
  let qindex = 100;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    qindex,
    limit,
    8,
    Default::default(),
    0,
    0,
    0,
    false,
    false,
    0,
    0,
    0,
    true,
    None,
  );
}

pub(crate) fn get_decoder<T: Pixel>(
  decoder: &str, w: usize, h: usize,
) -> Box<dyn TestDecoder<T>> {
  get_grain_decoder(decoder, w, h, true)
}

fn get_grain_decoder<T: Pixel>(
  decoder: &str, w: usize, h: usize, apply_grain: bool,
) -> Box<dyn TestDecoder<T>> {
  match decoder {
    #[cfg(feature = "decode_test")]
    "aom" => Box::new(AomDecoder::<T>::setup_decoder(w, h, apply_grain)),
    #[cfg(feature = "decode_test_dav1d")]
    "dav1d" => Box::new(Dav1dDecoder::<T>::setup_decoder(w, h, apply_grain)),
    _ => unimplemented!(),
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
#[ignore]
fn rdo_loop_decision_lrf_sanity(decoder: &str) {
  let limit = 2;
  let w = 936;
  let h = 1404;
  let speed = 9;
  let q = 240;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    q,
    limit,
    8,
    Default::default(),
    6,
    6,
    0,
    true,
    false,
    0,
    0,
    0,
    false,
    None,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
#[ignore]
fn rdo_loop_decision_cdef_sanity(decoder: &str) {
  let limit = 2;
  let w = 1404;
  let h = 936;
  let speed = 9;
  let q = 240;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    true,
    w,
    h,
    speed,
    q,
    limit,
    8,
    Default::default(),
    6,
    6,
    0,
    true,
    false,
    0,
    0,
    0,
    false,
    None,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
#[ignore]
fn film_grain_table_luma_only(decoder: &str) {
  let quantizer = 100;
  let limit = 5; // Include inter frames
  let speed = 10;
  let w = 64;
  let h = 80;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    false,
    w,
    h,
    speed,
    quantizer,
    limit,
    8,
    Default::default(),
    15,
    15,
    0,
    true,
    false,
    0,
    0,
    0,
    false,
    Some(vec![GrainTableSegment {
      start_time: 0,
      end_time: 9223372036854775807,
      scaling_points_y: ArrayVec::from([
        [0, 20],
        [20, 5],
        [39, 4],
        [59, 3],
        [78, 3],
        [98, 3],
        [118, 3],
        [137, 3],
        [157, 3],
        [177, 3],
        [196, 3],
        [216, 4],
        [235, 4],
        [255, 4],
      ]),
      scaling_points_cb: ArrayVec::new(),
      scaling_points_cr: ArrayVec::new(),
      scaling_shift: 8,
      ar_coeff_lag: 0,
      ar_coeffs_y: ArrayVec::new(),
      ar_coeffs_cb: ArrayVec::try_from([0].as_slice()).unwrap(),
      ar_coeffs_cr: ArrayVec::try_from([0].as_slice()).unwrap(),
      ar_coeff_shift: 6,
      cb_mult: 0,
      cb_luma_mult: 0,
      cb_offset: 0,
      cr_mult: 0,
      cr_luma_mult: 0,
      cr_offset: 0,
      overlap_flag: true,
      chroma_scaling_from_luma: false,
      grain_scale_shift: 0,
      random_seed: 7391,
    }]),
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
#[ignore]
fn film_grain_table_chroma(decoder: &str) {
  let quantizer = 100;
  let limit = 5; // Include inter frames
  let speed = 10;
  let w = 64;
  let h = 80;

  let mut dec = get_decoder::<u8>(decoder, w as usize, h as usize);
  dec.encode_decode(
    false,
    w,
    h,
    speed,
    quantizer,
    limit,
    8,
    Default::default(),
    15,
    15,
    0,
    true,
    false,
    0,
    0,
    0,
    false,
    Some(vec![GrainTableSegment {
      start_time: 0,
      end_time: 9223372036854775807,
      scaling_points_y: ArrayVec::from([
        [0, 0],
        [20, 4],
        [39, 3],
        [59, 3],
        [78, 3],
        [98, 3],
        [118, 4],
        [137, 4],
        [157, 4],
        [177, 4],
        [196, 4],
        [216, 5],
        [235, 5],
        [255, 5],
      ]),
      scaling_points_cb: ArrayVec::from([
        [0, 0],
        [28, 0],
        [57, 0],
        [85, 0],
        [113, 0],
        [142, 0],
        [170, 0],
        [198, 0],
        [227, 0],
        [255, 1],
      ]),
      scaling_points_cr: ArrayVec::from([
        [0, 0],
        [28, 0],
        [57, 0],
        [85, 0],
        [113, 0],
        [142, 0],
        [170, 0],
        [198, 0],
        [227, 0],
        [255, 1],
      ]),
      scaling_shift: 8,
      ar_coeff_lag: 0,
      ar_coeffs_y: ArrayVec::new(),
      ar_coeffs_cb: ArrayVec::try_from([0].as_slice()).unwrap(),
      ar_coeffs_cr: ArrayVec::try_from([0].as_slice()).unwrap(),
      ar_coeff_shift: 6,
      cb_mult: 128,
      cb_luma_mult: 192,
      cb_offset: 256,
      cr_mult: 128,
      cr_luma_mult: 192,
      cr_offset: 256,
      overlap_flag: true,
      chroma_scaling_from_luma: false,
      grain_scale_shift: 0,
      random_seed: 7391,
    }]),
  );
}

mod deep_pyramids {
  use super::*;
  use crate::data::FrameType;
  use crate::frame::{FrameParameters, FrameTypeOverride};

  /// A clip with steady horizontal motion over a smooth random texture, with
  ///  new content, coded as a keyframe, from each frame in `cuts` on. Steady motion lets the
  ///  encoder pick long groups, so every pyramid depth is exercised.
  fn fill_moving_frame<T: Pixel>(
    frame: &mut Frame<T>, frameno: usize, cuts: &[usize], bit_depth: usize,
  ) {
    let scene = cuts.iter().filter(|&&c| c <= frameno).count() as u64;
    let mut ra = ChaChaRng::seed_from_u64(scene);
    let texture: Vec<u8> = (0..64 * 64).map(|_| ra.random()).collect();
    let sample = |x: usize, y: usize| {
      // A 2x2 box filter keeps the texture predictable at subpixel steps.
      let t = |x: usize, y: usize| texture[(y % 64) * 64 + x % 64] as u32;
      ((t(x, y) + t(x + 1, y) + t(x, y + 1) + t(x + 1, y + 1)) / 4) as u16
    };
    for (pli, plane) in frame.planes.iter_mut().enumerate() {
      let stride = plane.cfg.stride;
      let shift = frameno * 2 >> plane.cfg.xdec;
      for (y, row) in plane.data.chunks_mut(stride).enumerate() {
        for (x, pixel) in row.iter_mut().enumerate() {
          let v = sample(x + shift + 17 * pli, y);
          *pixel = T::cast_from(v << (bit_depth - 8));
        }
      }
    }
  }

  fn encode_decode_deep<T: Pixel>(
    decoder: &str, limit: usize, cuts: &[usize], bit_depth: usize,
    chroma_sampling: ChromaSampling, bitrate: i32, error_resilient: bool,
    tile_cols_log2: usize, tile_rows_log2: usize,
  ) {
    encode_decode_deep_filtered::<T>(
      decoder,
      limit,
      cuts,
      bit_depth,
      chroma_sampling,
      bitrate,
      error_resilient,
      tile_cols_log2,
      tile_rows_log2,
      false,
    );
  }

  fn encode_decode_deep_filtered<T: Pixel>(
    decoder: &str, limit: usize, cuts: &[usize], bit_depth: usize,
    chroma_sampling: ChromaSampling, bitrate: i32, error_resilient: bool,
    tile_cols_log2: usize, tile_rows_log2: usize, temporal_filter: bool,
  ) {
    let (w, h) = (64, 80);
    let mut enc = EncoderConfig::with_speed_preset(10);
    enc.quantizer = 100;
    enc.min_key_frame_interval = 0;
    enc.max_key_frame_interval = 240;
    enc.deep_pyramids = true;
    enc.temporal_filter = temporal_filter;
    enc.error_resilient = error_resilient;
    enc.width = w;
    enc.height = h;
    enc.bit_depth = bit_depth;
    enc.chroma_sampling = chroma_sampling;
    enc.bitrate = bitrate;
    enc.tile_cols = 1 << tile_cols_log2;
    enc.tile_rows = 1 << tile_rows_log2;
    encode_decode_deep_config::<T>(decoder, limit, cuts, enc);
  }

  /// Encodes the moving clip with `enc` and checks that every packet
  ///  decodes to the encoder's reconstruction.
  fn encode_decode_deep_config<T: Pixel>(
    decoder: &str, limit: usize, cuts: &[usize], enc: EncoderConfig,
  ) {
    let (w, h, bit_depth, chroma_sampling) =
      (enc.width, enc.height, enc.bit_depth, enc.chroma_sampling);
    let cfg = Config::new().with_encoder_config(enc).with_threads(2);
    let mut ctx: Context<T> = cfg.new_context().unwrap();

    for frameno in 0..limit {
      let mut input = ctx.new_frame();
      fill_moving_frame(&mut input, frameno, cuts, bit_depth);
      // Cuts are forced, so they are keyframes whatever scene detection
      //  makes of the synthetic content.
      let frame_type_override = if cuts.contains(&frameno) {
        FrameTypeOverride::Key
      } else {
        FrameTypeOverride::No
      };
      let params = FrameParameters {
        frame_type_override,
        opaque: None,
        t35_metadata: Box::new([]),
      };
      ctx.send_frame((input, params)).unwrap();
    }
    ctx.flush();

    let mut dec = get_decoder::<T>(decoder, w, h);
    let mut rec_fifo = VecDeque::new();
    let mut shown = Vec::new();
    let mut keyframes = Vec::new();
    loop {
      match ctx.receive_packet() {
        Ok(pkt) => {
          if pkt.frame_type == FrameType::KEY {
            keyframes.push(pkt.input_frameno as usize);
          }
          if let Some(rec) = pkt.rec {
            shown.push(pkt.input_frameno as usize);
            rec_fifo.push_back((*rec).clone());
          }
          if let DecodeResult::Corrupted(n) = dec.decode_packet(
            &pkt.data,
            &mut rec_fifo,
            w,
            h,
            chroma_sampling,
            bit_depth,
            true,
          ) {
            panic!(
              "{n} corrupted frames at input frame {}",
              pkt.input_frameno
            );
          }
        }
        Err(EncoderStatus::Encoded) => {}
        Err(EncoderStatus::LimitReached) => break,
        Err(e) => panic!("unexpected encoder status {e:?}"),
      }
    }
    assert_eq!(shown, (0..limit).collect::<Vec<_>>());
    assert!(rec_fifo.is_empty(), "every shown frame was decoded");
    let mut expected_keyframes = vec![0];
    expected_keyframes.extend(cuts.iter().filter(|&&c| c < limit));
    assert_eq!(keyframes, expected_keyframes);
  }

  #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
  #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
  fn clip_lengths(decoder: &str) {
    for limit in [1, 2, 3, 5, 17, 33, 100] {
      encode_decode_deep::<u8>(
        decoder,
        limit,
        &[],
        8,
        ChromaSampling::Cs420,
        0,
        false,
        0,
        0,
      );
    }
  }

  #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
  #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
  fn scene_cuts(decoder: &str) {
    // A cut at every position of the first group, and two close cuts.
    for cut in 1..=33 {
      encode_decode_deep::<u8>(
        decoder,
        40,
        &[cut],
        8,
        ChromaSampling::Cs420,
        0,
        false,
        0,
        0,
      );
    }
    encode_decode_deep::<u8>(
      decoder,
      60,
      &[20, 23, 40],
      8,
      ChromaSampling::Cs420,
      0,
      false,
      0,
      0,
    );
  }

  #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
  #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
  fn temporal_filter(decoder: &str) {
    for (limit, cuts) in [(2, &[][..]), (40, &[]), (70, &[20, 45])] {
      encode_decode_deep_filtered::<u8>(
        decoder,
        limit,
        cuts,
        8,
        ChromaSampling::Cs420,
        0,
        false,
        0,
        0,
        true,
      );
    }
    encode_decode_deep_filtered::<u16>(
      decoder,
      40,
      &[],
      10,
      ChromaSampling::Cs420,
      0,
      false,
      1,
      0,
      true,
    );
  }

  #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
  #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
  fn bitrate(decoder: &str) {
    encode_decode_deep::<u8>(
      decoder,
      70,
      &[45],
      8,
      ChromaSampling::Cs420,
      200,
      false,
      0,
      0,
    );
  }

  /// Every encoder option of the fork, rate controlled.
  fn all_options(bitrate: i32) -> EncoderConfig {
    let mut enc = EncoderConfig::with_speed_preset(2);
    enc.width = 360;
    enc.height = 204;
    enc.bitrate = bitrate;
    enc.min_key_frame_interval = 0;
    enc.max_key_frame_interval = 240;
    enc.switchable_filters = true;
    enc.temporal_mv = true;
    enc.ext_partitions = true;
    enc.temporal_filter = true;
    enc.quant_matrices = true;
    enc.coeff_opt = true;
    enc.variance_boost = true;
    enc.psy_rd = true;
    enc.sah_tune = true;
    enc.eighth_pel = true;
    enc.film_grain = 8;
    enc.film_grain_denoise = true;
    enc.cdef_search = true;
    enc.tx_search = true;
    enc.motion_modes = true;
    enc.restoration_search = Some(crate::encoder::RestorationSearch::Sah);
    enc.deep_pyramids = true;
    enc.tpl_recon = true;
    enc.compound_modes = true;
    enc.filter_intra = true;
    enc
  }

  #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
  #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
  fn bitrate_all_options(decoder: &str) {
    // The quantizer is the rate control's ceiling, as the command line sets
    //  it, so frames coded well below it take the high-quantizer transform
    //  controls, which allow two inter transform splits.
    let mut enc = all_options(3_000_000);
    enc.quantizer = 255;
    encode_decode_deep_config::<u8>(decoder, 9, &[], enc);
  }

  #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
  #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
  fn error_resilient_and_tiles(decoder: &str) {
    encode_decode_deep::<u8>(
      decoder,
      40,
      &[],
      8,
      ChromaSampling::Cs420,
      0,
      true,
      0,
      0,
    );
    encode_decode_deep::<u8>(
      decoder,
      40,
      &[],
      8,
      ChromaSampling::Cs420,
      0,
      false,
      1,
      1,
    );
  }

  #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
  #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
  fn chroma_444(decoder: &str) {
    encode_decode_deep::<u8>(
      decoder,
      40,
      &[35],
      8,
      ChromaSampling::Cs444,
      0,
      false,
      0,
      0,
    );
  }

  #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
  #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
  fn high_bit_depth(decoder: &str) {
    for cs in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
      encode_decode_deep::<u16>(decoder, 40, &[35], 10, cs, 0, false, 0, 0);
    }
  }
}
