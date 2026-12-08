use super::*;
use crate::partition::{BlockSize, PartitionType};
use crate::prelude::{FrameType, Tune};
use std::time::{Duration, Instant};

const EXTENDED: [PartitionType; 6] = [
  PartitionType::PARTITION_HORZ_A,
  PartitionType::PARTITION_HORZ_B,
  PartitionType::PARTITION_VERT_A,
  PartitionType::PARTITION_VERT_B,
  PartitionType::PARTITION_HORZ_4,
  PartitionType::PARTITION_VERT_4,
];

// A panning brick wall with independently moving patterned panels. Generate
// the scene in luma coordinates so all three planes describe the same motion.
fn moving_detail<T: Pixel>(
  frame: &mut Frame<T>, w: usize, h: usize, t: usize, depth: usize,
) {
  for (p, plane) in frame.planes.iter_mut().enumerate() {
    let stride = plane.cfg.stride;
    let (xd, yd) = (plane.cfg.xdec, plane.cfg.ydec);
    for (y, row) in plane
      .data_origin_mut()
      .chunks_mut(stride)
      .take(h.div_ceil(1 << yd))
      .enumerate()
    {
      for (x, pixel) in row[..w.div_ceil(1 << xd)].iter_mut().enumerate() {
        let (x, y) = (x << xd, y << yd);
        let bx = x + 2 * t + 9 * (y / 13 % 2);
        let brick = (bx / 23 * 13 + y / 13 * 31 + p * 7) % 75;
        let mut v = if y % 13 == 0 || bx % 23 == 0 {
          164
        } else {
          50 + brick + ((bx * 3 + y * 7) ^ (bx / 3 + 11 * y)) % 27
        };
        let px = (x + 96 - 3 * t % 96) % 96;
        let py = (y + t) % 61;
        if px < 42 && py < 28 {
          v = 43 + (19 * (px / 3) + 37 * (py / 7) + p * 61) % 183;
        }
        let px = (x + 2 * t + 9) % 77;
        let py = (y + 53 - 2 * t % 53) % 53;
        if px < 18 && py < 43 {
          v = 36 + ((px * 5 + py * 11 + p * 43) ^ (py / 3 * 17)) % 193;
        }
        let scale = 1 << (depth - 8);
        *pixel = T::cast_from((v * scale + (bx ^ y) % scale) as u16);
      }
    }
  }
}

struct Measurement {
  bytes: usize,
  psnr: f64,
  counts: [usize; 10],
  elapsed: Duration,
}

fn measure<T: Pixel>(
  enc: EncoderConfig, frames: usize, decoder: &str,
) -> Measurement {
  let (w, h, depth, cs) =
    (enc.width, enc.height, enc.bit_depth, enc.chroma_sampling);
  let force = enc.forced_partition;
  let still = enc.still_picture;
  let reorder = !enc.low_latency;
  let mut dec = get_decoder::<T>(decoder, w, h);
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(1)
    .new_context::<T>()
    .unwrap();
  let mut sources = Vec::new();
  for n in 0..frames {
    let mut frame = ctx.new_frame();
    if still {
      for plane in &mut frame.planes {
        plane.data.fill(T::cast_from(128u8));
      }
    } else {
      moving_detail(&mut frame, w, h, n, depth);
    }
    for plane in &mut frame.planes {
      plane.pad(w, h);
    }
    let frame = std::sync::Arc::new(frame);
    ctx.send_frame(frame.clone()).unwrap();
    sources.push(frame);
  }
  let start = Instant::now();
  ctx.flush();
  let mut counts = [0; 10];
  let mut bytes = 32;
  let mut score = LumaScore { sources: sources.into(), samples: 0, sse: 0 };
  let (mut shown, mut hidden, mut inter) = (0, 0, 0);
  let mut fifo = VecDeque::new();
  loop {
    let pkt = match ctx.receive_packet() {
      Ok(pkt) => pkt,
      Err(EncoderStatus::Encoded) => {
        hidden += 1;
        continue;
      }
      Err(EncoderStatus::LimitReached) => break,
      Err(e) => panic!("partition encode failed: {e:?}"),
    };
    assert_eq!(pkt.input_frameno as usize, shown);
    shown += 1;
    inter += usize::from(pkt.frame_type == FrameType::INTER);
    bytes += 12 + pkt.data.len(); // IVF packet header and payload.
    if let Some((size, shape)) = force {
      // A forced symbol needs both half-block origins within the frame.
      let half = size.width() / 2;
      let expected =
        ((w + half - 1) / size.width()) * ((h + half - 1) / size.height());
      assert_eq!(
        pkt.enc_stats.partition_counts[shape as usize], expected,
        "frame {} {w}x{h} {depth}-bit {cs:?} {size:?} {shape:?}",
        pkt.input_frameno
      );
    }
    for (sum, n) in counts.iter_mut().zip(pkt.enc_stats.partition_counts) {
      *sum += n;
    }
    if still {
      assert!(
        pkt.enc_stats.luma_pred_mode_counts
          [crate::prelude::PredictionMode::DC_PRED as usize]
          > 0
      );
    }
    let rec = pkt.rec.unwrap();
    fifo.push_back((*rec).clone());
    assert!(matches!(
      dec.decode_with_score(
        &pkt.data,
        &mut fifo,
        w,
        h,
        cs,
        depth,
        true,
        Some(&mut score)
      ),
      DecodeResult::Done
    ));
  }
  let elapsed = start.elapsed();
  assert_eq!((shown, inter), (frames, frames - 1));
  if reorder {
    assert!(hidden > 0, "no hidden coded frames");
  }
  if !fifo.is_empty() {
    assert!(matches!(
      dec.decode_with_score(
        &[],
        &mut fifo,
        w,
        h,
        cs,
        depth,
        true,
        Some(&mut score)
      ),
      DecodeResult::Done
    ));
  }
  assert!(fifo.is_empty(), "decoder omitted {} frames", fifo.len());
  assert_eq!(score.samples, frames * w * h);
  let peak = ((1 << depth) - 1) as f64;
  let psnr =
    10.0 * (peak * peak * score.samples as f64 / score.sse as f64).log10();
  Measurement { bytes, psnr, counts, elapsed }
}

fn config(speed: u8, w: usize, h: usize, q: usize) -> EncoderConfig {
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.width = w;
  enc.height = h;
  enc.quantizer = q;
  enc.min_key_frame_interval = 64;
  enc.max_key_frame_interval = 64;
  enc.ext_partitions = true;
  enc
}

fn forced<T: Pixel>(decoder: &str, depth: usize, cs: ChromaSampling) {
  use BlockSize::*;
  use ChromaSampling::*;
  use PartitionType::*;
  for size in [BLOCK_16X16, BLOCK_32X32, BLOCK_64X64] {
    for shape in EXTENDED {
      // Subsampled_Size (AV1 5.11.38) rejects each vertical rectangle
      // in a vertical A/B or four-strip partition in 4:2:2.
      if cs == Cs422
        && matches!(
          shape,
          PARTITION_VERT_A | PARTITION_VERT_B | PARTITION_VERT_4
        )
      {
        continue;
      }
      let side = size.width() * 2;
      let dim = if depth == 8 { side - 1 } else { side + 1 };
      let mut enc = config(if depth == 8 { 6 } else { 2 }, dim, dim, 105);
      enc.chroma_sampling = cs;
      enc.bit_depth = depth;
      enc.low_latency = true;
      enc.forced_partition = Some((size, shape));
      measure::<T>(enc, 2, decoder);
    }
  }
}

macro_rules! forced_cases {
  ($(($name:ident, $pixel:ty, $depth:literal, $cs:ident)),+) => {$(
    #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
    #[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
    fn $name(decoder: &str) { forced::<$pixel>(decoder, $depth, ChromaSampling::$cs); }
  )+};
}

forced_cases! {
  (forced_partitions_8bit_420, u8, 8, Cs420),
  (forced_partitions_8bit_422, u8, 8, Cs422),
  (forced_partitions_8bit_444, u8, 8, Cs444),
  (forced_partitions_10bit_420, u16, 10, Cs420),
  (forced_partitions_10bit_422, u16, 10, Cs422),
  (forced_partitions_10bit_444, u16, 10, Cs444)
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn partition_still_picture_strip_palette_flag(decoder: &str) {
  // The still-picture header enables screen content tools. Flat DC strips
  // must code use_palette = 0 even when their short side is only 4 pixels.
  for shape in
    [PartitionType::PARTITION_HORZ_4, PartitionType::PARTITION_VERT_4]
  {
    let mut enc = config(6, 32, 32, 96);
    enc.still_picture = true;
    enc.low_latency = true;
    enc.forced_partition = Some((BlockSize::BLOCK_16X16, shape));
    measure::<u8>(enc, 1, decoder);
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn forced_partitions_tiles_and_partial_strips(decoder: &str) {
  use PartitionType::*;
  for (w, h, shape) in [
    (128, 128, PARTITION_HORZ_A),
    (128, 104, PARTITION_HORZ_4),
    (104, 128, PARTITION_VERT_4),
  ] {
    // Each tile owns one superblock. At the short edge, strip 3 begins at
    // pixel 112, beyond the visible 104 pixels; strip 2 is partially visible.
    let mut enc = config(6, w, h, 108);
    enc.tile_cols = 2;
    enc.tile_rows = 2;
    enc.low_latency = true;
    enc.forced_partition = Some((BlockSize::BLOCK_64X64, shape));
    measure::<u8>(enc.clone(), 2, decoder);
    enc.bit_depth = 10;
    measure::<u16>(enc, 2, decoder);
  }
}

fn normal_search(decoder: &str, speed: u8) {
  for q in [52, 108, 182] {
    for tiles in [1, 2] {
      let side = if tiles == 1 { 48 } else { 80 };
      let mut enc = config(speed, side, side, q);
      enc.tile_cols = tiles;
      enc.tile_rows = tiles;
      measure::<u8>(enc, 5, decoder);
    }
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn search_partitions_speed_0(decoder: &str) {
  normal_search(decoder, 0);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn search_partitions_speed_2(decoder: &str) {
  normal_search(decoder, 2);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn search_partitions_speed_6(decoder: &str) {
  normal_search(decoder, 6);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn partition_search_size_quality_and_histogram(decoder: &str) {
  const FRAMES: usize = 48;
  let mut enc = config(2, 256, 192, 108);
  enc.low_latency = true;
  enc.tune = Tune::Psnr;
  enc.ext_partitions = false;
  let off = measure::<u8>(enc.clone(), FRAMES, decoder);
  enc.ext_partitions = true;
  let on = measure::<u8>(enc, FRAMES, decoder);
  eprintln!("speed 2 Q108, 256x192, {FRAMES} frames. Off {} bytes, {:.5} dB, {:?}. On {} bytes, {:.5} dB, {:?}. Partitions {:?}.",
    off.bytes, off.psnr, off.elapsed, on.bytes, on.psnr, on.elapsed, on.counts);
  for shape in EXTENDED {
    assert!(
      on.counts[shape as usize] > 0,
      "missing {shape:?}, histogram {:?}",
      on.counts
    );
  }
  assert!(
    (on.bytes < off.bytes && on.psnr >= off.psnr - 0.05)
      || (on.bytes <= off.bytes && on.psnr > off.psnr),
    "off {} bytes {:.5} dB, on {} bytes {:.5} dB",
    off.bytes,
    off.psnr,
    on.bytes,
    on.psnr
  );
}
