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
  enc: EncoderConfig, frames: usize, decoder: Option<&str>,
) -> Measurement {
  let (w, h, depth, cs) =
    (enc.width, enc.height, enc.bit_depth, enc.chroma_sampling);
  let force = enc.forced_partition;
  let still = enc.still_picture;
  let reorder = !enc.low_latency;
  let mut dec = decoder.map(|name| get_decoder::<T>(name, w, h));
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
  let (mut bytes, mut samples, mut sse) = (32, 0usize, 0u64);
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
      // The interior is a two-by-two grid of target blocks. This verifies
      // that the forced nodes survive partition trials on key and inter frames.
      assert_eq!(
        pkt.enc_stats.partition_counts[shape as usize], 4,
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
    for (src, dst) in
      sources[pkt.input_frameno as usize].planes.iter().zip(&rec.planes)
    {
      let pw = w.div_ceil(1 << src.cfg.xdec);
      let ph = h.div_ceil(1 << src.cfg.ydec);
      samples += pw * ph;
      for (a, b) in src
        .data_origin()
        .chunks(src.cfg.stride)
        .zip(dst.data_origin().chunks(dst.cfg.stride))
        .take(ph)
      {
        for (&v, &r) in a[..pw].iter().zip(&b[..pw]) {
          let d = i32::cast_from(v) - i32::cast_from(r);
          sse += (d * d) as u64;
        }
      }
    }
    if let Some(dec) = &mut dec {
      fifo.push_back((*rec).clone());
      assert!(matches!(
        dec.decode_packet(&pkt.data, &mut fifo, w, h, cs, depth, true),
        DecodeResult::Done
      ));
    }
  }
  let elapsed = start.elapsed();
  assert_eq!((shown, inter), (frames, frames - 1));
  if reorder {
    assert!(hidden > 0, "no hidden coded frames");
  }
  if let Some(dec) = &mut dec {
    if !fifo.is_empty() {
      assert!(matches!(
        dec.decode_packet(&[], &mut fifo, w, h, cs, depth, true),
        DecodeResult::Done
      ));
    }
    assert!(fifo.is_empty(), "decoder omitted {} frames", fifo.len());
  }
  let peak = ((1 << depth) - 1) as f64;
  let psnr = 10.0 * (peak * peak * samples as f64 / sse as f64).log10();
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
      measure::<T>(enc, 2, Some(decoder));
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
    measure::<u8>(enc, 1, Some(decoder));
  }
}

fn normal_search(decoder: &str, speed: u8) {
  for q in [52, 108, 182] {
    for tiles in [1, 2] {
      let side = if tiles == 1 { 48 } else { 80 };
      let mut enc = config(speed, side, side, q);
      enc.tile_cols = tiles;
      enc.tile_rows = tiles;
      measure::<u8>(enc, 5, Some(decoder));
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

#[test]
fn partition_search_size_quality_and_histogram() {
  const FRAMES: usize = 48;
  let mut enc = config(2, 256, 192, 108);
  enc.low_latency = true;
  enc.tune = Tune::Psnr;
  enc.ext_partitions = false;
  let off = measure::<u8>(enc.clone(), FRAMES, None);
  enc.ext_partitions = true;
  let on = measure::<u8>(enc, FRAMES, None);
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
