use super::*;
use crate::data::FrameType;
use std::assert_eq;
use std::time::Instant;

// Patches of ridges with different orientations, with grain and a slow pan.
fn texture(
  x: usize, y: usize, plane: usize, frame: usize, depth: usize,
) -> u16 {
  let x = x + frame;
  let direction = (x / 24 + 3 * (y / 24) + plane) % 6;
  let phase = [x, y, x + y, x + 2 * y, 2 * x + y, x.abs_diff(y)][direction];
  let ridge = (phase % 23).abs_diff(11);
  let grain = ((x * 317 + y * 151 + x * y * 13) % 17) as i32 - 8;
  let value = 36
    + 12 * ridge as i32
    + ((x / 3 + y / 4 + 19 * plane) % 57) as i32
    + grain;
  (value << (depth - 8)) as u16
}

fn encode<T: Pixel>(enc: EncoderConfig, frames: usize) -> Vec<Packet<T>> {
  let depth = enc.bit_depth;
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(2)
    .new_context::<T>()
    .unwrap();
  for i in 0..frames {
    let mut frame = ctx.new_frame();
    for (pli, plane) in frame.planes.iter_mut().enumerate() {
      let (w, h, stride) =
        (plane.cfg.width, plane.cfg.height, plane.cfg.stride);
      for (y, row) in
        plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
      {
        for (x, pixel) in row[..w].iter_mut().enumerate() {
          *pixel = T::cast_from(texture(x, y, pli, i, depth));
        }
      }
    }
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();
  let mut packets = Vec::new();
  let mut hidden = 0;
  loop {
    match ctx.receive_packet() {
      Ok(pkt) => packets.push(pkt),
      Err(EncoderStatus::Encoded) => hidden += 1,
      Err(EncoderStatus::LimitReached) => break,
      status => panic!("unexpected encoder result {status:?}"),
    }
  }
  assert_eq!(packets.len(), frames);
  if frames > 1 {
    assert!(
      hidden > 0
        && packets.iter().any(|pkt| pkt.frame_type == FrameType::INTER)
    );
  }
  packets
}

fn settings(
  speed: u8, q: usize, depth: usize, sampling: ChromaSampling, w: usize,
  h: usize,
) -> EncoderConfig {
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.width = w;
  enc.height = h;
  enc.bit_depth = depth;
  enc.chroma_sampling = sampling;
  enc.quantizer = q;
  enc.min_key_frame_interval = 30;
  enc.max_key_frame_interval = 30;
  enc.low_latency = false;
  enc
}

fn metrics(packets: &[Packet<u8>], w: usize, h: usize) -> (usize, f64) {
  let mut sse = 0u64;
  let mut samples = 0u64;
  let mut bytes = 32; // IVF header
  for pkt in packets {
    bytes += 12 + pkt.data.len();
    for (pli, plane) in pkt.rec.as_ref().unwrap().planes.iter().enumerate() {
      let width = w.div_ceil(1 << plane.cfg.xdec);
      let height = h.div_ceil(1 << plane.cfg.ydec);
      for (y, row) in
        plane.data_origin().chunks(plane.cfg.stride).take(height).enumerate()
      {
        for (x, &v) in row[..width].iter().enumerate() {
          let error = texture(x, y, pli, pkt.input_frameno as usize, 8) as i32
            - i32::from(v);
          sse += error.pow(2) as u64;
        }
      }
      samples += (width * height) as u64;
    }
  }
  (bytes, 10.0 * (255.0f64.powi(2) * samples as f64 / sse as f64).log10())
}

fn reconstruction<T: Pixel>(decoder: &str, depth: usize, speed: u8) {
  let (w, h) = (32, 24);
  for sampling in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
    for q in [32, 128, 224] {
      for matrices in [false, true] {
        let mut enc = settings(speed, q, depth, sampling, w, h);
        enc.coeff_opt = true;
        enc.quant_matrices = matrices;
        let packets = encode::<T>(enc, 5);
        verify_quant_packets(decoder, &packets, w, h, sampling, depth);
      }
    }
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn coeff_opt_8bit_speed0(decoder: &str) {
  reconstruction::<u8>(decoder, 8, 0);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn coeff_opt_8bit_speed6(decoder: &str) {
  reconstruction::<u8>(decoder, 8, 6);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn coeff_opt_10bit_speed0(decoder: &str) {
  reconstruction::<u16>(decoder, 10, 0);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn coeff_opt_10bit_speed6(decoder: &str) {
  reconstruction::<u16>(decoder, 10, 6);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn coeff_opt_size_and_psnr(decoder: &str) {
  let (w, h) = (96, 72);
  let sampling = ChromaSampling::Cs420;
  let mut enc = settings(6, 128, 8, sampling, w, h);

  let start = Instant::now();
  let off = encode::<u8>(enc.clone(), 5);
  let off_time = start.elapsed();
  enc.coeff_opt = true;
  let start = Instant::now();
  let on = encode::<u8>(enc.clone(), 5);
  let on_time = start.elapsed();
  verify_quant_packets(decoder, &on, w, h, sampling, 8);
  let (off_size, off_psnr) = metrics(&off, w, h);
  let (on_size, on_psnr) = metrics(&on, w, h);
  eprintln!("coeff_opt off {off_size} bytes {off_psnr:.5} dB {off_time:?}, on {on_size} bytes {on_psnr:.5} dB {on_time:?}");
  assert!(on_size < off_size);
  // The optimiser trades distortion for rate at the encoder's lambda, so the
  // same quantizer lands lower on the curve. Compare it with the
  // optimiser-off curve between the quantizers that bracket its size.
  enc.coeff_opt = false;
  let mut upper = (off_size, off_psnr);
  let lower = loop {
    enc.quantizer += 4;
    let point = metrics(&encode::<u8>(enc.clone(), 5), w, h);
    if point.0 <= on_size {
      break point;
    }
    upper = point;
  };
  let log_size = |bytes: usize| (bytes as f64).ln();
  let t = (log_size(on_size) - log_size(lower.0))
    / (log_size(upper.0) - log_size(lower.0));
  let off_at_size = lower.1 + t * (upper.1 - lower.1);
  eprintln!("coeff_opt off curve at {on_size} bytes: {off_at_size:.5} dB");
  assert!(on_psnr > off_at_size);
}

#[test]
fn coeff_opt_reordered_rate_at_equal_psnr() {
  let (w, h) = (96, 72);
  let mut enc = settings(6, 128, 8, ChromaSampling::Cs420, w, h);
  let (off_size, target) = metrics(&encode::<u8>(enc.clone(), 9), w, h);
  enc.coeff_opt = true;
  let (mut lo, mut hi) = (0, 255);
  let mut best = None;
  while lo <= hi {
    let q = (lo + hi) / 2;
    enc.quantizer = q;
    let (bytes, psnr) = metrics(&encode::<u8>(enc.clone(), 9), w, h);
    if psnr >= target {
      best = Some((bytes, psnr));
      lo = q + 1;
    } else {
      if q == 0 {
        break;
      }
      hi = q - 1;
    }
  }
  let (on_size, on_psnr) = best.unwrap();
  eprintln!("Reordered: off {off_size} bytes at {target:.5} dB, on {on_size} bytes at {on_psnr:.5} dB");
  assert!(on_size < off_size && on_psnr >= target);
}
