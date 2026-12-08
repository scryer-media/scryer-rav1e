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
  encode_with(enc, frames, texture)
}

fn encode_with<T: Pixel>(
  enc: EncoderConfig, frames: usize,
  sample: impl Fn(usize, usize, usize, usize, usize) -> u16,
) -> Vec<Packet<T>> {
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
          *pixel = T::cast_from(sample(x, y, pli, i, depth));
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

fn verify_packets<T: Pixel>(
  decoder: &str, packets: &[Packet<T>], w: usize, h: usize,
  sampling: ChromaSampling, depth: usize,
) {
  let mut dec = get_decoder::<T>(decoder, w, h);
  let mut pending = VecDeque::new();
  for pkt in packets {
    pending.push_back(pkt.rec.as_ref().unwrap().as_ref().clone());
    assert!(matches!(
      dec.decode_packet(&pkt.data, &mut pending, w, h, sampling, depth, true),
      DecodeResult::Done
    ));
  }
  if !pending.is_empty() {
    assert!(matches!(
      dec.decode_packet(&[], &mut pending, w, h, sampling, depth, true),
      DecodeResult::Done
    ));
  }
  assert!(pending.is_empty());
}

fn reconstruction<T: Pixel>(decoder: &str, depth: usize, speed: u8) {
  let (w, h) = (32, 24);
  for sampling in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
    for q in [32, 128, 224] {
      for frames in [1, 5] {
        let mut enc = settings(speed, q, depth, sampling, w, h);
        enc.filter_intra = true;
        enc.still_picture = frames == 1;
        let packets = encode::<T>(enc, frames);
        verify_packets(decoder, &packets, w, h, sampling, depth);
      }
    }
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn filter_intra_8bit_speed0(decoder: &str) {
  reconstruction::<u8>(decoder, 8, 0);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn filter_intra_8bit_speed6(decoder: &str) {
  reconstruction::<u8>(decoder, 8, 6);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn filter_intra_10bit_speed0(decoder: &str) {
  reconstruction::<u16>(decoder, 10, 0);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn filter_intra_10bit_speed6(decoder: &str) {
  reconstruction::<u16>(decoder, 10, 6);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn filter_intra_psnr_422(decoder: &str) {
  let (w, h) = (24, 24);
  let sampling = ChromaSampling::Cs422;
  let mut cfg = settings(6, 128, 10, sampling, w, h);
  cfg.filter_intra = true;
  cfg.tune = crate::encoder::Tune::Psnr;
  cfg.speed_settings.transform.tx_domain_distortion = true;
  cfg.speed_settings.transform.tx_domain_rate = false;
  let exact = encode::<u16>(cfg.clone(), 5);
  cfg.speed_settings.transform.tx_domain_rate = true;
  let estimated = encode::<u16>(cfg, 5);
  verify_packets(decoder, &estimated, w, h, sampling, 10);
  verify_packets(decoder, &exact, w, h, sampling, 10);
}

fn filter_intra_10bit_444_modes(decoder: &str) -> [usize; 5] {
  let mut all = [0; 5];
  let (w, h) = (97, 73);
  let sampling = ChromaSampling::Cs444;
  for tune in [crate::encoder::Tune::Psychovisual, crate::encoder::Tune::Psnr]
  {
    let mut enc = settings(2, 128, 10, sampling, w, h);
    enc.tune = tune;
    enc.speed_settings.transform.tx_domain_distortion = true;
    enc.filter_intra = true;
    enc.speed_settings.transform.rdo_tx_decision = true;
    let packets = encode_with::<u16>(enc, 5, |x, y, p, t, depth| {
      let luma = texture(x, y, 0, t, depth);
      match p {
        0 => luma,
        1 => 96 + luma * 3 / 4,
        _ => 850 - luma / 2,
      }
    });
    verify_packets(decoder, &packets, w, h, sampling, 10);
    let mut counts = [0; 5];
    let mut cfl = 0;
    let mut split = 0;
    for packet in packets {
      cfl += packet.enc_stats.filter_intra_cfl_blocks;
      split += packet.enc_stats.filter_intra_split_blocks;
      for (total, count) in
        counts.iter_mut().zip(packet.enc_stats.filter_intra_blocks)
      {
        *total += count;
      }
    }
    eprintln!(
    "10-bit 4:4:4 {tune:?} filtered modes {counts:?}, CfL {cfl}, split {split}"
  );
    assert!(cfl > 0, "expected a filtered block with nonzero CfL alpha");
    assert!(split > 0, "expected a split-transform filtered block");
    for (total, count) in all.iter_mut().zip(counts) {
      *total += count;
    }
  }
  all
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn filter_intra_size_and_psnr(decoder: &str) {
  let (w, h) = (192, 144);
  let sampling = ChromaSampling::Cs420;
  let mut enc = settings(0, 128, 8, sampling, w, h);
  enc.still_picture = true;
  let start = Instant::now();
  let off = encode::<u8>(enc.clone(), 1);
  let off_time = start.elapsed();
  enc.filter_intra = true;
  let start = Instant::now();
  let on = encode::<u8>(enc.clone(), 1);
  let on_time = start.elapsed();
  verify_packets(decoder, &on, w, h, sampling, 8);
  let (off_size, off_psnr) = metrics(&off, w, h);
  let (on_size, on_psnr) = metrics(&on, w, h);
  eprintln!("filter_intra off {off_size} bytes {off_psnr:.5} dB {off_time:?}, on {on_size} bytes {on_psnr:.5} dB {on_time:?}");
  let mut modes = on[0].enc_stats.filter_intra_blocks;
  eprintln!("final filter-intra blocks by mode {modes:?}");
  assert!(modes.iter().filter(|&&n| n > 0).count() >= 3);
  // A finer quantizer keeps the sharper diagonal ridges, where D157 can win.
  enc.quantizer = 48;
  let fine = encode::<u8>(enc, 1);
  verify_packets(decoder, &fine, w, h, sampling, 8);
  let fine_modes = fine[0].enc_stats.filter_intra_blocks;
  eprintln!("q48 filter-intra blocks by mode {fine_modes:?}");
  for (total, count) in modes.iter_mut().zip(fine_modes) {
    *total += count;
  }
  let high_depth = filter_intra_10bit_444_modes(decoder);
  assert!(modes.iter().zip(high_depth).all(|(&a, b)| a + b > 0),
    "expected all five modes across the still and 10-bit fixtures: {modes:?}, {high_depth:?}");
  assert!(on_size <= off_size && on_psnr >= off_psnr - 0.05);
}
