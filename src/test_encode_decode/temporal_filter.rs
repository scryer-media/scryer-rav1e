use super::*;

const W: usize = 131;
const H: usize = 133;
const FRAMES: usize = 9;

fn clean(x: usize, y: usize, t: usize, p: usize) -> u8 {
  let a = x + 2 * t;
  (54 + (a / 17 + y / 15) % 2 * 64 + (a + 2 * y + 9 * p) % 45) as u8
}

fn encode<T: Pixel>(
  enabled: bool, depth: usize, sampling: ChromaSampling, speed: u8,
  tiles: usize, quantizer: usize,
) -> (Vec<Packet<T>>, u64, usize) {
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.width = W;
  enc.height = H;
  enc.bit_depth = depth;
  enc.chroma_sampling = sampling;
  enc.quantizer = quantizer;
  enc.min_key_frame_interval = 60;
  enc.max_key_frame_interval = 60;
  enc.tile_cols = tiles;
  enc.tile_rows = tiles;
  enc.temporal_filter = enabled;
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(1)
    .new_context::<T>()
    .unwrap();
  let mut rng = ChaChaRng::from_seed([57; 32]);
  let mut originals = Vec::new();
  let planes = if sampling == ChromaSampling::Cs400 { 1 } else { 3 };
  for t in 0..FRAMES {
    let mut frame = ctx.new_frame();
    for (p, plane) in frame.planes[..planes].iter_mut().enumerate() {
      let (xd, yd, stride) =
        (plane.cfg.xdec, plane.cfg.ydec, plane.cfg.stride);
      let (w, h) = (W.div_ceil(1 << xd), H.div_ceil(1 << yd));
      for (y, row) in
        plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
      {
        for (x, v) in row[..w].iter_mut().enumerate() {
          let noisy = i32::from(clean(x << xd, y << yd, t, p))
            + rng.random_range(-14..=14);
          *v = T::cast_from((noisy as u16) << (depth - 8));
        }
      }
    }
    originals.push(frame.clone());
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();
  let mut packets = Vec::new();
  let mut hidden = false;
  let mut sse = 0;
  let mut samples = 0;
  loop {
    match ctx.receive_packet() {
      Ok(pkt) => {
        let t = pkt.input_frameno as usize;
        let source = pkt.source.as_ref().unwrap();
        for (p, plane) in source.planes[..planes].iter().enumerate() {
          let cfg = &plane.cfg;
          let original = &originals[t].planes[p];
          let (w, h) = (W.div_ceil(1 << cfg.xdec), H.div_ceil(1 << cfg.ydec));
          for y in 0..h {
            assert_eq!(
              &plane.data_origin()[y * cfg.stride..][..w],
              &original.data_origin()[y * original.cfg.stride..][..w],
              "source frame {t}, plane {p}, row {y}"
            );
          }
        }
        let rec = pkt.rec.as_ref().unwrap();
        for (p, plane) in rec.planes[..planes].iter().enumerate() {
          let (xd, yd, stride) =
            (plane.cfg.xdec, plane.cfg.ydec, plane.cfg.stride);
          let (w, h) = (W.div_ceil(1 << xd), H.div_ceil(1 << yd));
          for y in 0..h {
            for x in 0..w {
              let diff = i32::cast_from(plane.data_origin()[y * stride + x])
                - (i32::from(clean(x << xd, y << yd, t, p)) << (depth - 8));
              sse += (i64::from(diff) * i64::from(diff)) as u64;
              samples += 1;
            }
          }
        }
        packets.push(pkt);
      }
      Err(EncoderStatus::Encoded) => hidden = true,
      Err(EncoderStatus::LimitReached) => break,
      Err(e) => panic!("unexpected encoder status {e:?}"),
    }
  }
  assert!(hidden);
  assert_eq!(packets.len(), FRAMES);
  (packets, sse, samples)
}

fn verify<T: Pixel>(decoder: &str, depth: usize, sampling: ChromaSampling) {
  for speed in [2, 6] {
    for tiles in [1, 2] {
      let (packets, ..) =
        encode::<T>(true, depth, sampling, speed, tiles, 110);
      let mut dec = get_decoder::<T>(decoder, W, H);
      let mut rec = VecDeque::new();
      for pkt in packets {
        rec.push_back(pkt.rec.as_deref().unwrap().clone());
        assert!(matches!(
          dec.decode_packet(&pkt.data, &mut rec, W, H, sampling, depth, true),
          DecodeResult::Done
        ));
      }
      if !rec.is_empty() {
        assert!(matches!(
          dec.decode_packet(&[], &mut rec, W, H, sampling, depth, true),
          DecodeResult::Done
        ));
      }
      assert!(rec.is_empty());
    }
  }
}

macro_rules! test_format {
  ($name:ident,$pixel:ty,$depth:literal,$sampling:ident) => {
    #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
    #[cfg_attr(
      feature = "decode_test_dav1d",
      interpolate_test(dav1d, "dav1d")
    )]
    fn $name(decoder: &str) {
      verify::<$pixel>(decoder, $depth, ChromaSampling::$sampling);
    }
  };
}

test_format!(temporal_filter_reordered_8b_420, u8, 8, Cs420);
test_format!(temporal_filter_reordered_8b_444, u8, 8, Cs444);
test_format!(temporal_filter_reordered_10b_420, u16, 10, Cs420);
test_format!(temporal_filter_reordered_10b_444, u16, 10, Cs444);
test_format!(temporal_filter_reordered_12b_422, u16, 12, Cs422);
test_format!(temporal_filter_reordered_8b_mono, u8, 8, Cs400);

#[test]
fn temporal_filter_noisy_motion_size_and_clean_psnr() {
  let measure = |enabled, quantizer| {
    let (packets, sse, samples) =
      encode::<u8>(enabled, 8, ChromaSampling::Cs420, 2, 1, quantizer);
    let size = packets.iter().map(|p| p.data.len()).sum::<usize>();
    let psnr = 10.0 * (255.0f64.powi(2) * samples as f64 / sse as f64).log10();
    (size, psnr)
  };
  let (off, on) = (measure(false, 110), measure(true, 110));
  eprintln!(
    "moving noise Q110, bytes and clean PSNR-YUV: off {off:?}, on {on:?}"
  );
  // At this noise level and quantizer the reference strength filters luma
  // lightly and chroma, with twice the decay control, strongly. Measure the
  // clean error over every plane, then also against the unfiltered curve at
  // equal size, between the quantizers that bracket the filtered size.
  assert!(on.0 < off.0 && on.1 >= off.1);
  let mut upper = off;
  let mut quantizer = 110;
  let lower = loop {
    quantizer += 4;
    let point = measure(false, quantizer);
    if point.0 <= on.0 {
      break point;
    }
    upper = point;
  };
  let log_size = |bytes: usize| (bytes as f64).ln();
  let t = (log_size(on.0) - log_size(lower.0))
    / (log_size(upper.0) - log_size(lower.0));
  let off_at_size = lower.1 + t * (upper.1 - lower.1);
  eprintln!("unfiltered curve at {} bytes: {off_at_size:.5} dB", on.0);
  assert!(on.1 > off_at_size);
}
