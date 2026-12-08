use super::*;
use crate::prelude::{FrameType, Tune};

fn pan<T: Pixel>(
  frame: &mut Frame<T>, w: usize, h: usize, n: usize, depth: usize,
) {
  // Sample a smooth textured surface analytically at each frame's subpixel
  // location. Chroma planes sample the same surface at their own spacing.
  let scale = ((1 << depth) - 1) as f64 / 255.0;
  for (p, plane) in frame.planes.iter_mut().enumerate() {
    let (xd, yd, stride) = (plane.cfg.xdec, plane.cfg.ydec, plane.cfg.stride);
    for (y, row) in plane
      .data_origin_mut()
      .chunks_mut(stride)
      .take(h.div_ceil(1 << yd))
      .enumerate()
    {
      for (x, pix) in row[..w.div_ceil(1 << xd)].iter_mut().enumerate() {
        let x = (x << xd) as f64 + n as f64 * 3.0 / 8.0;
        let y = (y << yd) as f64 - n as f64 / 8.0;
        let phase = p as f64 * 0.7;
        let value = 126.0
          + 41.0 * (x * 0.31 + y * 0.07 + phase).sin()
          + 32.0 * (y * 0.39 - x * 0.12).cos()
          + 25.0 * ((x + y) * 0.59 + phase).sin()
          + 18.0 * ((0.042 * x).cos() * 9.0 + y * 0.12).cos();
        *pix = T::cast_from((value * scale).round() as u16);
      }
    }
    plane.pad(w, h);
  }
}

struct Metrics {
  bytes: usize,
  psnr: f64,
  coded: [usize; 2],
  compound: usize,
}

fn encode<T: Pixel>(
  enc: EncoderConfig, frames: usize, decoder: Option<&str>,
) -> Metrics {
  let (w, h, cs, depth) =
    (enc.width, enc.height, enc.chroma_sampling, enc.bit_depth);
  let force = enc.forced_eighth_pel;
  let enabled = enc.eighth_pel;
  let reordered = !enc.low_latency;
  let mut decoder = decoder.map(|name| get_decoder::<T>(name, w, h));
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(1)
    .new_context::<T>()
    .unwrap();
  let mut source = Vec::new();
  for n in 0..frames {
    let mut frame = ctx.new_frame();
    pan(&mut frame, w, h, n, depth);
    let frame = std::sync::Arc::new(frame);
    ctx.send_frame(frame.clone()).unwrap();
    source.push(frame);
  }
  ctx.flush();
  let (mut bytes, mut samples, mut sse) = (32, 0usize, 0u64);
  let (mut shown, mut hidden, mut high, mut compound) = (0, 0, 0, 0);
  let mut coded = [0; 2];
  let mut fifo = VecDeque::new();
  loop {
    let pkt = match ctx.receive_packet() {
      Ok(pkt) => pkt,
      Err(EncoderStatus::Encoded) => {
        hidden += 1;
        continue;
      }
      Err(EncoderStatus::LimitReached) => break,
      Err(e) => panic!("encode failed: {e:?}"),
    };
    assert_eq!(pkt.input_frameno as usize, shown);
    assert_eq!(pkt.frame_type == FrameType::KEY, shown == 0);
    if let Some(hp) = pkt.enc_stats.high_precision_mv {
      let refs = pkt.enc_stats.reference_hp_areas;
      let area: Vec<_> = refs.into_iter().flatten().map(usize::from).collect();
      let reference_pct = area.iter().sum::<usize>() / area.len().max(1);
      let normal = w * h < 0xa1400
        && (pkt.qp < 128 || pkt.qp < 196 && reference_pct > 50);
      let want = force.map_or(normal, |v| v[shown % 2]);
      assert_eq!(
        hp,
        enabled && want,
        "frame {shown}, quantizer index {}",
        pkt.qp
      );
      high += usize::from(hp);
      if !hp {
        assert_eq!(pkt.enc_stats.coded_mv_counts[1], 0);
      }
    }
    shown += 1;
    compound += pkt.enc_stats.compound_mv_blocks;
    for (sum, n) in coded.iter_mut().zip(pkt.enc_stats.coded_mv_counts) {
      *sum += n;
    }
    bytes += 12 + pkt.data.len();
    let rec = pkt.rec.unwrap();

    for (a, b) in
      source[pkt.input_frameno as usize].planes.iter().zip(&rec.planes)
    {
      let pw = w.div_ceil(1 << a.cfg.xdec);
      let ph = h.div_ceil(1 << a.cfg.ydec);
      samples += pw * ph;
      for (a, b) in a
        .data_origin()
        .chunks(a.cfg.stride)
        .zip(b.data_origin().chunks(b.cfg.stride))
        .take(ph)
      {
        for (&v, &r) in a[..pw].iter().zip(&b[..pw]) {
          let d = i32::cast_from(v) - i32::cast_from(r);
          sse += (d * d) as u64;
        }
      }
    }
    if let Some(dec) = &mut decoder {
      fifo.push_back((*rec).clone());
      assert!(matches!(
        dec.decode_packet(&pkt.data, &mut fifo, w, h, cs, depth, true),
        DecodeResult::Done
      ));
    }
  }
  assert_eq!(shown, frames);
  if reordered {
    assert!(hidden > 0);
  }
  if enabled && force == Some([true; 2]) {
    assert!(high > 0);
  }
  if enabled && !reordered && force == Some([true, false]) {
    assert_eq!(high, (frames - 1) / 2);
  }
  if let Some(dec) = &mut decoder {
    if !fifo.is_empty() {
      assert!(matches!(
        dec.decode_packet(&[], &mut fifo, w, h, cs, depth, true),
        DecodeResult::Done
      ));
    }
    assert!(fifo.is_empty());
  }
  let peak = ((1 << depth) - 1) as f64;
  Metrics {
    bytes,
    psnr: 10.0 * (peak * peak * samples as f64 / sse as f64).log10(),
    coded,
    compound,
  }
}

fn config(speed: u8, w: usize, h: usize, q: usize) -> EncoderConfig {
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.width = w;
  enc.height = h;
  enc.quantizer = q;
  enc.min_key_frame_interval = 64;
  enc.max_key_frame_interval = 64;
  enc.tune = Tune::Psnr;
  enc.eighth_pel = true;
  enc
}

fn forced<T: Pixel>(decoder: &str, depth: usize) {
  let mut odd = 0;
  let mut compound = 0;
  for speed in [0, 2, 6] {
    for cs in
      [ChromaSampling::Cs420, ChromaSampling::Cs422, ChromaSampling::Cs444]
    {
      for tiles in [1, 2] {
        // 4:2:2 tile widths align to a pair of superblocks.
        let (w, h) = if tiles == 1 {
          (64, 48)
        } else if cs == ChromaSampling::Cs422 {
          (192, 80)
        } else {
          (80, 80)
        };
        let mut enc = config(speed, w, h, 172);
        enc.chroma_sampling = cs;
        enc.bit_depth = depth;
        enc.tile_cols = tiles;
        enc.tile_rows = tiles;
        enc.forced_eighth_pel =
          Some(if tiles == 1 { [true; 2] } else { [false, true] });
        let result = encode::<T>(enc, 9, Some(decoder));
        odd += result.coded[1];
        compound += result.compound;
      }
    }
  }
  assert!(odd > 0, "no coded eighth-pel vectors");
  assert!(compound > 0, "no compound blocks");
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn forced_eighth_pel_8bit(decoder: &str) {
  forced::<u8>(decoder, 8);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn forced_eighth_pel_10bit(decoder: &str) {
  forced::<u16>(decoder, 10);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn eighth_pel_frame_decision(decoder: &str) {
  for q in [40, 110, 190] {
    encode::<u8>(config(6, 80, 64, q), 9, Some(decoder));
  }
  let mut alternating = config(6, 80, 64, 172);
  alternating.low_latency = true;
  alternating.forced_eighth_pel = Some([true, false]);
  encode::<u8>(alternating, 9, Some(decoder));
}

#[test]
fn eighth_pel_size_and_quality() {
  for q in [40, 110, 190] {
    let mut enc = config(6, 128, 96, q);
    enc.low_latency = true;
    enc.eighth_pel = false;
    let off = encode::<u8>(enc.clone(), 13, None);
    enc.eighth_pel = true;
    let on = encode::<u8>(enc, 13, None);
    eprintln!("Q{q}: off {} bytes {:.5} dB, on {} bytes {:.5} dB, {} odd of {} coded vectors",off.bytes,off.psnr,on.bytes,on.psnr,on.coded[1],on.coded.iter().sum::<usize>());
    assert_eq!(off.coded[1], 0);
    if q == 40 {
      assert!(on.coded[1] > 0);
      // Fewer bytes, and any PSNR loss smaller than one dB per halving of
      // the size, which is far below the usual rate-distortion slope.
      let saved = (off.bytes as f64 / on.bytes as f64).log2();
      assert!(
        (on.bytes <= off.bytes && on.psnr > off.psnr)
          || (on.bytes < off.bytes && off.psnr - on.psnr <= saved.max(0.02))
      );
    }
  }
}
