use super::*;
use crate::data::FrameType;
use crate::encoder::Tune;

#[derive(Copy, Clone, Debug)]
enum Clip {
  Pan,
  Skyline { q: usize, grain: bool, size: (usize, usize) },
  IntegerPatches,
  FractionalPatches,
}

const WIDTH: usize = 96;
const HEIGHT: usize = 64;

// Bilinear samples of crisp rooflines moving 3/4 pixel horizontally and
// 1/4 pixel vertically per frame, measured in luma sample coordinates.
fn skyline<T: Pixel>(
  frame: &mut Frame<T>, number: usize, depth: usize, grain: bool,
  size: (usize, usize),
) {
  let mut rng = ChaChaRng::seed_from_u64(number as u64);
  let colours =
    [[192, 148, 101], [66, 119, 143], [109, 103, 152], [215, 103, 136]];
  for (p, plane) in frame.planes.iter_mut().enumerate() {
    let (stride, xd, yd) = (plane.cfg.stride, plane.cfg.xdec, plane.cfg.ydec);
    for (y, row) in
      plane.data_origin_mut().chunks_mut(stride).take(size.1 >> yd).enumerate()
    {
      for (x, pixel) in row[..size.0 >> xd].iter_mut().enumerate() {
        let sample = |x: usize, y: usize| {
          let building = x / 19;
          let roof = 12 + (building * 11 + 7) % 25;
          let colour = if y < roof {
            0
          } else if x % 19 > 2 && x % 6 < 3 && (y - roof) % 8 < 4 {
            3
          } else {
            1 + building % 2
          };
          colours[colour][p]
        };
        let (u, v) = (4 * (x << xd) + 3 * number, 4 * (y << yd) + number);
        let (x, y) = (u / 4, v / 4);
        let (fx, fy) = ((u % 4) as i32, (v % 4) as i32);
        let a = (4 - fx) * sample(x, y) + fx * sample(x + 1, y);
        let b = (4 - fx) * sample(x, y + 1) + fx * sample(x + 1, y + 1);
        let value = ((4 - fy) * a + fy * b + 8) / 16;
        let noise = if grain { rng.random_range(-20..=20) } else { 0 };
        *pixel = T::cast_from(((value + noise) << (depth - 8)) as u16);
      }
    }
  }
}

fn moving_frame<T: Pixel>(frame: &mut Frame<T>, number: usize, depth: usize) {
  use std::f64::consts::TAU;
  // Translate a continuous texture with independent high spatial frequencies.
  // Different orientations in each quadrant expose both filter directions.
  let dx = number as f64 * 1.375;
  let dy = number as f64 * 0.625;
  for (p, plane) in frame.planes.iter_mut().enumerate() {
    let cfg = &plane.cfg;
    let (stride, xd, yd) = (cfg.stride, cfg.xdec, cfg.ydec);
    let (width, height) = (WIDTH >> xd, HEIGHT >> yd);
    for (y, row) in
      plane.data_origin_mut().chunks_mut(stride).take(height).enumerate()
    {
      for (x, pixel) in row[..width].iter_mut().enumerate() {
        let x = ((x << xd) as f64 - dx).rem_euclid(WIDTH as f64);
        let y = ((y << yd) as f64 - dy).rem_euclid(HEIGHT as f64);
        let phase = 0.4 * p as f64;
        let fx = if x < WIDTH as f64 / 2.0 { 0.12 } else { 0.39 };
        let fy = if y < HEIGHT as f64 / 2.0 { 0.08 } else { 0.35 };
        let a = (TAU * fx * x + phase).sin();
        let b = (TAU * fy * y - phase).cos();
        let c = (TAU * (0.037 * x + 0.073 * y) + phase).cos();
        let value = 0.5 + 0.24 * a + 0.13 * b + 0.08 * a * b + 0.05 * c;
        *pixel =
          T::cast_from((value * ((1 << depth) - 1) as f64).round() as u16);
      }
    }
  }
}

// Each 32×32 patch moves by its own eighth-pixel displacement per frame.
fn patch_frame<T: Pixel>(
  frame: &mut Frame<T>, number: usize, depth: usize, motions: [(i32, i32); 4],
) {
  let t = number as i32;
  for (p, plane) in frame.planes.iter_mut().enumerate() {
    let cfg = &plane.cfg;
    let (stride, xd, yd) = (cfg.stride, cfg.xdec, cfg.ydec);
    let (w, h) = (192 >> xd, 160 >> yd);
    for (y, row) in
      plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
    {
      for (x, pixel) in row[..w].iter_mut().enumerate() {
        let (x, y) = ((x << xd) as i32, (y << yd) as i32);
        let (dx, dy) = motions[((x / 32 + 3 * (y / 32)) % 4) as usize];
        let (u, v) = (8 * x + dx * t, 8 * y + dy * t);
        let (fx, fy) = (u.rem_euclid(8), v.rem_euclid(8));
        let (u, v) = (u.div_euclid(8), v.div_euclid(8));
        let texture = |a: i32, b: i32| {
          let detail = (a.div_euclid(7) ^ b.div_euclid(3) ^ p as i32) & 1;
          ((13 * a + 5 * b) & 127) + 56 * detail + 24
        };
        let top = (8 - fx) * texture(u, v) + fx * texture(u + 1, v);
        let bottom = (8 - fx) * texture(u, v + 1) + fx * texture(u + 1, v + 1);
        let value = ((8 - fy) * top + fy * bottom + 32) / 64;
        *pixel = T::cast_from((value << (depth - 8)) as u16);
      }
    }
  }
}

struct ClipResult {
  ivf_bytes: usize,
  psnr: f64,
  pair_mask: u16,
  inferred_global_modes: u8,
  frame_counts: [usize; 4],
}

fn encode_clip<T: Pixel>(
  clip: Clip, speed: u8, depth: usize, sampling: ChromaSampling,
  enabled: bool, tune: Tune, decoder: Option<&str>,
) -> ClipResult {
  let (width, height, frames, quantizer) = match clip {
    Clip::Pan => (WIDTH, HEIGHT, 13, 72),
    Clip::Skyline { q, size: (w, h), .. } => (w, h, 17, q),
    Clip::IntegerPatches => (192, 160, 17, 64),
    Clip::FractionalPatches => (192, 160, 17, 72),
  };
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.width = width;
  enc.height = height;
  enc.quantizer = quantizer;
  enc.tune = tune;
  enc.bit_depth = depth;
  enc.chroma_sampling = sampling;
  enc.low_latency = false;
  enc.min_key_frame_interval = 64;
  enc.max_key_frame_interval = 64;
  enc.switchable_filters = enabled;
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(2)
    .new_context::<T>()
    .unwrap();
  let mut dec = decoder.map(|name| get_decoder::<T>(name, width, height));
  let mut fifo = VecDeque::new();
  let mut inputs = Vec::new();
  for n in 0..frames {
    let mut frame = ctx.new_frame();
    match clip {
      Clip::Pan => moving_frame(&mut frame, n, depth),
      Clip::Skyline { grain, size, .. } => {
        skyline(&mut frame, n, depth, grain, size)
      }
      Clip::IntegerPatches => patch_frame(
        &mut frame,
        n,
        depth,
        [(0, 0), (16, 0), (0, -24), (-8, 16)],
      ),
      Clip::FractionalPatches => {
        patch_frame(&mut frame, n, depth, [(0, 0), (9, 3), (-5, 11), (-15, 7)])
      }
    }
    inputs.push(frame.clone());
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();

  let mut shown = 0;
  let mut inter = 0;
  // IVF has a 32-byte file header and a 12-byte header for each packet.
  let mut ivf_bytes = 32;
  let mut squared_error = 0u64;
  let mut samples = 0usize;
  let mut pair_mask = 0;
  let mut compound_mask = 0;
  let mut inferred_global_modes = 0;
  let mut frame_counts = [0; 4];
  loop {
    let pkt = match ctx.receive_packet() {
      Ok(pkt) => pkt,
      Err(EncoderStatus::Encoded) => continue,
      Err(EncoderStatus::LimitReached) => break,
      Err(err) => panic!("encoder failed: {err}"),
    };
    assert_eq!(pkt.input_frameno as usize, shown);
    inter += usize::from(pkt.frame_type == FrameType::INTER);
    shown += 1;
    ivf_bytes += 12 + pkt.data.len();
    let [single, compound] = pkt.enc_stats.interp_filter_masks;
    pair_mask |= single | compound;
    compound_mask |= compound;
    inferred_global_modes |= pkt.enc_stats.inferred_global_modes;
    for (count, n) in
      frame_counts.iter_mut().zip(pkt.enc_stats.interp_frame_counts)
    {
      *count += n;
    }
    let rec = pkt.rec.unwrap();
    let source = &inputs[pkt.input_frameno as usize];
    for (src, dst) in source.planes.iter().zip(&rec.planes) {
      let (w, h) = (width >> src.cfg.xdec, height >> src.cfg.ydec);
      let orig = src.data_origin().chunks(src.cfg.stride);
      let recon = dst.data_origin().chunks(dst.cfg.stride);
      for (a, b) in orig.zip(recon).take(h) {
        for (&x, &y) in a[..w].iter().zip(&b[..w]) {
          let diff = i32::cast_from(x) - i32::cast_from(y);
          squared_error += (diff * diff) as u64;
        }
      }
      samples += w * h;
    }
    if let Some(dec) = &mut dec {
      fifo.push_back((*rec).clone());
      assert!(matches!(
        dec.decode_packet(
          &pkt.data, &mut fifo, width, height, sampling, depth, true
        ),
        DecodeResult::Done
      ));
    }
  }
  assert_eq!(shown, frames);
  assert!(inter > frames / 2);
  if !matches!(clip, Clip::Skyline { .. }) {
    assert_ne!(compound_mask, 0, "clip did not exercise compound prediction");
  }
  if let Some(dec) = &mut dec {
    if !fifo.is_empty() {
      assert!(matches!(
        dec.decode_packet(
          &[],
          &mut fifo,
          width,
          height,
          sampling,
          depth,
          true
        ),
        DecodeResult::Done
      ));
    }
    assert!(fifo.is_empty(), "decoder omitted {} frames", fifo.len());
  }
  let peak = ((1 << depth) - 1) as f64;
  let psnr =
    10.0 * (peak * peak * samples as f64 / squared_error as f64).log10();
  ClipResult {
    ivf_bytes,
    psnr,
    pair_mask,
    inferred_global_modes,
    frame_counts,
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn switchable_interpolation_reconstruction(decoder: &str) {
  for speed in [0, 6] {
    for sampling in
      [ChromaSampling::Cs420, ChromaSampling::Cs422, ChromaSampling::Cs444]
    {
      encode_clip::<u8>(
        Clip::Pan,
        speed,
        8,
        sampling,
        true,
        Tune::Psychovisual,
        Some(decoder),
      );
      encode_clip::<u16>(
        Clip::Pan,
        speed,
        10,
        sampling,
        true,
        Tune::Psychovisual,
        Some(decoder),
      );
    }
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn switchable_interpolation_identity_global(decoder: &str) {
  let result = encode_clip::<u8>(
    Clip::IntegerPatches,
    6,
    8,
    ChromaSampling::Cs420,
    true,
    Tune::Psychovisual,
    Some(decoder),
  );
  assert_eq!(
    result.inferred_global_modes, 3,
    "expected both GLOBALMV and GLOBAL_GLOBALMV"
  );
}

#[test]
fn switchable_interpolation_size_and_psnr() {
  for grain in [false, true] {
    for q in [60, 100, 150] {
      let clip = Clip::Skyline { q, grain, size: (192, 128) };
      let encode = |on| {
        encode_clip::<u8>(
          clip,
          2,
          8,
          ChromaSampling::Cs420,
          on,
          Tune::Psychovisual,
          None,
        )
      };
      let off = encode(false);
      let on = encode(true);
      eprintln!("{clip:?}: off {} bytes {:.5} dB, on {} bytes {:.5} dB, frame modes {:?}", off.ivf_bytes, off.psnr, on.ivf_bytes, on.psnr, on.frame_counts);
      if !grain {
        assert!(on.ivf_bytes <= off.ivf_bytes && on.psnr >= off.psnr);
      }
    }
  }
}

#[test]
fn switchable_interpolation_compact_matched_quality() {
  for q in [60, 100, 150] {
    let encode = |q, on| {
      encode_clip::<u8>(
        Clip::Skyline { q, grain: false, size: (WIDTH, HEIGHT) },
        6,
        8,
        ChromaSampling::Cs420,
        on,
        Tune::Psychovisual,
        None,
      )
    };
    let off = encode(q, false);
    let mut on = encode(q, true);
    eprintln!(
      "compact Q{q}: {} -> {} bytes, {:.5} -> {:.5} dB",
      off.ivf_bytes, on.ivf_bytes, off.psnr, on.psnr
    );
    // At a fixed quantizer the smaller stream can also have lower PSNR.
    // Compare actual streams at or above the reference quality.
    let mut matched_q = q;
    while on.psnr < off.psnr && matched_q > 0 && on.ivf_bytes <= off.ivf_bytes
    {
      matched_q -= 1;
      on = encode(matched_q, true);
    }
    assert!(
      on.ivf_bytes <= off.ivf_bytes && on.psnr >= off.psnr,
      "compact Q{q} vs Q{matched_q}: {} -> {} bytes, {:.5} -> {:.5} dB",
      off.ivf_bytes,
      on.ivf_bytes,
      off.psnr,
      on.psnr
    );
  }
}

#[test]
fn switchable_interpolation_fractional_motion() {
  for (clip, tune) in
    [(Clip::FractionalPatches, Tune::Psychovisual), (Clip::Pan, Tune::Psnr)]
  {
    let off =
      encode_clip::<u8>(clip, 6, 8, ChromaSampling::Cs420, false, tune, None);
    let on =
      encode_clip::<u8>(clip, 6, 8, ChromaSampling::Cs420, true, tune, None);
    eprintln!(
      "{clip:?}, {tune:?} tuning, Q72. Fixed {} IVF bytes, {:.4} dB. \
       Switchable {} IVF bytes, {:.4} dB, {} signaled filter pairs.",
      off.ivf_bytes,
      off.psnr,
      on.ivf_bytes,
      on.psnr,
      on.pair_mask.count_ones()
    );
    assert_eq!(off.pair_mask, 1);
    assert!(on.pair_mask.count_ones() >= 4);
    assert_ne!(on.pair_mask & !0b1_0001_0001, 0);
    assert!(on.ivf_bytes < off.ivf_bytes);
    assert!(on.psnr >= off.psnr - 0.05);
  }
}
