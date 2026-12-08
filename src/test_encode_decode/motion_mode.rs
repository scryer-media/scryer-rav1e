use super::*;

// Square patches, each moving by its own eighth-pixel displacement per frame,
// so blocks along patch edges see neighbours with different motion. The
// whole picture also zooms and turns slightly about its centre, which local
// warped motion can follow.
fn patch_frame<T: Pixel>(
  frame: &mut Frame<T>, number: usize, depth: usize, size: (usize, usize),
) {
  const MOTIONS: [(i32, i32); 4] = [(0, 0), (11, 3), (-5, 13), (-17, 7)];
  let t = number as i32;
  for (p, plane) in frame.planes.iter_mut().enumerate() {
    let cfg = &plane.cfg;
    let (stride, xd, yd) = (cfg.stride, cfg.xdec, cfg.ydec);
    let (w, h) = (size.0 >> xd, size.1 >> yd);
    for (y, row) in
      plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
    {
      for (x, pixel) in row[..w].iter_mut().enumerate() {
        let (x, y) = ((x << xd) as i32, (y << yd) as i32);
        let (dx, dy) = MOTIONS[((x / 24 + 3 * (y / 24)) % 4) as usize];
        let (cx, cy) = (x - 88, y - 72);
        let u = 8 * x + dx * t + (cx + cy) * t / 8;
        let v = 8 * y + dy * t + (cy - cx) * t / 8;
        let (fx, fy) = (u.rem_euclid(8), v.rem_euclid(8));
        let (u, v) = (u.div_euclid(8), v.div_euclid(8));
        let texture = |a: i32, b: i32| {
          let detail = (a.div_euclid(5) ^ b.div_euclid(3) ^ p as i32) & 1;
          ((11 * a + 7 * b) & 127) + 56 * detail + 24
        };
        let top = (8 - fx) * texture(u, v) + fx * texture(u + 1, v);
        let bottom = (8 - fx) * texture(u, v + 1) + fx * texture(u + 1, v + 1);
        let value = ((8 - fy) * top + fy * bottom + 32) / 64;
        *pixel = T::cast_from((value << (depth - 8)) as u16);
      }
    }
  }
}

/// Encode with OBMC and local warped motion, decode every packet and compare it
/// with the encoder's reconstruction. Returns the motion mode counts.
fn encode_decode<T: Pixel>(
  speed: u8, depth: usize, sampling: ChromaSampling, tiles: usize,
  extras: bool, decoder: &str,
) -> [usize; 3] {
  let (width, height, frames) = (176, 144, 9);
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.width = width;
  enc.height = height;
  enc.quantizer = 90;
  enc.bit_depth = depth;
  enc.chroma_sampling = sampling;
  enc.low_latency = false;
  enc.min_key_frame_interval = 64;
  enc.max_key_frame_interval = 64;
  enc.tiles = tiles;
  enc.motion_modes = true;
  if extras {
    enc.switchable_filters = true;
  }
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(2)
    .new_context::<T>()
    .unwrap();
  let mut dec = get_decoder::<T>(decoder, width, height);
  let mut fifo = VecDeque::new();
  for n in 0..frames {
    let mut frame = ctx.new_frame();
    patch_frame(&mut frame, n, depth, (width, height));
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();
  let mut counts = [0; 3];
  loop {
    let pkt = match ctx.receive_packet() {
      Ok(pkt) => pkt,
      Err(EncoderStatus::Encoded) => continue,
      Err(EncoderStatus::LimitReached) => break,
      Err(err) => panic!("encoder failed: {err}"),
    };
    for (c, n) in counts.iter_mut().zip(pkt.enc_stats.motion_mode_counts) {
      *c += n;
    }
    fifo.push_back((*pkt.rec.unwrap()).clone());
    assert!(matches!(
      dec.decode_packet(
        &pkt.data, &mut fifo, width, height, sampling, depth, true
      ),
      DecodeResult::Done
    ));
  }
  if !fifo.is_empty() {
    assert!(matches!(
      dec.decode_packet(&[], &mut fifo, width, height, sampling, depth, true),
      DecodeResult::Done
    ));
  }
  assert!(fifo.is_empty(), "decoder omitted {} frames", fifo.len());
  counts
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn motion_modes_reconstruction(decoder: &str) {
  for sampling in
    [ChromaSampling::Cs420, ChromaSampling::Cs422, ChromaSampling::Cs444]
  {
    for (speed, tiles, extras) in [(2, 1, false), (6, 4, true)] {
      let counts =
        encode_decode::<u8>(speed, 8, sampling, tiles, extras, decoder);
      eprintln!("8-bit {sampling:?} speed {speed} tiles {tiles}: {counts:?}");
      assert_ne!(counts[1], 0, "no block chose OBMC");
      assert_ne!(counts[2], 0, "no block chose warped motion");
      let counts =
        encode_decode::<u16>(speed, 10, sampling, tiles, extras, decoder);
      eprintln!("10-bit {sampling:?} speed {speed} tiles {tiles}: {counts:?}");
      assert_ne!(counts[1], 0, "no block chose OBMC");
      assert_ne!(counts[2], 0, "no block chose warped motion");
    }
  }
}
