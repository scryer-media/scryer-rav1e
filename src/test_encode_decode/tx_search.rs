use super::*;
use crate::api::SceneDetectionSpeed;

// Partial superblocks on the last row and column, so transform blocks meet
// the picture edge.
const WIDTH: usize = 168;
const HEIGHT: usize = 136;

// Regions that favour different transform types and sizes: horizontal and
// vertical stripes, a sharp checker, grain and a smooth ramp, all moving.
fn fill<T: Pixel>(frame: &mut Frame<T>, t: usize, depth: usize, seed: u8) {
  let mut rng = ChaChaRng::from_seed([seed; 32]);
  for (pli, plane) in frame.planes.iter_mut().enumerate() {
    let cfg = &plane.cfg;
    let (w, h, stride, xd, yd) =
      (cfg.width, cfg.height, cfg.stride, cfg.xdec, cfg.ydec);
    for (y, row) in
      plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
    {
      for (x, pixel) in row[..w].iter_mut().enumerate() {
        let (lx, ly) = ((x << xd) + 2 * t, (y << yd) + t);
        let v = match (lx / 40 + 2 * (ly / 40)) % 5 {
          0 => 40 + 150 * (ly / 3 % 2),
          1 => 40 + 150 * (lx / 5 % 2),
          2 => 30 + 180 * ((lx / 2 + ly / 2) % 2),
          3 => 60 + (lx + ly + 9 * pli) % 64 + rng.random_range(0..96),
          _ => 20 + (lx * 2 + ly + 31 * pli) % 200,
        };
        *pixel = T::cast_from((v << (depth - 8)) as u16);
      }
    }
  }
}

#[allow(clippy::too_many_arguments)]
fn packets<T: Pixel>(
  q: usize, depth: usize, sampling: ChromaSampling, tiles: usize, speed: u8,
  frames: usize, ext_partitions: bool, low_latency: bool,
) -> Vec<Packet<T>> {
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.width = WIDTH;
  enc.height = HEIGHT;
  enc.bit_depth = depth;
  enc.chroma_sampling = sampling;
  enc.quantizer = q;
  enc.min_key_frame_interval = 0;
  enc.max_key_frame_interval = 60;
  enc.tile_cols = tiles;
  enc.tile_rows = tiles;
  enc.low_latency = low_latency;
  enc.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  enc.ext_partitions = ext_partitions;
  enc.tx_search = true;
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(2)
    .new_context::<T>()
    .unwrap();
  for t in 0..frames {
    let mut frame = ctx.new_frame();
    fill(&mut frame, t, depth, 23);
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();
  let mut packets = Vec::new();
  loop {
    match ctx.receive_packet() {
      Ok(pkt) => packets.push(pkt),
      Err(EncoderStatus::Encoded) => {}
      Err(EncoderStatus::LimitReached) => break,
      Err(e) => panic!("unexpected encoder status {e:?}"),
    }
  }
  assert_eq!(packets.len(), frames);
  packets
}

fn verify<T: Pixel>(
  decoder: &str, packets: &[Packet<T>], sampling: ChromaSampling, depth: usize,
) {
  let mut dec = get_decoder::<T>(decoder, WIDTH, HEIGHT);
  let mut rec = VecDeque::new();
  for pkt in packets {
    rec.push_back(pkt.rec.as_deref().unwrap().clone());
    assert!(matches!(
      dec.decode_packet(
        &pkt.data, &mut rec, WIDTH, HEIGHT, sampling, depth, true,
      ),
      DecodeResult::Done
    ));
  }
  if !rec.is_empty() {
    assert!(matches!(
      dec.decode_packet(&[], &mut rec, WIDTH, HEIGHT, sampling, depth, true),
      DecodeResult::Done
    ));
  }
  assert!(rec.is_empty(), "decoder did not return every reconstructed frame");
}

fn reconstruction<T: Pixel>(
  decoder: &str, depth: usize, sampling: ChromaSampling,
) {
  // q 240 puts qp above 58, where the SAH depth band widens inter search.
  for q in [40, 128, 240] {
    for (tiles, ext, low_latency) in
      [(1, false, false), (2, false, true), (1, true, false)]
    {
      let packets =
        packets::<T>(q, depth, sampling, tiles, 2, 5, ext, low_latency);
      verify(decoder, &packets, sampling, depth);
    }
  }
}

macro_rules! test_tx_search {
  ($name:ident, $pixel:ty, $depth:expr, $sampling:ident) => {
    #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
    #[cfg_attr(
      feature = "decode_test_dav1d",
      interpolate_test(dav1d, "dav1d")
    )]
    fn $name(decoder: &str) {
      reconstruction::<$pixel>(decoder, $depth, ChromaSampling::$sampling);
    }
  };
}

test_tx_search!(tx_search_8b_420, u8, 8, Cs420);
test_tx_search!(tx_search_8b_444, u8, 8, Cs444);
test_tx_search!(tx_search_8b_422, u8, 8, Cs422);
test_tx_search!(tx_search_10b_420, u16, 10, Cs420);
test_tx_search!(tx_search_10b_444, u16, 10, Cs444);
