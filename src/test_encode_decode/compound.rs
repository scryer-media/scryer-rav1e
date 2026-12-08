use super::*;
use crate::api::config::SceneDetectionSpeed;
use crate::util::CastFromPrimitive;

#[derive(Clone, Copy)]
struct Clip {
  width: usize,
  height: usize,
  length: usize,
  depth: usize,
  speed: u8,
  q: usize,
  sampling: ChromaSampling,
  tiles: usize,
}

// Two textures moving in opposite directions, cross-faded over the clip,
// with a hard-edged sprite: averaging, weighted and masked blends all apply.
fn sample(x: usize, y: usize, p: usize, t: usize, length: usize) -> u16 {
  let a = |x: usize, y: usize| (x * 7 + y * 3 + (x / 9 ^ y / 7) * 19) % 200;
  let b = |x: usize, y: usize| (x * 5 + y * 11 + (x / 5 ^ y / 11) * 23) % 200;
  let va = a(x + t * 2, y + p * 3);
  let vb = b(x + 64 - t * 2, y + p * 5);
  let mixed = (va * (length - t) + vb * t) / length;
  let sx = 8 + t * 3;
  let v = if x >= sx && x < sx + 20 && y >= 12 && y < 30 {
    (x * 13 + y * 9 + p * 31) % 64 + 160
  } else {
    mixed
  };
  20 + v as u16
}

fn run<T: Pixel>(
  decoder: &str, clip: Clip, enabled: bool,
) -> (usize, [usize; 7]) {
  let Clip { width: w, height: h, length, depth, speed, q, sampling, tiles } =
    clip;
  let mut cfg = EncoderConfig::with_speed_preset(speed);
  cfg.width = w;
  cfg.height = h;
  cfg.chroma_sampling = sampling;
  cfg.bit_depth = depth;
  cfg.quantizer = q;
  cfg.speed_settings.transform.tx_domain_distortion = false;
  cfg.compound_modes = enabled;
  cfg.tile_cols = tiles;
  cfg.tile_rows = tiles;
  cfg.min_key_frame_interval = 1;
  cfg.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  let mut ctx = Config::new()
    .with_encoder_config(cfg)
    .with_threads(2)
    .new_context::<T>()
    .unwrap();
  let mut decoder = get_decoder::<T>(decoder, w, h);
  for t in 0..length {
    let mut input = ctx.new_frame();
    for (p, plane) in input.planes.iter_mut().enumerate() {
      let stride = plane.cfg.stride;
      let origin = plane.cfg.yorigin * stride + plane.cfg.xorigin;
      for y in 0..h.div_ceil(1 << plane.cfg.ydec) {
        for x in 0..w.div_ceil(1 << plane.cfg.xdec) {
          let v =
            sample(x << plane.cfg.xdec, y << plane.cfg.ydec, p, t, length)
              << (depth - 8);
          plane.data[origin + y * stride + x] = T::cast_from(v);
        }
      }
    }
    ctx.send_frame(input).unwrap();
  }
  ctx.flush();
  let mut fifo = VecDeque::new();
  let mut packets = 0;
  let mut bytes = 0;
  let mut counts = [0; 7];
  loop {
    match ctx.receive_packet() {
      Ok(pkt) => {
        fifo.push_back((*pkt.rec.unwrap()).clone());
        assert!(!matches!(
          decoder
            .decode_packet(&pkt.data, &mut fifo, w, h, sampling, depth, true),
          DecodeResult::Corrupted(_)
        ));
        bytes += pkt.data.len();
        for (sum, n) in
          counts.iter_mut().zip(pkt.enc_stats.compound_blend_counts)
        {
          *sum += n;
        }
        packets += 1;
      }
      Err(EncoderStatus::Encoded) => continue,
      Err(EncoderStatus::LimitReached) => break,
      Err(status) => panic!("Unexpected encoder status {status:?}"),
    }
  }
  assert!(fifo.is_empty());
  assert_eq!(packets, length);
  (bytes, counts)
}

const FADE: Clip = Clip {
  width: 96,
  height: 64,
  length: 12,
  depth: 8,
  speed: 2,
  q: 100,
  sampling: ChromaSampling::Cs420,
  tiles: 1,
};

// counts: 0 average, 1 distance, 2 wedge, 3 diff-weighted,
// 4 inter-intra size without inter-intra, 5 ii smooth, 6 ii wedge.
#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn compound_fade(decoder: &str) {
  let (_, off) = run::<u8>(decoder, FADE, false);
  assert_eq!([off[1], off[2], off[3], off[5], off[6]], [0; 5]);
  let (_, on) = run::<u8>(decoder, FADE, true);
  println!("counts={on:?}");
  assert!(on[1] > 0 && on[2] + on[3] > 0 && on[5] + on[6] > 0);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn compound_10bit_444_tiles(decoder: &str) {
  let clip = Clip {
    width: 67,
    height: 71,
    length: 8,
    depth: 10,
    q: 130,
    sampling: ChromaSampling::Cs444,
    tiles: 2,
    ..FADE
  };
  let (_, on) = run::<u16>(decoder, clip, true);
  println!("counts={on:?}");
}
