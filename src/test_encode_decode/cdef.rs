use super::*;
use crate::api::SceneDetectionSpeed;

// The final row and column are partial superblocks, including in tiled runs.
const WIDTH: usize = 176;
const HEIGHT: usize = 152;

fn cdef_packets<T: Pixel>(
  enabled: bool, q: usize, depth: usize, sampling: ChromaSampling,
  tiles: usize, restoration: bool, frames: usize,
) -> Vec<Packet<T>> {
  let mut enc = EncoderConfig::with_speed_preset(9);
  enc.width = WIDTH;
  enc.height = HEIGHT;
  enc.bit_depth = depth;
  enc.chroma_sampling = sampling;
  enc.quantizer = q;
  enc.tile_cols = tiles;
  enc.tile_rows = tiles;
  enc.low_latency = frames == 1;
  enc.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  enc.speed_settings.cdef = true;
  enc.speed_settings.lrf = restoration;
  enc.cdef_search = enabled;
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(2)
    .new_context::<T>()
    .unwrap();
  let mut rng = ChaChaRng::from_seed([17; 32]);
  for t in 0..frames {
    let mut frame = ctx.new_frame();
    for (pli, plane) in frame.planes.iter_mut().enumerate() {
      let cfg = &plane.cfg;
      let (w, h, stride, xd, yd) =
        (cfg.width, cfg.height, cfg.stride, cfg.xdec, cfg.ydec);
      for (y, row) in
        plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
      {
        for (x, pixel) in row[..w].iter_mut().enumerate() {
          let bx = (x << xd) / 64;
          let by = (y << yd) / 64;
          let v = match (bx + 2 * by) % 3 {
            0 => 24 + 200 * ((x + 2 * y + 3 * t + pli) / 9 % 2),
            1 => {
              16 + ((x + 3 * y + t + 5 * pli) % 64) + rng.random_range(0..128)
            }
            _ => 36 + (3 * x + y + 7 * t + pli) % 48 + 112 * (y / 17 % 2),
          };
          *pixel = T::cast_from((v << (depth - 8)) as u16);
        }
      }
    }
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();
  let mut packets = Vec::new();
  let mut encoded_hidden = false;
  loop {
    match ctx.receive_packet() {
      Ok(pkt) => packets.push(pkt),
      Err(EncoderStatus::Encoded) => encoded_hidden = true,
      Err(EncoderStatus::LimitReached) => break,
      Err(e) => panic!("unexpected encoder status {e:?}"),
    }
  }
  assert_eq!(packets.len(), frames);
  assert_eq!(encoded_hidden, frames > 1);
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
      dec.decode_packet(&[], &mut rec, WIDTH, HEIGHT, sampling, depth, true,),
      DecodeResult::Done
    ));
  }
  assert!(rec.is_empty(), "decoder did not return every reconstructed frame");
}

fn reconstruction<T: Pixel>(
  decoder: &str, depth: usize, sampling: ChromaSampling,
) {
  let mut used_multiple = false;
  for q in [32, 128, 224] {
    for tiles in [1, 2] {
      for restoration in [false, true] {
        // A complete four-frame prediction group following the keyframe.
        let frames = if q == 128 && tiles == 2 && restoration { 5 } else { 1 };
        let packets = cdef_packets::<T>(
          true,
          q,
          depth,
          sampling,
          tiles,
          restoration,
          frames,
        );
        used_multiple |= packets
          .iter()
          .any(|p| p.enc_stats.cdef_indices_used.count_ones() > 1);
        verify(decoder, &packets, sampling, depth);
      }
    }
  }
  assert!(used_multiple, "expected multiple CDEF indices in one frame");
}

macro_rules! test_cdef_search {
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

test_cdef_search!(cdef_search_8b_420, u8, 8, Cs420);
test_cdef_search!(cdef_search_8b_444, u8, 8, Cs444);
test_cdef_search!(cdef_search_10b_420, u16, 10, Cs420);
test_cdef_search!(cdef_search_10b_444, u16, 10, Cs444);

#[test]
fn cdef_textured_frame_distortion() {
  let error = |enabled| {
    let packets =
      cdef_packets::<u8>(enabled, 128, 8, ChromaSampling::Cs420, 1, false, 1);
    packets[0].enc_stats.perceptual_distortion
  };
  let fixed = error(false);
  let searched = error(true);
  eprintln!("Q128 perceptual distortion: fixed={fixed}, searched={searched}");
  assert!(searched > 0 && fixed > 0);
  assert!(searched <= fixed, "searched {searched}, fixed {fixed}");
}
