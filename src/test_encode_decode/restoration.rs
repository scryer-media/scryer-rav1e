use super::*;
use crate::api::SceneDetectionSpeed;
use crate::encoder::RestorationSearch;

#[derive(Copy, Clone)]
struct Case {
  width: usize,
  height: usize,
  depth: usize,
  sampling: ChromaSampling,
  q: usize,
  tiles: usize,
  speed: u8,
  frames: usize,
  search: Option<RestorationSearch>,
  cdef_search: bool,
  low_latency: bool,
}

const BASE: Case = Case {
  width: 176,
  height: 152,
  depth: 8,
  sampling: ChromaSampling::Cs420,
  q: 128,
  tiles: 1,
  speed: 6,
  frames: 3,
  search: Some(RestorationSearch::Aom),
  cdef_search: false,
  low_latency: true,
};

fn packets<T: Pixel>(c: Case) -> Vec<Packet<T>> {
  let mut enc = EncoderConfig::with_speed_preset(c.speed);
  enc.width = c.width;
  enc.height = c.height;
  enc.bit_depth = c.depth;
  enc.chroma_sampling = c.sampling;
  enc.quantizer = c.q;
  enc.tile_cols = c.tiles;
  enc.tile_rows = c.tiles;
  enc.low_latency = c.low_latency;
  enc.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  enc.speed_settings.cdef = true;
  enc.speed_settings.lrf = true;
  enc.cdef_search = c.cdef_search;
  enc.restoration_search = c.search;
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(2)
    .new_context::<T>()
    .unwrap();
  let mut rng = ChaChaRng::from_seed([23; 32]);
  for t in 0..c.frames {
    let mut frame = ctx.new_frame();
    for (pli, plane) in frame.planes.iter_mut().enumerate() {
      let cfg = &plane.cfg;
      let (w, h, stride, xd, yd) =
        (cfg.width, cfg.height, cfg.stride, cfg.xdec, cfg.ydec);
      for (y, row) in
        plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
      {
        for (x, pixel) in row[..w].iter_mut().enumerate() {
          // Mid-frequency texture, hard edges and grain in separate regions.
          let region = ((x << xd) / 48 + (y << yd) / 40) % 4;
          let (fx, fy) = ((x << xd) as f64, (y << yd) as f64);
          let v = match region {
            0 | 3 => {
              (128.
                + 60. * (0.9 * fx + 0.3 * fy + t as f64).sin()
                + 30. * (0.45 * fx - 0.8 * fy + pli as f64).sin())
                as usize
                + rng.random_range(0..6)
            }
            1 => 64 + 96 * usize::from((x + y + t) % 23 < 11),
            _ => 90 + (x + 2 * y) % 40 + rng.random_range(0..60),
          };
          *pixel = T::cast_from((v << (c.depth - 8)) as u16);
        }
      }
    }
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
  assert_eq!(packets.len(), c.frames);
  packets
}

fn verify<T: Pixel>(decoder: &str, c: Case, packets: &[Packet<T>]) {
  let mut dec = get_decoder::<T>(decoder, c.width, c.height);
  let mut rec = VecDeque::new();
  for pkt in packets {
    rec.push_back(pkt.rec.as_deref().unwrap().clone());
    assert!(matches!(
      dec.decode_packet(
        &pkt.data, &mut rec, c.width, c.height, c.sampling, c.depth, true,
      ),
      DecodeResult::Done
    ));
  }
  assert!(rec.is_empty(), "decoder did not return every reconstructed frame");
}

fn run<T: Pixel>(decoder: &str, cases: &[Case]) -> [usize; 3] {
  let mut units = [0; 3];
  for &c in cases {
    let packets = packets::<T>(c);
    verify(decoder, c, &packets);
    for pkt in &packets {
      for (sum, n) in units.iter_mut().zip(pkt.enc_stats.lrf_units) {
        *sum += n;
      }
    }
  }
  units
}

fn cases(base: Case) -> Vec<Case> {
  let mut cases = Vec::new();
  for q in [32, 128, 224] {
    for tiles in [1, 2] {
      cases.push(Case { q, tiles, ..base });
    }
  }
  cases.push(Case { speed: 9, frames: 1, ..base });
  cases.push(Case { cdef_search: true, ..base });
  cases.push(Case { cdef_search: true, tiles: 2, q: 200, ..base });
  // Large enough for every restoration unit size
  cases.push(Case { width: 520, height: 392, frames: 2, ..base });
  cases.push(Case { width: 520, height: 392, frames: 1, tiles: 2, ..base });
  // Frame reordering puts frames on the top pyramid level
  cases.push(Case { low_latency: false, frames: 6, ..base });
  let sah: Vec<Case> = cases
    .iter()
    .map(|&c| Case { search: Some(RestorationSearch::Sah), ..c })
    .collect();
  cases.extend(sah);
  cases
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn restoration_search_8b_420(decoder: &str) {
  let units = run::<u8>(decoder, &cases(BASE));
  eprintln!("8-bit 4:2:0 units none/wiener/sgrproj {units:?}");
  assert!(units[1] > 0 && units[2] > 0, "{units:?}");
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn restoration_search_10b_420(decoder: &str) {
  let units = run::<u16>(decoder, &cases(Case { depth: 10, ..BASE }));
  eprintln!("10-bit 4:2:0 units none/wiener/sgrproj {units:?}");
  assert!(units[1] > 0, "{units:?}");
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn restoration_search_8b_444(decoder: &str) {
  let base = Case { sampling: ChromaSampling::Cs444, ..BASE };
  let units = run::<u8>(decoder, &cases(base));
  eprintln!("8-bit 4:4:4 units none/wiener/sgrproj {units:?}");
  assert!(units[1] > 0, "{units:?}");
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn restoration_search_8b_422(decoder: &str) {
  let base = Case { sampling: ChromaSampling::Cs422, ..BASE };
  let units = run::<u8>(decoder, &cases(base));
  eprintln!("8-bit 4:2:2 units none/wiener/sgrproj {units:?}");
}

#[test]
fn restoration_search_off_codes_no_wiener() {
  let packets = packets::<u8>(Case { search: None, ..BASE });
  assert!(packets.iter().all(|p| p.enc_stats.lrf_units[1] == 0));
}
