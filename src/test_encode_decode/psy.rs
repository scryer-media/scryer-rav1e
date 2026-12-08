use super::*;
use crate::api::color::{
  ColorDescription, ColorPrimaries, MatrixCoefficients,
  TransferCharacteristics,
};
use crate::api::SceneDetectionSpeed;

// The final row and column are partial superblocks, including in tiled runs.
const WIDTH: usize = 176;
const HEIGHT: usize = 152;

#[derive(Copy, Clone, Default)]
struct Options {
  variance_boost: bool,
  psy_rd: bool,
  cdef_search: bool,
  switchable_filters: bool,
  hdr: bool,
  stack: bool,
  sah_tune: bool,
  /// Deep groups with the temporal filter.
  deep: bool,
  tpl_recon: bool,
}

fn packets<T: Pixel>(
  opts: Options, q: usize, depth: usize, tiles: usize, speed: u8,
  frames: usize,
) -> Vec<Packet<T>> {
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.width = WIDTH;
  enc.height = HEIGHT;
  enc.bit_depth = depth;
  enc.chroma_sampling = ChromaSampling::Cs420;
  enc.quantizer = q;
  enc.tile_cols = tiles;
  enc.tile_rows = tiles;
  enc.low_latency = frames == 1;
  enc.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  enc.speed_settings.cdef = true;
  enc.variance_boost = opts.variance_boost;
  enc.psy_rd = opts.psy_rd;
  enc.cdef_search = opts.cdef_search;
  enc.switchable_filters = opts.switchable_filters;
  enc.deep_pyramids = opts.deep;
  enc.temporal_filter = opts.deep;
  enc.tpl_recon = opts.tpl_recon;
  if opts.stack {
    enc.temporal_mv = true;
    enc.ext_partitions = true;
    enc.temporal_filter = true;
    enc.quant_matrices = true;
    enc.coeff_opt = true;
  }
  enc.sah_tune = opts.sah_tune;
  if opts.hdr {
    enc.color_description = Some(ColorDescription {
      color_primaries: ColorPrimaries::BT2020,
      transfer_characteristics: TransferCharacteristics::SMPTE2084,
      matrix_coefficients: MatrixCoefficients::BT2020NCL,
    });
  }
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(2)
    .new_context::<T>()
    .unwrap();
  let mut rng = ChaChaRng::from_seed([23; 32]);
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
          let v = match (bx + 2 * by) % 4 {
            // Dark, nearly flat.
            0 => 18 + rng.random_range(0..2) + pli,
            // Smooth ramp.
            1 => 60 + (x + y + 2 * t) / 4 + 10 * pli,
            // Grain over a mid level.
            2 => 90 + rng.random_range(0..48),
            // Moving stripes.
            _ => 30 + 160 * ((x + 2 * y + 3 * t + pli) / 7 % 2),
          };
          *pixel = T::cast_from((v << (depth - 8)) as u16);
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
  assert_eq!(packets.len(), frames);
  packets
}

fn verify<T: Pixel>(decoder: &str, packets: &[Packet<T>], depth: usize) {
  let mut dec = get_decoder::<T>(decoder, WIDTH, HEIGHT);
  let mut rec = VecDeque::new();
  for pkt in packets {
    rec.push_back(pkt.rec.as_deref().unwrap().clone());
    assert!(matches!(
      dec.decode_packet(
        &pkt.data,
        &mut rec,
        WIDTH,
        HEIGHT,
        ChromaSampling::Cs420,
        depth,
        true,
      ),
      DecodeResult::Done
    ));
  }
  if !rec.is_empty() {
    assert!(matches!(
      dec.decode_packet(
        &[],
        &mut rec,
        WIDTH,
        HEIGHT,
        ChromaSampling::Cs420,
        depth,
        true,
      ),
      DecodeResult::Done
    ));
  }
  assert!(rec.is_empty(), "decoder did not return every reconstructed frame");
}

fn reconstruction<T: Pixel>(decoder: &str, depth: usize, opts: Options) {
  for q in [40, 140, 230] {
    for tiles in [1, 2] {
      let packets = packets::<T>(opts, q, depth, tiles, 6, 5);
      verify(decoder, &packets, depth);
    }
  }
  // Slow speed with a key frame only and with reordered frames.
  verify(decoder, &packets::<T>(opts, 140, depth, 2, 2, 1), depth);
  verify(decoder, &packets::<T>(opts, 140, depth, 1, 2, 3), depth);
}

const BOOST: Options = Options {
  variance_boost: true,
  psy_rd: false,
  cdef_search: false,
  switchable_filters: false,
  hdr: false,
  stack: false,
  sah_tune: false,
  deep: false,
  tpl_recon: false,
};
const PSY: Options = Options {
  variance_boost: false,
  psy_rd: true,
  cdef_search: false,
  switchable_filters: false,
  hdr: false,
  stack: false,
  sah_tune: false,
  deep: false,
  tpl_recon: false,
};
const ALL: Options = Options {
  variance_boost: true,
  psy_rd: true,
  cdef_search: true,
  switchable_filters: true,
  hdr: false,
  stack: false,
  sah_tune: false,
  deep: false,
  tpl_recon: false,
};
const BOOST_HDR: Options = Options {
  variance_boost: true,
  psy_rd: false,
  cdef_search: false,
  switchable_filters: false,
  hdr: true,
  stack: false,
  sah_tune: false,
  deep: false,
  tpl_recon: false,
};

const STACK_PSY: Options = Options {
  variance_boost: true,
  psy_rd: true,
  cdef_search: false,
  switchable_filters: true,
  hdr: false,
  stack: true,
  sah_tune: false,
  deep: false,
  tpl_recon: false,
};
const SAH_TUNE: Options = Options { sah_tune: true, ..STACK_PSY };
const SAH_TUNE_HDR: Options = Options { hdr: true, ..SAH_TUNE };

macro_rules! test_psy {
  ($name:ident, $pixel:ty, $depth:expr, $opts:expr) => {
    #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
    #[cfg_attr(
      feature = "decode_test_dav1d",
      interpolate_test(dav1d, "dav1d")
    )]
    fn $name(decoder: &str) {
      reconstruction::<$pixel>(decoder, $depth, $opts);
    }
  };
}

test_psy!(variance_boost_8b, u8, 8, BOOST);
test_psy!(variance_boost_10b, u16, 10, BOOST);
test_psy!(variance_boost_pq_10b, u16, 10, BOOST_HDR);
test_psy!(psy_rd_8b, u8, 8, PSY);
test_psy!(psy_rd_10b, u16, 10, PSY);
test_psy!(psy_combined_8b, u8, 8, ALL);
test_psy!(psy_combined_10b, u16, 10, ALL);
test_psy!(psy_stack_8b, u8, 8, STACK_PSY);
test_psy!(psy_stack_10b, u16, 10, STACK_PSY);
test_psy!(sah_tune_8b, u8, 8, SAH_TUNE);
test_psy!(sah_tune_10b, u16, 10, SAH_TUNE);
test_psy!(sah_tune_pq_10b, u16, 10, SAH_TUNE_HDR);

fn total_bytes(packets: &[Packet<u8>]) -> usize {
  packets.iter().map(|p| p.data.len()).sum()
}

#[test]
fn options_change_the_stream() {
  let off = packets::<u8>(Options::default(), 140, 8, 1, 6, 3);
  let boost = packets::<u8>(BOOST, 140, 8, 1, 6, 3);
  let psy = packets::<u8>(PSY, 140, 8, 1, 6, 3);
  let data = |p: &[Packet<u8>]| -> Vec<Vec<u8>> {
    p.iter().map(|pkt| pkt.data.clone()).collect()
  };
  assert_ne!(data(&off), data(&boost));
  assert_ne!(data(&off), data(&psy));
  let stack = packets::<u8>(STACK_PSY, 140, 8, 1, 6, 3);
  let tune = packets::<u8>(SAH_TUNE, 140, 8, 1, 6, 3);
  assert_ne!(data(&stack), data(&tune));
  // Lowering the quantizer of flat superblocks spends more bits.
  assert!(total_bytes(&boost) > total_bytes(&off));
}

const DEEP_TPL: Options = Options {
  variance_boost: false,
  psy_rd: false,
  cdef_search: false,
  switchable_filters: false,
  hdr: false,
  stack: false,
  sah_tune: false,
  deep: true,
  tpl_recon: true,
};

/// Deep groups with the model: a key frame, a 32-frame group and a shorter
/// one, so the model window spans two mini-GOPs and stops at the stream end.
fn deep_tpl_reconstruction<T: Pixel>(decoder: &str, depth: usize) {
  for tiles in [1, 2] {
    let packets = packets::<T>(DEEP_TPL, 140, depth, tiles, 6, 50);
    verify(decoder, &packets, depth);
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn deep_tpl_8b(decoder: &str) {
  deep_tpl_reconstruction::<u8>(decoder, 8);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn deep_tpl_10b(decoder: &str) {
  deep_tpl_reconstruction::<u16>(decoder, 10);
}

#[test]
fn deep_tpl_changes_the_stream() {
  let deep = Options { tpl_recon: false, ..DEEP_TPL };
  let off = packets::<u8>(deep, 140, 8, 1, 6, 40);
  let tpl = packets::<u8>(DEEP_TPL, 140, 8, 1, 6, 40);
  let q =
    |p: &[Packet<u8>]| -> Vec<u8> { p.iter().map(|pkt| pkt.qp).collect() };
  // The model sets frame quantizers in place of the hierarchy table.
  assert_ne!(q(&off), q(&tpl));
}
