use super::*;
use crate::api::SceneDetectionSpeed;

// One bit per independent encoder setting. Every test case emits all fifteen
// two-feature combinations, then the stream with all six enabled together.
fn settings(
  mask: u8, speed: u8, depth: usize, cs: ChromaSampling, tiles: usize,
) -> EncoderConfig {
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.deep_pyramids = mask & 1 != 0;
  enc.quant_matrices = mask & 2 != 0;
  enc.coeff_opt = mask & 4 != 0;
  enc.cdef_search = mask & 8 != 0;
  enc.switchable_filters = mask & 16 != 0;
  enc.filter_intra = mask & 32 != 0;
  enc.width = if tiles == 1 { 48 } else { 68 };
  enc.height = if tiles == 1 { 40 } else { 66 };
  enc.bit_depth = depth;
  enc.chroma_sampling = cs;
  enc.quantizer = 110;
  enc.low_latency = false;
  enc.tile_cols = tiles;
  enc.tile_rows = tiles;
  enc.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  enc
}

fn verify<T: Pixel>(name: &str, enc: EncoderConfig, mask: u8, speed: u8) {
  let (w, h, depth, cs) =
    (enc.width, enc.height, enc.bit_depth, enc.chroma_sampling);
  let count = if enc.deep_pyramids { 17 } else { 5 };
  let mut decoder = get_decoder::<T>(name, w, h);
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(1)
    .new_context::<T>()
    .unwrap();
  for i in 0..count {
    let mut input = ctx.new_frame();
    for (p, plane) in input.planes.iter_mut().enumerate() {
      let (width, height, stride) = (
        w.div_ceil(1 << plane.cfg.xdec),
        h.div_ceil(1 << plane.cfg.ydec),
        plane.cfg.stride,
      );
      for (y, row) in
        plane.data_origin_mut().chunks_mut(stride).take(height).enumerate()
      {
        for (x, sample) in row[..width].iter_mut().enumerate() {
          let sample_at = |u: usize| {
            (7 * (u / 3)
              + 13 * (y / 4)
              + 29 * p
              + ((u * 19 + y * 17 + u * y) % 31))
              % 208
              + 20
          };
          let u = x + i / 4;
          let level =
            ((4 - i % 4) * sample_at(u) + (i % 4) * sample_at(u + 1) + 2) / 4;
          *sample = T::cast_from((level << (depth - 8)) as u16);
        }
      }
    }
    ctx.send_frame(input).unwrap();
  }
  ctx.flush();
  let mut fifo = VecDeque::new();
  let mut shown = 0;
  loop {
    match ctx.receive_packet() {
      Ok(pkt) => {
        assert_eq!(pkt.input_frameno, shown);
        fifo.push_back((*pkt.rec.unwrap()).clone());
        assert!(
          matches!(
            decoder.decode_packet(&pkt.data, &mut fifo, w, h, cs, depth, true),
            DecodeResult::Done
          ),
          "mask {mask:06b}, speed {speed}, frame {shown}"
        );
        shown += 1;
      }
      Err(EncoderStatus::Encoded) => continue,
      Err(EncoderStatus::LimitReached) => break,
      Err(e) => panic!(
        "combined encode failed for mask {mask:06b} at speed {speed}: {e:?}"
      ),
    }
  }
  if !fifo.is_empty() {
    assert!(matches!(
      decoder.decode_packet(&[], &mut fifo, w, h, cs, depth, true),
      DecodeResult::Done
    ));
  }
  assert!(fifo.is_empty());
  assert_eq!(shown as usize, count);
}

fn matrix<T: Pixel>(
  decoder: &str, speed: u8, depth: usize, cs: ChromaSampling,
) {
  for tiles in [1, 2] {
    for mask in (1u8..64).filter(|m| m.count_ones() == 2 || *m == 63) {
      verify::<T>(
        decoder,
        settings(mask, speed, depth, cs, tiles),
        mask,
        speed,
      );
    }
  }
}

macro_rules! combined_case {
  ($name:ident, $speed:expr, $pixel:ty, $depth:expr, $cs:ident) => {
    #[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
    #[cfg_attr(
      feature = "decode_test_dav1d",
      interpolate_test(dav1d, "dav1d")
    )]
    fn $name(decoder: &str) {
      matrix::<$pixel>(decoder, $speed, $depth, ChromaSampling::$cs);
    }
  };
}
combined_case!(combined_s0_8b_420, 0, u8, 8, Cs420);
combined_case!(combined_s0_8b_444, 0, u8, 8, Cs444);
combined_case!(combined_s0_10b_420, 0, u16, 10, Cs420);
combined_case!(combined_s0_10b_444, 0, u16, 10, Cs444);
combined_case!(combined_s2_8b_420, 2, u8, 8, Cs420);
combined_case!(combined_s2_8b_444, 2, u8, 8, Cs444);
combined_case!(combined_s2_10b_420, 2, u16, 10, Cs420);
combined_case!(combined_s2_10b_444, 2, u16, 10, Cs444);
combined_case!(combined_s6_8b_420, 6, u8, 8, Cs420);
combined_case!(combined_s6_8b_444, 6, u8, 8, Cs444);
combined_case!(combined_s6_10b_420, 6, u16, 10, Cs420);
combined_case!(combined_s6_10b_444, 6, u16, 10, Cs444);
