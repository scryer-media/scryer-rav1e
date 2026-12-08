use super::*;
use crate::api::SceneDetectionSpeed;
use crate::grain_analysis::GrainAnalysis;

const WIDTH: usize = 129;
const HEIGHT: usize = 97;
const FRAMES: usize = 11;

fn noisy(frame: usize) -> bool {
  // One clean hidden reference and one clean displayed inter picture.
  !matches!(frame, 4 | 7)
}

/// Pictures 9 and 10 are the same picture, so they estimate the same model.
fn noise_seed(frame: usize) -> u64 {
  4219 + frame.min(9) as u64
}

fn source<T: Pixel>(
  ctx: &Context<T>, index: usize, depth: usize, cs: ChromaSampling,
) -> Frame<T> {
  let mut frame = ctx.new_frame();
  let mut rng = ChaChaRng::seed_from_u64(noise_seed(index));
  let planes = if cs == ChromaSampling::Cs400 { 1 } else { 3 };
  for (p, plane) in frame.planes[..planes].iter_mut().enumerate() {
    let (w, h, stride) = (
      WIDTH.div_ceil(1 << plane.cfg.xdec),
      HEIGHT.div_ceil(1 << plane.cfg.ydec),
      plane.cfg.stride,
    );
    for (y, row) in
      plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
    {
      for (x, pixel) in row[..w].iter_mut().enumerate() {
        let level = if p == 0 {
          50 + (125 * x / w) as i32
        } else {
          100 + (35 * y / h) as i32
        };
        let noise: i32 = if noisy(index) {
          (0..3).map(|_| rng.random_range(-11..=11)).sum()
        } else {
          0
        };
        *pixel = T::cast_from((level + noise) << (depth - 8));
      }
    }
  }
  frame
}

fn encode<T: Pixel>(
  strength: u8, denoise: bool, depth: usize, cs: ChromaSampling,
  threads: usize,
) -> Vec<(Packet<T>, Frame<T>)> {
  let mut cfg = EncoderConfig::with_speed_preset(8);
  cfg.width = WIDTH;
  cfg.height = HEIGHT;
  cfg.chroma_sampling = cs;
  cfg.quantizer = 110;
  cfg.low_latency = false;
  cfg.bit_depth = depth;
  cfg.min_key_frame_interval = 30;
  cfg.max_key_frame_interval = 30;
  cfg.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  cfg.film_grain = strength;
  cfg.film_grain_denoise = denoise;
  let mut ctx = Config::new()
    .with_encoder_config(cfg)
    .with_threads(threads)
    .new_context()
    .unwrap();
  let mut sources = Vec::new();
  for i in 0..FRAMES {
    let input = source(&ctx, i, depth, cs);
    sources.push(input.clone());
    ctx.send_frame(input).unwrap();
  }
  ctx.flush();
  let mut packets = Vec::new();
  loop {
    match ctx.receive_packet() {
      Ok(packet) => {
        let index = packets.len();
        assert_eq!(packet.input_frameno, index as u64);
        packets.push((packet, sources[index].clone()));
      }
      Err(EncoderStatus::Encoded) => (),
      Err(EncoderStatus::LimitReached) => break,
      Err(err) => panic!("grain encode stopped: {err:?}"),
    }
  }
  assert_eq!(packets.len(), FRAMES);
  packets
}

fn reconstruction<T: Pixel>(
  decoder: &str, depth: usize, cs: ChromaSampling, denoise: bool,
) {
  let packets = encode::<T>(8, denoise, depth, cs, 2);
  let mut clean = get_grain_decoder::<T>(decoder, WIDTH, HEIGHT, false);
  let mut grained = get_grain_decoder::<T>(decoder, WIDTH, HEIGHT, true);
  let mut fifo = VecDeque::new();
  for (pkt, input) in packets {
    let rec = pkt.rec.unwrap();
    fifo.push_back((*rec).clone());
    assert!(matches!(
      clean
        .decode_packet(&pkt.data, &mut fifo, WIDTH, HEIGHT, cs, depth, true),
      DecodeResult::Done
    ));
    assert!(fifo.is_empty(), "decoder did not verify the displayed picture");
    let mut output = Vec::new();
    assert!(matches!(
      grained.decode_packet_with_luma(
        &pkt.data,
        &mut fifo,
        WIDTH,
        HEIGHT,
        cs,
        depth,
        false,
        Some(&mut output)
      ),
      DecodeResult::Done
    ));
    assert_eq!(output.len(), WIDTH * HEIGHT);
    let luma = &rec.planes[0];
    let residual = luma
      .data_origin()
      .chunks(luma.cfg.stride)
      .zip(output.chunks(WIDTH))
      .flat_map(|(clean, full)| {
        clean.iter().zip(full).map(|(&a, &b)| {
          let d = i32::cast_from(a) - i32::from(b);
          (d * d) as u64
        })
      })
      .sum::<u64>();
    // The model the encoder estimates for this source picture decides
    // whether the decoder adds luma grain.
    let estimate =
      GrainAnalysis::analyze(&input, cs, depth, (WIDTH, HEIGHT), 8, false);
    let luma_grain = estimate
      .is_some_and(|e| e.grain.scaling_points_y.iter().any(|p| p[1] > 0));
    assert_eq!(
      residual > 0,
      luma_grain,
      "{decoder} {depth}-bit {cs:?} input {}",
      pkt.input_frameno
    );
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn grain_estimated_reconstruction(decoder: &str) {
  for cs in [
    ChromaSampling::Cs400,
    ChromaSampling::Cs420,
    ChromaSampling::Cs422,
    ChromaSampling::Cs444,
  ] {
    for denoise in [false, true] {
      reconstruction::<u8>(decoder, 8, cs, denoise);
      reconstruction::<u16>(decoder, 10, cs, denoise);
    }
  }
}

#[test]
fn grain_estimation_is_deterministic_and_codes_the_chosen_picture() {
  let packets = |strength, denoise, threads| {
    encode::<u8>(strength, denoise, 8, ChromaSampling::Cs420, threads)
      .into_iter()
      .map(|(packet, _)| packet)
      .collect::<Vec<_>>()
  };
  let data = |packets: &[Packet<u8>]| {
    packets.iter().map(|p| p.data.clone()).collect::<Vec<_>>()
  };
  let planes = |frame: &Frame<u8>| {
    frame.planes.iter().map(|p| p.data.to_vec()).collect::<Vec<_>>()
  };
  let off = packets(0, false, 1);
  let coded = packets(8, false, 1);
  let denoised = packets(8, true, 1);
  assert_eq!(data(&coded), data(&packets(8, false, 4)));
  assert_eq!(data(&denoised), data(&packets(8, true, 4)));
  // SAH: film_grain_denoise_apply off codes the source picture, so only the
  // frame headers carry the grain.
  for (a, b) in coded.iter().zip(&off) {
    assert_eq!(
      planes(a.rec.as_ref().unwrap()),
      planes(b.rec.as_ref().unwrap())
    );
  }
  // With it on the denoised picture is coded, and the packet still reports
  // the source picture.
  assert!(denoised.iter().zip(&off).any(|(a, b)| {
    planes(a.rec.as_ref().unwrap()) != planes(b.rec.as_ref().unwrap())
  }));
  for (a, b) in denoised.iter().zip(&off) {
    let (a, b) = (a.source.as_ref().unwrap(), b.source.as_ref().unwrap());
    for (a, b) in a.planes.iter().zip(&b.planes) {
      let w = WIDTH.div_ceil(1 << a.cfg.xdec);
      let rows = |p: &crate::frame::Plane<u8>| {
        p.data_origin()
          .chunks(p.cfg.stride)
          .take(HEIGHT.div_ceil(1 << p.cfg.ydec))
          .flat_map(|row| row[..w].to_vec())
          .collect::<Vec<_>>()
      };
      assert_eq!(rows(a), rows(b));
    }
  }
}
