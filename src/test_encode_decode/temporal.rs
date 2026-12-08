use super::*;
use crate::api::config::SceneDetectionSpeed;
use crate::frame::{FrameParameters, FrameTypeOverride};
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
  low_latency: bool,
  tiles: usize,
  cut: Option<usize>,
}

fn sample(x: usize, y: usize, p: usize, t: usize, cut: bool) -> u16 {
  let x = x + t * 2;
  let pattern = (x * 7 + y * 3 + (x / 9 ^ y / 7) * 19 + p * 21) % 216;
  if cut {
    235 - pattern as u16
  } else {
    18 + pattern as u16
  }
}

fn run<T: Pixel>(
  decoder: &str, clip: Clip, enabled: bool,
) -> (usize, f64, [usize; 3]) {
  let Clip {
    width: w,
    height: h,
    length,
    depth,
    speed,
    q,
    sampling,
    low_latency,
    tiles,
    cut,
  } = clip;
  let mut cfg = EncoderConfig::with_speed_preset(speed);
  cfg.width = w;
  cfg.height = h;
  cfg.chroma_sampling = sampling;
  cfg.bit_depth = depth;
  cfg.quantizer = q;
  // Match the CLI's psychovisual configuration for the PSNR comparison.
  cfg.speed_settings.transform.tx_domain_distortion = false;
  cfg.low_latency = low_latency;
  cfg.temporal_mv = enabled;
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
          let v = sample(
            x << plane.cfg.xdec,
            y << plane.cfg.ydec,
            p,
            t,
            cut.is_some_and(|n| t >= n),
          ) << (depth - 8);
          plane.data[origin + y * stride + x] = T::cast_from(v);
        }
      }
    }
    let override_type = if Some(t) == cut {
      FrameTypeOverride::Key
    } else {
      FrameTypeOverride::No
    };
    ctx
      .send_frame((
        input,
        FrameParameters {
          frame_type_override: override_type,
          ..Default::default()
        },
      ))
      .unwrap();
  }
  ctx.flush();
  let mut fifo = VecDeque::new();
  let mut packets = 0;
  let mut bytes = 0;
  let mut squared_error = 0u64;
  let mut counts = [0; 3];
  loop {
    match ctx.receive_packet() {
      Ok(pkt) => {
        let t = pkt.input_frameno as usize;
        assert_eq!(t, packets);
        let rec = pkt.rec.unwrap();
        for y in 0..h {
          for x in 0..w {
            let original =
              sample(x, y, 0, t, cut.is_some_and(|n| t >= n)) << (depth - 8);
            let delta = i64::from(original)
              - i64::from(u16::cast_from(rec.planes[0].p(x, y)));
            squared_error += (delta * delta) as u64;
          }
        }
        fifo.push_back((*rec).clone());
        assert!(!matches!(
          decoder
            .decode_packet(&pkt.data, &mut fifo, w, h, sampling, depth, true),
          DecodeResult::Corrupted(_)
        ));
        bytes += pkt.data.len();
        for (sum, n) in counts.iter_mut().zip(pkt.enc_stats.temporal_counts) {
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
  let peak = (1usize << depth) - 1;
  let psnr = 10.
    * ((peak * peak * w * h * length) as f64 / squared_error as f64).log10();
  (bytes, psnr, counts)
}

const PAN: Clip = Clip {
  width: 129,
  height: 97,
  length: 65,
  depth: 8,
  speed: 6,
  q: 100,
  sampling: ChromaSampling::Cs420,
  low_latency: false,
  tiles: 1,
  cut: None,
};

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn temporal_pan(decoder: &str) {
  for q in [60, 100, 170] {
    let clip = Clip { q, ..PAN };
    let (off, base, _) = run::<u8>(decoder, clip, false);
    let (on, psnr, counts) = run::<u8>(decoder, clip, true);
    println!("q={q} off={off} on={on} off_y_psnr={base:.5} on_y_psnr={psnr:.5} blocks={counts:?}");
    assert!(counts[1] > 0 && counts[2] > 0);
    if q == 100 {
      assert!(on < off && psnr >= base - 0.05);
    }
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn temporal_10bit_tiles_scene_cut(decoder: &str) {
  run::<u16>(
    decoder,
    Clip {
      width: 131,
      height: 133,
      length: 12,
      depth: 10,
      speed: 2,
      q: 145,
      sampling: ChromaSampling::Cs444,
      tiles: 2,
      cut: Some(6),
      ..PAN
    },
    true,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn temporal_wrap_low_latency(decoder: &str) {
  run::<u8>(
    decoder,
    Clip {
      width: 31,
      height: 25,
      length: 70,
      speed: 6,
      q: 85,
      low_latency: true,
      ..PAN
    },
    true,
  );
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn temporal_slow_partitions(decoder: &str) {
  run::<u16>(
    decoder,
    Clip {
      width: 49,
      height: 43,
      length: 9,
      depth: 10,
      speed: 0,
      q: 125,
      ..PAN
    },
    true,
  );
}
