// Copyright (c) 2018-2022, The rav1e contributors. All rights reserved
//
// This source code is subject to the terms of the BSD 2 Clause License and
// the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
// was not distributed with this source code in the LICENSE file, you can
// obtain it at www.aomedia.org/license/software. If the Alliance for Open
// Media Patent License 1.0 was not distributed with this source code in the
// PATENTS file, you can obtain it at www.aomedia.org/license/patent.

use crate::encoder::FrameInvariants;
use crate::prelude::*;

use std::sync::Arc;

use interpolate_name::interpolate_test;

mod twopass;
#[cfg(any(feature = "decode_test", feature = "decode_test_dav1d"))]
#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn fixed_interp_filters_reconstruct(decoder: &str) {
  use crate::mc::FilterMode;
  use crate::test_encode_decode::{get_decoder, DecodeResult};
  use std::collections::VecDeque;

  // Exercise both fixed nonregular filters through subpixel prediction and
  // header coding without depending on which filter wins a particular clip.
  let (w, h) = (64usize, 48usize);
  let mut enc = EncoderConfig::with_speed_preset(6);
  enc.width = w;
  enc.height = h;
  enc.quantizer = 60;
  enc.min_key_frame_interval = 64;
  enc.max_key_frame_interval = 64;
  enc.switchable_filters = true;
  enc.low_latency = true;
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(1)
    .new_context::<u8>()
    .unwrap();
  let mut decoder = get_decoder::<u8>(decoder, w, h);
  let mut fifo = VecDeque::new();
  for t in 0..13usize {
    let mut frame = ctx.new_frame();
    for p in &mut frame.planes {
      let (width, height, stride) =
        (w >> p.cfg.xdec, h >> p.cfg.ydec, p.cfg.stride);
      for (y, row) in
        p.data_origin_mut().chunks_mut(stride).take(height).enumerate()
      {
        for (x, pix) in row[..width].iter_mut().enumerate() {
          let f =
            |x: usize| (x * 13 + y * 7 + 43 * ((x / 3 ^ y / 5) & 1)) & 255;
          let phase = if t <= 6 { t } else { 6 + 4 * (t - 6) };
          let i = x + phase / 2;
          *pix = ((f(i) + f(i + phase % 2)) / 2) as u8;
        }
      }
    }
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();
  let mut modes = [0usize; 4];
  let mut packets = 0;
  loop {
    for data in ctx.inner.frame_data.values_mut().flatten() {
      if data.fi.frame_type.has_inter() && data.fi.input_frameno <= 7 {
        data.fi.is_filter_switchable = false;
        data.fi.default_filter = if data.fi.input_frameno == 7 {
          FilterMode::REGULAR
        } else if data.fi.input_frameno % 2 == 0 {
          FilterMode::SMOOTH
        } else {
          FilterMode::SHARP
        };
      }
    }
    let packet = match ctx.receive_packet() {
      Ok(packet) => packet,
      Err(EncoderStatus::Encoded) => continue,
      Err(EncoderStatus::LimitReached) => break,
      Err(e) => panic!("unexpected encode result {e:?}"),
    };
    packets += 1;
    for (count, n) in
      modes.iter_mut().zip(packet.enc_stats.interp_frame_counts)
    {
      *count += n;
    }
    fifo.push_back((*packet.rec.unwrap()).clone());
    assert!(matches!(
      decoder.decode_packet(
        &packet.data,
        &mut fifo,
        w,
        h,
        ChromaSampling::Cs420,
        8,
        true
      ),
      DecodeResult::Done
    ));
  }
  if !fifo.is_empty() {
    assert!(matches!(
      decoder.decode_packet(
        &[],
        &mut fifo,
        w,
        h,
        ChromaSampling::Cs420,
        8,
        true
      ),
      DecodeResult::Done
    ));
  }
  assert!(fifo.is_empty());
  assert_eq!(packets, 13);
  assert!(modes[1] >= 3 && modes[2] >= 3, "{modes:?}");
  assert!(
    modes[0] > 0,
    "forced fixed regular frame was not recorded: {modes:?}"
  );
}

fn setup_config(
  w: usize, h: usize, speed: u8, quantizer: usize, bit_depth: usize,
  chroma_sampling: ChromaSampling, min_keyint: u64, max_keyint: u64,
  bitrate: i32, low_latency: bool, switch_frame_interval: u64,
  no_scene_detection: bool, rdo_lookahead_frames: usize,
  min_quantizer: Option<u8>,
) -> Config {
  let mut enc = EncoderConfig::with_speed_preset(speed);
  enc.quantizer = quantizer;
  enc.min_key_frame_interval = min_keyint;
  enc.max_key_frame_interval = max_keyint;
  enc.low_latency = low_latency;
  enc.switch_frame_interval = switch_frame_interval;
  enc.width = w;
  enc.height = h;
  enc.bit_depth = bit_depth;
  enc.chroma_sampling = chroma_sampling;
  enc.bitrate = bitrate;
  if no_scene_detection {
    enc.speed_settings.scene_detection_mode = SceneDetectionSpeed::None;
  }
  enc.speed_settings.rdo_lookahead_frames = rdo_lookahead_frames;
  if let Some(min_quantizer) = min_quantizer {
    enc.min_quantizer = min_quantizer;
  }

  Config::new().with_encoder_config(enc).with_threads(1)
}

fn setup_encoder<T: Pixel>(
  w: usize, h: usize, speed: u8, quantizer: usize, bit_depth: usize,
  chroma_sampling: ChromaSampling, min_keyint: u64, max_keyint: u64,
  bitrate: i32, low_latency: bool, switch_frame_interval: u64,
  no_scene_detection: bool, rdo_lookahead_frames: usize,
  min_quantizer: Option<u8>,
) -> Context<T> {
  let cfg = setup_config(
    w,
    h,
    speed,
    quantizer,
    bit_depth,
    chroma_sampling,
    min_keyint,
    max_keyint,
    bitrate,
    low_latency,
    switch_frame_interval,
    no_scene_detection,
    rdo_lookahead_frames,
    min_quantizer,
  );
  cfg.new_context().unwrap()
}

/*
fn fill_frame<T: Pixel>(ra: &mut ChaChaRng, frame: &mut Frame<T>) {
  for plane in frame.planes.iter_mut() {
    let stride = plane.cfg.stride;
    for row in plane.data.chunks_mut(stride) {
      for pixel in row {
        let v: u8 = ra.random();
        *pixel = T::cast_from(v);
      }
    }
  }
}
*/

fn fill_frame_const<T: Pixel>(frame: &mut Frame<T>, value: T) {
  for plane in frame.planes.iter_mut() {
    let stride = plane.cfg.stride;
    for row in plane.data.chunks_mut(stride) {
      for pixel in row {
        *pixel = value;
      }
    }
  }
}

#[cfg(feature = "channel-api")]
mod channel {
  use super::*;

  #[interpolate_test(low_latency_no_scene_change, true, true)]
  #[interpolate_test(reorder_no_scene_change, false, true)]
  #[interpolate_test(low_latency_scene_change_detection, true, false)]
  #[interpolate_test(reorder_scene_change_detection, false, false)]
  fn flush(low_lantency: bool, no_scene_detection: bool) {
    let cfg = setup_config(
      64,
      80,
      10,
      100,
      8,
      ChromaSampling::Cs420,
      150,
      200,
      0,
      low_lantency,
      0,
      no_scene_detection,
      10,
      None,
    );

    let limit = 41;

    let (mut sf, rp) = cfg.new_channel::<u8>().unwrap();

    for _ in 0..limit {
      let input = sf.new_frame();
      let _ = sf.send(input);
    }

    drop(sf);

    let mut count = 0;

    for _ in 0..limit {
      let _ = rp
        .recv()
        .map(|_| {
          eprintln!("Packet Received {}/{}", count, limit);
          count += 1;
        })
        .unwrap();
    }

    assert_eq!(limit, count);
  }
}

#[interpolate_test(low_latency_no_scene_change, true, true)]
#[interpolate_test(reorder_no_scene_change, false, true)]
#[interpolate_test(low_latency_scene_change_detection, true, false)]
#[interpolate_test(reorder_scene_change_detection, false, false)]
fn flush(low_lantency: bool, no_scene_detection: bool) {
  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    150,
    200,
    0,
    low_lantency,
    0,
    no_scene_detection,
    10,
    None,
  );
  let limit = 41;

  for _ in 0..limit {
    let input = ctx.new_frame();
    let _ = ctx.send_frame(input);
  }

  ctx.flush();

  let mut count = 0;

  'out: for _ in 0..limit {
    loop {
      match ctx.receive_packet() {
        Ok(_) => {
          eprintln!("Packet Received {}/{}", count, limit);
          count += 1;
        }
        Err(EncoderStatus::EnoughData) => {
          eprintln!("{:?}", EncoderStatus::EnoughData);

          break 'out;
        }
        Err(e) => {
          eprintln!("{:?}", e);
          break;
        }
      }
    }
  }

  assert_eq!(limit, count);
}

#[interpolate_test(low_latency_no_scene_change, true, true)]
#[interpolate_test(reorder_no_scene_change, false, true)]
#[interpolate_test(low_latency_scene_change_detection, true, false)]
#[interpolate_test(reorder_scene_change_detection, false, false)]
fn flush_unlimited(low_lantency: bool, no_scene_detection: bool) {
  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    150,
    200,
    0,
    low_lantency,
    0,
    no_scene_detection,
    10,
    None,
  );
  let limit = 41;

  for _ in 0..limit {
    let input = ctx.new_frame();
    let _ = ctx.send_frame(input);
  }

  ctx.flush();

  let mut count = 0;

  'out: for _ in 0..limit {
    loop {
      match ctx.receive_packet() {
        Ok(_) => {
          eprintln!("Packet Received {}/{}", count, limit);
          count += 1;
        }
        Err(EncoderStatus::EnoughData) => {
          eprintln!("{:?}", EncoderStatus::EnoughData);

          break 'out;
        }
        Err(e) => {
          eprintln!("{:?}", e);
          break;
        }
      }
    }
  }

  assert_eq!(limit, count);
}

fn send_frames<T: Pixel>(
  ctx: &mut Context<T>, limit: u64, scene_change_at: u64,
) {
  for i in 0..limit {
    if i < scene_change_at {
      send_test_frame(ctx, T::min_value());
    } else {
      send_test_frame(ctx, T::max_value());
    }
  }
}

fn send_test_frame<T: Pixel>(ctx: &mut Context<T>, content_value: T) {
  let mut input = ctx.new_frame();
  fill_frame_const(&mut input, content_value);
  let _ = ctx.send_frame(Arc::new(input));
}

fn get_frame_invariants<T: Pixel>(
  ctx: Context<T>,
) -> impl Iterator<Item = Option<FrameInvariants<T>>> {
  ctx.inner.frame_data.into_values().map(|v| v.map(|v| v.fi))
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
fn output_frameno_low_latency_minus(missing: u64) {
  // Test output_frameno configurations when there are <missing> less frames
  // than the perfect subgop size, in no-reorder mode.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    5,
    5,
    0,
    true,
    0,
    true,
    10,
    None,
  );
  let limit = 10 - missing;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    match missing {
      0 => {
        &[
          Some(0), // I-frame
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          Some(6),
          Some(7),
          Some(8),
          Some(9),
        ][..]
      }
      1 => {
        &[
          Some(0), // I-frame
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          Some(6),
          Some(7),
          Some(8),
        ][..]
      }
      _ => unreachable!(),
    }
  );
}

#[test]
fn switch_frame_interval() {
  // Test output_frameno configurations when there are <missing> less frames
  // than the perfect subgop size, in no-reorder mode.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    5,
    5,
    0,
    true,
    2,
    true,
    10,
    None,
  );
  let limit = 10;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| (fi.input_frameno, fi.frame_type)))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    &[
      Some((0, FrameType::KEY)),
      Some((1, FrameType::INTER)),
      Some((2, FrameType::SWITCH)),
      Some((3, FrameType::INTER)),
      Some((4, FrameType::SWITCH)),
      Some((5, FrameType::KEY)),
      Some((6, FrameType::INTER)),
      Some((7, FrameType::SWITCH)),
      Some((8, FrameType::INTER)),
      Some((9, FrameType::SWITCH)),
    ][..]
  );
}

#[test]
fn minimum_frame_delay() {
  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    5,
    5,
    0,
    true,
    0,
    true,
    1,
    None,
  );

  let limit = 4; // 4 frames in for 1 frame out (delay of 3 frames)
  send_frames(&mut ctx, limit, 0);

  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| (fi.input_frameno, fi.frame_type)))
    .collect::<Vec<_>>();

  assert_eq!(&data[..], &[Some((0, FrameType::KEY))][..]);
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
fn pyramid_level_low_latency_minus(missing: u64) {
  // Test pyramid_level configurations when there are <missing> less frames
  // than the perfect subgop size, in no-reorder mode.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    5,
    5,
    0,
    true,
    0,
    true,
    10,
    None,
  );
  let limit = 10 - missing;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  // data[output_frameno] = pyramid_level

  assert!(get_frame_invariants(ctx)
    .map(|fi| fi.unwrap().pyramid_level)
    .all(|pyramid_level| pyramid_level == 0));
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
#[interpolate_test(2, 2)]
#[interpolate_test(3, 3)]
#[interpolate_test(4, 4)]
fn output_frameno_reorder_minus(missing: u64) {
  // Test output_frameno configurations when there are <missing> less frames
  // than the perfect subgop size.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    5,
    5,
    0,
    false,
    0,
    true,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);

  let limit = 10 - missing;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  // data[output_frameno] = (input_frameno, !invalid)
  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    match missing {
      0 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          Some(9),
          Some(7),
          Some(6),
          Some(7),
          Some(8),
          Some(9),
        ][..]
      }
      1 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          None,
          Some(7),
          Some(6),
          Some(7),
          Some(8),
          None,
        ][..]
      }
      2 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          None,
          Some(7),
          Some(6),
          Some(7),
          None,
          None,
        ][..]
      }
      3 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          None,
          None,
          Some(6),
          None,
          None,
          None,
        ][..]
      }
      4 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
        ][..]
      }
      _ => unreachable!(),
    }
  );
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
#[interpolate_test(2, 2)]
#[interpolate_test(3, 3)]
#[interpolate_test(4, 4)]
fn pyramid_level_reorder_minus(missing: u64) {
  // Test pyramid_level configurations when there are <missing> less frames
  // than the perfect subgop size.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    5,
    5,
    0,
    false,
    0,
    true,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);

  let limit = 10 - missing;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  // data[output_frameno] = pyramid_level
  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.pyramid_level))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    match missing {
      0 => {
        &[
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
        ][..]
      }
      1 => {
        &[
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0), // I-frame
          None,
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          None,
        ][..]
      }
      2 => {
        &[
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0), // I-frame
          None,
          Some(1),
          Some(2),
          Some(1),
          None,
          None,
        ][..]
      }
      3 => {
        &[
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0), // I-frame
          None,
          None,
          Some(2),
          None,
          None,
          None,
        ][..]
      }
      4 => {
        &[
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0), // I-frame
        ][..]
      }
      _ => unreachable!(),
    }
  );
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
#[interpolate_test(2, 2)]
#[interpolate_test(3, 3)]
#[interpolate_test(4, 4)]
fn output_frameno_reorder_scene_change_at(scene_change_at: u64) {
  // Test output_frameno configurations when there's a scene change at the
  // <scene_change_at>th frame.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    5,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);

  let limit = 10;
  send_frames(&mut ctx, limit, scene_change_at);
  ctx.flush();

  // data[output_frameno] = (input_frameno, !invalid)
  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    match scene_change_at {
      0 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5),
          Some(9),
          Some(7),
          Some(6),
          Some(7),
          Some(8),
          Some(9),
        ][..]
      }
      1 => {
        &[
          Some(0), // I-frame
          Some(1), // I-frame
          Some(5),
          Some(3),
          Some(2),
          Some(3),
          Some(4),
          Some(5),
          Some(6),
          None,
          Some(8),
          Some(7),
          Some(8),
          Some(9),
          None,
        ][..]
      }
      2 => {
        &[
          Some(0), // I-frame
          None,
          None,
          Some(1),
          None,
          None,
          None,
          Some(2), // I-frame
          Some(6),
          Some(4),
          Some(3),
          Some(4),
          Some(5),
          Some(6),
          Some(7),
          None,
          Some(9),
          Some(8),
          Some(9),
          None,
          None,
        ][..]
      }
      3 => {
        &[
          Some(0), // I-frame
          None,
          Some(2),
          Some(1),
          Some(2),
          None,
          None,
          Some(3), // I-frame
          Some(7),
          Some(5),
          Some(4),
          Some(5),
          Some(6),
          Some(7),
          Some(8),
          None,
          None,
          Some(9),
          None,
          None,
          None,
        ][..]
      }
      4 => {
        &[
          Some(0), // I-frame
          None,
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          None,
          Some(4), // I-frame
          Some(8),
          Some(6),
          Some(5),
          Some(6),
          Some(7),
          Some(8),
          Some(9),
        ][..]
      }
      _ => unreachable!(),
    }
  );
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
#[interpolate_test(2, 2)]
#[interpolate_test(3, 3)]
#[interpolate_test(4, 4)]
fn pyramid_level_reorder_scene_change_at(scene_change_at: u64) {
  // Test pyramid_level configurations when there's a scene change at the
  // <scene_change_at>th frame.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    5,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);

  let limit = 10;
  send_frames(&mut ctx, limit, scene_change_at);
  ctx.flush();

  // data[output_frameno] = pyramid_level
  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.pyramid_level))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    match scene_change_at {
      0 => {
        &[
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0),
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
        ][..]
      }
      1 => {
        &[
          Some(0), // I-frame
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0),
          None,
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          None,
        ][..]
      }
      2 => {
        &[
          Some(0), // I-frame
          None,
          None,
          Some(2),
          None,
          None,
          None,
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0),
          None,
          Some(1),
          Some(2),
          Some(1),
          None,
          None,
        ][..]
      }
      3 => {
        &[
          Some(0), // I-frame
          None,
          Some(1),
          Some(2),
          Some(1),
          None,
          None,
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0),
          None,
          None,
          Some(2),
          None,
          None,
          None,
        ][..]
      }
      4 => {
        &[
          Some(0), // I-frame
          None,
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          None,
          Some(0), // I-frame
          Some(0),
          Some(1),
          Some(2),
          Some(1),
          Some(2),
          Some(0),
          Some(0),
        ][..]
      }
      _ => unreachable!(),
    }
  );
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
#[interpolate_test(2, 2)]
#[interpolate_test(3, 3)]
#[interpolate_test(4, 4)]
fn output_frameno_incremental_reorder_minus(missing: u64) {
  // Test output_frameno configurations when there are <missing> less frames
  // than the perfect subgop size, computing the lookahead data incrementally.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    5,
    5,
    0,
    false,
    0,
    true,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);

  let limit = 10 - missing;
  for _ in 0..limit {
    send_frames(&mut ctx, 1, 0);
  }
  ctx.flush();

  // data[output_frameno] = (input_frameno, !invalid)
  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    match missing {
      0 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          Some(9),
          Some(7),
          Some(6),
          Some(7),
          Some(8),
          Some(9),
        ][..]
      }
      1 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          None,
          Some(7),
          Some(6),
          Some(7),
          Some(8),
          None,
        ][..]
      }
      2 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          None,
          Some(7),
          Some(6),
          Some(7),
          None,
          None,
        ][..]
      }
      3 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
          None,
          None,
          Some(6),
          None,
          None,
          None,
        ][..]
      }
      4 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5), // I-frame
        ][..]
      }
      _ => unreachable!(),
    }
  );
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
#[interpolate_test(2, 2)]
#[interpolate_test(3, 3)]
#[interpolate_test(4, 4)]
fn output_frameno_incremental_reorder_scene_change_at(scene_change_at: u64) {
  // Test output_frameno configurations when there's a scene change at the
  // <scene_change_at>th frame, computing the lookahead data incrementally.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    5,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);

  let limit = 10;
  for i in 0..limit {
    send_frames(&mut ctx, 1, scene_change_at.saturating_sub(i));
  }
  ctx.flush();

  // data[output_frameno] = (input_frameno, !invalid)
  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    match scene_change_at {
      0 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
          Some(5),
          Some(9),
          Some(7),
          Some(6),
          Some(7),
          Some(8),
          Some(9),
        ][..]
      }
      1 => {
        &[
          Some(0), // I-frame
          Some(1), // I-frame
          Some(5),
          Some(3),
          Some(2),
          Some(3),
          Some(4),
          Some(5),
          Some(6),
          None,
          Some(8),
          Some(7),
          Some(8),
          Some(9),
          None,
        ][..]
      }
      2 => {
        &[
          Some(0), // I-frame
          None,
          None,
          Some(1),
          None,
          None,
          None,
          Some(2), // I-frame
          Some(6),
          Some(4),
          Some(3),
          Some(4),
          Some(5),
          Some(6),
          Some(7),
          None,
          Some(9),
          Some(8),
          Some(9),
          None,
          None,
        ][..]
      }
      3 => {
        &[
          Some(0), // I-frame
          None,
          Some(2),
          Some(1),
          Some(2),
          None,
          None,
          Some(3), // I-frame
          Some(7),
          Some(5),
          Some(4),
          Some(5),
          Some(6),
          Some(7),
          Some(8),
          None,
          None,
          Some(9),
          None,
          None,
          None,
        ][..]
      }
      4 => {
        &[
          Some(0), // I-frame
          None,
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          None,
          Some(4), // I-frame
          Some(8),
          Some(6),
          Some(5),
          Some(6),
          Some(7),
          Some(8),
          Some(9),
        ][..]
      }
      _ => unreachable!(),
    }
  );
}

fn send_frame_kf<T: Pixel>(ctx: &mut Context<T>, keyframe: bool) {
  let input = ctx.new_frame();

  let frame_type_override =
    if keyframe { FrameTypeOverride::Key } else { FrameTypeOverride::No };

  let opaque = Some(Opaque::new(keyframe));

  let fp = FrameParameters {
    frame_type_override,
    opaque,
    t35_metadata: Box::new([]),
  };

  let _ = ctx.send_frame((input, fp));
}

#[test]
fn test_opaque_delivery() {
  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    5,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  let kf_at = 3;

  let limit = 5;
  for i in 0..limit {
    send_frame_kf(&mut ctx, kf_at == i);
  }
  ctx.flush();

  while let Ok(pkt) = ctx.receive_packet() {
    let Packet { opaque, input_frameno, .. } = pkt;
    if let Some(opaque) = opaque {
      let kf = opaque.downcast::<bool>().unwrap();
      assert_eq!(kf, Box::new(input_frameno == kf_at));
    }
  }
}

fn send_frame_t35<T: Pixel>(ctx: &mut Context<T>) {
  let input = ctx.new_frame();

  let frame_type_override = FrameTypeOverride::No;

  let opaque = None;

  let t35_metadata = Box::new([T35 {
    country_code: 0xFF,
    country_code_extension_byte: 0x00,
    data: Box::new(*b"AYAYA"),
  }]);

  let fp = FrameParameters { frame_type_override, opaque, t35_metadata };

  let _ = ctx.send_frame((input, fp));
}

#[test]
fn test_t35_parameter() {
  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    5,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  let limit = 2;
  for _ in 0..limit {
    send_frame_t35(&mut ctx);
  }
  ctx.flush();

  while ctx.receive_packet().is_ok() {}
}

#[interpolate_test(0, 0)]
#[interpolate_test(1, 1)]
#[interpolate_test(2, 2)]
#[interpolate_test(3, 3)]
#[interpolate_test(4, 4)]
fn output_frameno_incremental_reorder_keyframe_at(kf_at: u64) {
  // Test output_frameno configurations when there's a forced keyframe at the
  // <kf_at>th frame, computing the lookahead data incrementally.

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    5,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);

  let limit = 5;
  for i in 0..limit {
    send_frame_kf(&mut ctx, kf_at == i);
  }
  ctx.flush();

  // data[output_frameno] = (input_frameno, !invalid)
  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    match kf_at {
      0 => {
        &[
          Some(0), // I-frame
          Some(4),
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          Some(4),
        ][..]
      }
      1 => {
        &[
          Some(0), // I-frame
          Some(1), // I-frame
          None,
          Some(3),
          Some(2),
          Some(3),
          Some(4),
          None,
        ][..]
      }
      2 => {
        &[
          Some(0), // I-frame
          None,
          None,
          Some(1),
          None,
          None,
          None,
          Some(2), // I-frame
          None,
          Some(4),
          Some(3),
          Some(4),
          None,
          None,
        ][..]
      }
      3 => {
        &[
          Some(0), // I-frame
          None,
          Some(2),
          Some(1),
          Some(2),
          None,
          None,
          Some(3), // I-frame
          None,
          None,
          Some(4),
          None,
          None,
          None,
        ][..]
      }
      4 => {
        &[
          Some(0), // I-frame
          None,
          Some(2),
          Some(1),
          Some(2),
          Some(3),
          None,
          Some(4), // I-frame
        ][..]
      }
      _ => unreachable!(),
    }
  );
}

#[interpolate_test(1, 1)]
#[interpolate_test(2, 2)]
#[interpolate_test(3, 3)]
fn output_frameno_no_scene_change_at_short_flash(flash_at: u64) {
  // Test output_frameno configurations when there's a single-frame flash at the
  // <flash_at>th frame.
  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    5,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);

  let limit = 5;
  for i in 0..limit {
    if i == flash_at {
      send_test_frame(&mut ctx, u8::MIN);
    } else {
      send_test_frame(&mut ctx, u8::MAX);
    }
  }
  ctx.flush();

  // data[output_frameno] = (input_frameno, !invalid)
  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    &[
      Some(0), // I-frame
      Some(4),
      Some(2),
      Some(1),
      Some(2),
      Some(3),
      Some(4),
    ]
  );
}

#[test]
fn output_frameno_no_scene_change_at_flash_smaller_than_max_len_flash() {
  // Test output_frameno configurations when there's a multi-frame flash
  // with length equal to the max flash length

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    10,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);
  assert_eq!(ctx.inner.inter_cfg.group_input_len, 4);

  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MIN);
  ctx.flush();

  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    &[
      Some(0), // I-frame
      Some(4),
      Some(2),
      Some(1),
      Some(2),
      Some(3),
      Some(4),
      None,
      Some(6),
      Some(5),
      Some(6),
      Some(7),
      None,
    ]
  );
}

#[test]
fn output_frameno_scene_change_before_flash_longer_than_max_flash_len() {
  // Test output_frameno configurations when there's a multi-frame flash
  // with length greater than the max flash length

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    10,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);
  assert_eq!(ctx.inner.inter_cfg.group_input_len, 4);

  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MAX);
  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MIN);
  ctx.flush();

  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    &[
      Some(0), // I-frame
      None,
      None,
      Some(1),
      None,
      None,
      None,
      Some(2), // I-frame
      Some(6),
      Some(4),
      Some(3),
      Some(4),
      Some(5),
      Some(6),
      Some(10),
      Some(8),
      Some(7),
      Some(8),
      Some(9),
      Some(10),
      None,
      None,
      Some(11),
      None,
      None,
      None,
    ]
  );
}

#[test]
fn output_frameno_scene_change_after_multiple_flashes() {
  // Test output_frameno configurations when there are multiple consecutive flashes

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    10,
    0,
    false,
    0,
    false,
    10,
    None,
  );

  // TODO: when we support more pyramid depths, this test will need tweaks.
  assert_eq!(ctx.inner.inter_cfg.pyramid_depth, 2);
  assert_eq!(ctx.inner.inter_cfg.group_input_len, 4);

  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, u8::MIN);
  send_test_frame(&mut ctx, 40);
  send_test_frame(&mut ctx, 100);
  send_test_frame(&mut ctx, 160);
  send_test_frame(&mut ctx, 240);
  send_test_frame(&mut ctx, 240);
  send_test_frame(&mut ctx, 240);
  send_test_frame(&mut ctx, 240);
  send_test_frame(&mut ctx, 240);
  send_test_frame(&mut ctx, 240);
  ctx.flush();

  let data = get_frame_invariants(ctx)
    .map(|fi| fi.map(|fi| fi.input_frameno))
    .collect::<Vec<_>>();

  assert_eq!(
    &data[..],
    &[
      Some(0), // I-frame
      Some(4),
      Some(2),
      Some(1),
      Some(2),
      Some(3),
      Some(4),
      Some(5),
      Some(9),
      Some(7),
      Some(6),
      Some(7),
      Some(8),
      Some(9),
      None,
      None,
      Some(10),
      None,
      None,
      None,
    ]
  );
}

#[derive(Clone, Copy)]
struct LookaheadTestExpectations {
  pre_receive_frame_q_lens: [usize; 60],
  pre_receive_fi_lens: [usize; 60],
  post_receive_frame_q_lens: [usize; 60],
  post_receive_fi_lens: [usize; 60],
}

#[test]
fn lookahead_size_properly_bounded_8() {
  const LOOKAHEAD_SIZE: usize = 8;
  const EXPECTATIONS: LookaheadTestExpectations = LookaheadTestExpectations {
    pre_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
      21, 19, 20, 20, 21, 19, 20, 20, 21, 19, 20, 20, 21, 19, 20, 20, 21, 19,
      20, 20, 21, 19, 20, 20, 21, 19, 20, 20, 21, 19, 20, 20, 21, 19, 20, 20,
      21, 19, 20, 20,
    ],
    pre_receive_fi_lens: [
      0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 7, 7, 7, 7, 13, 13, 13, 13, 19, 19, 19,
      14, 20, 19, 19, 14, 20, 19, 19, 14, 20, 19, 19, 14, 20, 19, 19, 14, 20,
      19, 19, 14, 20, 19, 19, 14, 20, 19, 19, 14, 20, 19, 19, 14, 20, 19, 19,
      14, 20, 19,
    ],
    post_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
      18, 19, 19, 20, 18, 19, 19, 20, 18, 19, 19, 20, 18, 19, 19, 20, 18, 19,
      19, 20, 18, 19, 19, 20, 18, 19, 19, 20, 18, 19, 19, 20, 18, 19, 19, 20,
      18, 19, 19, 20,
    ],
    post_receive_fi_lens: [
      0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 7, 7, 7, 7, 13, 13, 13, 13, 19, 19, 14,
      14, 19, 19, 14, 14, 19, 19, 14, 14, 19, 19, 14, 14, 19, 19, 14, 14, 19,
      19, 14, 14, 19, 19, 14, 14, 19, 19, 14, 14, 19, 19, 14, 14, 19, 19, 14,
      14, 19, 19,
    ],
  };
  lookahead_size_properly_bounded(LOOKAHEAD_SIZE, false, &EXPECTATIONS);
}

#[test]
fn lookahead_size_properly_bounded_10() {
  const LOOKAHEAD_SIZE: usize = 10;
  const EXPECTATIONS: LookaheadTestExpectations = LookaheadTestExpectations {
    pre_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
      21, 22, 23, 20, 21, 22, 23, 20, 21, 22, 23, 20, 21, 22, 23, 20, 21, 22,
      23, 20, 21, 22, 23, 20, 21, 22, 23, 20, 21, 22, 23, 20, 21, 22, 23, 20,
      21, 22, 23, 20,
    ],
    pre_receive_fi_lens: [
      0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 7, 7, 7, 7, 13, 13, 13, 13, 19, 19, 19,
      19, 25, 19, 19, 19, 25, 19, 19, 19, 25, 19, 19, 19, 25, 19, 19, 19, 25,
      19, 19, 19, 25, 19, 19, 19, 25, 19, 19, 19, 25, 19, 19, 19, 25, 19, 19,
      19, 25, 19,
    ],
    post_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
      21, 22, 19, 20, 21, 22, 19, 20, 21, 22, 19, 20, 21, 22, 19, 20, 21, 22,
      19, 20, 21, 22, 19, 20, 21, 22, 19, 20, 21, 22, 19, 20, 21, 22, 19, 20,
      21, 22, 19, 20,
    ],
    post_receive_fi_lens: [
      0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 7, 7, 7, 7, 13, 13, 13, 13, 19, 19, 19,
      19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
      19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
      19, 19, 19,
    ],
  };
  lookahead_size_properly_bounded(LOOKAHEAD_SIZE, false, &EXPECTATIONS);
}

#[test]
fn lookahead_size_properly_bounded_16() {
  const LOOKAHEAD_SIZE: usize = 16;
  const EXPECTATIONS: LookaheadTestExpectations = LookaheadTestExpectations {
    pre_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
      21, 22, 23, 24, 25, 26, 27, 28, 29, 27, 28, 28, 29, 27, 28, 28, 29, 27,
      28, 28, 29, 27, 28, 28, 29, 27, 28, 28, 29, 27, 28, 28, 29, 27, 28, 28,
      29, 27, 28, 28,
    ],
    pre_receive_fi_lens: [
      0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 7, 7, 7, 7, 13, 13, 13, 13, 19, 19, 19,
      19, 25, 25, 25, 25, 31, 31, 31, 26, 32, 31, 31, 26, 32, 31, 31, 26, 32,
      31, 31, 26, 32, 31, 31, 26, 32, 31, 31, 26, 32, 31, 31, 26, 32, 31, 31,
      26, 32, 31,
    ],
    post_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
      21, 22, 23, 24, 25, 26, 27, 28, 26, 27, 27, 28, 26, 27, 27, 28, 26, 27,
      27, 28, 26, 27, 27, 28, 26, 27, 27, 28, 26, 27, 27, 28, 26, 27, 27, 28,
      26, 27, 27, 28,
    ],
    post_receive_fi_lens: [
      0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 7, 7, 7, 7, 13, 13, 13, 13, 19, 19, 19,
      19, 25, 25, 25, 25, 31, 31, 26, 26, 31, 31, 26, 26, 31, 31, 26, 26, 31,
      31, 26, 26, 31, 31, 26, 26, 31, 31, 26, 26, 31, 31, 26, 26, 31, 31, 26,
      26, 31, 31,
    ],
  };
  lookahead_size_properly_bounded(LOOKAHEAD_SIZE, false, &EXPECTATIONS);
}

#[test]
fn lookahead_size_properly_bounded_lowlatency_8() {
  const LOOKAHEAD_SIZE: usize = 8;
  const EXPECTATIONS: LookaheadTestExpectations = LookaheadTestExpectations {
    pre_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 13, 13, 13, 13, 13, 13, 13,
      13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
      13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13,
      13, 13, 13, 13,
    ],
    pre_receive_fi_lens: [
      0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10,
      10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
      10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10,
      10, 10, 10,
    ],
    post_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12,
      12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
      12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
      12, 12, 12, 12,
    ],
    post_receive_fi_lens: [
      0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
      9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
      9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    ],
  };
  lookahead_size_properly_bounded(LOOKAHEAD_SIZE, true, &EXPECTATIONS);
}

#[test]
fn lookahead_size_properly_bounded_lowlatency_1() {
  const LOOKAHEAD_SIZE: usize = 1;
  const EXPECTATIONS: LookaheadTestExpectations = LookaheadTestExpectations {
    pre_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
      6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
      6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
    ],
    pre_receive_fi_lens: [
      0, 0, 0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
      3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
      3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    ],
    post_receive_frame_q_lens: [
      1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
      5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
      5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    ],
    post_receive_fi_lens: [
      0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
      2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
      2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    ],
  };
  lookahead_size_properly_bounded(LOOKAHEAD_SIZE, true, &EXPECTATIONS);
}

fn lookahead_size_properly_bounded(
  rdo_lookahead: usize, low_latency: bool,
  expectations: &LookaheadTestExpectations,
) {
  // Test that lookahead reads in the proper number of frames at once

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    100,
    8,
    ChromaSampling::Cs420,
    0,
    100,
    0,
    low_latency,
    0,
    true,
    rdo_lookahead,
    None,
  );

  const LIMIT: usize = 60;

  let mut pre_receive_frame_q_lens = [0; LIMIT];
  let mut pre_receive_fi_lens = [0; LIMIT];
  let mut post_receive_frame_q_lens = [0; LIMIT];
  let mut post_receive_fi_lens = [0; LIMIT];

  for i in 0..LIMIT {
    let input = ctx.new_frame();
    let _ = ctx.send_frame(input);
    pre_receive_frame_q_lens[i] = ctx.inner.frame_q.len();
    pre_receive_fi_lens[i] = ctx.inner.frame_data.len();
    while ctx.receive_packet().is_ok() {
      // Receive packets until lookahead consumed, due to pyramids receiving frames in groups
    }
    post_receive_frame_q_lens[i] = ctx.inner.frame_q.len();
    post_receive_fi_lens[i] = ctx.inner.frame_data.len();
  }

  assert_eq!(
    &pre_receive_frame_q_lens[..],
    &expectations.pre_receive_frame_q_lens[..]
  );
  assert_eq!(&pre_receive_fi_lens[..], &expectations.pre_receive_fi_lens[..]);
  assert_eq!(
    &post_receive_frame_q_lens[..],
    &expectations.post_receive_frame_q_lens[..]
  );
  assert_eq!(
    &post_receive_fi_lens[..],
    &expectations.post_receive_fi_lens[..]
  );

  ctx.flush();
  let end = ctx.inner.frame_q.get(&(LIMIT as u64));
  assert!(end.is_some());
  assert!(end.unwrap().is_none());

  while let Ok(_) | Err(EncoderStatus::Encoded) = ctx.receive_packet() {
    // Receive packets until all frames consumed
  }
  assert_eq!(ctx.inner.frames_processed, LIMIT as u64);
}

#[test]
fn zero_frames() {
  let config = Config::default();
  let mut ctx: Context<u8> = config.new_context().unwrap();
  ctx.flush();
  assert_eq!(ctx.receive_packet(), Err(EncoderStatus::LimitReached));
}

#[test]
fn tile_cols_overflow() {
  let enc = EncoderConfig { tile_cols: usize::MAX, ..Default::default() };
  let config = Config::new().with_encoder_config(enc);
  let _: Result<Context<u8>, _> = config.new_context();
}

#[test]
fn max_key_frame_interval_overflow() {
  let enc = EncoderConfig {
    max_key_frame_interval: i32::MAX as u64,
    reservoir_frame_delay: None,
    ..Default::default()
  };
  let config = Config::new().with_encoder_config(enc);
  let _: Result<Context<u8>, _> = config.new_context();
}

#[test]
fn target_bitrate_overflow() {
  let enc = EncoderConfig {
    bitrate: i32::MAX,
    time_base: Rational::new(i64::MAX as u64, 1),
    ..Default::default()
  };
  let config = Config::new().with_encoder_config(enc);
  let _: Result<Context<u8>, _> = config.new_context();
}

#[test]
fn time_base_den_divide_by_zero() {
  let enc =
    EncoderConfig { time_base: Rational::new(1, 0), ..Default::default() };
  let config = Config::new().with_encoder_config(enc);
  let _: Result<Context<u8>, _> = config.new_context();
}

#[test]
fn large_width_assert() {
  let enc = EncoderConfig { width: u32::MAX as usize, ..Default::default() };
  let config = Config::new().with_encoder_config(enc);
  let _: Result<Context<u8>, _> = config.new_context();
}

#[test]
fn reservoir_max_overflow() {
  let enc = EncoderConfig {
    reservoir_frame_delay: Some(i32::MAX),
    bitrate: i32::MAX,
    time_base: Rational::new(i32::MAX as u64 * 2, 1),
    ..Default::default()
  };
  let config = Config::new().with_encoder_config(enc);
  let _: Result<Context<u8>, _> = config.new_context();
}

#[test]
fn zero_width() {
  let enc = EncoderConfig { width: 0, ..Default::default() };
  let config = Config::new().with_encoder_config(enc);
  let res: Result<Context<u8>, _> = config.new_context();
  assert!(res.is_err());
}

#[test]
fn rdo_lookahead_frames_overflow() {
  let enc = EncoderConfig {
    speed_settings: SpeedSettings {
      rdo_lookahead_frames: usize::MAX,
      ..Default::default()
    },
    ..Default::default()
  };
  let config = Config::new().with_encoder_config(enc);
  let res: Result<Context<u8>, _> = config.new_context();
  assert!(res.is_err());
}

#[test]
fn log_q_exp_overflow() {
  let enc = EncoderConfig {
    width: 16,
    height: 16,
    sample_aspect_ratio: Rational::new(1, 1),
    bit_depth: 8,
    chroma_sampling: ChromaSampling::Cs420,
    chroma_sample_position: ChromaSamplePosition::Unknown,
    pixel_range: PixelRange::Limited,
    color_description: None,
    mastering_display: None,
    content_light: None,
    level_idx: Some(31),
    enable_timing_info: false,
    ext_partitions: false,
    forced_partition: None,
    still_picture: false,
    filter_intra: false,
    palette: false,
    error_resilient: false,
    switch_frame_interval: 0,
    time_base: Rational { num: 1, den: 25 },
    min_key_frame_interval: 12,
    max_key_frame_interval: 240,
    reservoir_frame_delay: None,
    low_latency: false,
    deep_pyramids: false,
    quantizer: 100,
    cdef_search: false,
    temporal_filter: false,
    tx_search: false,
    restoration_search: None,
    tpl_recon: false,
    switchable_filters: false,
    quant_matrices: false,
    coeff_opt: false,
    variance_boost: false,
    psy_rd: false,
    sah_tune: false,
    noise_norm_strength: 1,
    sharpness: 1,
    motion_modes: false,
    compound_modes: false,
    min_quantizer: 64,
    bitrate: 1,
    tune: Tune::Psychovisual,
    film_grain_params: None,
    film_grain: 0,
    film_grain_denoise: false,
    tile_cols: 0,
    tile_rows: 0,
    tiles: 0,
    speed_settings: SpeedSettings {
      multiref: false,
      fast_deblock: true,
      rdo_lookahead_frames: 40,
      scene_detection_mode: SceneDetectionSpeed::None,
      cdef: true,
      lrf: true,
      partition: PartitionSpeedSettings {
        partition_range: PartitionRange::new(
          BlockSize::BLOCK_64X64,
          BlockSize::BLOCK_64X64,
        ),
        encode_bottomup: false,
        non_square_partition_max_threshold: BlockSize::BLOCK_4X4,
      },
      transform: TransformSpeedSettings {
        reduced_tx_set: true,
        tx_domain_distortion: true,
        tx_domain_rate: false,
        rdo_tx_decision: false,
        ..Default::default()
      },
      prediction: PredictionSpeedSettings {
        prediction_modes: PredictionModesSetting::Simple,
        ..Default::default()
      },
      motion: MotionSpeedSettings {
        include_near_mvs: false,
        use_satd_subpel: false,
        ..Default::default()
      },
      ..Default::default()
    },
    ..Default::default()
  };
  let config = Config::new().with_encoder_config(enc).with_threads(1);

  let mut ctx: Context<u8> = config.new_context().unwrap();
  for _ in 0..2 {
    ctx.send_frame(ctx.new_frame()).unwrap();
  }
  ctx.flush();

  ctx.receive_packet().unwrap();
  let _ = ctx.receive_packet();
}

#[test]
fn guess_frame_subtypes_assert() {
  let enc = EncoderConfig {
    width: 16,
    height: 16,
    sample_aspect_ratio: Rational::new(1, 1),
    bit_depth: 8,
    chroma_sampling: ChromaSampling::Cs420,
    chroma_sample_position: ChromaSamplePosition::Unknown,
    pixel_range: PixelRange::Limited,
    color_description: None,
    mastering_display: None,
    content_light: None,
    level_idx: Some(31),
    enable_timing_info: false,
    ext_partitions: false,
    forced_partition: None,
    still_picture: false,
    filter_intra: false,
    palette: false,
    error_resilient: false,
    switch_frame_interval: 0,
    time_base: Rational { num: 1, den: 25 },
    min_key_frame_interval: 0,
    max_key_frame_interval: 1,
    reservoir_frame_delay: None,
    low_latency: false,
    deep_pyramids: false,
    quantizer: 100,
    cdef_search: false,
    temporal_filter: false,
    tx_search: false,
    restoration_search: None,
    tpl_recon: false,
    switchable_filters: false,
    quant_matrices: false,
    coeff_opt: false,
    variance_boost: false,
    psy_rd: false,
    sah_tune: false,
    noise_norm_strength: 1,
    sharpness: 1,
    motion_modes: false,
    compound_modes: false,
    min_quantizer: 0,
    bitrate: 16384,
    tune: Tune::Psychovisual,
    film_grain_params: None,
    film_grain: 0,
    film_grain_denoise: false,
    tile_cols: 0,
    tile_rows: 0,
    tiles: 0,
    speed_settings: SpeedSettings {
      multiref: false,
      fast_deblock: true,
      rdo_lookahead_frames: 40,
      scene_detection_mode: SceneDetectionSpeed::None,
      cdef: true,
      lrf: true,
      partition: PartitionSpeedSettings {
        partition_range: PartitionRange::new(
          BlockSize::BLOCK_64X64,
          BlockSize::BLOCK_64X64,
        ),
        encode_bottomup: false,
        non_square_partition_max_threshold: BlockSize::BLOCK_4X4,
      },
      transform: TransformSpeedSettings {
        reduced_tx_set: true,
        tx_domain_distortion: true,
        tx_domain_rate: false,
        rdo_tx_decision: false,
        ..Default::default()
      },
      prediction: PredictionSpeedSettings {
        prediction_modes: PredictionModesSetting::Simple,
        ..Default::default()
      },
      motion: MotionSpeedSettings {
        include_near_mvs: false,
        use_satd_subpel: false,
        ..Default::default()
      },
      ..Default::default()
    },
    ..Default::default()
  };
  let config = Config::new().with_encoder_config(enc).with_threads(1);

  let mut ctx: Context<u8> = config.new_context().unwrap();
  ctx.send_frame(ctx.new_frame()).unwrap();
  ctx.flush();

  ctx.receive_packet().unwrap();
}

#[test]
fn min_quantizer_bounds_correctly() {
  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    255,
    8,
    ChromaSampling::Cs420,
    25,
    25,
    25000,
    true,
    0,
    true,
    1,
    Some(100),
  );

  let limit = 25;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  for i in 0..limit {
    ctx.inner.encode_packet(i).unwrap();
    let frame_data = ctx.inner.frame_data.get(&i).unwrap().as_ref().unwrap();
    if i == 0 {
      assert_eq!(68, frame_data.fi.base_q_idx);
    } else {
      assert_eq!(96, frame_data.fi.base_q_idx);
    }
  }

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    255,
    8,
    ChromaSampling::Cs420,
    25,
    25,
    2000,
    true,
    0,
    true,
    1,
    Some(100),
  );

  let limit = 25;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  for i in 0..limit {
    ctx.inner.encode_packet(i).unwrap();
    let frame_data = ctx.inner.frame_data.get(&i).unwrap().as_ref().unwrap();
    if i == 0 {
      assert!(frame_data.fi.base_q_idx > 68);
    } else {
      assert!(frame_data.fi.base_q_idx > 96);
    }
  }
}

#[test]
fn max_quantizer_bounds_correctly() {
  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    120,
    8,
    ChromaSampling::Cs420,
    25,
    25,
    2000,
    true,
    0,
    true,
    1,
    None,
  );

  let limit = 25;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  for i in 0..limit {
    ctx.inner.encode_packet(i).unwrap();
    let frame_data = ctx.inner.frame_data.get(&i).unwrap().as_ref().unwrap();
    if i == 0 {
      assert_eq!(95, frame_data.fi.base_q_idx);
    } else {
      assert_eq!(115, frame_data.fi.base_q_idx);
    }
  }

  let mut ctx = setup_encoder::<u8>(
    64,
    80,
    10,
    120,
    8,
    ChromaSampling::Cs420,
    25,
    25,
    20000,
    true,
    0,
    true,
    1,
    None,
  );

  let limit = 25;
  send_frames(&mut ctx, limit, 0);
  ctx.flush();

  for i in 0..limit {
    ctx.inner.encode_packet(i).unwrap();
    let frame_data = ctx.inner.frame_data.get(&i).unwrap().as_ref().unwrap();
    if i == 0 {
      assert!(frame_data.fi.base_q_idx < 95);
    } else {
      assert!(frame_data.fi.base_q_idx < 115);
    }
  }
}

mod deep_pyramids {
  use super::*;
  use crate::api::deep::{plan_group, DeepState, GroupFrame, MAX_GROUP_LEN};
  use crate::header::ReferenceMode;
  use crate::partition::RefType::*;
  use crate::partition::{INTER_REFS_PER_FRAME, REF_FRAMES};

  /// (offset, level, show_existing_frame, show_frame, past, future)
  fn group_tuples(
    len: u64,
  ) -> Vec<(u64, u64, bool, bool, Option<u64>, Option<u64>)> {
    plan_group(len)
      .iter()
      .map(|f| {
        (
          f.offset,
          f.level,
          f.show_existing_frame,
          f.show_frame,
          (!f.show_existing_frame).then_some(f.past),
          f.future,
        )
      })
      .collect()
  }

  #[test]
  fn group_order_depth_2() {
    assert_eq!(
      group_tuples(4),
      [
        (4, 0, false, false, Some(0), None),
        (2, 1, false, false, Some(0), Some(4)),
        (1, 2, false, true, Some(0), Some(2)),
        (2, 1, true, true, None, None),
        (3, 2, false, true, Some(2), Some(4)),
        (4, 0, true, true, None, None),
      ]
    );
  }

  #[test]
  fn group_order_depth_3() {
    assert_eq!(
      group_tuples(8),
      [
        (8, 0, false, false, Some(0), None),
        (4, 1, false, false, Some(0), Some(8)),
        (2, 2, false, false, Some(0), Some(4)),
        (1, 3, false, true, Some(0), Some(2)),
        (2, 2, true, true, None, None),
        (3, 3, false, true, Some(2), Some(4)),
        (4, 1, true, true, None, None),
        (6, 2, false, false, Some(4), Some(8)),
        (5, 3, false, true, Some(4), Some(6)),
        (6, 2, true, true, None, None),
        (7, 3, false, true, Some(6), Some(8)),
        (8, 0, true, true, None, None),
      ]
    );
  }

  #[test]
  fn group_order_short() {
    assert_eq!(group_tuples(1), [(1, 0, false, true, Some(0), None)]);
    assert_eq!(
      group_tuples(2),
      [
        (2, 0, false, false, Some(0), None),
        (1, 1, false, true, Some(0), Some(2)),
        (2, 0, true, true, None, None),
      ]
    );
    assert_eq!(
      group_tuples(3),
      [
        (3, 0, false, false, Some(0), None),
        (1, 1, false, true, Some(0), Some(3)),
        (2, 2, false, true, Some(1), Some(3)),
        (3, 0, true, true, None, None),
      ]
    );
  }

  /// Every length up to 32 codes each frame once, shows the frames in
  ///  order, and only references coded lower-level frames.
  #[test]
  fn group_properties() {
    for len in 1..=MAX_GROUP_LEN {
      let group = plan_group(len);
      let mut coded_level = vec![None; len as usize + 1];
      coded_level[0] = Some(0);
      let mut shown = Vec::new();
      let mut max_level = 0;
      for &GroupFrame {
        offset,
        level,
        show_existing_frame,
        show_frame,
        past,
        future,
        ..
      } in &group
      {
        if show_existing_frame {
          assert_eq!(coded_level[offset as usize], Some(level));
          assert!(show_frame);
          shown.push(offset);
          continue;
        }
        assert!(coded_level[offset as usize].is_none(), "len {len}");
        assert!(past < offset);
        let past_level = coded_level[past as usize].expect("past is coded");
        assert!(past_level < level || (past == 0 && level == 0));
        if let Some(future) = future {
          assert!(future > offset);
          let future_level =
            coded_level[future as usize].expect("future is coded");
          assert!(future_level < level);
        } else {
          assert_eq!((offset, level), (len, 0));
        }
        coded_level[offset as usize] = Some(level);
        max_level = max_level.max(level);
        if show_frame {
          shown.push(offset);
        }
      }
      assert_eq!(shown, (1..=len).collect::<Vec<_>>(), "len {len}");
      // The depth is the number of halvings down to single frames.
      let depth = 64 - (len - 1).leading_zeros() as u64;
      assert_eq!(max_level, depth, "len {len}");
      if len.is_power_of_two() {
        // Every frame that is not a leaf is hidden and shown again.
        assert_eq!(group.len() as u64, len + len / 2);
      }
    }
  }

  /// The coded frames of a group as (offset, rc_level).
  fn group_rc_levels(len: u64) -> Vec<(u64, u64)> {
    plan_group(len)
      .iter()
      .filter(|f| !f.show_existing_frame)
      .map(|f| (f.offset, f.rc_level))
      .collect()
  }

  /// A 4-frame group takes the quantizer levels of the default pyramid.
  #[test]
  fn group_rc_levels_depth_2() {
    assert_eq!(group_rc_levels(4), [(4, 0), (2, 1), (1, 2), (3, 2)]);
  }

  /// Longer groups keep the default pyramid's cadence: P quantizers at every
  ///  fourth frame, B0 between them, B1 on the leaves.
  #[test]
  fn group_rc_levels_keep_default_cadence() {
    for len in [8, 16, 32] {
      for (offset, rc_level) in group_rc_levels(len) {
        let expected = match offset % 4 {
          0 => 0,
          2 => 1,
          _ => 2,
        };
        assert_eq!(rc_level, expected, "len {len} offset {offset}");
      }
    }
  }

  /// In every group, the frames no other frame references take the leaf
  ///  quantizer, the frames only those reference the B0 one, and all other
  ///  frames the P one.
  #[test]
  fn group_rc_levels_follow_height() {
    for len in 1..=MAX_GROUP_LEN {
      let group = plan_group(len);
      let coded: Vec<&GroupFrame> =
        group.iter().filter(|f| !f.show_existing_frame).collect();
      let children = |offset: u64| {
        coded
          .iter()
          .filter(|c| c.past == offset || c.future == Some(offset))
          .filter(|c| c.offset != offset && c.offset < len)
          .copied()
          .collect::<Vec<_>>()
      };
      for f in &coded {
        // The anchor's children are the frames inside the group that
        //  reference it directly.
        let kids = children(f.offset);
        let height = if kids.is_empty() {
          0
        } else if kids.iter().all(|k| children(k.offset).is_empty()) {
          1
        } else {
          2
        };
        assert_eq!(
          f.rc_level,
          crate::api::deep::rc_level(height),
          "len {len} offset {}",
          f.offset
        );
      }
      for f in group.iter().filter(|f| f.show_existing_frame) {
        assert_eq!(f.rc_level, 0);
      }
    }
  }

  /// The reference pictures of a coded frame, by reference type.
  #[derive(Debug, PartialEq, Eq)]
  struct PlannedRefs {
    input: u64,
    level: u64,
    refs: [u64; INTER_REFS_PER_FRAME],
    primary: u64,
    stored: bool,
  }

  /// Simulates the reference slots across a sequence of groups, checks
  ///  every planned frame against them, and returns the coded frames.
  fn check_planned_groups(lens: &[u64]) -> Vec<PlannedRefs> {
    let mut state = DeepState::new(true, 64, 64);
    state.start_gop(0);
    // (input frame number, level) per slot.
    let mut slots = [Some((0u64, 0u64)); REF_FRAMES];
    let mut displayed = 0;
    let mut planned = Vec::new();
    for &len in lens {
      let base = state.base;
      state.plan(len);
      let group = plan_group(len);
      assert_eq!(state.pending.len(), group.len());
      for (f, gf) in state.pending.drain(..).zip(group) {
        assert_eq!(f.input_frameno, base + gf.offset);
        if f.show_existing_frame {
          assert_eq!(f.refresh_frame_flags, 0);
          assert_eq!(
            slots[f.frame_to_show_map_idx as usize].map(|s| s.0),
            Some(f.input_frameno)
          );
          assert_eq!(f.input_frameno, displayed + 1);
          displayed += 1;
          continue;
        }
        let input = f.input_frameno;
        let refs = f.ref_frames.map(|s| slots[s as usize].unwrap().0);
        for &r in &refs {
          assert_ne!(r, input);
          assert!(r.abs_diff(input) <= 127, "reference too far");
        }
        // The nearest lower-level neighbours.
        assert_eq!(refs[LAST_FRAME.to_index()], base + gf.past);
        if let Some(future) = gf.future {
          assert!(f.reference_select);
          assert_eq!(refs[BWDREF_FRAME.to_index()], base + future);
        } else {
          assert!(!f.reference_select);
          assert_eq!(input, base + len);
        }
        let stored = f.refresh_frame_flags != 0;
        if stored {
          assert_eq!(f.refresh_frame_flags.count_ones(), 1);
          let slot = f.refresh_frame_flags.trailing_zeros() as usize;
          assert_eq!(f.frame_to_show_map_idx as usize, slot);
          slots[slot] = Some((input, f.level));
        } else {
          // Only the top layer of a 32-frame group is not stored.
          assert!(f.show_frame);
          assert_eq!((len, f.level), (32, 5));
        }
        if f.show_frame {
          assert_eq!(input, displayed + 1);
          displayed += 1;
        } else {
          assert!(input > displayed + 1);
        }
        assert!((1..=8).contains(&f.me_range_scale));
        planned.push(PlannedRefs {
          input,
          level: f.level,
          refs,
          primary: refs[f.primary_ref_frame as usize],
          stored,
        });
      }
      assert_eq!(displayed, base + len);
    }
    planned
  }

  #[test]
  fn planned_reference_slots() {
    check_planned_groups(&[32; 12]);
    check_planned_groups(&[4, 8, 16, 32, 16, 8, 4, 32, 32, 32, 32, 32]);
    check_planned_groups(&[1]);
    check_planned_groups(&[16, 16, 32, 16, 8, 4, 2, 1]);
    // A one-frame group is coded at layer 1 and only ever ends a GOP (the
    //  window rule leaves it as the last frame before a keyframe).
    for len in [2, 4, 8, 16, 32] {
      check_planned_groups(&[32, len, 32, 16, 16, len, len, 32]);
      check_planned_groups(&[32, len, 1]);
    }
  }

  // SAH: av1_generate_rps_info, set_ref_list_counts, prune_refs
  #[test]
  fn planned_reference_lists() {
    // The second of two 32-frame groups, one frame per level. After the
    //  first group, slots 0..8 hold 0 (keyframe), 32, 0, 0, 16, 24, 28, 30,
    //  with the latest level-0 frame in slot 1 and level-1 frame in slot 4.
    let planned = check_planned_groups(&[32, 32]);
    let refs = |input: u64| {
      let p = planned.iter().find(|p| p.input == input).unwrap();
      (p.level, p.refs, p.primary, p.stored)
    };
    // The anchor: LAST2 is the keyframe, LAST3 repeats it and is pruned to
    //  LAST, ALTREF2 is the latest level-1 frame.
    assert_eq!(refs(64), (0, [32, 0, 32, 32, 32, 16, 32], 32, true));
    // GOLDEN would repeat LAST3 (the keyframe) and is pruned to LAST. The
    //  primary reference is the first of the highest layer not above 1.
    assert_eq!(refs(48), (1, [32, 16, 0, 32, 64, 24, 28], 16, true));
    assert_eq!(refs(40), (2, [32, 24, 16, 32, 48, 64, 28], 24, true));
    assert_eq!(refs(36), (3, [32, 28, 16, 0, 40, 48, 64], 28, true));
    assert_eq!(refs(34), (4, [32, 30, 16, 64, 36, 40, 48], 30, true));
    assert_eq!(refs(33), (5, [32, 16, 48, 64, 34, 36, 40], 34, false));
    // The top layer is not stored.
    assert_eq!(planned.iter().filter(|p| !p.stored).count(), 32);

    // A single frame before a keyframe, after a 32-frame group: low-delay
    //  references, no future list.
    let planned = check_planned_groups(&[32, 1]);
    let p = planned.last().unwrap();
    assert_eq!(
      (p.input, p.refs, p.primary, p.stored),
      (33, [32, 16, 0, 32, 32, 32, 32], 16, true)
    );
  }

  fn deep_encoder(
    no_scene_detection: bool, max_keyint: u64, low_latency: bool,
  ) -> Context<u8> {
    let mut cfg = setup_config(
      64,
      80,
      10,
      100,
      8,
      ChromaSampling::Cs420,
      0,
      max_keyint,
      0,
      low_latency,
      0,
      no_scene_detection,
      10,
      None,
    );
    cfg.enc.deep_pyramids = true;
    cfg.new_context().unwrap()
  }

  /// Replays the frame headers against the reference slots and returns the
  ///  coded (not shown again) frames as (input, level, show_frame).
  fn check_stream(
    fis: &[FrameInvariants<u8>], limit: u64, keyframes: &[u64],
  ) -> Vec<(u64, u64, bool)> {
    let mut slots = [None::<u64>; REF_FRAMES];
    let mut displayed = 0;
    let mut gop_start = 0;
    let mut seen_keyframes = Vec::new();
    let mut coded = Vec::new();
    for fi in fis {
      let input = fi.input_frameno;
      if fi.is_show_existing_frame() {
        assert_eq!(slots[fi.frame_to_show_map_idx as usize], Some(input));
        assert!(fi.show_frame);
        assert_eq!(input, displayed);
        displayed += 1;
        continue;
      }
      coded.push((input, fi.pyramid_level, fi.show_frame));
      if fi.frame_type == FrameType::KEY {
        assert!(fi.show_frame);
        assert_eq!(input, displayed);
        displayed += 1;
        gop_start = input;
        seen_keyframes.push(input);
        assert_eq!(fi.refresh_frame_flags, (1 << REF_FRAMES) - 1);
        slots = [Some(input); REF_FRAMES];
        continue;
      }
      assert_eq!(fi.frame_type, FrameType::INTER);
      assert_eq!(fi.order_hint, ((input - gop_start) & 0xff) as u32);
      for i in 0..INTER_REFS_PER_FRAME {
        let r = slots[fi.ref_frames[i] as usize].expect("filled slot");
        assert!(r >= gop_start, "reference across a keyframe");
        assert_ne!(r, input);
        assert!(r.abs_diff(input) <= 127);
      }
      // Compound prediction is allowed when BWDREF is a future frame.
      let bwd =
        slots[fi.ref_frames[BWDREF_FRAME.to_index()] as usize].unwrap();
      assert_eq!(fi.reference_mode == ReferenceMode::SELECT, bwd > input);
      // A leaf no later frame references is not stored.
      if fi.refresh_frame_flags == 0 {
        assert!(fi.show_frame);
      } else {
        assert_eq!(fi.refresh_frame_flags.count_ones(), 1);
        slots[fi.refresh_frame_flags.trailing_zeros() as usize] = Some(input);
      }
      if fi.show_frame {
        assert_eq!(input, displayed);
        displayed += 1;
      } else {
        assert!(input > displayed);
      }
    }
    assert_eq!(displayed, limit);
    assert_eq!(seen_keyframes, keyframes);
    coded
  }

  fn collect(ctx: Context<u8>) -> Vec<FrameInvariants<u8>> {
    get_frame_invariants(ctx)
      .map(|fi| fi.expect("deep pyramids leave no invalid frames"))
      .collect()
  }

  #[test]
  fn full_group_levels() {
    let mut ctx = deep_encoder(true, 240, false);
    assert!(ctx.inner.inter_cfg.deep);
    let limit = 33;
    send_frames(&mut ctx, limit, 0);
    ctx.flush();
    let coded = check_stream(&collect(ctx), limit, &[0]);
    assert_eq!(
      &coded[..8],
      &[
        (0, 0, true),
        (32, 0, false),
        (16, 1, false),
        (8, 2, false),
        (4, 3, false),
        (2, 4, false),
        (1, 5, true),
        (3, 5, true),
      ]
    );
  }

  /// Deep frames take the quantizer sub-types of the default pyramid: the
  ///  P sub-type at every fourth frame of a full group, B0 between those,
  ///  and B1 on the leaves.
  #[test]
  fn full_group_subtypes() {
    use crate::rate::{
      FRAME_SUBTYPE_B0, FRAME_SUBTYPE_B1, FRAME_SUBTYPE_I, FRAME_SUBTYPE_P,
    };
    let mut ctx = deep_encoder(true, 240, false);
    let limit = 33;
    send_frames(&mut ctx, limit, 0);
    ctx.flush();
    for fi in collect(ctx).iter().filter(|fi| !fi.is_show_existing_frame()) {
      let expected = match fi.input_frameno {
        0 => FRAME_SUBTYPE_I,
        n if n % 4 == 0 => FRAME_SUBTYPE_P,
        n if n % 2 == 0 => FRAME_SUBTYPE_B0,
        _ => FRAME_SUBTYPE_B1,
      };
      assert_eq!(fi.get_frame_subtype(), expected, "{}", fi.input_frameno);
    }
  }

  #[interpolate_test(len_1, 1)]
  #[interpolate_test(len_2, 2)]
  #[interpolate_test(len_3, 3)]
  #[interpolate_test(len_5, 5)]
  #[interpolate_test(len_17, 17)]
  #[interpolate_test(len_33, 33)]
  #[interpolate_test(len_34, 34)]
  #[interpolate_test(len_100, 100)]
  fn clip_length(limit: u64) {
    let mut ctx = deep_encoder(true, 240, false);
    send_frames(&mut ctx, limit, 0);
    ctx.flush();
    check_stream(&collect(ctx), limit, &[0]);
  }

  #[test]
  fn forced_keyframe_at_every_position() {
    for kf_at in 1..=34 {
      let mut ctx = deep_encoder(true, 240, false);
      let limit = 45;
      for i in 0..limit {
        send_frame_kf(&mut ctx, i == kf_at);
      }
      ctx.flush();
      check_stream(&collect(ctx), limit, &[0, kf_at]);
    }
  }

  #[test]
  fn scene_cut_positions() {
    for cut in [1, 2, 3, 7, 15, 16, 17, 31, 32, 33] {
      let mut ctx = deep_encoder(false, 240, false);
      let limit = 45;
      send_frames(&mut ctx, limit, cut);
      ctx.flush();
      check_stream(&collect(ctx), limit, &[0, cut]);
    }
  }

  #[test]
  fn max_keyint() {
    let mut ctx = deep_encoder(true, 20, false);
    let limit = 50;
    send_frames(&mut ctx, limit, 0);
    ctx.flush();
    check_stream(&collect(ctx), limit, &[0, 20, 40]);
  }

  /// Encodes a moving noisy texture with deep groups and the temporal
  ///  filter, receiving packets after every frame or only after the flush.
  fn deep_filtered_encode(
    limit: u64, interleave: bool,
  ) -> (Vec<(u64, Vec<u8>)>, Vec<(u64, u64, Option<(u64, u64)>, bool)>) {
    let mut cfg = setup_config(
      64,
      80,
      10,
      100,
      8,
      ChromaSampling::Cs420,
      0,
      240,
      0,
      false,
      0,
      true,
      10,
      None,
    );
    cfg.enc.deep_pyramids = true;
    cfg.enc.temporal_filter = true;
    let mut ctx: Context<u8> = cfg.new_context().unwrap();
    let mut packets = Vec::new();
    let mut filtered = Vec::new();
    let drain =
      |ctx: &mut Context<u8>,
       packets: &mut Vec<_>,
       filtered: &mut Vec<(u64, u64, Option<(u64, u64)>, bool)>| {
        loop {
          for data in ctx.inner.frame_data.values().flatten() {
            let fi = &data.fi;
            if !fi.is_show_existing_frame()
              && !filtered.iter().any(|f| f.0 == fi.input_frameno)
            {
              filtered.push((
                fi.input_frameno,
                fi.pyramid_level,
                fi.deep_group,
                data.fs.unfiltered_input.is_some(),
              ));
            }
          }
          match ctx.receive_packet() {
            Ok(pkt) => packets.push((pkt.input_frameno, pkt.data)),
            Err(EncoderStatus::Encoded) => {}
            Err(_) => break,
          }
        }
      };
    let mut seed = 1u32;
    for t in 0..limit as usize {
      let mut frame = ctx.new_frame();
      for plane in frame.planes.iter_mut() {
        let stride = plane.cfg.stride;
        for (y, row) in plane.data.chunks_mut(stride).enumerate() {
          for (x, pixel) in row.iter_mut().enumerate() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *pixel =
              ((x + t + y * 2) % 128 + 60) as u8 + ((seed >> 16) % 12) as u8;
          }
        }
      }
      ctx.send_frame(Arc::new(frame)).unwrap();
      if interleave {
        drain(&mut ctx, &mut packets, &mut filtered);
      }
    }
    ctx.flush();
    drain(&mut ctx, &mut packets, &mut filtered);
    (packets, filtered)
  }

  #[test]
  fn temporal_filter_layers_and_arrival() {
    let limit = 45;
    let (all, frames) = deep_filtered_encode(limit, false);
    let (interleaved, _) = deep_filtered_encode(limit, true);
    // The filter waits for its window, so arrival does not change the output.
    assert_eq!(all, interleaved);
    assert_eq!(frames.len(), limit as usize);
    // SAH: copy_tf_params. Key frames, anchors and L1 pictures, except a
    //  group's top layer.
    for &(input, level, group, filtered) in &frames {
      let expected = match group {
        None => true,
        Some((len, _)) => {
          level <= 1 && level < crate::api::deep::ceil_log2(len)
        }
      };
      assert_eq!(filtered, expected, "input {input} level {level} {group:?}");
    }
  }

  #[test]
  fn low_latency_is_unchanged() {
    let order = |deep: bool| {
      let mut ctx = setup_encoder::<u8>(
        64,
        80,
        10,
        100,
        8,
        ChromaSampling::Cs420,
        0,
        240,
        0,
        true,
        0,
        true,
        10,
        None,
      );
      if deep {
        ctx = deep_encoder(true, 240, true);
      }
      assert!(!ctx.inner.inter_cfg.deep);
      send_frames(&mut ctx, 20, 0);
      ctx.flush();
      get_frame_invariants(ctx)
        .map(|fi| {
          fi.map(|fi| {
            (fi.input_frameno, fi.ref_frames, fi.refresh_frame_flags)
          })
        })
        .collect::<Vec<_>>()
    };
    assert_eq!(order(true), order(false));
  }
}
