// Copyright (c) 2026, The rav1e contributors. All rights reserved
// SPDX-License-Identifier: BSD-2-Clause

use super::*;

fn feed_clip(ctx: &mut Context<u8>, frames: usize) {
  for t in 0..frames {
    let mut frame = ctx.new_frame();
    for (p, plane) in frame.planes.iter_mut().enumerate() {
      for y in 0..plane.cfg.height {
        for x in 0..plane.cfg.width {
          let u = x + t + 7 * p;
          let v = y + t / 3;
          let texture = (u * 31 ^ v * 17 ^ u * v) & 63;
          let patch = ((x + t * 3) / 11 ^ (y + t) / 9) & 1;
          let i =
            (y + plane.cfg.yorigin) * plane.cfg.stride + x + plane.cfg.xorigin;
          plane.data[i] = (48 + texture + 72 * patch) as u8;
        }
      }
    }
    ctx.send_frame(frame).unwrap();
  }
  ctx.flush();
}

fn encode(frames: usize, keyint: u64, bitrate: i32, deep: bool) -> usize {
  let mut cfg = setup_config(
    64,
    64,
    10,
    255,
    8,
    ChromaSampling::Cs420,
    keyint,
    keyint,
    bitrate,
    false,
    0,
    true,
    10,
    None,
  );
  cfg.enc.time_base = Rational::new(1, 30);
  cfg.enc.deep_pyramids = deep;
  if bitrate == 180_000 {
    cfg.enc.reservoir_frame_delay = Some(60);
  }
  let mut first = cfg
    .clone()
    .with_rate_control(RateControlConfig::default().with_emit_data(true))
    .new_context()
    .unwrap();
  feed_clip(&mut first, frames);
  let mut metrics = Vec::new();
  let summary = loop {
    match first.receive_packet() {
      Ok(_) | Err(EncoderStatus::Encoded | EncoderStatus::LimitReached) => (),
      Err(e) => panic!("first pass: {e:?}"),
    }
    match first.rc_receive_pass_data().unwrap() {
      RcData::Frame(data) => metrics.push(data),
      RcData::Summary(data) => break data,
    }
  };
  let mut second = cfg
    .with_rate_control(
      RateControlConfig::from_summary_slice(&summary).unwrap(),
    )
    .new_context()
    .unwrap();
  feed_clip(&mut second, frames);
  let mut metrics = metrics.into_iter();
  let mut bytes = 0;
  let mut shown = 0;
  loop {
    while second.rc_second_pass_data_required() > 0 {
      second.rc_send_pass_data(&metrics.next().unwrap()).unwrap();
    }
    match second.receive_packet() {
      Ok(packet) => {
        bytes += packet.data.len();
        shown += 1;
      }
      Err(EncoderStatus::Encoded) => (),
      Err(EncoderStatus::LimitReached) => break,
      Err(e) => panic!("second pass: {e:?}"),
    }
  }
  assert_eq!(shown, frames);
  assert!(metrics.next().is_none());
  bytes
}

#[interpolate_test(twopass_eof_17, 17)]
#[interpolate_test(twopass_eof_48, 48)]
#[interpolate_test(twopass_eof_100, 100)]
#[interpolate_test(twopass_eof_250, 250)]
fn size_at_end(frames: usize) {
  let mut failures = Vec::new();
  for keyint in [30, 240, 300] {
    for bitrate in [90_000, 180_000] {
      for deep in [false, true] {
        let target = frames as f64 * f64::from(bitrate) / 240.0;
        let actual = encode(frames, keyint, bitrate, deep);
        let err = (actual as f64 / target - 1.0) * 100.0;
        eprintln!("frames={frames} keyint={keyint} bitrate={bitrate} deep={deep} target={target} actual={actual} error={err:.3}%");
        if err.abs() > 2.0 {
          failures.push((keyint, bitrate, deep, err));
        }
      }
    }
  }
  assert!(failures.is_empty(), "{failures:?}");
}
