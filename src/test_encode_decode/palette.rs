use super::*;
use crate::data::FrameType;

// Glyph-like strokes in a few flat colours over a flat background, scrolling
// sideways so inter frames carry new intra content.
fn screen(
  x: usize, y: usize, plane: usize, frame: usize, depth: usize,
) -> u16 {
  let x = x + 3 * frame;
  let (cx, cy, gx, gy) = (x / 8, y / 8, x % 8, y % 8);
  let ink = (1..6).contains(&gx)
    && (1..7).contains(&gy)
    && match (cx * 7 + cy * 13) % 5 {
      0 => gx == 1 || gy == 6,
      1 => gx == 3 || gy == 1,
      2 => gx + gy == 7 || gy == 3,
      3 => gx == 1 || gx == 5 || gy == 1,
      _ => false,
    };
  let accent = (cy / 2 + cx / 3) % 3 == 0;
  // Chroma bands that luma does not follow, so CfL cannot predict them.
  let band = ((x + 2 * y) / 6) % 3;
  let value = match (plane, ink, accent) {
    (0, true, _) => 24,
    (0, false, true) => 168,
    (0, false, false) => 232,
    (1, true, _) => 96,
    (1, false, _) => [128, 160, 112][band],
    (_, true, _) => 150,
    (_, false, _) => [128, 80, 140][band],
  };
  value << (depth - 8)
}

fn encode<T: Pixel>(enc: EncoderConfig, frames: usize) -> Vec<Packet<T>> {
  let depth = enc.bit_depth;
  let mut ctx = Config::new()
    .with_encoder_config(enc)
    .with_threads(1)
    .new_context::<T>()
    .unwrap();
  for i in 0..frames {
    let mut frame = ctx.new_frame();
    for (pli, plane) in frame.planes.iter_mut().enumerate() {
      let (w, h, stride) =
        (plane.cfg.width, plane.cfg.height, plane.cfg.stride);
      for (y, row) in
        plane.data_origin_mut().chunks_mut(stride).take(h).enumerate()
      {
        for (x, pixel) in row[..w].iter_mut().enumerate() {
          *pixel = T::cast_from(screen(x, y, pli, i, depth));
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
      status => panic!("unexpected encoder result {status:?}"),
    }
  }
  assert_eq!(packets.len(), frames);
  packets
}

fn verify_packets<T: Pixel>(
  decoder: &str, packets: &[Packet<T>], w: usize, h: usize,
  sampling: ChromaSampling, depth: usize,
) {
  let mut dec = get_decoder::<T>(decoder, w, h);
  let mut pending = VecDeque::new();
  for pkt in packets {
    pending.push_back(pkt.rec.as_ref().unwrap().as_ref().clone());
    assert!(matches!(
      dec.decode_packet(&pkt.data, &mut pending, w, h, sampling, depth, true),
      DecodeResult::Done
    ));
  }
  if !pending.is_empty() {
    assert!(matches!(
      dec.decode_packet(&[], &mut pending, w, h, sampling, depth, true),
      DecodeResult::Done
    ));
  }
  assert!(pending.is_empty());
}

fn reconstruction<T: Pixel>(decoder: &str, depth: usize) {
  // Odd sizes put partial blocks on the right and bottom edges.
  let (w, h) = (70, 46);
  for sampling in [ChromaSampling::Cs420, ChromaSampling::Cs444] {
    let mut enc = EncoderConfig::with_speed_preset(2);
    enc.width = w;
    enc.height = h;
    enc.bit_depth = depth;
    enc.chroma_sampling = sampling;
    enc.quantizer = 140;
    enc.min_key_frame_interval = 30;
    enc.max_key_frame_interval = 30;
    enc.low_latency = false;
    enc.palette = true;
    let packets = encode::<T>(enc, 4);
    verify_packets(decoder, &packets, w, h, sampling, depth);
    let mut blocks = [0; 2];
    let mut inter = 0;
    for pkt in &packets {
      for (total, count) in blocks.iter_mut().zip(pkt.enc_stats.palette_blocks)
      {
        *total += count;
      }
      if pkt.frame_type != FrameType::KEY {
        inter += pkt.enc_stats.palette_blocks[0];
      }
    }
    eprintln!(
      "{depth}-bit {sampling:?} palette blocks {blocks:?}, luma in inter frames {inter}"
    );
    assert!(blocks[0] > 0, "expected a luma palette block");
    assert!(blocks[1] > 0, "expected a chroma palette block");
  }
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn palette_8bit(decoder: &str) {
  reconstruction::<u8>(decoder, 8);
}

#[cfg_attr(feature = "decode_test", interpolate_test(aom, "aom"))]
#[cfg_attr(feature = "decode_test_dav1d", interpolate_test(dav1d, "dav1d"))]
fn palette_10bit(decoder: &str) {
  reconstruction::<u16>(decoder, 10);
}
