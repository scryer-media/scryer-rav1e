/// Select frame-level inverse quantization matrices for Y, U and V.
pub(crate) fn quant_matrix_levels(base_q_idx: u8, enabled: bool) -> [u8; 3] {
  if !enabled {
    return [15; 3];
  }
  let level =
    |min: u16| (min + u16::from(base_q_idx) * (16 - min) / 256) as u8;
  let luma = level(6);
  let chroma = level(8);
  [luma, chroma, chroma]
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn quant_matrix_levels_follow_frame_quantizer() {
    for (q, expected) in [
      (1, [6, 8, 8]),
      (128, [11, 12, 12]),
      (223, [14, 14, 14]),
      (224, [14, 15, 15]),
      (230, [14, 15, 15]),
      (231, [15; 3]),
      (255, [15; 3]),
    ] {
      assert_eq!(quant_matrix_levels(q, true), expected);
      assert_eq!(quant_matrix_levels(q, false), [15; 3]);
    }
  }
}
