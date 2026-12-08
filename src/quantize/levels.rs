// SAH: default enable_qm level bounds (min_qm_level, max_qm_level,
// min_chroma_qm_level, max_chroma_qm_level).
const LUMA_LEVELS: (u16, u16) = (6, 10);
const CHROMA_LEVELS: (u16, u16) = (8, 15);

// SAH: aom_get_qmlevel
fn qm_level(qindex: u8, (first, last): (u16, u16)) -> u8 {
  (first + u16::from(qindex) * (last + 1 - first) / 256).clamp(first, last)
    as u8
}

/// Select frame-level inverse quantization matrices for Y, U and V.
///
/// Chroma levels follow each chroma plane's AC quantizer index.
// SAH: svt_av1_qm_init
pub(crate) fn quant_matrix_levels(
  base_q_idx: u8, ac_delta_q: [i8; 3], enabled: bool,
) -> [u8; 3] {
  if !enabled {
    return [15; 3];
  }
  let chroma = |delta: i8| {
    let qindex = (i16::from(base_q_idx) + i16::from(delta)).clamp(0, 255);
    qm_level(qindex as u8, CHROMA_LEVELS)
  };
  [
    qm_level(base_q_idx, LUMA_LEVELS),
    chroma(ac_delta_q[1]),
    chroma(ac_delta_q[2]),
  ]
}

#[cfg(test)]
mod test {
  use super::*;

  #[test]
  fn quant_matrix_levels_follow_frame_quantizer() {
    // Expected values from SAH's svt_av1_qm_init and aom_get_qmlevel with
    // its default bounds: luma 6..=10, chroma 8..=15.
    for (q, delta, expected) in [
      (1, [0; 3], [6, 8, 8]),
      (51, [0; 3], [6, 9, 9]),
      (52, [0; 3], [7, 9, 9]),
      (100, [0; 3], [7, 11, 11]),
      (128, [0; 3], [8, 12, 12]),
      (204, [0; 3], [9, 14, 14]),
      (205, [0; 3], [10, 14, 14]),
      (224, [0; 3], [10, 15, 15]),
      (255, [0; 3], [10, 15, 15]),
      (100, [0, -20, 12], [7, 10, 11]),
      (100, [0, 28, -100], [7, 12, 8]),
      (250, [0, 30, -128], [10, 15, 11]),
    ] {
      assert_eq!(quant_matrix_levels(q, delta, true), expected, "q {q}");
      assert_eq!(quant_matrix_levels(q, delta, false), [15; 3]);
    }
  }
}
