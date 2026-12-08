use super::noise_model::model_from_denoised;
use super::*;
use crate::frame::FrameAlloc;
use std::fmt::Write as _;
use std::time::Instant;

struct Generator(u32);

impl Generator {
  fn noise(&mut self) -> f32 {
    self.0 ^= self.0 << 13;
    self.0 ^= self.0 >> 17;
    self.0 ^= self.0 << 5;
    ((self.0 >> 8) as f32 / 16777216.0 - 0.5) * 12.0_f32.sqrt()
  }
}

// Independent causal grain generator. Innovation strength rises with luma;
// the chroma innovation also contains a measured co-sited luma contribution.
fn fixture<T: Pixel>(
  w: usize, h: usize, cs: ChromaSampling, bd: usize, seed: u32,
) -> (Frame<T>, Frame<T>) {
  let mut src = Frame::<T>::new(w, h, cs);
  let mut clean = src.clone();
  let mut rng = Generator(seed);
  let mut luma = Vec::new();
  for p in 0..if cs == ChromaSampling::Cs400 { 1 } else { 3 } {
    let cfg = &src.planes[p].cfg;
    let (xd, yd, stride) = (cfg.xdec, cfg.ydec, cfg.stride);
    let (pw, ph) = (w.div_ceil(1 << xd), h.div_ceil(1 << yd));
    let mut noise = vec![0.0; pw * ph];
    let dst = src.planes[p].data_origin_mut();
    let ideal = clean.planes[p].data_origin_mut();
    for y in 0..ph {
      for x in 0..pw {
        let i = y * pw + x;
        let signal = 24.0 + 207.0 * x as f32 / (pw - 1) as f32;
        let left = if x > 0 { noise[i - 1] } else { 0.0 };
        let up = if y > 0 { noise[i - pw] } else { 0.0 };
        let sample = if p == 0 {
          0.36 * left + 0.16 * up + (4.0 + 12.0 * signal / 255.0) * rng.noise()
        } else {
          let mut corr = 0.0;
          for dy in 0..1 << yd {
            for dx in 0..1 << xd {
              corr += luma[((y << yd) + dy).min(h - 1) * w
                + ((x << xd) + dx).min(w - 1)];
            }
          }
          0.18 * left
            + 0.4 * corr / (1 << (xd + yd)) as f32
            + 5.0 * rng.noise()
        };
        noise[i] = sample;
        let scale = (1 << (bd - 8)) as f32;
        ideal[y * stride + x] = T::cast_from((signal * scale).round() as u32);
        dst[y * stride + x] = T::cast_from(
          ((signal + sample) * scale)
            .round()
            .clamp(0.0, ((1 << bd) - 1) as f32) as u32,
        );
      }
    }
    if p == 0 {
      luma = noise;
    }
  }
  (src, clean)
}

/// The SAH synthesis output in `known-grain.y` as luma, with flat chroma.
fn known_grain() -> Frame<u8> {
  let (w, h) = (192, 128);
  let mut src = Frame::<u8>::new(w, h, ChromaSampling::Cs420);
  let stride = src.planes[0].cfg.stride;
  let raw = include_bytes!("known-grain.y");
  for (y, row) in raw.chunks_exact(w).enumerate() {
    src.planes[0].data_origin_mut()[y * stride..y * stride + w]
      .copy_from_slice(row);
  }
  for plane in &mut src.planes[1..] {
    plane.data.fill(128);
  }
  src
}

/// The model's parameters in the C oracle's text form.
fn describe(params: Option<&GrainParams>) -> String {
  let Some(g) = params else {
    return "apply_grain 0\n".into();
  };
  let mut out = String::from("apply_grain 1\n");
  for (name, points) in ["y", "cb", "cr"].iter().zip(&g.scaling_points) {
    write!(out, "{name} {}", points.len()).unwrap();
    for p in points {
      write!(out, " {},{}", p[0], p[1]).unwrap();
    }
    out.push('\n');
  }
  writeln!(
    out,
    "scaling_shift {} ar_coeff_lag {} ar_coeff_shift {}",
    g.scaling_shift, g.ar_coeff_lag, g.ar_coeff_shift
  )
  .unwrap();
  for (name, coeffs) in ["ar_y", "ar_cb", "ar_cr"].iter().zip(&g.ar_coeffs) {
    out.push_str(name);
    for c in coeffs {
      write!(out, " {c}").unwrap();
    }
    out.push('\n');
  }
  out
}

/// Position-weighted sum of each denoised plane.
fn checksum(planes: &[Vec<u16>]) -> Vec<u64> {
  planes
    .iter()
    .map(|plane| {
      plane.iter().enumerate().fold(0u64, |acc, (i, &v)| {
        acc.wrapping_add(u64::from(v) * (i as u64 % 65521 + 1))
      })
    })
    .collect()
}

struct Case {
  name: &'static str,
  padded: PaddedPicture,
  strength: u8,
}

fn cases() -> Vec<Case> {
  let padded = |frame: &Frame<u8>, dims| {
    PaddedPicture::new(frame, ChromaSampling::Cs420, 8, dims).unwrap()
  };
  let (noisy_420, clean_420) =
    fixture::<u8>(203, 117, ChromaSampling::Cs420, 8, 1769);
  let (noisy_444, _) = fixture::<u16>(128, 96, ChromaSampling::Cs444, 10, 3);
  vec![
    Case {
      name: "noisy_420_8bit",
      padded: padded(&noisy_420, (203, 117)),
      strength: 8,
    },
    Case {
      name: "clean_420_8bit",
      padded: padded(&clean_420, (203, 117)),
      strength: 8,
    },
    Case {
      name: "noisy_444_10bit",
      padded: PaddedPicture::new(
        &noisy_444,
        ChromaSampling::Cs444,
        10,
        (128, 96),
      )
      .unwrap(),
      strength: 8,
    },
    Case {
      name: "known_grain_420_8bit",
      padded: padded(&known_grain(), (192, 128)),
      strength: 25,
    },
  ]
}

// SAH: svt_aom_denoise_and_model_run, built from SAH's own noise_model.c and
// run on the same padded planes at the same strength: the signalled model and
// a position-weighted sum of each denoised plane. SAH also signals a model for
// the clean picture.
const ORACLE: &[(&str, &str, [u64; 3])] = &[
  (
    "noisy_420_8bit",
    concat!(
      "apply_grain 1\n",
      "y 10 0,37 27,37 67,29 94,25 134,20 148,20 188,13 215,12 228,14 255,14\n",
      "cb 10 0,37 27,37 54,39 67,40 121,36 161,35 174,32 201,32 242,34 255,34\n",
      "cr 8 0,39 27,39 67,36 121,36 148,38 201,34 242,33 255,33\n",
      "scaling_shift 11 ar_coeff_lag 3 ar_coeff_shift 8\n",
      "ar_y 7 -10 -7 -12 -3 20 30 -8 23 6 6 -16 11 3 -20 -23 -4 -23 -12 -3 -4 -3 -22 -66\n",
      "ar_cb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n",
      "ar_cr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n",
    ),
    [40555779788, 2528708361, 2532890983],
  ),
  (
    "clean_420_8bit",
    concat!(
      "apply_grain 1\n",
      "y 14 0,11 27,11 54,6 67,5 94,5 121,6 134,6 148,5 174,8 188,6 201,9 228,12 242,13 255,13\n",
      "cb 10 0,12 27,12 67,5 94,5 121,6 134,6 161,6 174,6 201,7 255,11\n",
      "cr 10 0,12 27,12 67,5 94,5 121,6 134,6 161,6 174,6 201,7 255,11\n",
      "scaling_shift 11 ar_coeff_lag 3 ar_coeff_shift 7\n",
      "ar_y 6 19 40 60 20 -3 -2 3 16 42 44 15 -4 2 -8 -19 -11 -12 -18 2 -6 -3 -19 -65\n",
      "ar_cb 17 38 59 73 -3 0 0 7 14 20 16 -1 1 0 -4 -9 -17 -33 -1 0 0 -25 -57 -91 56\n",
      "ar_cr 17 38 59 73 -3 0 0 7 14 20 16 -1 1 0 -4 -9 -17 -33 -1 0 0 -25 -57 -91 56\n",
    ),
    [40584964083, 2532936054, 2532936054],
  ),
  (
    "noisy_444_10bit",
    concat!(
      "apply_grain 1\n",
      "y 2 0,25 255,14\n",
      "cb 2 0,23 255,21\n",
      "cr 2 0,26 255,23\n",
      "scaling_shift 11 ar_coeff_lag 3 ar_coeff_shift 7\n",
      "ar_y 1 8 12 0 11 19 0 -7 -7 11 9 2 19 -6 16 4 -8 -8 -5 -17 6 5 -7 -35\n",
      "ar_cb 13 8 0 -10 -2 4 -23 -22 -6 5 16 -11 3 11 9 -17 12 -7 -10 -10 -5 8 -2 -6 65\n",
      "ar_cr 4 12 -7 -8 -9 7 -14 -11 -17 -14 -26 4 7 12 -17 -9 -9 -21 1 -3 9 -4 -1 -27 39\n",
    ),
    [38581699858, 38582885651, 38594827198],
  ),
  (
    "known_grain_420_8bit",
    concat!(
      "apply_grain 1\n",
      "y 11 0,157 54,157 81,157 94,152 107,146 121,141 161,128 201,127 215,125 228,127 255,127\n",
      "cb 2 0,0 255,0\n",
      "cr 2 0,0 255,0\n",
      "scaling_shift 11 ar_coeff_lag 3 ar_coeff_shift 9\n",
      "ar_y -22 -58 -21 -17 -21 -54 -14 33 -26 -5 -28 -7 -30 -53 -39 1 -20 -2 -25 7 -26 19 -47 -61\n",
      "ar_cb 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n",
      "ar_cr 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n",
    ),
    [38705385139, 2416312320, 2416312320],
  ),
];

#[test]
fn grain_matches_sah_model() {
  for case in cases() {
    let (denoised, params) =
      denoise_and_model(&case.padded.picture(), case.strength);
    let (_, text, sums) = ORACLE
      .iter()
      .find(|(name, ..)| *name == case.name)
      .unwrap_or_else(|| panic!("no oracle output for {}", case.name));
    assert_eq!(describe(params.as_ref()), *text, "{}", case.name);
    assert_eq!(checksum(&denoised), sums, "{}", case.name);
  }
}

/// Writes each case's padded planes for the C oracle and prints this port's
/// output for it.
#[test]
#[ignore = "writes oracle inputs to GRAIN_ORACLE_DIR"]
fn grain_oracle_inputs() {
  let dir =
    std::path::PathBuf::from(std::env::var("GRAIN_ORACLE_DIR").unwrap());
  for case in cases() {
    let p = &case.padded;
    let mut raw = Vec::new();
    for plane in &p.samples {
      for &v in plane {
        if p.bit_depth > 8 {
          raw.extend_from_slice(&v.to_le_bytes());
        } else {
          raw.push(v as u8);
        }
      }
    }
    std::fs::write(dir.join(format!("{}.raw", case.name)), raw).unwrap();
    let (denoised, params) = denoise_and_model(&p.picture(), case.strength);
    let ss = if p.chroma_shift == Some(0) { 444 } else { 420 };
    let args = format!(
      "{} {} {} {ss} {}",
      p.width, p.height, p.bit_depth, case.strength
    );
    std::fs::write(dir.join(format!("{}.args", case.name)), args).unwrap();
    let ours =
      format!("{}sums {:?}\n", describe(params.as_ref()), checksum(&denoised));
    std::fs::write(dir.join(format!("{}.ours", case.name)), ours).unwrap();
  }
}

/// Prints this port's output for one frame of an 8-bit 4:2:0 raw file and
/// writes the padded planes the C oracle reads.
#[test]
#[ignore = "reads GRAIN_CLIP=path:width:height:frame:strength"]
fn grain_oracle_clip() {
  let spec = std::env::var("GRAIN_CLIP").unwrap();
  let parts: Vec<&str> = spec.split(':').collect();
  let [path, w, h, index, strength] = parts[..] else { panic!("{spec}") };
  let (w, h, index): (usize, usize, usize) =
    (w.parse().unwrap(), h.parse().unwrap(), index.parse().unwrap());
  let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
  let size = w * h + 2 * cw * ch;
  let data = std::fs::read(path).unwrap();
  let data = &data[index * size..(index + 1) * size];
  let mut frame = Frame::<u8>::new(w, h, ChromaSampling::Cs420);
  let mut offset = 0;
  for (p, (pw, ph)) in [(w, h), (cw, ch), (cw, ch)].into_iter().enumerate() {
    let stride = frame.planes[p].cfg.stride;
    for y in 0..ph {
      frame.planes[p].data_origin_mut()[y * stride..y * stride + pw]
        .copy_from_slice(&data[offset + y * pw..offset + (y + 1) * pw]);
    }
    offset += pw * ph;
  }
  let padded =
    PaddedPicture::new(&frame, ChromaSampling::Cs420, 8, (w, h)).unwrap();
  let raw: Vec<u8> =
    padded.samples.iter().flatten().map(|&v| v as u8).collect();
  std::fs::write(format!("{path}.{index}.padded"), raw).unwrap();
  let start = Instant::now();
  let (_, params) =
    denoise_and_model(&padded.picture(), strength.parse().unwrap());
  eprintln!("{}x{} in {:?}", padded.width, padded.height, start.elapsed());
  print!("{}", describe(params.as_ref()));
}

#[test]
fn grain_monochrome_matches_luma_of_color() {
  // The luma model reads only luma, so a monochrome picture gets the luma
  // parameters of the same picture with chroma, and no chroma curves.
  let (src, _) = fixture::<u8>(203, 117, ChromaSampling::Cs420, 8, 1769);
  let color = GrainAnalysis::analyze(
    &src,
    ChromaSampling::Cs420,
    8,
    (203, 117),
    8,
    true,
  )
  .unwrap();
  let mono = GrainAnalysis::analyze(
    &src,
    ChromaSampling::Cs400,
    8,
    (203, 117),
    8,
    true,
  )
  .unwrap();
  let (c, m) = (&color.grain, &mono.grain);
  assert_eq!(c.scaling_points_y, m.scaling_points_y);
  assert_eq!(c.ar_coeffs_y, m.ar_coeffs_y);
  assert!(m.scaling_points_cb.is_empty() && m.scaling_points_cr.is_empty());
  let (a, b) = (color.denoised.unwrap(), mono.denoised.unwrap());
  assert_eq!(a.planes[0].data[..], b.planes[0].data[..]);
}

#[test]
fn grain_denoised_picture_replaces_visible_samples() {
  // SAH: svt_aom_denoise_and_model_run copies the denoised planes over the
  // source picture.
  let (w, h, cs) = (203, 117, ChromaSampling::Cs420);
  let (src, _) = fixture::<u8>(w, h, cs, 8, 1769);
  let padded = PaddedPicture::new(&src, cs, 8, (w, h)).unwrap();
  let (planes, _) = denoise_and_model(&padded.picture(), 8);
  let estimate = GrainAnalysis::analyze(&src, cs, 8, (w, h), 8, true).unwrap();
  let out = estimate.denoised.unwrap();
  for (p, samples) in planes.iter().enumerate() {
    let shift = usize::from(p > 0);
    let stride = padded.width >> shift;
    let plane = &out.planes[p];
    for y in 0..(h + shift) >> shift {
      for x in 0..(w + shift) >> shift {
        assert_eq!(
          u16::from(plane.data_origin()[y * plane.cfg.stride + x]),
          samples[y * stride + x]
        );
      }
    }
  }
  let coded = GrainAnalysis::analyze(&src, cs, 8, (w, h), 8, false).unwrap();
  assert!(coded.denoised.is_none());
  assert_eq!(coded.grain, estimate.grain);
}

#[test]
fn grain_seed_sequence() {
  // SAH: assign_film_grain_random_seed
  let mut analysis = GrainAnalysis::default();
  let seeds: Vec<u16> = (0..4).map(|_| analysis.next_seed()).collect();
  assert_eq!(seeds, [7391, 10772, 14153, 17534]);
}

fn strength(points: &[[u8; 2]], shift: u8, x: u8) -> f64 {
  let pair = points.windows(2).find(|p| x <= p[1][0]).unwrap();
  let f = f64::from(x - pair[0][0]) / f64::from(pair[1][0] - pair[0][0]);
  ((1.0 - f) * f64::from(pair[0][1]) + f * f64::from(pair[1][1]))
    / f64::from(1 << (shift - 5))
}

fn legality(g: &GrainTableSegment, mono: bool) {
  assert!((8..=11).contains(&g.scaling_shift));
  assert!((6..=9).contains(&g.ar_coeff_shift));
  assert!(g.ar_coeff_lag <= 3 && g.grain_scale_shift <= 3);
  let n = 2 * usize::from(g.ar_coeff_lag) * (usize::from(g.ar_coeff_lag) + 1);
  for (p, (points, coeffs)) in [
    (&g.scaling_points_y[..], &g.ar_coeffs_y[..]),
    (&g.scaling_points_cb[..], &g.ar_coeffs_cb[..]),
    (&g.scaling_points_cr[..], &g.ar_coeffs_cr[..]),
  ]
  .into_iter()
  .enumerate()
  {
    assert!(points.len() <= if p == 0 { 14 } else { 10 });
    assert!(points.windows(2).all(|q| q[0][0] < q[1][0]));
    if !points.is_empty() {
      assert_eq!(coeffs.len(), n + usize::from(p != 0));
    }
    if mono && p != 0 {
      assert!(points.is_empty());
    }
  }
  assert!(g.cb_offset < 512 && g.cr_offset < 512);
}

#[test]
fn grain_model_legality_and_repeatability() {
  for cs in
    [ChromaSampling::Cs400, ChromaSampling::Cs420, ChromaSampling::Cs444]
  {
    for seed in 1..=4 {
      let (w, h) = (93 + 2 * seed as usize, 67 + 4 * seed as usize);
      let (src, _) = fixture::<u16>(w, h, cs, 10, seed);
      let run = |threads| {
        rayon::ThreadPoolBuilder::new()
          .num_threads(threads)
          .build()
          .unwrap()
          .install(|| GrainAnalysis::analyze(&src, cs, 10, (w, h), 8, true))
      };
      let (a, b) = (run(1), run(3));
      assert_eq!(a.is_some(), b.is_some());
      let (Some(a), Some(b)) = (a, b) else { continue };
      legality(&a.grain, cs == ChromaSampling::Cs400);
      assert_eq!(a.grain, b.grain);
      let (a, b) = (a.denoised.unwrap(), b.denoised.unwrap());
      for (a, b) in a.planes.iter().zip(&b.planes) {
        assert_eq!(&a.data[..], &b.data[..]);
      }
    }
  }
  // SAH: svt_aom_denoise_and_model_run has no 4:2:2 layout.
  let (src, _) = fixture::<u16>(96, 64, ChromaSampling::Cs422, 10, 1);
  assert!(GrainAnalysis::analyze(
    &src,
    ChromaSampling::Cs422,
    10,
    (96, 64),
    8,
    false
  )
  .is_none());
}

#[test]
#[ignore = "release-mode timing on a generated 1080p frame"]
fn grain_analysis_1080p_timing() {
  let cs = ChromaSampling::Cs420;
  let (src, _) = fixture::<u8>(1920, 1080, cs, 8, 3179);
  let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
  let start = Instant::now();
  let result = pool
    .install(|| GrainAnalysis::analyze(&src, cs, 8, (1920, 1080), 8, false));
  assert!(result.is_some());
  eprintln!(
    "1080p grain estimation, 4 threads: {:.3} ms",
    start.elapsed().as_secs_f64() * 1000.0
  );
}

// The fit stage alone, given the generator's exact noise-free picture: the AR
// coefficients, the luma-to-chroma coefficient and the scaling curve must
// come back.
fn fit_recovery<T: Pixel>(cs: ChromaSampling, bd: usize) {
  let (w, h) = (384, 192);
  let (src, clean) = fixture::<T>(w, h, cs, bd, 1769);
  let source = PaddedPicture::new(&src, cs, bd, (w, h)).unwrap();
  let clean = PaddedPicture::new(&clean, cs, bd, (w, h)).unwrap();
  let refs: Vec<&[u16]> = clean.samples.iter().map(Vec::as_slice).collect();
  let g = segment(&model_from_denoised(&source.picture(), &refs).unwrap());
  legality(&g, false);
  let ar = |c: i8| f64::from(c) / f64::from(1 << g.ar_coeff_shift);
  let (left, up) = (ar(g.ar_coeffs_y[23]), ar(g.ar_coeffs_y[17]));
  let samples =
    [48, 128, 208].map(|x| strength(&g.scaling_points_y, g.scaling_shift, x));
  let luma_impulse = strength(&g.scaling_points_y, g.scaling_shift, 128);
  let chroma_impulse = strength(&g.scaling_points_cb, g.scaling_shift, 128);
  let cross = ar(g.ar_coeffs_cb[24]) * chroma_impulse / luma_impulse;
  eprintln!("fit recovery {bd}-bit {cs:?}: Y left {left:.4} up {up:.4}, Cb left {:.4} cross {cross:.4}, innovations {samples:.3?}", ar(g.ar_coeffs_cb[23]));
  assert!((left - 0.36).abs() < 0.10 && (up - 0.16).abs() < 0.10);
  assert!(
    (ar(g.ar_coeffs_cb[23]) - 0.18).abs() < 0.10 && (cross - 0.4).abs() < 0.12
  );
  for (measured, x) in samples.into_iter().zip([48, 128, 208]) {
    assert!((measured - (4.0 + 12.0 * f64::from(x) / 255.0)).abs() < 1.7);
  }
}

#[test]
fn grain_fit_recovery_8bit() {
  fit_recovery::<u8>(ChromaSampling::Cs444, 8);
}

#[test]
fn grain_fit_recovery_10bit() {
  fit_recovery::<u16>(ChromaSampling::Cs444, 10);
}
