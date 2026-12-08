//! A line-for-line port of SAH's film grain estimator: the flat block finder,
//! the Wiener denoiser and the auto-regressive noise model. The arithmetic
//! keeps SAH's types and operation order so the signalled parameters match
//! SAH's exactly.

use super::fft::Fft2d;
use super::window::*;
use rayon::prelude::*;

/// One picture to model. Samples hold native code values for 8 to 12 bits.
pub(super) struct Picture<'a> {
  pub(super) planes: [&'a [u16]; 3],
  pub(super) width: usize,
  pub(super) height: usize,
  /// log2 of the chroma subsampling, the same in both directions; `None`
  /// for a monochrome picture.
  pub(super) chroma_shift: Option<usize>,
  pub(super) bit_depth: usize,
}

impl Picture<'_> {
  fn plane_count(&self) -> usize {
    if self.chroma_shift.is_some() {
      3
    } else {
      1
    }
  }
}

/// The film grain parameters of `AomFilmGrain` that the model fills in.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct GrainParams {
  pub(super) scaling_points: [Vec<[i32; 2]>; 3],
  pub(super) scaling_shift: i32,
  pub(super) ar_coeff_lag: i32,
  pub(super) ar_coeffs: [Vec<i32>; 3],
  pub(super) ar_coeff_shift: i32,
}

// SAH: svt_aom_denoise_and_model_ctor
pub(super) fn block_size(width: usize, height: usize) -> usize {
  // SAH: svt_aom_derive_input_resolution, INPUT_SIZE_1080p_TH and
  // INPUT_SIZE_4K_TH with adaptive_film_grain on.
  let size = width * height;
  if size < 0x53_5200 {
    8
  } else if size < 0x140_A000 {
    16
  } else {
    32
  }
}

// SAH: svt_aom_noise_psd_get_default_value
fn noise_psd(block_size: usize, factor: f32) -> f32 {
  (factor * factor / 10000.0) * block_size as f32 * block_size as f32 / 8.0
}

/// Estimate grain for one picture at `strength` (1 to 50).
///
/// Returns the denoised planes and, when the model could be fitted, the
/// grain parameters.
// SAH: svt_aom_denoise_and_model_run
pub(super) fn denoise_and_model(
  pic: &Picture, strength: u8,
) -> (Vec<Vec<u16>>, Option<GrainParams>) {
  let block_size = block_size(pic.width, pic.height);
  // SAH: svt_aom_denoise_and_model_ctor keeps noise_level as a float.
  let noise_level = (f64::from(strength) / 10.0) as f32;
  let sub = pic.chroma_shift.unwrap_or(0);
  // SAH: denoise_and_model_realloc_if_necessary
  let psd = [
    noise_psd(block_size, noise_level),
    noise_psd(block_size >> sub, noise_level),
    noise_psd(block_size >> sub, noise_level),
  ];
  let denoised = wiener_denoise_2d(pic, &psd, block_size);
  let refs: Vec<&[u16]> = denoised.iter().map(Vec::as_slice).collect();
  let params = model_from_denoised(pic, &refs);
  (denoised, params)
}

/// Fit the grain model to a picture and its denoised version.
// SAH: svt_aom_denoise_and_model_run, the flat block search and the model
// update around its denoising step
pub(super) fn model_from_denoised(
  pic: &Picture, denoised: &[&[u16]],
) -> Option<GrainParams> {
  let block_size = block_size(pic.width, pic.height);
  let finder = FlatBlockFinder::new(block_size, pic.bit_depth);
  let flat_blocks = finder.run(pic.planes[0], pic.width, pic.height);
  let mut model = NoiseModel::new(pic.bit_depth);
  let status = model.update(pic, denoised, &flat_blocks, block_size);
  (status == Status::Ok).then(|| {
    model.save_latest();
    model.grain_parameters(pic.plane_count())
  })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Status {
  Ok,
  InsufficientFlatBlocks,
  InsufficientNoisePixels,
  InternalError,
}

// SAH: linsolve
fn linsolve(
  n: usize, a: &mut [f64], stride: usize, b: &mut [f64], x: &mut [f64],
) -> bool {
  const TINY_NEAR_ZERO: f64 = 1.0E-16;
  for k in 0..n.saturating_sub(1) {
    for i in (k + 1..n).rev() {
      if a[(i - 1) * stride + k].abs() < a[i * stride + k].abs() {
        for j in 0..n {
          a.swap(i * stride + j, (i - 1) * stride + j);
        }
        b.swap(i, i - 1);
      }
    }
    for i in k..n - 1 {
      if a[k * stride + k].abs() < TINY_NEAR_ZERO {
        return false;
      }
      let c = a[(i + 1) * stride + k] / a[k * stride + k];
      for j in 0..n {
        a[(i + 1) * stride + j] -= c * a[k * stride + j];
      }
      b[i + 1] -= c * b[k];
    }
  }
  for i in (0..n).rev() {
    if a[i * stride + i].abs() < TINY_NEAR_ZERO {
      return false;
    }
    let mut c = 0.0;
    for j in i + 1..n {
      c += a[i * stride + j] * x[j];
    }
    x[i] = (b[i] - c) / a[i * stride + i];
  }
  true
}

// SAH: AomEquationSystem
#[derive(Clone)]
struct EquationSystem {
  a: Vec<f64>,
  b: Vec<f64>,
  x: Vec<f64>,
  n: usize,
}

impl EquationSystem {
  // SAH: equation_system_init
  fn new(n: usize) -> Self {
    Self { a: vec![0.0; n * n], b: vec![0.0; n], x: vec![0.0; n], n }
  }

  // SAH: equation_system_clear
  fn clear(&mut self) {
    self.a.fill(0.0);
    self.b.fill(0.0);
    self.x.fill(0.0);
  }

  // SAH: equation_system_copy
  fn copy_from(&mut self, src: &Self) {
    self.a.copy_from_slice(&src.a);
    self.x.copy_from_slice(&src.x);
    self.b.copy_from_slice(&src.b);
  }

  // SAH: equation_system_solve
  fn solve(&mut self) -> bool {
    let n = self.n;
    let mut a = self.a.clone();
    let mut b = self.b.clone();
    if !linsolve(n, &mut a, n, &mut b, &mut self.x) {
      return false;
    }
    !self.x.iter().any(|v| v.is_nan())
  }
}

// SAH: AomNoiseStrengthSolver
#[derive(Clone)]
struct StrengthSolver {
  eqns: EquationSystem,
  min_intensity: f64,
  max_intensity: f64,
  num_bins: usize,
  num_equations: i32,
  total: f64,
}

impl StrengthSolver {
  // SAH: svt_aom_noise_strength_solver_init
  fn new(num_bins: usize, bit_depth: usize) -> Self {
    Self {
      eqns: EquationSystem::new(num_bins),
      min_intensity: 0.0,
      max_intensity: f64::from((1 << bit_depth) - 1),
      num_bins,
      num_equations: 0,
      total: 0.0,
    }
  }

  // SAH: noise_strength_solver_clear
  fn clear(&mut self) {
    self.eqns.clear();
    self.num_equations = 0;
    self.total = 0.0;
  }

  // SAH: noise_strength_solver_copy
  fn copy_from(&mut self, src: &Self) {
    self.eqns.copy_from(&src.eqns);
    self.num_equations = src.num_equations;
    self.total = src.total;
  }

  // SAH: noise_strength_solver_get_bin_index
  fn bin_index(&self, value: f64) -> f64 {
    let val = fclamp(value, self.min_intensity, self.max_intensity);
    let range = self.max_intensity - self.min_intensity;
    (self.num_bins - 1) as f64 * (val - self.min_intensity) / range
  }

  // SAH: noise_strength_solver_get_value
  fn value(&self, x: f64) -> f64 {
    let bin = self.bin_index(x);
    let i0 = bin.floor() as usize;
    let i1 = (self.num_bins - 1).min(i0 + 1);
    let a = bin - i0 as f64;
    (1.0 - a) * self.eqns.x[i0] + a * self.eqns.x[i1]
  }

  // SAH: svt_aom_noise_strength_solver_add_measurement
  fn add_measurement(&mut self, block_mean: f64, noise_std: f64) {
    let bin = self.bin_index(block_mean);
    let i0 = bin.floor() as usize;
    let i1 = (self.num_bins - 1).min(i0 + 1);
    let a = bin - i0 as f64;
    let n = self.num_bins;
    let e = &mut self.eqns;
    e.a[i0 * n + i0] += (1.0 - a) * (1.0 - a);
    e.a[i1 * n + i0] += a * (1.0 - a);
    e.a[i1 * n + i1] += a * a;
    e.a[i0 * n + i1] += a * (1.0 - a);
    e.b[i0] += (1.0 - a) * noise_std;
    e.b[i1] += a * noise_std;
    self.total += noise_std;
    self.num_equations += 1;
  }

  // SAH: svt_aom_noise_strength_solver_solve
  // Like SAH, this leaves the regularisation in `b`.
  fn solve(&mut self) -> bool {
    let n = self.num_bins;
    let k_alpha = 2.0 * f64::from(self.num_equations) / n as f64;
    let old_a = self.eqns.a.clone();
    let a = &mut self.eqns.a;
    for i in 0..n {
      let i_lo = i.saturating_sub(1);
      let i_hi = (n - 1).min(i + 1);
      a[i * n + i_lo] -= k_alpha;
      a[i * n + i] += 2.0 * k_alpha;
      a[i * n + i_hi] -= k_alpha;
    }
    let mean = self.total / f64::from(self.num_equations);
    for i in 0..n {
      a[i * n + i] += 1.0 / 8192.0;
      self.eqns.b[i] += mean / 8192.0;
    }
    let result = self.eqns.solve();
    self.eqns.a = old_a;
    result
  }

  // SAH: svt_aom_noise_strength_solver_get_center
  fn center(&self, i: usize) -> f64 {
    let range = self.max_intensity - self.min_intensity;
    i as f64 / (self.num_bins - 1) as f64 * range + self.min_intensity
  }

  // SAH: update_piecewise_linear_residual
  fn update_residual(
    &self, points: &[[f64; 2]], residual: &mut [f64], start: usize, end: usize,
  ) {
    let dx = 255.0 / self.num_bins as f64;
    for i in start.max(1)..end.min(points.len() - 1) {
      let lower = (self.bin_index(points[i - 1][0]).floor() as i32).max(0);
      let upper = (self.num_bins as i32 - 1)
        .min(self.bin_index(points[i + 1][0]).ceil() as i32);
      let mut r = 0.0;
      for j in lower..=upper {
        let x = self.center(j as usize);
        if x < points[i - 1][0] || x >= points[i + 1][0] {
          continue;
        }
        let y = self.eqns.x[j as usize];
        let a = (x - points[i - 1][0]) / (points[i + 1][0] - points[i - 1][0]);
        let estimate_y = points[i - 1][1] * (1.0 - a) + points[i + 1][1] * a;
        r += (y - estimate_y).abs();
      }
      residual[i] = r * dx;
    }
  }

  // SAH: svt_aom_noise_strength_solver_fit_piecewise
  fn fit_piecewise(&self, max_output_points: usize) -> Vec<[f64; 2]> {
    let k_tolerance = self.max_intensity * 0.00625 / 255.0;
    let mut points: Vec<[f64; 2]> =
      (0..self.num_bins).map(|i| [self.center(i), self.eqns.x[i]]).collect();
    let mut residual = vec![0.0; self.num_bins];
    self.update_residual(&points, &mut residual, 0, self.num_bins);
    // Like SAH, `residual` is not shifted when a point is removed.
    while points.len() > 2 {
      let mut min_index = 1;
      for j in 1..points.len() - 1 {
        if residual[j] < residual[min_index] {
          min_index = j;
        }
      }
      let dx = points[min_index + 1][0] - points[min_index - 1][0];
      let avg_residual = residual[min_index] / dx;
      if points.len() <= max_output_points && avg_residual > k_tolerance {
        break;
      }
      points.remove(min_index);
      self.update_residual(
        &points,
        &mut residual,
        min_index - 1,
        min_index + 1,
      );
    }
    points
  }
}

// SAH: fclamp
fn fclamp(value: f64, low: f64, high: f64) -> f64 {
  if value < low {
    low
  } else if value > high {
    high
  } else {
    value
  }
}

// SAH: AOMMAX
fn max_f64(a: f64, b: f64) -> f64 {
  if a > b {
    a
  } else {
    b
  }
}

// SAH: AOMMIN
fn min_f64(a: f64, b: f64) -> f64 {
  if a < b {
    a
  } else {
    b
  }
}

// SAH: kLowPolyNumParams
const LOW_POLY: usize = 3;

// SAH: AomFlatBlockFinder
struct FlatBlockFinder {
  at_a_inv: [f64; LOW_POLY * LOW_POLY],
  a: Vec<f64>,
  block_size: usize,
  normalization: f64,
}

impl FlatBlockFinder {
  // SAH: svt_aom_flat_block_finder_init
  fn new(block_size: usize, bit_depth: usize) -> Self {
    let n = block_size * block_size;
    let mut eqns = EquationSystem::new(LOW_POLY);
    let mut a = vec![0.0; LOW_POLY * n];
    let half = block_size as f64 / 2.0;
    for y in 0..block_size {
      let yd = (y as f64 - half) / half;
      for x in 0..block_size {
        let xd = (x as f64 - half) / half;
        let coords = [yd, xd, 1.0];
        let row = y * block_size + x;
        a[LOW_POLY * row..LOW_POLY * row + LOW_POLY].copy_from_slice(&coords);
        for i in 0..LOW_POLY {
          for j in 0..LOW_POLY {
            eqns.a[LOW_POLY * i + j] += coords[i] * coords[j];
          }
        }
      }
    }
    let mut at_a_inv = [0.0; LOW_POLY * LOW_POLY];
    for i in 0..LOW_POLY {
      eqns.b.fill(0.0);
      eqns.b[i] = 1.0;
      let solved = eqns.solve();
      debug_assert!(solved);
      for j in 0..LOW_POLY {
        at_a_inv[j * LOW_POLY + i] = eqns.x[j];
      }
    }
    Self {
      at_a_inv,
      a,
      block_size,
      normalization: f64::from((1 << bit_depth) - 1),
    }
  }

  // SAH: svt_aom_flat_block_finder_extract_block_c
  fn extract_block(
    &self, data: &[u16], w: usize, h: usize, offsx: isize, offsy: isize,
    plane: &mut [f64], block: &mut [f64],
  ) {
    let bs = self.block_size;
    let n = bs * bs;
    let recp_norm = 1.0 / self.normalization;
    for yi in 0..bs {
      let y = (offsy + yi as isize).clamp(0, h as isize - 1) as usize;
      for xi in 0..bs {
        let x = (offsx + xi as isize).clamp(0, w as isize - 1) as usize;
        block[yi * bs + xi] = f64::from(data[y * w + x]) * recp_norm;
      }
    }
    // SAH: multiply_mat_1_n_3
    let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
    for (i, &b) in block[..n].iter().enumerate() {
      s0 += b * self.a[3 * i];
      s1 += b * self.a[3 * i + 1];
      s2 += b * self.a[3 * i + 2];
    }
    // SAH: multiply_mat_3_3_1
    let m = &self.at_a_inv;
    let mut coords = [0.0; 3];
    for (r, c) in coords.iter_mut().enumerate() {
      let mut sum = m[r * 3] * s0;
      sum += m[r * 3 + 1] * s1;
      sum += m[r * 3 + 2] * s2;
      *c = sum;
    }
    // SAH: multiply_mat_n_3_1
    for i in 0..n {
      let mut sum = self.a[3 * i] * coords[0];
      sum += self.a[3 * i + 1] * coords[1];
      sum += self.a[3 * i + 2] * coords[2];
      plane[i] = sum;
    }
    for i in 0..n {
      block[i] -= plane[i];
    }
  }

  // SAH: svt_aom_flat_block_finder_run
  fn run(&self, data: &[u16], w: usize, h: usize) -> Vec<u8> {
    let bs = self.block_size;
    let n = bs * bs;
    let k_trace_threshold = 0.15 / (32.0 * 32.0);
    let k_ratio_threshold = 1.25;
    let k_norm_threshold = 0.08 / (32.0 * 32.0);
    let k_var_threshold = 0.005 / n as f64;
    let num_blocks_w = w.div_ceil(bs);
    let num_blocks_h = h.div_ceil(bs);
    let results: Vec<(bool, f32)> = (0..num_blocks_w * num_blocks_h)
      .into_par_iter()
      .map_init(
        || (vec![0.0; n], vec![0.0; n]),
        |(plane, block), i| {
          let (bx, by) = (i % num_blocks_w, i / num_blocks_w);
          self.extract_block(
            data,
            w,
            h,
            (bx * bs) as isize,
            (by * bs) as isize,
            plane,
            block,
          );
          let (mut g_xx, mut g_xy, mut g_yy) = (0.0, 0.0, 0.0);
          let (mut var, mut mean) = (0.0, 0.0);
          for yi in 1..bs - 1 {
            for xi in 1..bs - 1 {
              let k = yi * bs + xi;
              let gx = (block[k + 1] - block[k - 1]) / 2.0;
              let gy = (block[k + bs] - block[k - bs]) / 2.0;
              g_xx += gx * gx;
              g_xy += gx * gy;
              g_yy += gy * gy;
              mean += block[k];
              var += block[k] * block[k];
            }
          }
          let interior = ((bs - 2) * (bs - 2)) as f64;
          mean /= interior;
          g_xx /= interior;
          g_xy /= interior;
          g_yy /= interior;
          var = var / interior - mean * mean;
          let trace = g_xx + g_yy;
          let det = g_xx * g_yy - g_xy * g_xy;
          let e1 = (trace + (trace * trace - 4.0 * det).sqrt()) / 2.0;
          let e2 = (trace - (trace * trace - 4.0 * det).sqrt()) / 2.0;
          let norm = e1;
          let ratio = e1 / max_f64(e2, 1e-6);
          let is_flat = trace < k_trace_threshold
            && ratio < k_ratio_threshold
            && norm < k_norm_threshold
            && var > k_var_threshold;
          let weights = [-6682.0, -0.2056, 13087.0, -12434.0, 2.5694];
          let score = (1.0
            / (1.0
              + (-(weights[0] * var
                + weights[1] * ratio
                + weights[2] * trace
                + weights[3] * norm
                + weights[4]))
                .exp())) as f32;
          (is_flat, if var > k_var_threshold { score } else { 0.0 })
        },
      )
      .collect();
    let mut flat_blocks: Vec<u8> =
      results.iter().map(|&(flat, _)| if flat { 255 } else { 0 }).collect();
    // SAH: the qsort by score only serves to find the 90th percentile value.
    let mut scores: Vec<f32> = results.iter().map(|&(_, s)| s).collect();
    let top = scores.len() * 90 / 100;
    let threshold =
      *scores.select_nth_unstable_by(top, |a, b| a.partial_cmp(b).unwrap()).1;
    for (flag, &(_, score)) in flat_blocks.iter_mut().zip(&results) {
      if score >= threshold {
        *flag |= 1;
      }
    }
    flat_blocks
  }
}

// SAH: AomNoiseState
#[derive(Clone)]
struct NoiseState {
  eqns: EquationSystem,
  strength_solver: StrengthSolver,
  num_observations: i32,
  ar_gain: f64,
}

impl NoiseState {
  // SAH: noise_state_init
  fn new(n: usize, bit_depth: usize) -> Self {
    Self {
      eqns: EquationSystem::new(n),
      strength_solver: StrengthSolver::new(20, bit_depth),
      num_observations: 0,
      ar_gain: 1.0,
    }
  }

  // SAH: ar_equation_system_solve
  fn ar_solve(&mut self, is_chroma: bool) -> bool {
    let ret = self.eqns.solve();
    self.ar_gain = 1.0;
    if !ret {
      return ret;
    }
    let chroma = usize::from(is_chroma);
    let n = self.eqns.n;
    let obs = f64::from(self.num_observations);
    let mut var = 0.0;
    for i in 0..n - chroma {
      var += self.eqns.a[i * n + i] / obs;
    }
    var /= (n - chroma) as f64;
    let mut sum_covar = 0.0;
    for i in 0..n - chroma {
      let mut bi = self.eqns.b[i];
      if is_chroma {
        bi -= self.eqns.a[i * n + (n - 1)] * self.eqns.x[n - 1];
      }
      sum_covar += (bi * self.eqns.x[i]) / obs;
    }
    let noise_var = max_f64(var - sum_covar, 1e-6);
    self.ar_gain = max_f64(1.0, max_f64(var / noise_var, 1e-6).sqrt());
    ret
  }

  // SAH: set_chroma_coefficient_fallback_soln
  fn chroma_fallback(&mut self) {
    let e = &mut self.eqns;
    let last = e.n - 1;
    e.x.fill(0.0);
    if e.a[last * e.n + last].abs() > 1e-6 {
      e.x[last] = e.b[last] / e.a[last * e.n + last];
    }
  }
}

// SAH: the lag of AOM_NOISE_SHAPE_SQUARE that
// denoise_and_model_realloc_if_necessary configures.
const LAG: i32 = 3;

// SAH: AomNoiseModel
struct NoiseModel {
  combined: [NoiseState; 3],
  latest: [NoiseState; 3],
  coords: Vec<[i32; 2]>,
  bit_depth: usize,
}

impl NoiseModel {
  // SAH: svt_aom_noise_model_init
  fn new(bit_depth: usize) -> Self {
    let mut coords = Vec::new();
    for y in -LAG..=0 {
      let max_x = if y == 0 { -1 } else { LAG };
      for x in -LAG..=max_x {
        coords.push([x, y]);
      }
    }
    let n = coords.len();
    let state = |c: usize| NoiseState::new(n + usize::from(c > 0), bit_depth);
    Self {
      combined: [state(0), state(1), state(2)],
      latest: [state(0), state(1), state(2)],
      coords,
      bit_depth,
    }
  }

  // SAH: add_block_observations
  fn add_block_observations(
    &mut self, c: usize, data: &[u16], denoised: &[u16], w: usize, h: usize,
    sub: usize, alt: Option<(&[u16], &[u16], usize)>, flat_blocks: &[u8],
    block_size: usize, num_blocks_w: usize, num_blocks_h: usize,
  ) {
    let lag = LAG as usize;
    let num_coords = self.coords.len();
    let normalization = f64::from((1 << self.bit_depth) - 1);
    let recp_sqr_norm = 1.0 / (normalization * normalization);
    let state = &mut self.latest[c];
    let n = state.eqns.n;
    let stride = w >> sub;
    let bsc = block_size >> sub;
    let mut buffer = vec![0.0; num_coords + 1];
    let mut buffer_norm = vec![0.0; n];
    for by in 0..num_blocks_h {
      let y_o = by * bsc;
      for bx in 0..num_blocks_w {
        let x_o = bx * bsc;
        if flat_blocks[by * num_blocks_w + bx] == 0 {
          continue;
        }
        let y_start =
          if by > 0 && flat_blocks[(by - 1) * num_blocks_w + bx] != 0 {
            0
          } else {
            lag as i32
          };
        let x_start = if bx > 0 && flat_blocks[by * num_blocks_w + bx - 1] != 0
        {
          0
        } else {
          lag as i32
        };
        let y_end = ((h >> sub) as i32 - (by * bsc) as i32).min(bsc as i32);
        let x_end = ((w >> sub) as i32 - (bx * bsc) as i32 - lag as i32).min(
          if bx + 1 < num_blocks_w
            && flat_blocks[by * num_blocks_w + bx + 1] != 0
          {
            bsc as i32
          } else {
            bsc as i32 - lag as i32
          },
        );
        for y in y_start..y_end {
          for x in x_start..x_end {
            let x = (x + x_o as i32) as usize;
            let y = (y + y_o as i32) as usize;
            // SAH: extract_ar_row_highbd
            for (i, &[dx, dy]) in self.coords.iter().enumerate() {
              let k =
                (y as i32 + dy) as usize * stride + (x as i32 + dx) as usize;
              buffer[i] = f64::from(data[k]) - f64::from(denoised[k]);
            }
            let val = f64::from(data[y * stride + x])
              - f64::from(denoised[y * stride + x]);
            if let Some((alt_data, alt_denoised, alt_stride)) = alt {
              let (mut avg_data, mut avg_denoised) = (0.0, 0.0);
              let mut num_samples = 0;
              for dy in 0..1 << sub {
                let y_up = (y << sub) + dy;
                for dx in 0..1 << sub {
                  let x_up = (x << sub) + dx;
                  avg_data += f64::from(alt_data[y_up * alt_stride + x_up]);
                  avg_denoised +=
                    f64::from(alt_denoised[y_up * alt_stride + x_up]);
                  num_samples += 1;
                }
              }
              buffer[num_coords] =
                (avg_data - avg_denoised) / f64::from(num_samples);
            }
            // SAH: svt_av1_add_block_observations_internal_c
            let e = &mut state.eqns;
            for i in 0..n {
              buffer_norm[i] = buffer[i] * recp_sqr_norm;
              e.b[i] += buffer_norm[i] * val;
            }
            for i in 0..n {
              let bni = buffer_norm[i];
              let row = &mut e.a[i * n..(i + 1) * n];
              for (a, &b) in row.iter_mut().zip(&buffer[..n]) {
                *a += bni * b;
              }
            }
          }
        }
        state.num_observations +=
          (y_end - y_start).max(0) * (x_end - x_start).max(0);
      }
    }
  }

  // SAH: add_noise_std_observations
  fn add_noise_std_observations(
    &mut self, c: usize, data: &[u16], denoised: &[u16], w: usize, h: usize,
    sub: usize, alt_data: Option<&[u16]>, flat_blocks: &[u8],
    block_size: usize, num_blocks_w: usize, num_blocks_h: usize,
  ) {
    let num_coords = self.coords.len();
    let luma_gain = self.latest[0].ar_gain;
    let noise_gain = self.latest[c].ar_gain;
    let corr = if c > 0 { self.latest[c].eqns.x[num_coords] } else { 0.0 };
    let bsc = block_size >> sub;
    let mut measurements = Vec::new();
    for by in 0..num_blocks_h {
      let y_o = by * bsc;
      for bx in 0..num_blocks_w {
        let x_o = bx * bsc;
        if flat_blocks[by * num_blocks_w + bx] == 0 {
          continue;
        }
        let num_samples_h = ((h >> sub) as i32 - y_o as i32).min(bsc as i32);
        let num_samples_w = ((w >> sub) as i32 - x_o as i32).min(bsc as i32);
        if num_samples_w * num_samples_h <= block_size as i32 {
          continue;
        }
        let block_mean = block_mean(
          alt_data.unwrap_or(data),
          w,
          h,
          x_o << sub,
          y_o << sub,
          block_size,
        );
        let noise_var =
          noise_var(data, denoised, w >> sub, h >> sub, x_o, y_o, bsc, bsc);
        let luma_strength = if c > 0 {
          luma_gain * self.latest[0].strength_solver.value(block_mean)
        } else {
          0.0
        };
        let p = corr * luma_strength;
        let uncorr_std = max_f64(noise_var / 16.0, noise_var - p * p).sqrt();
        measurements.push((block_mean, uncorr_std / noise_gain));
      }
    }
    let solver = &mut self.latest[c].strength_solver;
    for (mean, strength) in measurements {
      solver.add_measurement(mean, strength);
    }
  }

  // SAH: noise_model_update
  fn update(
    &mut self, pic: &Picture, denoised: &[&[u16]], flat_blocks: &[u8],
    block_size: usize,
  ) -> Status {
    let (w, h) = (pic.width, pic.height);
    let num_blocks_w = w.div_ceil(block_size);
    let num_blocks_h = h.div_ceil(block_size);
    for state in &mut self.latest {
      state.eqns.clear();
      state.num_observations = 0;
      state.strength_solver.clear();
    }
    if flat_blocks.iter().filter(|&&f| f != 0).count() <= 1 {
      return Status::InsufficientFlatBlocks;
    }
    let sub_c = pic.chroma_shift.unwrap_or(0);
    for c in 0..pic.plane_count() {
      let sub = if c > 0 { sub_c } else { 0 };
      let is_chroma = c > 0;
      let alt = is_chroma.then(|| (pic.planes[0], denoised[0], w));
      self.add_block_observations(
        c,
        pic.planes[c],
        denoised[c],
        w,
        h,
        sub,
        alt,
        flat_blocks,
        block_size,
        num_blocks_w,
        num_blocks_h,
      );
      if !self.latest[c].ar_solve(is_chroma) {
        if is_chroma {
          self.latest[c].chroma_fallback();
        } else {
          return Status::InsufficientNoisePixels;
        }
      }
      self.add_noise_std_observations(
        c,
        pic.planes[c],
        denoised[c],
        w,
        h,
        sub,
        is_chroma.then_some(pic.planes[0]),
        flat_blocks,
        block_size,
        num_blocks_w,
        num_blocks_h,
      );
      if !self.latest[c].strength_solver.solve() {
        return Status::InternalError;
      }
      let latest = &self.latest[c];
      let combined = &mut self.combined[c];
      combined.num_observations = latest.num_observations;
      combined.eqns.copy_from(&latest.eqns);
      if !combined.ar_solve(is_chroma) {
        if is_chroma {
          combined.chroma_fallback();
        } else {
          return Status::InternalError;
        }
      }
      combined.strength_solver.copy_from(&latest.strength_solver);
      if !combined.strength_solver.solve() {
        return Status::InternalError;
      }
    }
    Status::Ok
  }

  // SAH: svt_aom_noise_model_save_latest
  fn save_latest(&mut self) {
    for (combined, latest) in self.combined.iter_mut().zip(&self.latest) {
      combined.eqns.copy_from(&latest.eqns);
      combined.strength_solver.eqns.copy_from(&latest.strength_solver.eqns);
      combined.strength_solver.num_equations =
        latest.strength_solver.num_equations;
      combined.num_observations = latest.num_observations;
      combined.ar_gain = latest.ar_gain;
    }
  }

  // SAH: svt_aom_noise_model_get_grain_parameters
  fn grain_parameters(&self, planes: usize) -> GrainParams {
    let mut scaling: Vec<Vec<[f64; 2]>> = (0..3)
      .map(|c| {
        self.combined[c].strength_solver.fit_piecewise(if c == 0 {
          14
        } else {
          10
        })
      })
      .collect();
    let strength_divisor = f64::from(1 << (self.bit_depth - 8));
    let mut max_scaling_value = 1e-4;
    for points in &mut scaling {
      for p in points.iter_mut() {
        p[0] = min_f64(255.0, p[0] / strength_divisor);
        p[1] = min_f64(255.0, p[1] / strength_divisor);
        max_scaling_value = max_f64(p[1], max_scaling_value);
      }
    }
    let max_scaling_value_log2 =
      ((max_scaling_value.log2() + 1.0).floor() as i32).clamp(2, 5);
    let scale_factor = f64::from(1 << (8 - max_scaling_value_log2));
    let scaling_points = [0, 1, 2].map(|c| {
      scaling[c]
        .iter()
        .map(|p| {
          [
            (p[0] + 0.5) as i32,
            ((scale_factor * p[1] + 0.5) as i32).clamp(0, 255),
          ]
        })
        .collect::<Vec<_>>()
    });

    let n_coeff = self.combined[0].eqns.n;
    let mut max_coeff = 1e-4;
    let mut min_coeff = -1e-4;
    let mut y_corr = [0.0; 2];
    let mut avg_luma_strength = 0.0;
    for c in 0..3 {
      let eqns = &self.combined[c].eqns;
      for &x in &eqns.x[..n_coeff] {
        max_coeff = max_f64(max_coeff, x);
        min_coeff = min_f64(min_coeff, x);
      }
      let solver = &self.combined[c].strength_solver;
      let sn = solver.eqns.n;
      let mut average_strength = 0.0;
      let mut total_weight = 0.0;
      for i in 0..sn {
        let mut w = 0.0;
        for j in 0..sn {
          w += solver.eqns.a[i * sn + j];
        }
        let w = f64::sqrt(w);
        average_strength += solver.eqns.x[i] * w;
        total_weight += w;
      }
      if total_weight == 0.0 {
        average_strength = 1.0;
      } else {
        average_strength /= total_weight;
      }
      if c == 0 {
        avg_luma_strength = average_strength;
      } else {
        y_corr[c - 1] = if average_strength > 1e-6 {
          avg_luma_strength * eqns.x[n_coeff] / average_strength
        } else {
          0.0
        };
        max_coeff = max_f64(max_coeff, y_corr[c - 1]);
        min_coeff = min_f64(min_coeff, y_corr[c - 1]);
      }
    }
    let ar_coeff_shift = (7
      - max_f64(1.0 + max_coeff.log2().floor(), (-min_coeff).log2().ceil())
        as i32)
      .clamp(6, 9);
    let scale_ar_coeff = f64::from(1 << ar_coeff_shift);
    let ar_coeffs = [0, 1, 2].map(|c| {
      let eqns = &self.combined[c].eqns;
      let mut v: Vec<i32> = eqns.x[..n_coeff]
        .iter()
        .map(|&x| ((scale_ar_coeff * x).round() as i32).clamp(-128, 127))
        .collect();
      if c > 0 {
        v.push(
          ((scale_ar_coeff * y_corr[c - 1]).round() as i32).clamp(-128, 127),
        );
      }
      v
    });
    let mut params = GrainParams {
      scaling_points,
      scaling_shift: 5 + (8 - max_scaling_value_log2),
      ar_coeff_lag: LAG,
      ar_coeffs,
      ar_coeff_shift,
    };
    if planes == 1 {
      // A monochrome sequence signals no chroma grain.
      params.scaling_points[1].clear();
      params.scaling_points[2].clear();
    }
    params
  }
}

// SAH: get_block_mean_highbd
fn block_mean(
  data: &[u16], w: usize, h: usize, x_o: usize, y_o: usize, block_size: usize,
) -> f64 {
  let max_h = (h - y_o).min(block_size);
  let max_w = (w - x_o).min(block_size);
  let mut block_mean = 0.0;
  for y in 0..max_h {
    for x in 0..max_w {
      block_mean += f64::from(data[(y_o + y) * w + x_o + x]);
    }
  }
  block_mean / (max_w * max_h) as f64
}

// SAH: get_noise_var_highbd
fn noise_var(
  data: &[u16], denoised: &[u16], w: usize, h: usize, x_o: usize, y_o: usize,
  block_size_x: usize, block_size_y: usize,
) -> f64 {
  let max_h = (h - y_o).min(block_size_y);
  let max_w = (w - x_o).min(block_size_x);
  let mut noise_var = 0.0;
  let mut noise_mean = 0.0;
  for y in 0..max_h {
    for x in 0..max_w {
      let k = (y_o + y) * w + x_o + x;
      let noise = f64::from(data[k]) - f64::from(denoised[k]);
      noise_mean += noise;
      noise_var += noise * noise;
    }
  }
  noise_mean /= (max_w * max_h) as f64;
  noise_var / (max_w * max_h) as f64 - noise_mean * noise_mean
}

// SAH: get_half_cos_window
fn half_cos_window(block_size: usize) -> &'static [f32] {
  match block_size {
    4 => &HALF_COS_4,
    8 => &HALF_COS_8,
    16 => &HALF_COS_16,
    32 => &HALF_COS_32,
    _ => unreachable!("unsupported block size {block_size}"),
  }
}

// SAH: svt_aom_noise_tx_filter_c
fn noise_tx_filter(block_size: usize, tx_block: &mut [f32], psd: f32) {
  let k_beta = 1.1_f32;
  let k_beta_m1_div_k_beta = (k_beta - 1.0) / k_beta;
  let psd_mul_k_beta = k_beta * psd;
  let k_eps = 1e-6_f32;
  for c in tx_block[..2 * block_size * block_size].chunks_exact_mut(2) {
    let p = c[0] * c[0] + c[1] * c[1];
    if p > psd_mul_k_beta && f64::from(p) > 1e-6 {
      let val = (p - psd) / if p > k_eps { p } else { k_eps };
      c[0] *= val;
      c[1] *= val;
    } else {
      c[0] *= k_beta_m1_div_k_beta;
      c[1] *= k_beta_m1_div_k_beta;
    }
  }
}

// SAH: svt_aom_wiener_denoise_2d
fn wiener_denoise_2d(
  pic: &Picture, noise_psd: &[f32; 3], block_size: usize,
) -> Vec<Vec<u16>> {
  let (w, h) = (pic.width, pic.height);
  let num_blocks_w = w.div_ceil(block_size);
  let num_blocks_h = h.div_ceil(block_size);
  let result_stride = (num_blocks_w + 2) * block_size;
  let result_height = (num_blocks_h + 2) * block_size;
  let k_block_normalization = ((1 << pic.bit_depth) - 1) as f32;
  let mut result = vec![0.0_f32; result_stride * result_height];
  let mut out = Vec::with_capacity(pic.plane_count());
  for c in 0..pic.plane_count() {
    let sub = if c > 0 { pic.chroma_shift.unwrap_or(0) } else { 0 };
    let bsc = block_size >> sub;
    let finder = FlatBlockFinder::new(bsc, pic.bit_depth);
    let window = half_cos_window(bsc);
    let tx = Fft2d::new(bsc);
    let (pw, ph) = (w >> sub, h >> sub);
    let data = pic.planes[c];
    result.fill(0.0);
    let mut offsy = 0;
    while offsy < bsc {
      let mut offsx = 0;
      while offsx < bsc {
        // Blocks of one row write disjoint result rows, so rows run in
        // parallel while each result sample still sums in SAH's order.
        result[offsy * result_stride..]
          .par_chunks_mut(bsc * result_stride)
          .take(num_blocks_h + 1)
          .enumerate()
          .for_each_init(
            || {
              (
                vec![0.0_f64; bsc * bsc],
                vec![0.0_f64; bsc * bsc],
                vec![0.0_f32; bsc * bsc],
                vec![0.0_f32; 2 * bsc * bsc],
                vec![0.0_f32; 2 * bsc * bsc],
                vec![0.0_f32; 2 * bsc * bsc],
              )
            },
            |(plane_d, block_d, plane, block, temp, tx_block), (row, rows)| {
              let by = row as isize - 1;
              for bxi in 0..=num_blocks_w {
                let bx = bxi as isize - 1;
                finder.extract_block(
                  data,
                  pw,
                  ph,
                  bx * bsc as isize + offsx as isize,
                  by * bsc as isize + offsy as isize,
                  plane_d,
                  block_d,
                );
                // SAH: svt_av1_pointwise_multiply_c
                for i in 0..bsc * bsc {
                  plane[i] = window[i] * plane_d[i] as f32;
                  block[i] = window[i] * block_d[i] as f32;
                }
                // SAH: svt_aom_noise_tx_forward
                tx.forward(block, temp, tx_block);
                noise_tx_filter(bsc, tx_block, noise_psd[c]);
                // SAH: svt_aom_noise_tx_inverse
                tx.inverse(tx_block, temp, block);
                let n = (bsc * bsc) as f32;
                for v in &mut block[..bsc * bsc] {
                  *v /= n;
                }
                // SAH: svt_av1_apply_window_function_to_plane_c
                let x0 = bxi * bsc + offsx;
                for y in 0..bsc {
                  let dst = &mut rows[y * result_stride + x0..][..bsc];
                  for (x, r) in dst.iter_mut().enumerate() {
                    let k = y * bsc + x;
                    *r += (block[k] + plane[k]) * window[k];
                  }
                }
              }
            },
          );
        offsx += bsc / 2;
      }
      offsy += bsc / 2;
    }
    out.push(dither_and_quantize(
      &mut result,
      result_stride,
      pw,
      ph,
      bsc,
      k_block_normalization,
    ));
  }
  out
}

// SAH: dither_and_quantize_highbd
fn dither_and_quantize(
  result: &mut [f32], result_stride: usize, w: usize, h: usize,
  block_size: usize, block_normalization: f32,
) -> Vec<u16> {
  let mut denoised = vec![0; w * h];
  for y in 0..h {
    for x in 0..w {
      let idx = (y + block_size) * result_stride + x + block_size;
      let v = result[idx] * block_normalization + 0.5;
      let v = if v > 0.0 { v } else { 0.0 };
      let new_val =
        (if v < block_normalization { v } else { block_normalization }) as u16;
      let err = -(f32::from(new_val) / block_normalization - result[idx]);
      denoised[y * w + x] = new_val;
      if x + 1 < w {
        result[idx + 1] += err * 7.0 / 16.0;
      }
      if y + 1 < h {
        if x > 0 {
          result[idx + result_stride - 1] += err * 3.0 / 16.0;
        }
        result[idx + result_stride] += err * 5.0 / 16.0;
        if x + 1 < w {
          result[idx + result_stride + 1] += err * 1.0 / 16.0;
        }
      }
    }
  }
  denoised
}
