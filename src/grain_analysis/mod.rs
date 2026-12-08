mod fft;
mod fft1d;
mod noise_model;
mod window;

#[cfg(test)]
mod tests;

use self::noise_model::{denoise_and_model, GrainParams, Picture};
use crate::frame::{Frame, Plane};
use crate::prelude::ChromaSampling;
use crate::util::Pixel;
use av1_grain::GrainTableSegment;

// SAH: the sequence control set starts film_grain_random_seed at 7391 and
// apply_denoise_2d builds a fresh model for every picture, so only the seed
// carries from one picture to the next.
#[derive(Clone, Debug)]
pub(crate) struct GrainAnalysis {
  seed: u16,
}

impl Default for GrainAnalysis {
  fn default() -> Self {
    Self { seed: 7391 }
  }
}

/// The result of modelling one picture.
pub(crate) struct Estimate<T: Pixel> {
  pub(crate) grain: GrainTableSegment,
  /// The denoised picture, when it was asked for.
  pub(crate) denoised: Option<Frame<T>>,
}

impl GrainAnalysis {
  /// The seed for the next input picture.
  // SAH: assign_film_grain_random_seed steps by 3381 and never yields zero.
  pub(crate) fn next_seed(&mut self) -> u16 {
    let seed = self.seed;
    self.seed = self.seed.wrapping_add(3381);
    if self.seed == 0 {
      self.seed = 7391;
    }
    seed
  }

  /// Estimate the film grain of one source picture at `strength` (1 to 50).
  ///
  /// Returns `None` when SAH would signal no grain for it.
  // SAH: denoise_estimate_film_grain and apply_denoise_2d
  pub(crate) fn analyze<T: Pixel>(
    frame: &Frame<T>, sampling: ChromaSampling, bit_depth: usize,
    dimensions: (usize, usize), strength: u8, denoise: bool,
  ) -> Option<Estimate<T>> {
    let (width, height) = dimensions;
    let padded = PaddedPicture::new(frame, sampling, bit_depth, dimensions)?;
    let picture = padded.picture();
    let (chroma_shift, aligned_w) = (padded.chroma_shift, padded.width);
    let (denoised_planes, params) = denoise_and_model(&picture, strength);
    let params = params?;
    // SAH: svt_aom_denoise_and_model_run copies the denoised picture over
    // the source only when it signals grain.
    let denoised = denoise.then(|| {
      let mut out = frame.clone();
      for (p, samples) in denoised_planes.iter().enumerate() {
        let shift = if p > 0 { chroma_shift.unwrap_or(0) } else { 0 };
        let stride = aligned_w >> shift;
        let plane = &mut out.planes[p];
        let visible_w = (width + (1 << shift) - 1) >> shift;
        let visible_h = (height + (1 << shift) - 1) >> shift;
        let dst_stride = plane.cfg.stride;
        let dst = plane.data_origin_mut();
        for y in 0..visible_h {
          for x in 0..visible_w {
            dst[y * dst_stride + x] = T::cast_from(samples[y * stride + x]);
          }
        }
      }
      out
    });
    Some(Estimate { grain: segment(&params), denoised })
  }
}

/// A source picture as the noise model sees it.
struct PaddedPicture {
  samples: Vec<Vec<u16>>,
  width: usize,
  height: usize,
  chroma_shift: Option<usize>,
  bit_depth: usize,
}

impl PaddedPicture {
  fn new<T: Pixel>(
    frame: &Frame<T>, sampling: ChromaSampling, bit_depth: usize,
    (width, height): (usize, usize),
  ) -> Option<Self> {
    // SAH: svt_aom_denoise_and_model_run reads chroma as subsampled in both
    // directions or neither; 4:2:2 has no such layout.
    let chroma_shift = match sampling {
      ChromaSampling::Cs420 => Some(1),
      ChromaSampling::Cs444 => Some(0),
      ChromaSampling::Cs400 => None,
      ChromaSampling::Cs422 => return None,
    };
    if width == 0 || height == 0 {
      return None;
    }
    // SAH: svt_aom_pad_input_pictures extends the picture to a multiple of
    // MIN_BLOCK_SIZE by repeating the last column and row before the model
    // sees it.
    let aligned_w = width.next_multiple_of(8);
    let aligned_h = height.next_multiple_of(8);
    let planes = if chroma_shift.is_some() { 3 } else { 1 };
    let samples = (0..planes)
      .map(|p| {
        let shift = if p > 0 { chroma_shift.unwrap_or(0) } else { 0 };
        let visible = (
          (width + (1 << shift) - 1) >> shift,
          (height + (1 << shift) - 1) >> shift,
        );
        padded(
          &frame.planes[p],
          visible,
          (aligned_w >> shift, aligned_h >> shift),
        )
      })
      .collect();
    Some(Self {
      samples,
      width: aligned_w,
      height: aligned_h,
      chroma_shift,
      bit_depth,
    })
  }

  fn picture(&self) -> Picture<'_> {
    let empty: &[u16] = &[];
    Picture {
      planes: [
        &self.samples[0],
        self.samples.get(1).map_or(empty, Vec::as_slice),
        self.samples.get(2).map_or(empty, Vec::as_slice),
      ],
      width: self.width,
      height: self.height,
      chroma_shift: self.chroma_shift,
      bit_depth: self.bit_depth,
    }
  }
}

/// Copy the visible samples and repeat the last column and row up to `size`.
fn padded<T: Pixel>(
  plane: &Plane<T>, visible: (usize, usize), size: (usize, usize),
) -> Vec<u16> {
  let stride = plane.cfg.stride;
  let src = plane.data_origin();
  let mut out = Vec::with_capacity(size.0 * size.1);
  for y in 0..size.1 {
    let row = &src[y.min(visible.1 - 1) * stride..];
    out.extend((0..size.0).map(|x| {
      let v: u32 = row[x.min(visible.0 - 1)].into();
      v as u16
    }));
  }
  out
}

fn segment(params: &GrainParams) -> GrainTableSegment {
  let points = |c: usize| {
    params.scaling_points[c].iter().map(|p| [p[0] as u8, p[1] as u8])
  };
  let coeffs = |c: usize| params.ar_coeffs[c].iter().map(|&v| v as i8);
  GrainTableSegment {
    start_time: 0,
    end_time: u64::MAX,
    scaling_points_y: points(0).collect(),
    scaling_points_cb: points(1).collect(),
    scaling_points_cr: points(2).collect(),
    scaling_shift: params.scaling_shift as u8,
    ar_coeff_lag: params.ar_coeff_lag as u8,
    ar_coeffs_y: coeffs(0).collect(),
    ar_coeffs_cb: coeffs(1).collect(),
    ar_coeffs_cr: coeffs(2).collect(),
    ar_coeff_shift: params.ar_coeff_shift as u8,
    // SAH: svt_aom_noise_model_get_grain_parameters fixes these.
    cb_mult: 128,
    cb_luma_mult: 192,
    cb_offset: 256,
    cr_mult: 128,
    cr_luma_mult: 192,
    cr_offset: 256,
    chroma_scaling_from_luma: false,
    grain_scale_shift: 0,
    overlap_flag: true,
    random_seed: 0,
  }
}
