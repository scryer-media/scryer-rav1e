use super::fft1d::*;

type Fft1d = fn(&[f32], &mut [f32], usize);

/// The square real-to-complex transform the Wiener denoiser runs per block.
#[derive(Clone, Copy)]
pub(super) struct Fft2d {
  pub(super) n: usize,
  forward: Fft1d,
  inverse: Fft1d,
}

impl Fft2d {
  // SAH: svt_aom_noise_tx_malloc picks the transform pair for the block size.
  pub(super) fn new(n: usize) -> Self {
    let (forward, inverse): (Fft1d, Fft1d) = match n {
      4 => (fft1d_4, ifft1d_4),
      8 => (fft1d_8, ifft1d_8),
      16 => (fft1d_16, ifft1d_16),
      32 => (fft1d_32, ifft1d_32),
      _ => unreachable!("unsupported block size {n}"),
    };
    Self { n, forward, inverse }
  }

  // SAH: svt_aom_fft_2d_gen with simple_transpose and unpack_2d_output.
  // `output` holds 2 * n * n floats, `temp` at least n * n.
  pub(super) fn forward(
    &self, input: &[f32], temp: &mut [f32], output: &mut [f32],
  ) {
    let n = self.n;
    for x in 0..n {
      (self.forward)(&input[x..], &mut output[x..], n);
    }
    transpose(output, temp, n);
    for x in 0..n {
      (self.forward)(&temp[x..], &mut output[x..], n);
    }
    transpose(output, temp, n);
    unpack_2d_output(temp, output, n);
  }

  // SAH: svt_aom_ifft_2d_gen with a vector size of one.
  // `input` holds 2 * n * n floats, `temp` and `output` at least n * n.
  pub(super) fn inverse(
    &self, input: &[f32], temp: &mut [f32], output: &mut [f32],
  ) {
    let n = self.n;
    let h = n / 2;
    for y in 0..=h {
      output[y * n] = input[2 * y * n];
      output[y * n + 1] = input[2 * (y * n + h)];
    }
    for y in h + 1..n {
      output[y * n] = input[2 * (y - h) * n + 1];
      output[y * n + 1] = input[2 * ((y - h) * n + h) + 1];
    }
    for i in 0..2 {
      (self.inverse)(&output[i..], &mut temp[i..], n);
    }
    for y in 0..n {
      for x in 1..h {
        output[y * n + (x + 1)] = input[2 * (y * n + x)];
      }
      for x in 1..h {
        output[y * n + (x + h)] = input[2 * (y * n + x) + 1];
      }
    }
    for y in 2..n {
      (self.forward)(&output[y..], &mut temp[y..], n);
    }
    for x in 0..n {
      output[x] = temp[x * n];
      output[h * n + x] = temp[x * n + 1];
    }
    for y in 1..h {
      for x in 0..=h {
        output[x + y * n] = temp[(y + 1) + x * n]
          + if x > 0 && x < h { temp[(y + h) + (x + h) * n] } else { 0.0 };
      }
      for x in h + 1..n {
        output[x + y * n] =
          temp[(y + 1) + (n - x) * n] - temp[(y + h) + ((n - x) + h) * n];
      }
      for x in 0..=h {
        output[x + (y + h) * n] = temp[(y + h) + x * n]
          - if x > 0 && x < h { temp[(y + 1) + (x + h) * n] } else { 0.0 };
      }
      for x in h + 1..n {
        output[x + (y + h) * n] =
          temp[(y + 1) + ((n - x) + h) * n] + temp[(y + h) + (n - x) * n];
      }
    }
    for y in 0..n {
      (self.inverse)(&output[y..], &mut temp[y..], n);
    }
    transpose(temp, output, n);
  }
}

// SAH: simple_transpose
fn transpose(a: &[f32], b: &mut [f32], n: usize) {
  for y in 0..n {
    for x in 0..n {
      b[y * n + x] = a[x * n + y];
    }
  }
}

// SAH: unpack_2d_output
fn unpack_2d_output(col_fft: &[f32], output: &mut [f32], n: usize) {
  let h = n / 2;
  for y in 0..=h {
    let y2 = y + h;
    let y_extra = y2 > h && y2 < n;
    for x in 0..=h {
      let x2 = x + h;
      let x_extra = x2 > h && x2 < n;
      output[2 * (y * n + x)] = col_fft[y * n + x]
        - if x_extra && y_extra { col_fft[y2 * n + x2] } else { 0.0 };
      output[2 * (y * n + x) + 1] =
        (if y_extra { col_fft[y2 * n + x] } else { 0.0 })
          + if x_extra { col_fft[y * n + x2] } else { 0.0 };
      if y_extra {
        output[2 * ((n - y) * n + x)] = col_fft[y * n + x]
          + if x_extra { col_fft[y2 * n + x2] } else { 0.0 };
        output[2 * ((n - y) * n + x) + 1] = -col_fft[y2 * n + x]
          + if x_extra { col_fft[y * n + x2] } else { 0.0 };
      }
    }
  }
}
