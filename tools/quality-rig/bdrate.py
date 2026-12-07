"""Bjontegaard delta rate with PCHIP interpolation, standard library only.

Follows the method used by the AOM common test conditions: interpolate
log10(bitrate) as a monotone piecewise cubic of the metric score for each
curve, integrate both over the overlapping score range, and report the
average rate difference of `test` against `anchor` in percent. Negative
means `test` needs fewer bits for the same score.
"""

import math


def _pchip_slopes(xs, ys):
    n = len(xs)
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    d = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    if n == 2:
        return [d[0], d[0]]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])

    def end(h0, h1, d0, d1):
        s = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if s * d0 <= 0:
            return 0.0
        if d0 * d1 <= 0 and abs(s) > abs(3 * d0):
            return 3 * d0
        return s

    m[0] = end(h[0], h[1], d[0], d[1])
    m[-1] = end(h[-1], h[-2], d[-1], d[-2])
    return m


def _pchip_integral(xs, ys, lo, hi):
    """Integral of the PCHIP interpolant of (xs, ys) over [lo, hi]."""
    m = _pchip_slopes(xs, ys)
    total = 0.0
    for i in range(len(xs) - 1):
        a = max(lo, xs[i])
        b = min(hi, xs[i + 1])
        if b <= a:
            continue
        h = xs[i + 1] - xs[i]

        def f(x, i=i, h=h):
            t = (x - xs[i]) / h
            h00 = 2 * t**3 - 3 * t**2 + 1
            h10 = t**3 - 2 * t**2 + t
            h01 = -2 * t**3 + 3 * t**2
            h11 = t**3 - t**2
            return h00 * ys[i] + h10 * h * m[i] + h01 * ys[i + 1] + h11 * h * m[i + 1]

        # A cubic is integrated exactly by Simpson's rule.
        total += (b - a) / 6 * (f(a) + 4 * f((a + b) / 2) + f(b))
    return total


def _prepare(points):
    pts = sorted((score, math.log10(rate)) for rate, score in points)
    xs, ys = [], []
    for x, y in pts:
        if xs and x <= xs[-1]:
            # Equal scores: keep the lower rate. A non-increasing curve
            # point carries no extra information for the interpolation.
            continue
        xs.append(x)
        ys.append(y)
    return xs, ys


def bd_rate(anchor, test):
    """anchor, test: lists of (bitrate, score). Returns percent or None."""
    ax, ay = _prepare(anchor)
    tx, ty = _prepare(test)
    if len(ax) < 2 or len(tx) < 2:
        return None
    lo = max(ax[0], tx[0])
    hi = min(ax[-1], tx[-1])
    if hi <= lo:
        return None
    ia = _pchip_integral(ax, ay, lo, hi)
    it = _pchip_integral(tx, ty, lo, hi)
    return (10 ** ((it - ia) / (hi - lo)) - 1) * 100


if __name__ == "__main__":
    # Self-check: a curve against itself is 0, a curve at half the rate
    # everywhere is -50%.
    a = [(1000, 30.0), (2000, 33.0), (4000, 36.0), (8000, 39.0)]
    b = [(r / 2, s) for r, s in a]
    assert abs(bd_rate(a, a)) < 1e-9
    assert abs(bd_rate(a, b) + 50) < 1e-6, bd_rate(a, b)
    print("bdrate self-check ok")
