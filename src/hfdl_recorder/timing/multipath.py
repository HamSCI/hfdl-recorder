"""Fit paths of one HFDL burst to its known symbols, on the complex samples.

Devbox evaluation code (squitter fine-timing plan, Task 4); nothing on the
station calls it, and the analyser's version-2 answer does not change.

Model.  Path k is ``a_k * g(n - a1_k) * exp(j 2 pi f_k (n - n_c) / fs)``,
with g the known symbols rendered by ``known_symbols.render`` (A1 at
g's origin), a1_k in samples, f_k a Doppler in Hz, a_k a complex amplitude
and n_c the window's centre (so Doppler does not trade against phase).
One symbol-clock rate, ``clock_ppm``, scales the symbol period of every
path (Michael 2026-11-18): Riverhead's symbols run 220-270 ppm off our
GPS-locked sample clock, which moves its last probe ~2.6 samples.  The rate
scales about A1, so a path's delay keeps its definition at A1.

Template.  For each rate the known stream is rendered once on an FFT grid
with A1 at sample ``P0``; a path's signal is that spectrum times a phase
ramp for its A1 (exact for this band-limited signal), cropped to the
window.  The A1 derivative comes from the spectrum times ``-j 2 pi nu``;
the rate derivative from the same derivative weighted by time since A1
(see ``_columns``).

Mask.  A sample counts when, for every path, it sits inside a known run at
least ``GUARD_SYM`` symbols from either end, and outside every run of 4 or
more exact zeros in x.  The pre-key never enters.  The mask holds still
during one refinement and is rebuilt between refinements.

Refinement.  A coarse grid over the rate (``CLOCK_PPM_SPAN`` in steps of
``CLOCK_PPM_STEP``) at the seed's A1 and Doppler, then Levenberg-Marquardt
over every path's (a1, f, Re a, Im a) and the shared rate.

Sigma.  The residual J sums |r|^2 over complex samples, so each real
component carries variance ``J / (2 n_mask - P)`` with P real parameters;
the covariance is that times ``inv(Jr^T Jr)``, Jr the stacked real
Jacobian [Re; Im].  (The brief wrote ``J / (n_mask - 2K)`` times the same
inverse; with that stacking it overstates the variance by two.  The
synthetic honesty test settles which: see the task-4 report.)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import analyzer as _an
from .known_symbols import Pulse, known_runs, known_stream, render
from .waveform import PREKEY_LEN, SUBCARRIER_HZ, SYMBOL_RATE

GUARD_SYM = 3
MIN_MASK_SAMPLES = 600
LM_MAX_IT = 50
LM_TOL = 1e-9
CLOCK_PPM_SPAN = 600.0      # coarse rate grid covers +/- this
CLOCK_PPM_STEP = 50.0       # ... in steps of this
SEARCH_SPAN_S = 0.050       # other paths lie this close (Task 5); sizes the grid
_PAD_SYM = 12               # template grid: silent symbols ahead of A1
_MAX_MOVE_SYM = 2.0         # an A1 that moves further has diverged
_MASK_ROUNDS = 4            # refinements, each on a rebuilt mask
_ZERO_RUN = 4               # this many exact zeros in a row is a gap
_CACHE_MAX = 16

_cache: dict = {}


@dataclass
class PathFit:
    a1_s: float            # A1, seconds after x[0]
    delay_s: float         # arrival (A1 - 448 symbols) minus nominal, Arrival's convention
    arrival_offset_s: float  # arrival minus t0_utc, formed in-window
    doppler_hz: float
    amp: complex
    snr_db: float          # |amp|^2 * mean burst power / noise_sigma^2, in dB
    sigma_s: float         # 1-sigma delay from the fit covariance


@dataclass
class FitResult:
    ok: bool
    reason: str            # ok, no_seed, bad_input, too_few_samples, diverged
    paths: list[PathFit]   # sorted by delay, earliest first
    ref: int               # reference path index: 0, the earliest significant
    strongest: int
    noise_sigma: float     # per-sample complex RMS, analyzer._noise_sigma
    resid_ratio: float     # J / (n_mask * noise_sigma**2)
    n_mask: int
    pulse: Pulse
    segments: str
    cpu_s: float
    clock_ppm: float = float("nan")        # symbol clock against 1800 Bd at fs
    clock_sigma_ppm: float = float("nan")  # its 1-sigma from the covariance
    mask: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=int))


def _fail(reason: str, pulse: Pulse, segments: str, t_cpu: float,
          noise: float = float("nan"), n_mask: int = 0) -> FitResult:
    return FitResult(ok=False, reason=reason, paths=[], ref=-1, strongest=-1,
                     noise_sigma=noise, resid_ratio=float("nan"), n_mask=n_mask,
                     pulse=pulse, segments=segments,
                     cpu_s=time.process_time() - t_cpu)


def _grid(n: int, fs: float, n_sym: int) -> tuple[int, int]:
    """FFT length N and A1's grid position P0.

    The burst (n_sym symbols, rate up to the span's edge) placed anywhere
    from the grid's start to past the window's end must not wrap into the
    window, so N covers the window, the burst and the pad and search span
    on both sides."""
    sps = fs / SYMBOL_RATE
    pad = int(np.ceil(_PAD_SYM * sps))
    span = int(np.ceil(SEARCH_SPAN_S * fs))
    tpl = int(np.ceil(n_sym * sps * (1 + CLOCK_PPM_SPAN * 2e-6)))
    need = n + tpl + 2 * (pad + span)
    return 1 << int(np.ceil(np.log2(need))), pad


def _spectrum(fs: float, N: int, P0: int, m1, segments: str, pulse: Pulse,
              ppm: float) -> np.ndarray:
    key = (fs, N, P0, m1, segments, pulse, float(ppm))
    S = _cache.get(key)
    if S is None:
        sym, _ = known_stream(m1, segments)
        S = np.fft.fft(render(sym, fs, N, P0 / fs, pulse, ppm))
        if len(_cache) >= _CACHE_MAX:
            _cache.pop(next(iter(_cache)))
        _cache[key] = S
    return S


class _Model:
    """Signals and Jacobian columns for one window."""

    def __init__(self, x, fs, m1, segments, pulse):
        self.x, self.fs, self.m1 = x, fs, m1
        self.segments, self.pulse = segments, pulse
        self.n = len(x)
        sym, known = known_stream(m1, segments)
        self.runs = np.array(known_runs(known), dtype=float).reshape(-1, 2)
        self.N, self.P0 = _grid(self.n, fs, len(sym))
        self.nu = np.fft.fftfreq(self.N)                 # cycles per sample
        self.idx = np.arange(self.n, dtype=float)
        self.n_c = (self.n - 1) / 2.0
        zr = [(a, b) for a, b in known_runs(x == 0) if b - a >= _ZERO_RUN]
        self.gap = np.zeros(self.n, dtype=bool)
        for a, b in zr:
            self.gap[a:b] = True

    def g(self, a1: float, ppm: float, deriv: bool):
        """g(n - a1) and, with deriv, its derivative in n (per sample)."""
        S = _spectrum(self.fs, self.N, self.P0, self.m1, self.segments,
                      self.pulse, ppm)
        ramp = np.exp(-2j * np.pi * self.nu * (a1 - self.P0))
        g = np.fft.ifft(S * ramp)[: self.n]
        if not deriv:
            return g, None
        dg = np.fft.ifft(S * ramp * (2j * np.pi * self.nu))[: self.n]
        return g, dg

    def rot(self, f: float) -> np.ndarray:
        return np.exp(2j * np.pi * f * (self.idx - self.n_c) / self.fs)

    def mask(self, a1s, ppm: float) -> np.ndarray:
        """Indices of the samples the fit uses."""
        ok = ~self.gap
        sps = self.fs / SYMBOL_RATE * (1.0 + ppm * 1e-6)
        lo = self.runs[:, 0] + GUARD_SYM
        hi = self.runs[:, 1] - GUARD_SYM
        for a1 in a1s:
            pos = (self.idx - a1) / sps
            j = np.searchsorted(lo, pos, side="right") - 1
            jj = np.clip(j, 0, len(lo) - 1)
            ok &= (j >= 0) & (pos >= lo[jj]) & (pos <= hi[jj])
        return np.flatnonzero(ok)


def _unpack(theta, K):
    return theta[: 4 * K].reshape(K, 4), float(theta[4 * K])


def _evaluate(model: _Model, theta, K, m, deriv: bool):
    """Model on mask m and (with deriv) its complex Jacobian."""
    p, ppm = _unpack(theta, K)
    w = 2 * np.pi * SUBCARRIER_HZ / model.fs
    y = np.zeros(len(m), dtype=complex)
    cols = []
    dppm = np.zeros(len(m), dtype=complex)
    for a1, f, ar, ai in p:
        g, dg = model.g(a1, ppm, deriv)
        r = model.rot(f)[m]
        g = g[m]
        amp = complex(ar, ai)
        s = amp * g * r
        y += s
        if deriv:
            dg = dg[m]
            tau = model.idx[m] - a1
            cols += [-amp * dg * r,
                     s * 2j * np.pi * (model.idx[m] - model.n_c) / model.fs,
                     g * r, 1j * g * r]
            # g(tau) = e(tau / (1 + eps)) exp(j w tau): d/d eps is
            # -tau / (1 + eps) * (g' - j w g); per ppm, times 1e-6.
            dppm += amp * r * (-tau / (1 + ppm * 1e-6)) * (dg - 1j * w * g) * 1e-6
    if not deriv:
        return y, None
    return y, np.column_stack(cols + [dppm])


def _amplitudes(model: _Model, p, ppm, m) -> np.ndarray:
    """Linear least-squares amplitudes with every a1, f, rate held."""
    B = np.column_stack([model.g(a1, ppm, False)[0][m] * model.rot(f)[m]
                         for a1, f, _, _ in p])
    a, *_ = np.linalg.lstsq(B, model.x[m], rcond=None)
    return a


def _cost(model, theta, K, m) -> float:
    y, _ = _evaluate(model, theta, K, m, False)
    return float(np.sum(np.abs(model.x[m] - y) ** 2))


def _lm(model: _Model, theta, K, m):
    """Levenberg-Marquardt on fixed mask m.  Returns (theta, J)."""
    J0 = _cost(model, theta, K, m)
    lam = 1e-3
    for _ in range(LM_MAX_IT):
        y, Jc = _evaluate(model, theta, K, m, True)
        r = model.x[m] - y
        Jr = np.vstack([Jc.real, Jc.imag])
        rr = np.concatenate([r.real, r.imag])
        A = Jr.T @ Jr
        b = Jr.T @ rr
        D = np.diag(np.diag(A))
        while True:
            try:
                step = np.linalg.solve(A + lam * D, b)
            except np.linalg.LinAlgError:
                step = None
            if step is not None:
                trial = theta + step
                J1 = _cost(model, trial, K, m)
                if np.isfinite(J1) and J1 <= J0:
                    break
            lam *= 10.0
            if lam > 1e12:
                return theta, J0
        theta, rel = trial, (J0 - J1) / J0 if J0 > 0 else 0.0
        J0 = J1
        lam = max(lam / 10.0, 1e-12)
        if rel < LM_TOL:
            break
    return theta, J0


def fit_paths(x: np.ndarray, fs: float, t0_utc: float, nominal_utc: float,
              seed: _an.Arrival, *, pulse: Pulse = Pulse(),
              segments: str = "all", max_paths: int = 4,
              joint_refit: bool = True) -> FitResult:
    """Fit the seed's path (this task: one path) to the known symbols.

    Never raises on bad data; ``ok`` false with a reason instead.
    ``max_paths`` and ``joint_refit`` belong to the multipath search (Task 5)
    and change nothing yet.
    """
    t_cpu = time.process_time()
    if not seed.found or "ambiguous_far" in seed.flags.split(","):
        return _fail("no_seed", pulse, segments, t_cpu)
    x = np.asarray(x)
    if (x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x))
            or not np.isfinite(seed.arrival_offset_s)):
        return _fail("bad_input", pulse, segments, t_cpu)
    x = x.astype(complex)
    sps = fs / SYMBOL_RATE
    noise = _an._noise_sigma(x, fs)
    model = _Model(x, fs, seed.m1_shift, segments, pulse)

    a1_0 = (seed.arrival_offset_s + PREKEY_LEN / SYMBOL_RATE) * fs
    f0 = float(seed.doppler_hz) if np.isfinite(seed.doppler_hz) else 0.0
    K = 1

    # Coarse rate: each grid rate at the seed's A1 and Doppler, amplitude by
    # least squares on that rate's own mask; least residual per sample wins.
    best = None
    for ppm in np.arange(-CLOCK_PPM_SPAN, CLOCK_PPM_SPAN + 1e-9, CLOCK_PPM_STEP):
        m = model.mask([a1_0], ppm)
        if len(m) < MIN_MASK_SAMPLES:
            continue
        a = _amplitudes(model, [(a1_0, f0, 0, 0)], ppm, m)[0]
        theta = np.array([a1_0, f0, a.real, a.imag, ppm])
        c = _cost(model, theta, K, m) / len(m)
        if best is None or c < best[0]:
            best = (c, theta)
    if best is None:
        return _fail("too_few_samples", pulse, segments, t_cpu, noise,
                     len(model.mask([a1_0], 0.0)))
    theta = best[1]

    m = model.mask([a1_0], theta[4])
    J = float("nan")
    for _ in range(_MASK_ROUNDS):
        p, ppm = _unpack(theta, K)
        a = _amplitudes(model, p, ppm, m)
        theta[2:4 * K:4], theta[3:4 * K:4] = a.real, a.imag
        theta, J = _lm(model, theta, K, m)
        p, ppm = _unpack(theta, K)
        if (not np.isfinite(J) or np.any(np.abs(p[:, 0] - a1_0) > _MAX_MOVE_SYM * sps)
                or abs(ppm) > CLOCK_PPM_SPAN + CLOCK_PPM_STEP):
            return _fail("diverged", pulse, segments, t_cpu, noise, len(m))
        m_new = model.mask(p[:, 0], ppm)
        if len(m_new) < MIN_MASK_SAMPLES:
            return _fail("too_few_samples", pulse, segments, t_cpu, noise, len(m_new))
        if np.array_equal(m_new, m):
            break
        m = m_new
        J = _cost(model, theta, K, m)

    # Covariance from the stacked real Jacobian at the answer.
    y, Jc = _evaluate(model, theta, K, m, True)
    Jr = np.vstack([Jc.real, Jc.imag])
    P = Jr.shape[1]
    var = J / max(2 * len(m) - P, 1)
    try:
        cov = var * np.linalg.inv(Jr.T @ Jr)
    except np.linalg.LinAlgError:
        return _fail("diverged", pulse, segments, t_cpu, noise, len(m))

    p, ppm = _unpack(theta, K)
    paths = []
    for k, (a1, f, ar, ai) in enumerate(p):
        g, _ = model.g(a1, ppm, False)
        power = float(np.mean(np.abs(g[m]) ** 2))
        amp = complex(ar, ai)
        snr = 10 * np.log10(abs(amp) ** 2 * power / noise ** 2) if noise > 0 else float("inf")
        # Arrival's formulas: small differences first, no epoch subtraction.
        start = a1 - PREKEY_LEN * sps
        paths.append(PathFit(
            a1_s=float(a1 / fs),
            delay_s=float((t0_utc - nominal_utc) + start / fs),
            arrival_offset_s=float(start / fs),
            doppler_hz=float(f),
            amp=amp,
            snr_db=float(snr),
            sigma_s=float(np.sqrt(max(cov[4 * k, 4 * k], 0.0)) / fs),
        ))
    order = sorted(range(K), key=lambda k: paths[k].delay_s)
    paths = [paths[k] for k in order]
    strongest = int(np.argmax([abs(q.amp) for q in paths]))
    return FitResult(
        ok=True, reason="ok", paths=paths, ref=0, strongest=strongest,
        noise_sigma=noise,
        resid_ratio=float(J / (len(m) * noise ** 2)) if noise > 0 else float("nan"),
        n_mask=int(len(m)), pulse=pulse, segments=segments,
        cpu_s=time.process_time() - t_cpu,
        clock_ppm=float(ppm),
        clock_sigma_ppm=float(np.sqrt(max(cov[4 * K, 4 * K], 0.0))),
        mask=m,
    )
