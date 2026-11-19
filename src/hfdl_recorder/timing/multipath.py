"""Fit paths of one HFDL burst to its known symbols, on the complex samples.

Devbox evaluation code (squitter fine-timing plan, Tasks 4 and 5); nothing
on the station calls it, and the analyser's version-2 answer does not
change.

Model.  Path k is ``a_k * g(n - a1_k) * exp(j 2 pi f_k (n - n_c) / fs)``,
with g the known symbols rendered by ``known_symbols.render`` (A1 at
g's origin), a1_k in samples, f_k a Doppler in Hz, a_k a complex amplitude
and n_c the window's centre (so Doppler does not trade against phase).
One symbol-clock rate, ``clock_ppm``, scales the symbol period of every
path (Michael 2026-11-18): Riverhead's symbols run 220-270 ppm off our
GPS-locked sample clock, which moves its last probe ~2.6 samples.  The rate
scales about A1, so a path's delay keeps its definition at A1.

Template.  The known stream is rendered on an FFT grid with A1 at sample
``P0``; a path's signal is that spectrum times a phase ramp for its A1
(exact for this band-limited signal), cropped to the window.  The A1
derivative comes from the spectrum times ``-j 2 pi nu``; the rate
derivative from the same derivative weighted by time since A1 (see
``_rate_spectrum``).  Within one refinement the template follows the rate
to first order about an anchor rate, re-rendered once per mask round and
at the end, so the answer and its covariance use the exact template.

Mask.  A sample counts when, for every path, it sits inside a known run at
least ``GUARD_SYM`` symbols from either end, and outside every run of 4 or
more exact zeros in x.  The pre-key never enters.  The mask holds still
during one refinement and is rebuilt between refinements.

Refinement.  A coarse grid over the rate (``CLOCK_PPM_SPAN`` in steps of
``CLOCK_PPM_STEP``) and the Doppler (the seed's +/- ``DOPPLER_SEARCH_HZ``
in ``DOPPLER_STEP_HZ``) at the seed's A1, then Levenberg-Marquardt over
every path's (a1, f, Re a, Im a) and the shared rate.  The rate is the
transmitter's, so all paths share it.

More paths (Task 5).  After each refinement with K paths, the residual on
the mask is correlated with the template under Doppler hypotheses around
the strongest path's, over its A1 -``SEARCH_EARLY_S`` to
+``SEARCH_LATE_S``; the best cell at least ``MIN_PATH_SEP_S`` from every
path, refined on an 8x grid and a parabola, joins, and K+1 paths are
refined jointly.  It stays when J falls by ``PATH_DJ_MIN`` noise variances
or more, both J on the K+1 mask and the K-path model refined again there;
sigma_eff^2 = J_{K+1} / (n_mask - 2(K+1)).  A backward pass with the same
test then removes any path the later ones made redundant, and the search
resumes if that freed a slot with a net gain (``_SEARCH_ROUNDS`` at most).
Paths come out sorted by delay.  ``ref`` is the earliest confirmed path:
within ``CONFIRM_DB`` of the strongest and off the Doppler grid's edge
(``_confirm``); unconfirmed paths stay in ``paths``, flagged.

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
SEARCH_SPAN_S = 0.050       # sizes the template grid; covers the search below
MAX_PATHS = 4
SEARCH_EARLY_S = 0.020      # further paths searched this far before ...
SEARCH_LATE_S = 0.020       # ... and after the strongest path's A1
DOPPLER_SEARCH_HZ = 1.5     # Doppler hypotheses: strongest's +/- this ...
DOPPLER_STEP_HZ = 0.25      # ... in steps of this
MIN_PATH_SEP_S = 0.25e-3    # no candidate closer than this to a path
PATH_DJ_MIN = 12.0          # stop rule: J drop in noise variances to keep a path
CONFIRM_DB = 30.0           # a path within this of the strongest may be ref
_PAD_SYM = 12               # template grid: silent symbols ahead of A1
_MAX_MOVE_SYM = 2.0         # an A1 that moves further has diverged
_MASK_ROUNDS = 4            # refinements, each on a rebuilt mask
_ZERO_RUN = 4               # this many exact zeros in a row is a gap
_CACHE_MAX = 48             # templates: the 25-rate coarse grid and anchors
_REANCHOR_PPM = 0.5         # a refinement ends with the rate this near its anchor
_SEARCH_ROUNDS = 3          # grow-then-prune passes at most
_TPL_MAX = 16               # per model: remembered templates and phase ramps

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
    confirmed: bool = True  # may serve as ref; see FitResult.ref


@dataclass
class FitResult:
    ok: bool
    reason: str            # ok, no_seed, bad_input, too_few_samples, diverged
    paths: list[PathFit]   # sorted by delay, earliest first
    ref: int               # reference path index: the earliest confirmed path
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
    m1_shift: int | None = 0               # the M1 shift fitted with (refit_paths)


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
    """Spectrum of the known stream rendered at rate ``ppm`` with A1 at P0.

    Rendered over the burst's own span (every later sample is exactly zero)
    and zero-padded to N.  Least-recently-used cache, large enough for the
    coarse rate grid, which every window of a replay shares."""
    key = (fs, N, P0, m1, segments, pulse, float(ppm))
    S = _cache.pop(key, None)
    if S is None:
        sym, _ = known_stream(m1, segments)
        sps = fs / SYMBOL_RATE * (1.0 + abs(ppm) * 1e-6)
        n_r = min(N, P0 + int(np.ceil((len(sym) + _PAD_SYM) * sps)) + 1)
        g = np.zeros(N, dtype=complex)
        g[:n_r] = render(sym, fs, n_r, P0 / fs, pulse, ppm)
        S = np.fft.fft(g)
        while len(_cache) >= _CACHE_MAX:
            _cache.pop(next(iter(_cache)))
    _cache[key] = S
    return S


def _rate_spectrum(fs: float, N: int, P0: int, S: np.ndarray, ppm: float) -> np.ndarray:
    """Spectrum of d g / d ppm at A1 = P0, g's spectrum S at rate ``ppm``.

    g(tau) = e(tau / (1 + eps)) exp(j w tau): d/d eps is
    -tau / (1 + eps) * (g' - j w g); per ppm, times 1e-6.  tau runs from
    P0 on the grid (the template is zero near the grid's ends)."""
    nu = np.fft.fftfreq(N)
    w = 2 * np.pi * SUBCARRIER_HZ / fs
    g = np.fft.ifft(S)
    dg = np.fft.ifft(S * (2j * np.pi * nu))
    tau = np.arange(N) - P0
    return np.fft.fft(-tau / (1 + ppm * 1e-6) * (dg - 1j * w * g) * 1e-6)


class _Model:
    """Signals and Jacobian columns for one window.

    The template depends on the rate to first order about an anchor rate:
    S(ppm) = S(anchor) + (ppm - anchor) dS/dppm.  ``anchor`` re-renders;
    the refinement moves the anchor once per mask round and ends on the
    fitted rate, so the answer and its covariance use the exact template.
    (A render per LM trial cost about 13 ms and dominated the fit.)"""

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
        self._w_ramp = -2j * np.pi * self.nu             # phase ramp, per unit shift
        self._w_deriv = 2j * np.pi * self.nu             # A1 derivative weight
        self._ramps: dict = {}                           # a1 -> ramp (LRU, this model)
        self._tpl: dict = {}                             # (anchor, a1, ppm) -> g, dg, gp
        self.ppm_ref = None
        self.anchor(0.0)

    def anchor(self, ppm: float) -> None:
        ppm = float(ppm)
        if ppm == self.ppm_ref:
            return
        self.ppm_ref = ppm
        self.S = _spectrum(self.fs, self.N, self.P0, self.m1, self.segments,
                           self.pulse, ppm)
        self._SD = None

    @property
    def SD(self) -> np.ndarray:
        if self._SD is None:
            self._SD = _rate_spectrum(self.fs, self.N, self.P0, self.S, self.ppm_ref)
        return self._SD

    def spec(self, ppm: float) -> np.ndarray:
        d = float(ppm) - self.ppm_ref
        return self.S if d == 0 else self.S + d * self.SD

    def _ramp(self, a1: float) -> np.ndarray:
        ramp = self._ramps.pop(a1, None)
        if ramp is None:
            ramp = np.exp(self._w_ramp * (a1 - self.P0))
            ramp.setflags(write=False)
            while len(self._ramps) >= _TPL_MAX:
                self._ramps.pop(next(iter(self._ramps)))
        self._ramps[a1] = ramp
        return ramp

    def g(self, a1: float, ppm: float, deriv: bool):
        """g(n - a1) and, with deriv, its derivative in n (per sample) and
        in ppm.

        Remembers the last ``_TPL_MAX`` (anchor, a1, rate) results of this
        model; the arrays are read-only and go when the model does.  A
        repeated call returns the very arrays the first one computed."""
        key = (self.ppm_ref, float(a1), float(ppm))
        hit = self._tpl.pop(key, None)
        if hit is not None and (hit[1] is not None or not deriv):
            self._tpl[key] = hit
            return hit if deriv else (hit[0], None, None)
        S = self.spec(ppm)
        ramp = self._ramp(float(a1))
        Sr = S * ramp
        g = np.fft.ifft(Sr)[: self.n]
        if deriv:
            dg = np.fft.ifft(Sr * self._w_deriv)[: self.n]
            gp = np.fft.ifft(self.SD * ramp)[: self.n]
        else:
            dg = gp = None
        for v in (g, dg, gp):
            if v is not None:
                v.setflags(write=False)
        out = (g, dg, gp)
        while len(self._tpl) >= _TPL_MAX:
            self._tpl.pop(next(iter(self._tpl)))
        self._tpl[key] = out
        return out

    def rot(self, f: float) -> np.ndarray:
        return np.exp(2j * np.pi * f * (self.idx - self.n_c) / self.fs)

    def rot_m(self, f: float, m: np.ndarray) -> np.ndarray:
        """``rot(f)[m]`` computed on the mask's samples only."""
        return np.exp(2j * np.pi * f * (self.idx[m] - self.n_c) / self.fs)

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
    y = np.zeros(len(m), dtype=complex)
    cols = []
    dppm = np.zeros(len(m), dtype=complex)
    for a1, f, ar, ai in p:
        g, dg, gp = model.g(a1, ppm, deriv)
        r = model.rot_m(f, m)
        g = g[m]
        amp = complex(ar, ai)
        s = amp * g * r
        y += s
        if deriv:
            cols += [-amp * dg[m] * r,
                     s * 2j * np.pi * (model.idx[m] - model.n_c) / model.fs,
                     g * r, 1j * g * r]
            dppm += amp * r * gp[m]
    if not deriv:
        return y, None
    return y, np.column_stack(cols + [dppm])


def _amplitudes(model: _Model, p, ppm, m, which=None) -> np.ndarray:
    """Linear least-squares amplitudes of the paths in ``which`` (all when
    None), every a1, f, rate held and the other paths' signals fixed."""
    K = len(p)
    which = list(range(K)) if which is None else list(which)
    target = model.x[m].copy()
    cols = []
    for k, (a1, f, ar, ai) in enumerate(p):
        s = model.g(a1, ppm, False)[0][m] * model.rot_m(f, m)
        if k in which:
            cols.append(s)
        else:
            target -= complex(ar, ai) * s
    a, *_ = np.linalg.lstsq(np.column_stack(cols), target, rcond=None)
    return a


def _cost(model, theta, K, m) -> float:
    y, _ = _evaluate(model, theta, K, m, False)
    return float(np.sum(np.abs(model.x[m] - y) ** 2))


def _lm(model: _Model, theta, K, m, free=None):
    """Levenberg-Marquardt on fixed mask m over the parameters ``free``
    (indices into theta; all when None).  Returns (theta, J)."""
    free = np.arange(len(theta)) if free is None else np.asarray(free, dtype=int)
    J0 = _cost(model, theta, K, m)
    if len(free) == 0:
        return theta, J0
    lam = 1e-3
    for _ in range(LM_MAX_IT):
        y, Jc = _evaluate(model, theta, K, m, True)
        Jc = Jc[:, free]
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
                trial = theta.copy()
                trial[free] += step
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


def _refine(model: _Model, theta, K, m, a1_start, new_only: bool):
    """Mask rounds: amplitudes by least squares, then LM, then a rebuilt
    mask.  ``new_only`` moves the last path's four parameters alone.
    Returns (theta, J, m, reason)."""
    sps = model.fs / SYMBOL_RATE
    theta = np.array(theta, dtype=float)
    a1_start = np.asarray(a1_start, dtype=float)
    which = [K - 1] if new_only else None
    free = np.arange(4 * (K - 1), 4 * K) if new_only else None
    J = float("nan")
    for _ in range(_MASK_ROUNDS):
        model.anchor(theta[4 * K])
        p, ppm = _unpack(theta, K)
        a = _amplitudes(model, p, ppm, m, which)
        for k, ak in zip(range(K) if which is None else which, a):
            theta[4 * k + 2], theta[4 * k + 3] = ak.real, ak.imag
        theta, J = _lm(model, theta, K, m, free)
        p, ppm = _unpack(theta, K)
        if (not np.isfinite(J) or np.any(np.abs(p[:, 0] - a1_start) > _MAX_MOVE_SYM * sps)
                or abs(ppm) > CLOCK_PPM_SPAN + CLOCK_PPM_STEP):
            return theta, J, m, "diverged"
        m_new = model.mask(p[:, 0], ppm)
        if len(m_new) < MIN_MASK_SAMPLES:
            return theta, J, m_new, "too_few_samples"
        if np.array_equal(m_new, m) and abs(ppm - model.ppm_ref) < _REANCHOR_PPM:
            break
        m = m_new
    model.anchor(theta[4 * K])
    return theta, _cost(model, theta, K, m), m, "ok"


def _search(model: _Model, theta, K, m):
    """The strongest further path in the residual: (a1, doppler) or None.

    Correlates the residual on the current mask m with the template at the
    fitted rate, under each Doppler hypothesis, scored as the drop in J a
    lone template would buy there (|c|^2 over the template's energy on m).
    Off the mask the residual still holds the burst's unknown data at full
    strength, and the fit never sees those samples: correlating them finds
    data sidelobes at any lag."""
    model.anchor(theta[4 * K])
    p, ppm = _unpack(theta, K)
    fs, n, N, P0 = model.fs, model.n, model.N, model.P0
    y = np.zeros(n, dtype=complex)
    for a1, f, ar, ai in p:
        y += complex(ar, ai) * model.g(a1, ppm, False)[0] * model.rot(f)
    live = np.zeros(n, dtype=bool)
    live[m] = True
    e = np.where(live, model.x - y, 0.0)
    S = model.spec(ppm)
    G2 = np.fft.fft(np.abs(np.fft.ifft(S)) ** 2)
    EW = np.fft.fft(live.astype(float), N) * np.conj(G2)    # energy vs lag
    energy = np.fft.ifft(EW).real

    s = int(np.argmax(np.abs(p[:, 2] + 1j * p[:, 3])))
    a1s, fstrong = p[s, 0], p[s, 1]
    lo = max(int(np.ceil(a1s - SEARCH_EARLY_S * fs)), 0)
    hi = min(int(np.floor(a1s + SEARCH_LATE_S * fs)), n - 1)
    if hi < lo:
        return None
    lags = np.arange(lo, hi + 1, dtype=float)
    sep = MIN_PATH_SEP_S * fs
    near = np.any(np.abs(lags[:, None] - p[None, :, 0]) < sep, axis=1)
    d = (lags.astype(int) - P0) % N
    eng = energy[d]
    ok = (~near) & (eng > 1e-9 * max(float(eng.max()), 1e-300))
    if not ok.any():
        return None
    best = None
    nd = int(round(DOPPLER_SEARCH_HZ / DOPPLER_STEP_HZ))
    for f in fstrong + DOPPLER_STEP_HZ * np.arange(-nd, nd + 1):
        C = np.fft.fft(e * np.conj(model.rot(f)), N) * np.conj(S)
        c = np.fft.ifft(C)[d]
        score = np.where(ok, np.abs(c) ** 2 / np.where(ok, eng, 1.0), -np.inf)
        j = int(np.argmax(score))
        if best is None or score[j] > best[0]:
            best = (score[j], float(f), lags[j], C)
    _, f, lag0, C = best

    # Upsample by 8 around the peak, then a parabola through the top three.
    fine = lag0 + np.arange(-8, 9) / 8.0
    ph = np.exp(2j * np.pi * np.outer(fine - P0, model.nu))
    c_f = ph @ C / N
    e_f = (ph @ EW).real / N
    sc = np.abs(c_f) ** 2 / np.maximum(e_f, 1e-300)
    j = int(np.argmax(sc))
    a1 = fine[j]
    if 0 < j < len(fine) - 1:
        den = sc[j - 1] - 2 * sc[j] + sc[j + 1]
        if den < 0:
            a1 += 0.5 * (sc[j - 1] - sc[j + 1]) / den / 8.0
    if np.any(np.abs(a1 - p[:, 0]) < sep) or not (0 <= a1 <= n - 1):
        return None
    return float(a1), f


def _finish(model: _Model, theta, K, m, J, *, t0_utc, nominal_utc, noise,
            t_cpu) -> FitResult:
    """FitResult from a refined theta, covariance from the stacked real
    Jacobian of every parameter."""
    fs, pulse, segments = model.fs, model.pulse, model.segments
    sps = fs / SYMBOL_RATE
    model.anchor(theta[4 * K])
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
        g = model.g(a1, ppm, False)[0]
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
    _confirm(paths, strongest)
    ref = next(k for k, q in enumerate(paths) if q.confirmed)
    return FitResult(
        ok=True, reason="ok", paths=paths, ref=ref, strongest=strongest,
        noise_sigma=noise,
        resid_ratio=float(J / (len(m) * noise ** 2)) if noise > 0 else float("nan"),
        n_mask=int(len(m)), pulse=pulse, segments=segments,
        cpu_s=time.process_time() - t_cpu,
        clock_ppm=float(ppm),
        clock_sigma_ppm=float(np.sqrt(max(cov[4 * K, 4 * K], 0.0))),
        mask=m, m1_shift=model.m1,
    )


def _confirm(paths: list[PathFit], strongest: int) -> None:
    """Mark which paths may serve as ``ref`` (spec decision 1: the row's
    delay names the earliest significant path).

    A path is confirmed when its amplitude lies within ``CONFIRM_DB`` of the
    strongest path's and its Doppler sits more than one ``DOPPLER_STEP_HZ``
    inside the search grid around the strongest path's.  The stop rule
    alone admits about 1 % of noise-only paths, some 60 dB down at the
    grid's edge (seed 601 at -250 ppm, 40 dB: 0.73 ms early); as the
    earliest path one would move the answer.  Unconfirmed paths stay in
    ``paths``, flagged.  The strongest is always confirmed."""
    a_s = abs(paths[strongest].amp)
    f_s = paths[strongest].doppler_hz
    edge = DOPPLER_SEARCH_HZ - DOPPLER_STEP_HZ
    for k, q in enumerate(paths):
        level_ok = a_s > 0 and abs(q.amp) >= a_s * 10 ** (-CONFIRM_DB / 20)
        q.confirmed = k == strongest or (level_ok and abs(q.doppler_hz - f_s) < edge)


def _clean(x) -> np.ndarray | None:
    x = np.asarray(x)
    if x.ndim != 1 or len(x) == 0 or not np.all(np.isfinite(x)):
        return None
    return x.astype(complex)


def _gain(JK, J1, n_mask, K1) -> float:
    """Stop-rule statistic: the J drop in noise variances, sigma_eff^2 =
    J1 / (n_mask - 2 K1) from the larger model's K1 paths."""
    sig2 = J1 / max(n_mask - 2 * K1, 1)
    return (JK - J1) / sig2 if sig2 > 0 else float("inf")


def _grow(model: _Model, theta, J, m, K, max_paths, joint_refit):
    """Add searched paths while each one passes the stop rule.

    J_K is the K-path model refined again on the K+1 paths' mask, so both
    sides of the test are least squares on the same samples (a nested-model
    test; the prune below uses the same one)."""
    while K < max_paths:
        cand = _search(model, theta, K, m)
        if cand is None:
            break
        p, ppm = _unpack(theta, K)
        th1 = np.concatenate([theta[:4 * K], [cand[0], cand[1], 0.0, 0.0], [ppm]])
        starts = np.concatenate([p[:, 0], [cand[0]]])
        m1 = model.mask(starts, ppm)
        if len(m1) < MIN_MASK_SAMPLES:
            break
        th1, J1, m1, reason = _refine(model, th1, K + 1, m1, starts, not joint_refit)
        if reason != "ok":
            break
        model.anchor(theta[4 * K])
        _, JK = _lm(model, theta.copy(), K, m1, None if joint_refit else [])
        if _gain(JK, J1, len(m1), K + 1) < PATH_DJ_MIN:
            break
        theta, J, m, K = th1, J1, m1, K + 1
    return theta, J, m, K


def _drop(theta, K, k):
    keep = [i for i in range(K) if i != k]
    return np.concatenate([theta[4 * i:4 * i + 4] for i in keep] + [theta[4 * K:]])


def _prune(model: _Model, theta, J, m, K):
    """Backward pass of the stop rule: remove the path whose removal costs
    least while that cost, on the K-path mask with the others refined
    there, stays under PATH_DJ_MIN noise variances; refine the rest.

    A path accepted early, against a fit that later paths corrected (the
    one-path fit of a strong echo pair pulls the rate hundreds of ppm),
    can explain nothing once those paths are in."""
    pruned = False
    while K > 1:
        model.anchor(theta[4 * K])
        gains = []
        for k in range(K):
            th = _drop(theta, K, k)
            p, ppm = _unpack(th, K - 1)
            a = _amplitudes(model, p, ppm, m)
            th[2:4 * (K - 1):4], th[3:4 * (K - 1):4] = a.real, a.imag
            th, Jk = _lm(model, th, K - 1, m)
            gains.append((_gain(Jk, J, len(m), K), th))
        k = int(np.argmin([gn for gn, _ in gains]))
        if gains[k][0] >= PATH_DJ_MIN:
            break
        th = gains[k][1]
        a1s = th[0:4 * (K - 1):4].copy()
        m1 = model.mask(a1s, th[-1])
        if len(m1) < MIN_MASK_SAMPLES:
            break
        th, J1, m1, reason = _refine(model, th, K - 1, m1, a1s, False)
        if reason != "ok":
            break
        theta, J, m, K, pruned = th, J1, m1, K - 1, True
    return theta, J, m, K, pruned


def fit_paths(x: np.ndarray, fs: float, t0_utc: float, nominal_utc: float,
              seed: _an.Arrival, *, pulse: Pulse = Pulse(),
              segments: str = "all", max_paths: int = MAX_PATHS,
              joint_refit: bool = True) -> FitResult:
    """Fit the seed's path, then search the residual for up to
    ``max_paths`` paths in all (see the module docstring).

    ``joint_refit`` false moves only a new path's four parameters when it
    joins; the paths already found and the rate hold still, and no prune
    runs (a mutation the tests use).  Never raises on bad data; ``ok`` false with a reason
    instead.
    """
    t_cpu = time.process_time()
    if not seed.found or "ambiguous_far" in seed.flags.split(","):
        return _fail("no_seed", pulse, segments, t_cpu)
    x = _clean(x)
    if x is None or not np.isfinite(seed.arrival_offset_s):
        return _fail("bad_input", pulse, segments, t_cpu)
    noise = _an._noise_sigma(x, fs)
    model = _Model(x, fs, seed.m1_shift, segments, pulse)

    a1_0 = (seed.arrival_offset_s + PREKEY_LEN / SYMBOL_RATE) * fs
    f0 = float(seed.doppler_hz) if np.isfinite(seed.doppler_hz) else 0.0
    K = 1

    # Coarse rate and Doppler: each grid rate and each Doppler hypothesis
    # (the seed's +/- DOPPLER_SEARCH_HZ) at the seed's A1, amplitude by least
    # squares on that rate's own mask; least residual per sample wins.  The
    # seed's Doppler comes from the pre-key, where two paths' tones blend
    # into one peak: half a hertz off is a full turn over the burst.
    nd = int(round(DOPPLER_SEARCH_HZ / DOPPLER_STEP_HZ))
    dops = f0 + DOPPLER_STEP_HZ * np.arange(-nd, nd + 1)
    rots = [model.rot(f) for f in dops]
    best = None
    for ppm in np.arange(-CLOCK_PPM_SPAN, CLOCK_PPM_SPAN + 1e-9, CLOCK_PPM_STEP):
        m = model.mask([a1_0], ppm)
        if len(m) < MIN_MASK_SAMPLES:
            continue
        model.anchor(ppm)
        g = model.g(a1_0, ppm, False)[0][m]
        xm = x[m]
        e_x = float(np.vdot(xm, xm).real)
        for f, rot in zip(dops, rots):
            B = g * rot[m]
            e_b = float(np.vdot(B, B).real)
            if e_b <= 0:
                continue
            c = np.vdot(B, xm)
            cost = (e_x - abs(c) ** 2 / e_b) / len(m)
            if best is None or cost < best[0]:
                a = c / e_b
                best = (cost, np.array([a1_0, f, a.real, a.imag, ppm]))
    if best is None:
        return _fail("too_few_samples", pulse, segments, t_cpu, noise,
                     len(model.mask([a1_0], 0.0)))
    theta = best[1]

    theta, J, m, reason = _refine(model, theta, K, model.mask([a1_0], theta[4]),
                                  [a1_0], False)
    if reason != "ok":
        return _fail(reason, pulse, segments, t_cpu, noise, len(m))

    # Further paths: search the residual, refine K+1, keep on the stop rule;
    # then prune any path the others have made redundant, and search again
    # while a slot is free (bounded).
    for _ in range(_SEARCH_ROUNDS):
        K_was = K
        theta, J, m, K = _grow(model, theta, J, m, K, max_paths, joint_refit)
        if not joint_refit:
            break                    # the prune refines the survivors jointly
        theta, J, m, K, pruned = _prune(model, theta, J, m, K)
        if not pruned or K >= max_paths or K <= K_was:
            break

    return _finish(model, theta, K, m, J, t0_utc=t0_utc,
                   nominal_utc=nominal_utc, noise=noise, t_cpu=t_cpu)


def refit_paths(x: np.ndarray, fs: float, t0_utc: float, nominal_utc: float,
                start: FitResult, *, segments: str) -> FitResult:
    """Refine ``start``'s paths on another segment set: the same path
    count, pulse, M1 shift and starting values, no search."""
    t_cpu = time.process_time()
    if not start.ok or not start.paths:
        return _fail("no_seed", start.pulse, segments, t_cpu)
    x = _clean(x)
    if x is None:
        return _fail("bad_input", start.pulse, segments, t_cpu)
    noise = _an._noise_sigma(x, fs)
    model = _Model(x, fs, start.m1_shift, segments, start.pulse)
    K = len(start.paths)
    theta = np.array([v for q in start.paths
                      for v in (q.a1_s * fs, q.doppler_hz, q.amp.real, q.amp.imag)]
                     + [start.clock_ppm], dtype=float)
    if not np.all(np.isfinite(theta)):
        return _fail("bad_input", start.pulse, segments, t_cpu, noise)
    a1s = theta[0:4 * K:4].copy()
    m = model.mask(a1s, theta[4 * K])
    if len(m) < MIN_MASK_SAMPLES:
        return _fail("too_few_samples", start.pulse, segments, t_cpu, noise, len(m))
    theta, J, m, reason = _refine(model, theta, K, m, a1s, False)
    if reason != "ok":
        return _fail(reason, start.pulse, segments, t_cpu, noise, len(m))
    return _finish(model, theta, K, m, J, t0_utc=t0_utc,
                   nominal_utc=nominal_utc, noise=noise, t_cpu=t_cpu)
