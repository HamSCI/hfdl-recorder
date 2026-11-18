import numpy as np
import pytest

from hfdl_recorder.timing import analyzer as an
from hfdl_recorder.timing import known_symbols as ks
from hfdl_recorder.timing import multipath as mp

FS = 6000.0
NOMINAL = 1_793_000_000.0           # as test_analyzer.py
T0 = NOMINAL - 0.03


def _frac_delay(x, frac):
    """Delay x by frac samples (band-limited), padding so nothing wraps."""
    n = len(x)
    pad = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.fftfreq(pad)
    y = np.fft.ifft(np.fft.fft(x, pad) * np.exp(-2j * np.pi * f * frac))
    return y[:n]


def _burst(delay, snr_db, seed, doppler=0.0, clock_ppm=0.0):
    return ks.synth_burst(FS, delay, [(0.0, 1.0, doppler)], snr_db=snr_db,
                          rng=np.random.default_rng(seed), clock_ppm=clock_ppm)


def _seed(x):
    return an.time_squitter(x, FS, T0, NOMINAL, refuse_ambiguous=False)


def _fit(x, **kw):
    s = _seed(x)
    assert s.found, s.reason
    return mp.fit_paths(x, FS, T0, NOMINAL, s, **kw)


def _ref(r):
    assert r.ok, r.reason
    return r.paths[r.ref]


@pytest.mark.parametrize("d", [0.0050, 0.01234, 0.0201])
def test_single_path_delay(d):
    r = _fit(_burst(d, 20, 3))
    assert abs(_ref(r).delay_s - d) < 5e-6


def test_shift_moves_answer_exactly():
    x = _burst(0.0123, 20, 7)
    base = _ref(_fit(x))
    moved = _ref(_fit(_frac_delay(np.concatenate([np.zeros(37, complex), x]), 0.4)))
    assert abs((moved.delay_s - base.delay_s) - 37.4 / FS) < 1e-6


def test_precision_no_worse_than_v2():
    fit_err, v2_err = [], []
    for i in range(10):
        d = 0.004 + 0.0017 * i
        x = _burst(d, 10, 100 + i)
        s = _seed(x)
        assert s.found, s.reason
        v2_err.append(s.delay_s - d)
        fit_err.append(_ref(mp.fit_paths(x, FS, T0, NOMINAL, s)).delay_s - d)
    rms = lambda e: float(np.sqrt(np.mean(np.square(e))))
    assert rms(fit_err) <= 1.2 * rms(v2_err), (rms(fit_err), rms(v2_err))


def test_sigma_honest_single_path():
    z = []
    for i in range(40):
        d = 0.003 + 0.00041 * i
        p = _ref(_fit(_burst(d, 10, 200 + i)))
        z.append((p.delay_s - d) / p.sigma_s)
    q = float(np.sqrt(np.mean(np.square(z))))
    assert 0.7 <= q <= 1.5, q


def test_doppler_measured():
    p = _ref(_fit(_burst(0.01234, 20, 11, doppler=3.3)))
    assert abs(p.doppler_hz - 3.3) < 0.05


def test_snr_reported():
    p = _ref(_fit(_burst(0.0101, 20, 13)))
    assert abs(p.snr_db - 20.0) < 1.0, p.snr_db


def test_late_burst_clips_mask():
    late = _fit(_burst(0.150, 20, 17))
    assert abs(_ref(late).delay_s - 0.150) < 10e-6
    early = _fit(_burst(0.010, 20, 17))
    assert early.ok
    assert late.n_mask < early.n_mask


def test_zero_gap_left_out():
    x = _burst(0.0101, 20, 19)
    a1 = 0.03 + 0.0101 + 448 / 1800
    lo = int(round((a1 + (531 + 30 * 45) / 1800) * FS))
    x[lo:lo + 600] = 0.0
    r = _fit(x)
    assert abs(_ref(r).delay_s - 0.0101) < 10e-6
    assert not np.any((r.mask >= lo) & (r.mask < lo + 600))
    assert len(r.mask) == r.n_mask


def test_no_seed():
    x = _burst(0.0101, 20, 21)
    s = _seed(x)
    bad = an._not_found("no_peak")
    r = mp.fit_paths(x, FS, T0, NOMINAL, bad)
    assert not r.ok and r.reason == "no_seed"
    far = an.Arrival(**{**s.__dict__, "flags": "ambiguous_far"})
    r = mp.fit_paths(x, FS, T0, NOMINAL, far)
    assert not r.ok and r.reason == "no_seed"
    y = x.copy()
    y[5] = np.nan
    r = mp.fit_paths(y, FS, T0, NOMINAL, s)
    assert not r.ok and r.reason == "bad_input"


# Michael 2026-11-18: the fit carries a symbol-clock rate.
# -263 sits off the 50 ppm coarse grid, so only the refinement reaches it.
@pytest.mark.parametrize("ppm", [-250.0, 150.0, 0.0, -263.0])
def test_clock_rate_fitted(ppm):
    d = 0.01234
    r = _fit(_burst(d, 20, 23, clock_ppm=ppm))
    assert abs(r.clock_ppm - ppm) < 5.0, (r.clock_ppm, r.clock_sigma_ppm)
    assert abs(_ref(r).delay_s - d) < 5e-6
    assert 0 < r.clock_sigma_ppm < 5.0


def test_render_clock_scales_from_a1():
    # Symbol k's centre moves to a1 + (k + 0.5) * (1 + ppm * 1e-6) / 1800.
    a1, k, ppm = 0.01, 300, 1000.0
    sym = np.zeros(400, complex)
    sym[k] = 1.0
    up = 50 * FS                       # fine grid: 0.02 sample
    n = int(0.2 * up)
    for c in (0.0, ppm):
        m = np.abs(ks.render(sym, up, n, a1, ks.Pulse(), c))
        want = a1 + (k + 0.5) * (1 + c * 1e-6) / 1800
        assert abs(np.argmax(m) / up - want) * FS < 0.03
