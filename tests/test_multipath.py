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


# ---- Task 5: more paths, the joint refit and the stop rule ----

from hfdl_recorder.timing import waveform as w


def _multi(d, paths, snr_db, seed, pulse=ks.Pulse(), clock_ppm=0.0):
    return ks.synth_burst(FS, d, paths, snr_db=snr_db, pulse=pulse,
                          rng=np.random.default_rng(seed), clock_ppm=clock_ppm)


def _errors(r, want):
    """Delay error of each fitted path against the sorted true delays."""
    assert r.ok, r.reason
    assert len(r.paths) == len(want), [p.delay_s for p in r.paths]
    return [abs(p.delay_s - d) for p, d in zip(r.paths, sorted(want))]


def test_constants():
    assert mp.MAX_PATHS == 4
    assert (mp.SEARCH_EARLY_S, mp.SEARCH_LATE_S) == (0.020, 0.020)
    assert (mp.DOPPLER_SEARCH_HZ, mp.DOPPLER_STEP_HZ) == (1.5, 0.25)
    assert mp.MIN_PATH_SEP_S == 0.25e-3
    assert mp.PATH_DJ_MIN == 12.0


@pytest.mark.parametrize("extra", [0.0005, 0.0025])
def test_two_paths_resolved(extra):
    d = 0.0101
    for i in range(5):
        x = _multi(d, [(0.0, 1.0, 0.0), (extra, 0.5, 0.5)], 20, 300 + i)
        r = _fit(x)
        assert r.ok, r.reason
        assert len(r.paths) == 2, (i, [p.delay_s for p in r.paths])
        assert max(_errors(r, [d, d + extra])) < 20e-6, (i, _errors(r, [d, d + extra]))


def test_earliest_path_is_reference():
    d = 0.0101
    x = _multi(d, [(0.0, 0.4, 0.0), (0.003, 1.0, 0.0)], 20, 31)
    r = _fit(x)
    assert max(_errors(r, [d, d + 0.003])) < 20e-6
    assert r.ref == 0 and r.strongest == 1
    assert abs(r.paths[r.ref].delay_s - d) < 20e-6


def test_far_late_path_found():
    d = 0.0101
    x = _multi(d, [(0.0, 1.0, 0.0), (0.014, 0.3, 0.0)], 20, 37)
    r = _fit(x)
    assert max(_errors(r, [d, d + 0.014])) < 20e-6


def test_v2_ambiguous_near_window_fitted():
    # The window of test_analyzer's test_equal_echo_within_50ms_is_ambiguous.
    # synth_squitter fills the probe slots with random data, so only the
    # preamble is known there.
    d = 0.0101
    x = w.synth_squitter(FS, d, snr_db=20, paths=[(0.0, 1.0), (0.0025, 0.9)],
                         rng=np.random.default_rng(5))
    r = _fit(x, segments="preamble")
    assert r.ok, r.reason
    assert max(_errors(r, [d, d + 0.0025])) < 20e-6


@pytest.mark.parametrize("snr", [0, 20, 40])
def test_no_false_path(snr):
    # Review Focus 3.
    extra = 0
    for i in range(20):
        d = 0.004 + 0.0007 * i
        r = _fit(_burst(d, snr, 500 + 20 * snr + i))
        extra += len(r.paths) > 1
        assert abs(_ref(r).delay_s - d) < 20e-6, (i, r.ref, len(r.paths))
    assert extra <= 1, extra


def test_rate_offset_no_false_path():
    # Controller ruling 2: with the rate free, a -250 ppm burst fitted with
    # its own pulse stays one path, to the stop rule's false-alarm rate
    # (the bar of test_no_false_path: at most 1 of 20).
    d = 0.0101
    for pulse in (ks.Pulse("rc", 0.35), ks.Pulse("rrc", 0.35)):
        extra = 0
        for i in range(20):
            x = _multi(d, [(0.0, 1.0, 0.0)], 40, 600 + i, pulse=pulse,
                       clock_ppm=-250.0)
            r = _fit(x, pulse=pulse)
            assert r.ok, r.reason
            extra += len(r.paths) > 1
            assert abs(r.paths[r.ref].delay_s - d) < 5e-6, (pulse, i, r.ref)
            assert abs(r.clock_ppm + 250.0) < 5.0
        assert extra <= 1, (pulse, extra)


def test_false_path_is_not_ref():
    # Review fix round 1: seed 601 (rc, -250 ppm, 40 dB) grows a noise path
    # 0.73 ms early, 64 dB down, at the Doppler grid's edge.  It stays in
    # paths, unconfirmed; ref stays on the true path.
    d = 0.0101
    x = _multi(d, [(0.0, 1.0, 0.0)], 40, 601, clock_ppm=-250.0)
    r = _fit(x)
    assert r.ok, r.reason
    assert len(r.paths) == 2, [p.delay_s for p in r.paths]
    assert r.ref == 1 == r.strongest
    assert abs(r.paths[r.ref].delay_s - d) < 5e-6
    assert r.paths[r.ref].confirmed and not r.paths[0].confirmed


def test_weak_earlier_path_is_ref():
    # A genuine path 20 dB down and 3 ms early is confirmed and is ref.
    d = 0.0101
    x = _multi(d, [(0.0, 0.1, 0.0), (0.003, 1.0, 0.0)], 30, 43)
    r = _fit(x)
    assert max(_errors(r, [d, d + 0.003])) < 20e-6
    assert r.ref == 0 and r.strongest == 1
    assert all(p.confirmed for p in r.paths)
    assert abs(r.paths[r.ref].delay_s - d) < 20e-6


def test_refit_paths_same_count():
    d = 0.0101
    x = _multi(d, [(0.0, 1.0, 0.0), (0.0025, 0.5, 0.5)], 20, 41)
    full = _fit(x)
    assert len(full.paths) == 2
    pre = mp.refit_paths(x, FS, T0, NOMINAL, full, segments="preamble")
    assert pre.ok, pre.reason
    assert pre.segments == "preamble"
    assert len(pre.paths) == 2
    for a, b in zip(pre.paths, full.paths):
        assert abs(a.delay_s - b.delay_s) < 50e-6


def _nearest(r, want):
    """For each true delay, the error of the nearest fitted path."""
    if not r.ok or not r.paths:
        return [float("inf")] * len(want)
    return [min(abs(p.delay_s - d) for p in r.paths) for d in want]


def test_mutation_no_joint_refit_fails_overlap():
    d, extra = 0.0101, 0.0005
    bad = good = 0
    for i in range(5):
        x = _multi(d, [(0.0, 1.0, 0.0), (extra, 0.7, 0.0)], 30, 700 + i)
        s = _seed(x)
        assert s.found, s.reason
        joint = mp.fit_paths(x, FS, T0, NOMINAL, s)
        good += max(_nearest(joint, [d, d + extra])) < 20e-6
        lone = mp.fit_paths(x, FS, T0, NOMINAL, s, joint_refit=False)
        bad += max(_nearest(lone, [d, d + extra])) > 20e-6
    assert good == 5, good
    assert bad >= 3, bad


def test_mutation_wrong_pulse_fails():
    d = 0.0101
    made = ks.Pulse("rrc", 0.35)
    broken = 0
    for i in range(5):
        x = _multi(d, [(0.0, 1.0, 0.0)], 40, 800 + i, pulse=made)
        right = _fit(x, pulse=made)
        assert right.ok and len(right.paths) == 1, (i, len(right.paths))
        assert abs(right.paths[0].delay_s - d) < 5e-6
        wrong = _fit(x, pulse=ks.Pulse("rc", 0.35))
        broken += (not wrong.ok or len(wrong.paths) > 1
                   or abs(wrong.paths[wrong.ref].delay_s - d) > 5e-6)
    assert broken >= 3, broken


# ---- Task 10c: fit speedups must not change one bit ----------------------

class _OldModel(mp._Model):
    """The model as it was before the template cache and masked rotation."""

    def g(self, a1, ppm, deriv):
        S = self.spec(ppm)
        ramp = np.exp(-2j * np.pi * self.nu * (a1 - self.P0))
        g = np.fft.ifft(S * ramp)[: self.n]
        if not deriv:
            return g, None, None
        dg = np.fft.ifft(S * ramp * (2j * np.pi * self.nu))[: self.n]
        gp = np.fft.ifft(self.SD * ramp)[: self.n]
        return g, dg, gp

    def rot_m(self, f, m):
        return self.rot(f)[m]


def _same(a, b):
    assert a.ok == b.ok and a.reason == b.reason
    assert len(a.paths) == len(b.paths)
    assert (a.ref, a.strongest, a.n_mask, a.segments) == (b.ref, b.strongest, b.n_mask, b.segments)
    for f in ("noise_sigma", "resid_ratio", "clock_ppm", "clock_sigma_ppm"):
        assert getattr(a, f).hex() == getattr(b, f).hex(), f
    for p, q in zip(a.paths, b.paths):
        for f in ("a1_s", "delay_s", "arrival_offset_s", "doppler_hz", "snr_db", "sigma_s"):
            assert getattr(p, f).hex() == getattr(q, f).hex(), f
        assert (p.amp.real.hex(), p.amp.imag.hex()) == (q.amp.real.hex(), q.amp.imag.hex())
        assert p.confirmed == q.confirmed
    assert np.array_equal(a.mask, b.mask)


@pytest.mark.parametrize("paths,snr,seed,ppm", [
    ([(0.0, 1.0, 0.0), (0.8e-3, 0.5, 0.5)], 30, 11, 0.0),
    ([(0.0, 1.0, 0.0), (0.8e-3, 0.5, 0.5)], 15, 12, 200.0),
    ([(0.0, 1.0, 0.2), (0.6e-3, 0.6, -0.4), (2.5e-3, 0.4, 0.7)], 25, 13, 0.0),
    ([(0.0, 1.0, 0.0), (1.2e-3, 0.7, 0.3)], 8, 14, -150.0),
])
def test_fit_speedups_bit_identical(monkeypatch, paths, snr, seed, ppm):
    x = _multi(0.0, paths, snr, seed, clock_ppm=ppm)
    s = _seed(x)
    assert s.found, s.reason
    new = mp.fit_paths(x, FS, T0, NOMINAL, s)
    monkeypatch.setattr(mp, "_Model", _OldModel)
    old = mp.fit_paths(x, FS, T0, NOMINAL, s)
    assert new.ok
    _same(new, old)
    assert len(new.paths) >= 2 or snr < 10


def _model_pair():
    x = _multi(0.0, [(0.0, 1.0, 0.0)], 30, 21)
    s = _seed(x)
    assert s.found, s.reason
    args = (x, FS, s.m1_shift, "all", ks.Pulse())
    return mp._Model(*args), _OldModel(*args)


def _bits(t):
    return [None if v is None else v.tobytes() for v in t]


def test_template_memo_keys_and_eviction():
    new, old = _model_pair()
    a1 = float(new.P0) + 3.25
    # the rate is part of the key: same anchor and A1, two rates
    r1 = new.g(a1, 10.0, True)
    r2 = new.g(a1, 80.0, True)
    assert _bits(r1) == _bits(old.g(a1, 10.0, True))
    assert _bits(r2) == _bits(old.g(a1, 80.0, True))
    assert r1[0].tobytes() != r2[0].tobytes()
    assert r1[1].tobytes() != r2[1].tobytes()   # gp alone does not depend on the rate
    # a repeat returns what the first call computed
    assert _bits(new.g(a1, 10.0, True)) == _bits(old.g(a1, 10.0, True))
    # a plain call, then a deriv call, returns a real dg and gp
    a2 = a1 + 0.5
    g0, d0, p0 = new.g(a2, 10.0, False)
    assert d0 is None and p0 is None
    g1, d1, p1 = new.g(a2, 10.0, True)
    assert d1 is not None and p1 is not None
    assert _bits((g1, d1, p1)) == _bits(old.g(a2, 10.0, True))
    assert g0.tobytes() == g1.tobytes()
    # a different anchor gives different arrays, equal to the old model's
    before = new.g(a1, 10.0, True)
    new.anchor(40.0)
    old.anchor(40.0)
    after = new.g(a1, 10.0, True)
    assert _bits(after) == _bits(old.g(a1, 10.0, True))
    assert after[0].tobytes() != before[0].tobytes()
    new.anchor(0.0)
    old.anchor(0.0)
    assert _bits(new.g(a1, 10.0, True)) == _bits(before)
    # the arrays are read-only
    for v in after + r1:
        assert not v.flags.writeable
    # eviction: overflow the memo, then recheck an early key
    first = new.g(a1, 10.0, True)
    for i in range(mp._TPL_MAX + 4):
        new.g(a1 + 0.01 * (i + 1), 10.0, True)
    assert len(new._tpl) <= mp._TPL_MAX and len(new._ramps) <= mp._TPL_MAX
    again = new.g(a1, 10.0, True)
    assert _bits(again) == _bits(first) == _bits(old.g(a1, 10.0, True))
