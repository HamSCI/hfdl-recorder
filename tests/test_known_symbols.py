import json
from pathlib import Path

import numpy as np
import pytest

from hfdl_recorder.timing import analyzer as an
from hfdl_recorder.timing import known_symbols as ks
from hfdl_recorder.timing import multipath as mp
from hfdl_recorder.timing import waveform as w

FIXTURES = Path(__file__).parent / "fixtures" / "squitters"
FS = 6000.0


def test_layout():
    s, known = ks.known_stream(0, "all")
    assert len(s) == len(known) == 531 + 72 * 45
    runs = ks.known_runs(known)
    probes = [(531 + 45 * b + 30, 531 + 45 * b + 45) for b in range(72)]
    assert runs == [(0, 531)] + probes
    s, known = ks.known_stream(0, "preamble")
    assert ks.known_runs(known) == [(0, 531)]
    s, known = ks.known_stream(0, "probes")
    assert ks.known_runs(known) == probes
    s, known = ks.known_stream(None, "all")
    assert ks.known_runs(known)[:3] == [(0, 254), (396, 531), probes[0]]
    assert not np.any(s[~known])


def test_render_matches_waveform():
    rng = np.random.default_rng(3)
    sym = rng.choice([-1.0, 1.0], size=300)
    a1_s = 0.0371
    n = int(0.25 * FS)
    got = ks.render(sym, FS, n, a1_s, ks.Pulse("rc", 0.35))
    ref = w._render(sym, FS, n, a1_s, 0.35)
    assert np.max(np.abs(got - ref)) < 1e-12
    mod = w.modulate(sym, FS)
    shift = 0.0                      # a1_s = 0 reproduces modulate
    got0 = ks.render(sym, FS, len(mod), shift, ks.Pulse("rc", 0.35))
    assert np.max(np.abs(got0 - mod)) < 1e-12


@pytest.mark.parametrize("r", [0.2, 0.35, 0.5])
def test_rc_pulse_is_nyquist(r):
    k = np.arange(-8, 9)
    p = ks.pulse_shape(k.astype(float), ks.Pulse("rc", r))
    assert p[k == 0][0] == pytest.approx(1.0, abs=1e-12)
    assert np.max(np.abs(p[k != 0])) < 1e-12


@pytest.mark.parametrize("r", [0.2, 0.35, 0.5])
def test_rrc_squared_is_rc(r):
    sps = 32
    x = np.arange(-64 * sps, 64 * sps + 1) / sps
    rrc = ks.pulse_shape(x, ks.Pulse("rrc", r))
    conv = np.convolve(rrc, rrc) / sps
    xc = (np.arange(len(conv)) - (len(conv) - 1) / 2) / sps
    rc = ks.pulse_shape(xc, ks.Pulse("rc", r))
    assert np.max(np.abs(conv - rc)) < 1e-3 * rc.max()


def test_synth_path_lands_where_asked():
    rng = np.random.default_rng(1)
    delay = 0.0123457
    x = ks.synth_burst(FS, delay, [(0.0, 1.0, 0.0)], snr_db=200, rng=rng,
                       prekey_len=0)
    sym, known = ks.known_stream(0, "preamble")
    n = len(x)
    # correlate on a fine lag grid through direct evaluation of the render
    a1_true = 0.03 + delay + 448 / 1800
    best, best_v = None, -1.0
    for a1 in np.arange(a1_true - 0.5 / FS, a1_true + 0.5 / FS, 0.02 / FS):
        r = ks.render(sym, FS, n, a1, ks.Pulse())
        v = abs(np.vdot(r, x))
        if v > best_v:
            best, best_v = a1, v
    assert abs(best - a1_true) * FS < 0.01


def _probe_stat(x, fs, a1_s, sym, blocks, clock_ppm=0.0):
    """Mean over blocks of |<x,s>| / sqrt(<x,x><s,s>) on each block's samples."""
    s = ks.render(sym, fs, len(x), a1_s, ks.Pulse(), clock_ppm)
    T = (1 + clock_ppm * 1e-6) / 1800
    out = []
    for lo, hi in blocks:
        i0 = int(round((a1_s + lo * T) * fs))
        i1 = int(round((a1_s + hi * T) * fs))
        xs, ss = x[i0:i1], s[i0:i1]
        out.append(abs(np.vdot(ss, xs)) /
                   np.sqrt(np.vdot(xs, xs).real * np.vdot(ss, ss).real))
    return float(np.mean(out))


def _real(name):
    with np.load(FIXTURES / name) as z:
        x = np.asarray(z["x"], dtype=complex)
        meta = json.loads(str(z["meta"]))
    arr = an.time_squitter(x, meta["fs"], meta["t0_utc"], meta["nominal_utc"])
    assert arr.found
    fs = float(meta["fs"])
    xr = x * np.exp(-2j * np.pi * arr.doppler_hz * np.arange(len(x)) / fs)
    return xr, fs, arr.a1_utc - float(meta["t0_utc"]), arr.m1_shift


def _real_fitted(name):
    """The window at the one-path fit's A1, Doppler and symbol-clock rate.

    Without the rate the 72 probes reached only 2.75x (2558) and 2.63x
    (2566) of the wrong-sequence median: the A1-anchored 1800 Bd render
    drifts ~2.6 samples off Riverhead's symbol clock by the last probe
    (tools/probe_lag_fit.py; Michael 2026-11-18)."""
    with np.load(FIXTURES / name) as z:
        x = np.asarray(z["x"], dtype=complex)
        meta = json.loads(str(z["meta"]))
    fs = float(meta["fs"])
    seed = an.time_squitter(x, fs, meta["t0_utc"], meta["nominal_utc"],
                            refuse_ambiguous=False)
    r = mp.fit_paths(x, fs, meta["t0_utc"], meta["nominal_utc"], seed)
    assert r.ok, r.reason
    p = r.paths[r.ref]
    xr = x * np.exp(-2j * np.pi * p.doppler_hz * np.arange(len(x)) / fs)
    return xr, fs, p.a1_s, seed.m1_shift, r.clock_ppm


@pytest.mark.parametrize("name", ["4-8912-2558.npz", "4-8912-2566.npz"])
@pytest.mark.parametrize("which", ["probes", "tblocks"])
def test_real_windows_carry_the_probes(name, which):
    if which == "probes":
        x, fs, a1_s, shift, ppm = _real_fitted(name)
    else:
        (x, fs, a1_s, shift), ppm = _real(name), 0.0
    stream, known = ks.known_stream(shift, "probes")
    if which == "probes":
        idx = np.flatnonzero(known)
        blocks = [(531 + 45 * b + 30, 531 + 45 * b + 45) for b in range(72)]
    else:
        stream, known = ks.known_stream(shift, "preamble")
        idx = np.arange(396, 531)
        blocks = [(396 + 15 * b, 411 + 15 * b) for b in range(9)]
    keep = np.zeros(len(stream), dtype=bool)
    keep[idx] = True
    true_sym = np.where(keep, stream, 0.0)
    true_stat = _probe_stat(x, fs, a1_s, true_sym, blocks, ppm)
    t = w._bpsk(w._T_BITS)
    rng = np.random.default_rng(0)
    wrong = []
    while len(wrong) < 20:
        seq = rng.choice([-1.0, 1.0], size=15)
        if np.array_equal(seq, t) or np.array_equal(seq, -t):
            continue
        sym = np.zeros(len(stream))
        for lo, hi in blocks:
            sym[lo:hi] = seq
        wrong.append(_probe_stat(x, fs, a1_s, sym, blocks, ppm))
    assert true_stat >= 3 * np.median(wrong), (true_stat, np.median(wrong))


def test_t_sequence_is_0x9af_and_sits_in_the_preamble():
    packed = 0
    for b in w._T_BITS:
        packed = (packed << 1) | b
    assert packed == 0x9AF
    s, _ = ks.known_stream(0, "preamble")
    assert np.array_equal(s[396:531].real, np.tile(w._bpsk(w._T_BITS), 9))


@pytest.mark.parametrize("name", ["4-8912-2558.npz", "4-8912-2566.npz"])
def test_true_t_beats_every_single_bit_neighbour(name):
    x, fs, a1_s, shift = _real(name)
    stream, _ = ks.known_stream(shift, "preamble")
    blocks = [(396 + 15 * b, 411 + 15 * b) for b in range(9)]
    t = w._bpsk(w._T_BITS)

    def stat(seq):
        sym = np.zeros(len(stream))
        for lo, hi in blocks:
            sym[lo:hi] = seq
        return _probe_stat(x, fs, a1_s, sym, blocks)

    true = stat(t)
    for i in range(15):
        nb = t.copy()
        nb[i] = -nb[i]
        assert true > stat(nb), i
