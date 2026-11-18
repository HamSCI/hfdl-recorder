"""Devbox diagnostic: per-probe-block peak lag against block index.

Usage: python tools/probe_lag_fit.py WINDOW.npz [...]
Reads windows only; writes nothing.
"""
import json
import sys

import numpy as np

from hfdl_recorder.timing import analyzer as an
from hfdl_recorder.timing import known_symbols as ks

UP = 20
for path in sys.argv[1:]:
    with np.load(path, allow_pickle=False) as z:
        x = np.asarray(z["x"], dtype=complex)
        meta = json.loads(str(z["meta"]))
    fs = float(meta["fs"])
    arr = an.time_squitter(x, fs, meta["t0_utc"], meta["nominal_utc"])
    x = x * np.exp(-2j * np.pi * arr.doppler_hz * np.arange(len(x)) / fs)
    a1 = arr.a1_utc - float(meta["t0_utc"])
    sym, _ = ks.known_stream(arr.m1_shift, "probes")
    lags = np.arange(-4 * UP, 4 * UP + 1) / UP          # samples
    peaks = []
    for b in range(ks.N_BLOCKS):
        lo = ks.PREAMBLE_LEN + b * ks.BLOCK_LEN + ks.DATA_LEN
        stat = []
        for d in lags:
            s = ks.render(sym, fs, len(x), a1 + d / fs, ks.Pulse())
            i0 = int(round((a1 + lo / 1800) * fs))
            i1 = int(round((a1 + (lo + 15) / 1800) * fs))
            xs, ss = x[i0:i1], s[i0:i1]
            stat.append(abs(np.vdot(ss, xs)) / np.sqrt(
                np.vdot(xs, xs).real * np.vdot(ss, ss).real))
        peaks.append(lags[int(np.argmax(stat))])
    peaks = np.array(peaks)
    idx = np.arange(ks.N_BLOCKS)
    m, c = np.polyfit(idx, peaks, 1)
    res = peaks - (m * idx + c)
    # one block = 45 symbols = 45/1800 s = 0.025 s = 150 samples at 6 kS/s
    ppm = m / (45 / 1800 * fs) * 1e6
    print(f"{path}: slope {m:+.4f} samples/block ({ppm:+.0f} ppm), "
          f"intercept {c:+.2f} samples, residual sd {res.std():.2f}, "
          f"first8 mean {peaks[:8].mean():+.2f}, last8 mean {peaks[-8:].mean():+.2f}")
