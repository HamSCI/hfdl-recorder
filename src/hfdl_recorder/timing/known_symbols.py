"""The known symbols of a single-slot HFDL burst, and a renderer for them.

Protocol facts, read from dumphfdl v1.7.0 (GPLv3) ``src/hfdl.c`` as a
statement of ARINC 635, not copied.  Line numbers refer to that tag.

* Frame layout, lines 29-41 and the framer states, lines 780-890: A1, A2
  (127 symbols each), M1 (127), M2 (15, the first 15 symbols of the same M1
  sequence, lines 454-458), then nine T blocks (15 each, ``eq_train_seq_cnt
  = 9``, line 847), then 72 data segments for a single slot
  (``DATA_FRAME_CNT_SINGLE_SLOT``, line 37), each of 30 data symbols
  followed by one T block of 15 (lines 878-890).  The preamble is
  127 + 127 + 127 + 15 + 135 = 531 symbols.
* The probe is the T block, 15 bits ``0x9AF`` (line 181), BPSK +1/-1 as
  ``T_seq[0]`` (lines 157-160): +1 +1 +1 -1 +1 +1 -1 -1 +1 -1 +1 -1 -1 -1 -1.
  ``T_seq[1]`` is the negation; dumphfdl picks it when A1 correlates
  negative (``bitmask``, line 788), a receiver's sign ambiguity.  Probes
  and the preamble's T blocks are the same sequence for every M1 shift.
* M1 changes with the shift index (lines 449-458); that fixes the data
  scheme (``hfdl_frame_params``, lines 80-137): shifts 0, 1, 4, 5 BPSK;
  2, 6 QPSK; 3, 7 8-PSK.  Shifts 0-3 are single slot, 4-7 double slot.
  Data symbols are scrambled by a 15-bit m-sequence (lines 331-347,
  1004-1013): each is multiplied by +1 or -1.  So the data alphabet is its
  constellation closed under negation.  The unit-modulus phases of QPSK
  and 8-PSK are assumed exp(j 2 pi k / M); liquid-dsp may offset by pi/M.
  The scrambler's +-1 flip and an unknown-data fit make the difference
  invisible to this module.
* Data and probes do not depend on the M1 shift beyond that constellation.

The pulse shapes and renderer are our own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from . import waveform as _w
from .waveform import (PREKEY_LEN, REAL_PREKEY_LEN, SLOT_S, SUBCARRIER_HZ,
                       SYMBOL_RATE, _LEAD_S, _T_BITS, a_symbols, m1_symbols)

PREAMBLE_LEN = 531
DATA_LEN = 30
PROBE_LEN = 15
N_BLOCKS = 72
BLOCK_LEN = DATA_LEN + PROBE_LEN
_M1_AT = 2 * 127            # A1, A2 precede M1
_M2_END = _M1_AT + 127 + 15
_SPAN = 8                   # pulse kept to +/- this many symbols

_SEGMENTS = ("all", "preamble", "probes")


@dataclass(frozen=True)
class Pulse:
    family: str = "rc"          # "rc" or "rrc"
    rolloff: float = 0.35


def pulse_shape(x: np.ndarray, pulse: Pulse) -> np.ndarray:
    """Pulse value at x symbol periods from its centre.

    ``rc`` peaks at 1 and is zero at every other integer.  ``rrc`` has unit
    energy, so it convolved with itself gives ``rc``.
    """
    x = np.asarray(x, dtype=float)
    b = pulse.rolloff
    if pulse.family == "rc":
        return _w._rc_pulse(x, b)
    if pulse.family != "rrc":
        raise ValueError(f"unknown pulse family {pulse.family!r}")
    den = np.pi * x * (1.0 - (4.0 * b * x) ** 2)
    zero = np.abs(x) < 1e-9
    sing = np.abs(np.abs(x) - 1.0 / (4.0 * b)) < 1e-9
    safe = np.where(zero | sing, 1.0, den)
    num = np.sin(np.pi * x * (1.0 - b)) + 4.0 * b * x * np.cos(np.pi * x * (1.0 + b))
    p = num / safe
    at0 = 1.0 - b + 4.0 * b / np.pi
    atx = (b / np.sqrt(2.0)) * ((1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * b))
                                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * b)))
    return np.where(zero, at0, np.where(sing, atx, p))


def _block_symbols(m1_shift: int) -> tuple[np.ndarray, np.ndarray]:
    t = _w._bpsk(_T_BITS)
    m1 = m1_symbols(m1_shift)
    a = a_symbols()
    pre = np.concatenate([a, a, m1, m1[:15], np.tile(t, 9)])
    assert len(pre) == PREAMBLE_LEN
    return pre, t


def known_stream(m1_shift: int | None, segments: str = "all"
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Symbols from A1 through the last probe, and which of them are known.

    Unknown symbols hold 0.  ``m1_shift=None`` marks M1 and M2 unknown.
    The probes line up with a real burst only when the render follows the
    transmitter's symbol clock (``render``'s ``clock_ppm``): Riverhead's
    runs about -220 to -270 ppm against our sample clock, which moves the
    last probe about 2.6 samples (Michael 2026-11-18).
    """
    if segments not in _SEGMENTS:
        raise ValueError(f"segments must be one of {_SEGMENTS}")
    n = PREAMBLE_LEN + N_BLOCKS * BLOCK_LEN
    sym = np.zeros(n, dtype=complex)
    known = np.zeros(n, dtype=bool)
    pre, t = _block_symbols(0 if m1_shift is None else m1_shift)
    if segments in ("all", "preamble"):
        sym[:PREAMBLE_LEN] = pre
        known[:PREAMBLE_LEN] = True
        if m1_shift is None:
            sym[_M1_AT:_M2_END] = 0.0
            known[_M1_AT:_M2_END] = False
    if segments in ("all", "probes"):
        for b in range(N_BLOCKS):
            lo = PREAMBLE_LEN + b * BLOCK_LEN + DATA_LEN
            sym[lo:lo + PROBE_LEN] = t
            known[lo:lo + PROBE_LEN] = True
    return sym, known


def known_runs(known: np.ndarray) -> list[tuple[int, int]]:
    """Half-open runs of True in ``known``."""
    k = np.asarray(known, dtype=bool)
    edges = np.diff(np.concatenate([[0], k.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1).tolist(),
                    np.flatnonzero(edges == -1).tolist()))


def render(symbols: np.ndarray, fs: float, n: int, a1_s: float,
           pulse: Pulse, clock_ppm: float = 0.0) -> np.ndarray:
    """n samples at fs of complex ``symbols``; symbol k's pulse is centred at
    a1_s + (k + 0.5) * T, with T = (1 + clock_ppm * 1e-6) / 1800 s.  The
    1440 Hz subcarrier runs from a1_s, attached to the delayed signal as in
    ``waveform._render``; ``clock_ppm`` scales the symbol period only (a
    carrier offset is a Doppler, fitted on its own).  A negative
    ``clock_ppm`` makes the symbols come early by a growing amount; A1
    itself stays at a1_s."""
    syms = np.asarray(symbols, dtype=complex)
    t = np.arange(n) / fs - a1_s
    pos = t * (SYMBOL_RATE / (1.0 + clock_ppm * 1e-6)) - 0.5
    k0 = np.floor(pos).astype(int)
    out = np.zeros(n, dtype=complex)
    for off in range(-_SPAN + 1, _SPAN + 1):
        k = k0 + off
        ok = (k >= 0) & (k < len(syms))
        kk = np.clip(k, 0, len(syms) - 1)
        out += np.where(ok, syms[kk] * pulse_shape(pos - k, pulse), 0.0)
    return out * np.exp(2j * np.pi * SUBCARRIER_HZ * t)


_SCHEME = {0: 2, 1: 2, 4: 2, 5: 2, 2: 4, 6: 4, 3: 8, 7: 8}   # points per shift


def _data_symbols(m1_shift: int, size: int, rng) -> np.ndarray:
    m = _SCHEME[m1_shift]
    if m == 2:
        return rng.choice([-1.0, 1.0], size=size).astype(complex)
    return np.exp(2j * np.pi * rng.integers(0, m, size=size) / m)


def synth_burst(fs: float, delay_s: float,
                paths: Sequence[tuple[float, complex, float]], *, snr_db: float,
                rng, pulse: Pulse = Pulse(), m1_shift: int = 0,
                prekey_len: int = REAL_PREKEY_LEN,
                prekey_phase: float | None = None,
                clock_ppm: float = 0.0) -> np.ndarray:
    """A window holding one single-slot burst with the known symbols.

    Path k is (extra_delay_s, amplitude, doppler_hz); its A1 starts at
    0.03 + delay_s + extra_delay_s + 448/1800.  Data symbols are random in
    the M1 shift's constellation.  Noise is complex white at ``snr_db``
    against the mean power of one unit-amplitude path.  ``clock_ppm`` runs
    the transmitter's symbol clock off 1800 Bd (see ``render``); A1 stays
    put and the pre-key ends at A1.
    """
    n = int(round((_LEAD_S + SLOT_S) * fs))
    if prekey_phase is None:
        prekey_phase = rng.uniform(0.0, 2.0 * np.pi)
    sym, known = known_stream(m1_shift, "all")
    sym = sym.copy()
    unknown = np.flatnonzero(~known)
    sym[unknown] = _data_symbols(m1_shift, len(unknown), rng)
    rot = np.exp(1j * prekey_phase)
    a1_s = _LEAD_S + delay_s + PREKEY_LEN / SYMBOL_RATE
    ones = np.ones(prekey_len)

    def path(extra: float) -> np.ndarray:
        t_a1 = a1_s + extra
        out = render(sym, fs, n, t_a1, pulse, clock_ppm)
        if prekey_len > 0:
            t_pk = t_a1 - prekey_len * (1.0 + clock_ppm * 1e-6) / SYMBOL_RATE
            out = out + rot * render(ones, fs, n, t_pk, pulse, clock_ppm)
        return out

    idx = np.arange(n) / fs
    x = np.zeros(n, dtype=complex)
    for extra, amp, hz in paths:
        x += amp * path(extra) * np.exp(2j * np.pi * hz * idx)
    direct = path(0.0)
    live = np.abs(direct) > 0
    power = np.mean(np.abs(direct[live]) ** 2) if live.any() else 1.0
    sigma = np.sqrt(power / 10 ** (snr_db / 10) / 2)
    return x + sigma * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
