"""Pulse check tool (tools/pulse_check.py): roll-off recovery, verdict, read-only."""

import importlib.util
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "pulse_check.py"
_spec = importlib.util.spec_from_file_location("pulse_check", _TOOL)
pc = importlib.util.module_from_spec(_spec)
sys.modules["pulse_check"] = pc
_spec.loader.exec_module(pc)


@pytest.fixture(autouse=True)
def _ample_disk(monkeypatch):
    """The tool refuses to start below 1.5 GB free on --out's disk.  The
    tests write a few kB under tmp_path, which on the devbox sits on a
    shared 3.9 GB /tmp tmpfs whose free space wanders around that floor;
    without this, a run test failed whenever other users' files filled /tmp."""
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(
        total=10**13, used=0, free=10**13))

FS = 6000.0
NOMINAL = 1_793_000_000.0
T0 = NOMINAL - 0.03


def _burst(seed, snr=30.0, pulse=None):
    from hfdl_recorder.timing import known_symbols as ks
    pulse = pulse or ks.Pulse("rrc", 0.25)
    rng = np.random.default_rng(seed)
    return ks.synth_burst(FS, 0.0123, [(0.0, 1.0 + 0j, 0.0)], snr_db=snr,
                          rng=rng, pulse=pulse)


@pytest.mark.parametrize("seed", range(5))
def test_recovers_rolloff(seed):
    from hfdl_recorder.timing import analyzer as an
    x = _burst(seed)
    s = an.time_squitter(x, FS, T0, NOMINAL, refuse_ambiguous=False)
    assert s.found
    pulse, ratio = pc.best_pulse(x, FS, T0, NOMINAL, s)
    assert pulse.family == "rrc"
    assert abs(pulse.rolloff - 0.25) <= 0.03
    assert np.isfinite(ratio)


def test_verdict_rules():
    same = {"A": {1: (0.30, 0.25, 0.35, 50), 2: (0.32, 0.27, 0.37, 50)},
            "B": {1: (0.31, 0.26, 0.36, 50), 2: (0.29, 0.24, 0.34, 50)}}
    assert pc.verdict(same) == "receive chain"
    # Station A's two ground stations differ; each ground station agrees
    # across stations.
    tx = {"A": {1: (0.20, 0.18, 0.22, 50), 2: (0.40, 0.38, 0.42, 50)},
          "B": {1: (0.21, 0.19, 0.23, 50), 2: (0.41, 0.39, 0.43, 50)}}
    assert pc.verdict(tx) == "transmitters"
    # Ground station 1 also differs between stations: neither story fits.
    mixed = {"A": {1: (0.20, 0.18, 0.22, 50), 2: (0.40, 0.38, 0.42, 50)},
             "B": {1: (0.55, 0.53, 0.57, 50), 2: (0.41, 0.39, 0.43, 50)}}
    assert pc.verdict(mixed) == "inconclusive"
    assert pc.verdict({}) == "inconclusive"


def test_parabola_refines_between_grid_points():
    grid = [0.10, 0.15, 0.20, 0.25]
    ratios = [(g - 0.17) ** 2 + 1.0 for g in grid]
    assert pc._refine(grid, ratios) == pytest.approx(0.17, abs=1e-9)
    assert pc._refine(grid, [1.0, 2.0, 3.0, 4.0]) == 0.10   # minimum at the edge


def test_reads_without_writing(tmp_path):
    tree = tmp_path / "data"
    d = tree / "st" / "squitters" / "RX-status.local" / "20261110"
    d.mkdir(parents=True)
    x = _burst(0)
    meta = dict(t0_utc=T0, nominal_utc=NOMINAL, fs=6000, freq_khz=11184,
                gs_id=3)
    np.savez(d / "3-11184-1.npz", x=x.astype(np.complex64),
             meta=np.array(__import__("json").dumps(meta)))

    def listing():
        return sorted((str(p.relative_to(tree)), p.stat().st_mtime_ns,
                       p.stat().st_size) for p in tree.rglob("*"))
    before = listing()
    out = tmp_path / "out"
    rc = pc.main(["run", "--data", str(tree), "--stations", "st",
                  "--out", str(out), "--workers", "1"])
    assert rc == 0
    assert listing() == before
    assert (out / "pulse.md").exists() and (out / "pulse.toml").exists()


def _fit_rows(st, gs, n, rc_wins, rc_roll, rrc_roll, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        rc_better = i < rc_wins
        rows.append(dict(station=st, gs=gs, path=f"/{st}/{gs}/{i}",
                         rc_rolloff=float(rng.normal(rc_roll, 0.02)),
                         rrc_rolloff=float(rng.normal(rrc_roll, 0.02)),
                         rc_ratio=1.0 if rc_better else 2.0,
                         rrc_ratio=2.0 if rc_better else 1.0))
    return rows


def test_verdict_uses_common_family():
    # Each entry's own family differs from its peers' (rc 0.50, rrc 0.30), so
    # the entries' own intervals give "inconclusive".  The common family,
    # rrc fixed by the standard, gives every entry about 0.30.
    spec = [("s1", 1, 21, 21), ("s1", 2, 10, 0), ("s2", 1, 10, 0), ("s2", 2, 21, 21)]
    fits, sel = [], {}
    for k, (st, gs, n, rcw) in enumerate(spec):
        rows = _fit_rows(st, gs, n, rcw, 0.50, 0.30, k)
        fits += rows
        sel[(st, gs)] = ([r["path"] for r in rows], 30.0, False)
    summ = pc.summarise(sel, fits)
    assert {e["common_family"] for e in summ.values()} == {"rrc_standard"}
    assert all(abs(e["common_rolloff"] - 0.30) < 0.02 for e in summ.values())
    own = {st: {} for st in ("s1", "s2")}
    for (st, gs), e in summ.items():
        own[st][gs] = (e["rolloff"], e["ci_lo"], e["ci_hi"], e["n"])
    assert pc.verdict(own) == "inconclusive"
    assert pc.verdict(pc.vtable(summ)) == "receive chain"


def test_raising_worker_is_counted(tmp_path):
    tree = tmp_path / "data"
    d = tree / "st" / "squitters" / "RX-status.local" / "20261110"
    d.mkdir(parents=True)
    np.savez(d / "3-11184-1.npz", x=np.zeros(10, dtype=np.complex64))   # no meta
    row = pc.scan_one(("st", "20261110", str(d / "3-11184-1.npz")))
    assert row["error"].startswith("KeyError")
    out = tmp_path / "out"
    assert pc.main(["run", "--data", str(tree), "--stations", "st",
                    "--out", str(out), "--workers", "1"]) == 0
    md = (out / "pulse.md").read_text()
    assert "scan: 1 of 1 windows timed failed." in md
    assert "KeyError: 1; first message:" in md
