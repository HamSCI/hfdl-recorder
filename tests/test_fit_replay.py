"""Streaming replay (tools/fit_replay.py): both arms, resume, guards."""

import csv
import json
import math
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from hfdl_recorder.timing import batch
from hfdl_recorder.timing import known_symbols as ks

from .test_batch import FS, NOMINAL, _registration, _window

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))          # spawned pool workers import it by name
import fit_replay as fr                  # noqa: E402

PULSE = ("[b4.7]\nfamily = \"rc\"\nrolloff = 0.35\nn = 9\n"
         "common_family = \"rrc_standard\"\ncommon_rolloff = 0.31\n")


def _burst(delay, seed, paths=((0.0, 1.0, 0.0),), snr=30.0):
    return ks.synth_burst(FS, delay, [(e, complex(a), d) for e, a, d in paths],
                          snr_db=snr, rng=np.random.default_rng(seed))


def _noise():
    n = round((0.03 + 32 / 13) * FS)
    rng = np.random.default_rng(3)
    return rng.standard_normal(n) + 1j * rng.standard_normal(n)


@pytest.fixture(autouse=True)
def _ample_disk(monkeypatch):
    """run() refuses to start below 1.5 GB free on --out's disk.  The tests
    write a few kB under tmp_path, which on the devbox sits on a shared
    3.9 GB /tmp tmpfs whose free space wanders around that floor; without
    this, any run() test failed with SystemExit whenever other users' files
    filled /tmp.  test_space_guard sets its own figure over this one."""
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(
        total=10**13, used=0, free=10**13))


@pytest.fixture
def tree(tmp_path):
    """data/b4/squitters with a clean, an echo and a noise window."""
    data = tmp_path / "data"
    sq = data / "b4" / "squitters"
    clean, idx0 = _window(sq, 0.0123, frame=0, x=_burst(0.0123, 1))
    echo, _ = _window(sq, 0.0101, frame=1,
                      x=_burst(0.0101, 2, [(0.0, 1.0, 0.0), (0.0025, 0.9, 0.0)], 40))
    noise, _ = _window(sq, 0.0, frame=2, x=_noise())
    _registration(data / "b4" / "t3_shadow", idx0)
    (tmp_path / "pulse.toml").write_text(PULSE)
    return types.SimpleNamespace(data=data, sq=sq, out=tmp_path / "out",
                                 pulse=tmp_path / "pulse.toml",
                                 clean=clean, echo=echo, noise=noise)


def _run(t, *extra):
    return fr.main(["run", "--data", str(t.data), "--station", "b4", "--out",
                    str(t.out), "--pulse", str(t.pulse), "--workers", "1", *extra])


def _build(t, *extra):
    return fr.main(["build", "--out", str(t.out), "--data", str(t.data), *extra])


def _rows(t, arm):
    p = t.out / "rows" / f"b4.{arm}.jsonl"
    return [json.loads(s) for s in p.read_text().splitlines()]


def _csv(t, arm):
    with open(t.out / "arms" / arm / "b4" / "squitter-part1.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_both_arms_same_windows(tree):
    assert fr.main(["run", "--data", str(tree.data), "--station", "b4", "--out",
                    str(tree.out), "--pulse", str(tree.pulse), "--workers", "2",
                    "--split-every", "0"]) == 0          # the pool path
    v2, fit = _rows(tree, "v2"), _rows(tree, "fit")
    keys = {fr.window_key(p) for p in (tree.clean, tree.echo, tree.noise)}
    assert {r["window_key"] for r in v2} == keys == {r["window_key"] for r in fit}
    echo = fr.window_key(tree.echo)
    v = next(r for r in v2 if r["window_key"] == echo)
    f = next(r for r in fit if r["window_key"] == echo)
    assert not v["found"] and v["reason"] == "ambiguous"
    assert f["found"] and f["n_paths"] == 2
    assert f["pulse_source"] == "table" and f["pulse_family"] == "rc"
    assert len(json.loads(f["paths"])) == 2


def test_v2_row_equals_batch(tree):
    _run(tree)
    row, _ = batch._row_for(tree.clean, batch.Registrations(tree.data / "b4" / "t3_shadow"))
    row = {k: batch._clean(v) for k, v in row.items()}
    got = next(r for r in _rows(tree, "v2") if r["window_key"] == fr.window_key(tree.clean))
    assert got.pop("window_key") == fr.window_key(tree.clean)
    assert got == json.loads(json.dumps(row))


def test_fit_row_uses_counter_label(tree):
    regs = batch.Registrations(tree.data / "b4" / "t3_shadow")
    pulse, src = fr.pulse_for(fr.load_pulses(tree.pulse), "b4", 7)
    v2, fit = fr.replay_one(tree.clean, regs, pulse, False, pulse_source=src)
    assert fit["found"] and v2["found"]
    assert v2["delay_counter_s"] is not None
    assert abs((fit["delay_counter_s"] - v2["delay_counter_s"])
               - (fit["delay_s"] - v2["delay_s"])) < 1e-9
    assert fit["delay_s"] != v2["delay_s"]


def test_pulse_from_table_entry(tree):
    table = fr.load_pulses(tree.pulse)
    p, src = fr.pulse_for(table, "b4", 7)
    assert (p.family, p.rolloff, src) == ("rc", 0.35, "table")
    p, src = fr.pulse_for(table, "b4", 8)
    assert (p.family, p.rolloff, src) == ("rrc", 0.31, "default")
    _run(tree)
    f = next(r for r in _rows(tree, "fit") if r["window_key"] == fr.window_key(tree.clean))
    assert f["pulse_source"] == "table" and f["rolloff"] == 0.35


def test_failed_fit_never_falls_back(tree):
    regs = batch.Registrations(tree.data / "b4" / "t3_shadow")
    pulse, _ = fr.pulse_for({}, "b4", 7)
    v2, fit = fr.replay_one(tree.noise, regs, pulse, False)
    assert not v2["found"] and not fit["found"]
    assert fit["reason"] == "fit_no_seed" and fit["delay_s"] is None


def test_split_columns(tree):
    regs = batch.Registrations(tree.data / "b4" / "t3_shadow")
    pulse, _ = fr.pulse_for(fr.load_pulses(tree.pulse), "b4", 7)
    _, fit = fr.replay_one(tree.clean, regs, pulse, True)
    x, meta = batch.load_window(tree.clean)
    t0, nom = float(meta["t0_utc"]), float(meta["nominal_utc"])
    from hfdl_recorder.timing import analyzer as an
    from hfdl_recorder.timing import multipath as mp
    seed = an.time_squitter(x, FS, t0, nom, refuse_ambiguous=False)
    r = mp.fit_paths(x, FS, t0, nom, seed, pulse=pulse)
    pre = mp.refit_paths(x, FS, t0, nom, r, segments="preamble")
    prb = mp.refit_paths(x, FS, t0, nom, r, segments="probes")
    a, b = pre.paths[pre.ref], prb.paths[prb.ref]
    assert fit["split_delta_s"] == pytest.approx(a.delay_s - b.delay_s, abs=1e-12)
    assert fit["split_sigma_s"] == pytest.approx(math.hypot(a.sigma_s, b.sigma_s))


def test_split_every_one_splits_all_ok_windows(tree):
    _run(tree, "--split-every", "1")
    fits = {r["window_key"]: r for r in _rows(tree, "fit")}
    ok = [r for r in fits.values() if r["found"]]
    assert len(ok) >= 2
    assert all(r["split_sigma_s"] is not None for r in ok)
    assert all("split_delta_s" in r for r in fits.values() if r["fit_reason"] != "ambiguous_far")


def test_unreadable_entry_raises_missing_entry_defaults(tree):
    for body in ('family = "sinc"\nrolloff = 0.3\n', 'family = "rc"\nrolloff = "wide"\n'):
        tree.pulse.write_text("[b4.7]\n" + body)
        with pytest.raises(ValueError):
            _run(tree)
        assert not (tree.out / "rows").exists() or not any((tree.out / "rows").iterdir())
    p, src = fr.pulse_for({"b4": {}}, "b4", 7)
    assert src == "default"


def test_torn_line_is_retimed(tree):
    _run(tree, "--limit", "2")
    for arm in ("v2", "fit"):
        p = tree.out / "rows" / f"b4.{arm}.jsonl"
        p.write_text(p.read_text() + '{"window_key": "radiod0/2026')   # killed mid-write
    _run(tree)
    _build(tree)
    for arm in ("v2", "fit", "fit-all"):
        rows = _csv(tree, arm)
        assert len(rows) == 3 and len({r["window_key"] for r in rows}) == 3
    assert len((tree.out / "consumed-b4.txt").read_text().splitlines()) == 3
    for arm in ("v2", "fit"):
        for line in (tree.out / "rows" / f"b4.{arm}.jsonl").read_text().splitlines():
            json.loads(line)                  # no glued or torn line remains


def _tree_listing(root):
    return sorted((str(p.relative_to(root)), p.stat().st_mtime_ns)
                  for p in root.rglob("*"))


def test_window_dir_untouched(tree):
    before = _tree_listing(tree.data)
    _run(tree)
    _build(tree)
    assert _tree_listing(tree.data) == before


def test_resume_no_duplicates(tree):
    _run(tree, "--limit", "2")
    manifest = tree.out / "consumed-b4.txt"
    assert len(manifest.read_text().splitlines()) == 2
    _run(tree)
    lines = manifest.read_text().splitlines()
    assert len(lines) == 3 and len(set(lines)) == 3
    _build(tree)
    for arm in ("v2", "fit", "fit-all"):
        assert len(_csv(tree, arm)) == 3
    # A kill between flush and manifest: a row with no manifest line.
    v2 = tree.out / "rows" / "b4.v2.jsonl"
    fit = tree.out / "rows" / "b4.fit.jsonl"
    for p in (v2, fit):
        first = json.loads(p.read_text().splitlines()[0])
        first["delay_s"] = 0.5            # stale row; the re-timed one comes later
        p.write_text(p.read_text() + json.dumps(first) + "\n")
    manifest.write_text("\n".join(lines[1:]) + "\n")
    _run(tree)
    _build(tree)
    for arm in ("v2", "fit", "fit-all"):
        rows = _csv(tree, arm)
        assert len(rows) == 3 and len({r["window_key"] for r in rows}) == 3
        assert all(float(r["delay_s"] or 0) != 0.5 for r in rows)
    assert len(manifest.read_text().splitlines()) == 3


def test_same_name_two_days(tree):
    day2 = tree.sq / "radiod0" / "20261103"
    day2.mkdir()
    shutil.copy(tree.clean, day2 / tree.clean.name)
    _run(tree, "--split-every", "0")
    keys = [r["window_key"] for r in _rows(tree, "v2")]
    assert len(keys) == 4 and len(set(keys)) == 4
    assert len((tree.out / "consumed-b4.txt").read_text().splitlines()) == 4
    _build(tree)
    assert len(_csv(tree, "fit")) == 4


def test_space_guard(tree, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(
        total=10**12, used=10**12 - 10**9, free=10**9))
    with pytest.raises(SystemExit):
        _run(tree)
    assert not tree.out.exists()


def test_unpaired_tag(tree):
    # A window only the fit finds: the echo (v2 refuses it as ambiguous).
    _run(tree)
    _build(tree)
    echo, noise = fr.window_key(tree.echo), fr.window_key(tree.noise)
    by = {arm: {r["window_key"]: r for r in _csv(tree, arm)}
          for arm in ("v2", "fit", "fit-all")}
    assert "unpaired" in by["v2"][echo]["excluded"]
    assert "unpaired" in by["fit"][echo]["excluded"]
    assert "unpaired" not in by["fit-all"][echo]["excluded"]
    for arm in by:
        assert "unpaired" not in by[arm][noise]["excluded"]
    assert any(p.is_symlink() for p in (tree.out / "arms" / "fit" / "b4").glob("*.jsonl"))


# ---- --sample N ---------------------------------------------------------

def _only(monkeypatch, *paths):
    keep = {fr.window_key(p) for p in paths}
    monkeypatch.setattr(fr, "in_sample", lambda key, n: key in keep)


def test_in_sample_deterministic_and_close_to_one_in_n():
    keys = [f"radiod0/20261103/gs{i % 7}-{i}-{i}.npz" for i in range(10000)]
    first = [fr.in_sample(k, 4) for k in keys]
    assert first == [fr.in_sample(k, 4) for k in keys]
    assert 2200 <= sum(first) <= 2800
    assert all(fr.in_sample(k, 1) for k in keys)
    import hashlib
    k = keys[0]
    assert fr.in_sample(k, 4) == (
        int(hashlib.sha256(k.encode()).hexdigest()[:16], 16) % 4 == 0)


def test_run_sample_times_only_sampled(tree, monkeypatch):
    _only(monkeypatch, tree.echo)
    _run(tree, "--sample", "3")
    for arm in ("v2", "fit"):
        assert [r["window_key"] for r in _rows(tree, arm)] == [fr.window_key(tree.echo)]
    lines = (tree.out / "consumed-b4.txt").read_text().splitlines()
    assert lines == [str(tree.echo)]
    assert (tree.out / "sample.txt").read_text().strip() == "3"


def test_split_burst_rule_applies_within_sampled_list(tree, monkeypatch):
    # Sorted, the windows are w0, w1, w2.  Sample w1 and w2 with --split-every 2:
    # counted within the sample, w1 splits and w2 does not.  Counted over all
    # windows, w1 (index 1) would not split and w2 (index 2) would.
    w = sorted(fr.list_windows(tree.data, "b4"))
    assert len(w) == 3
    _only(monkeypatch, w[1], w[2])
    _run(tree, "--sample", "2", "--split-every", "2")
    fit = {r["window_key"]: r for r in _rows(tree, "fit")}
    assert set(fit) == {fr.window_key(w[1]), fr.window_key(w[2])}
    assert "split_delta_s" in fit[fr.window_key(w[1])]
    assert "split_delta_s" not in fit[fr.window_key(w[2])]


_CPU = ("v2_cpu_s", "fit_cpu_s")


def _cut_cpu_csv(path):
    """Raw CSV text with the two cpu columns cut by header index."""
    import io
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    drop = {rows[0].index(c) for c in _CPU if c in rows[0]}
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(
        [v for i, v in enumerate(r) if i not in drop] for r in rows)
    return buf.getvalue()


def _cut_cpu_line(line):
    import re
    return re.sub(r', "(?:v2|fit)_cpu_s": [^,}]+', "", line)


def test_sample_one_is_identical_to_no_sample(tree):
    """--sample 1 and no --sample give the same files, compared as text.

    Excluded: v2_cpu_s and fit_cpu_s, process times that differ between any
    two runs.  CSVs lose those columns by header index; JSONL lines lose those
    two fields by regex on the raw text.  Column and key order, number
    formatting and every other character must match.
    """
    import copy
    other = copy.copy(tree)
    other.out = tree.out.parent / "out1"
    _run(tree)
    _run(other, "--sample", "1")
    _build(tree)
    _build(other, "--sample", "1")
    assert (tree.out / "sample.txt").read_text() == (other.out / "sample.txt").read_text()
    assert ((tree.out / "consumed-b4.txt").read_bytes()
            == (other.out / "consumed-b4.txt").read_bytes())
    for arm in ("v2", "fit"):
        ra, rb = _rows(tree, arm), _rows(other, arm)
        assert [list(r) for r in ra] == [list(r) for r in rb]
        la = (tree.out / "rows" / f"b4.{arm}.jsonl").read_text().splitlines()
        lb = (other.out / "rows" / f"b4.{arm}.jsonl").read_text().splitlines()
        assert len(la) == len(lb) == 3
        assert [_cut_cpu_line(s) for s in la] == [_cut_cpu_line(s) for s in lb]
        assert all("_cpu_s" not in _cut_cpu_line(s) for s in la)
    for arm in ("v2", "fit", "fit-all"):
        name = Path("arms") / arm / "b4" / "squitter-part1.csv"
        assert _cut_cpu_csv(tree.out / name) == _cut_cpu_csv(other.out / name)
        has = set(_CPU) & set(_csv(tree, arm)[0])
        assert has == (set(_CPU) if arm != "v2" else set())    # the cut had work to do


def test_build_sample_drops_unsampled_rows_from_all_arms(tree, monkeypatch):
    _run(tree)                                    # the pilot: every window, no sample
    (tree.out / "sample.txt").unlink()            # a pilot has no sample.txt
    _only(monkeypatch, tree.clean, tree.echo)
    assert _build(tree, "--sample", "2") == 0
    want = {fr.window_key(tree.clean), fr.window_key(tree.echo)}
    for arm in ("v2", "fit", "fit-all"):
        assert {r["window_key"] for r in _csv(tree, arm)} == want


def test_mismatched_sample_refuses_run_and_build(tree):
    _run(tree, "--sample", "4", "--limit", "1")
    for call in (lambda: _run(tree, "--sample", "2"), lambda: _run(tree),
                 lambda: _build(tree, "--sample", "2"), lambda: _build(tree)):
        with pytest.raises(SystemExit) as e:
            call()
        msg = str(e.value)
        assert "4" in msg and "sample" in msg
    with pytest.raises(SystemExit) as e:
        _run(tree, "--sample", "2")
    assert "4" in str(e.value) and "2" in str(e.value)
    _run(tree, "--sample", "4")                   # same N resumes


def test_missing_sample_txt_is_unset(tree):
    _run(tree, "--limit", "1")                    # an old pilot: no sample.txt yet
    (tree.out / "sample.txt").unlink()
    _run(tree, "--sample", "1")
    assert (tree.out / "sample.txt").read_text().strip() == "1"
