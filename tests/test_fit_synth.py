"""Synthetic grid tool (tools/fit_synth.py): summary, marks, quick run."""

import importlib.util
import math
import shutil
import sys
import types
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "fit_synth.py"
_spec = importlib.util.spec_from_file_location("fit_synth", _TOOL)
fs = importlib.util.module_from_spec(_spec)
sys.modules["fit_synth"] = fs
_spec.loader.exec_module(fs)


@pytest.fixture(autouse=True)
def _ample_disk(monkeypatch):
    """The tool refuses to start below 1.5 GB free on --out's disk.  The
    tests write a few kB under tmp_path, which on the devbox sits on a
    shared 3.9 GB /tmp tmpfs whose free space wanders around that floor;
    without this, a run test failed whenever other users' files filled /tmp."""
    monkeypatch.setattr(shutil, "disk_usage", lambda p: types.SimpleNamespace(
        total=10**13, used=0, free=10**13))


def _trial(case, seed, n_true, truth, fit, sig, v2, n_conf=None, **kw):
    row = dict(case=case, n_true=n_true, snr_db=kw.get("snr", 20.0),
               spacing_ms=kw.get("sp", 0.0), amp2=kw.get("a", 0.0),
               ddop_hz=0.0, order="", seed=seed, truth_delays_s=truth,
               truth_amps=kw.get("amps", [1.0] * n_true), fit_delays_s=fit,
               fit_sigmas_s=sig, fit_confirmed=[1] * len(fit), ok=True,
               reason="ok", n_paths=len(fit),
               n_confirmed=len(fit) if n_conf is None else n_conf,
               v2_found=True, v2_delay_s=v2, cpu_s=0.5)
    return row


def test_summarise_counts_and_errors():
    t = 0.0123
    trials = [
        _trial("one", 0, 1, [t], [t + 1e-6], [1e-6], t + 2e-6),
        _trial("one", 1, 1, [t], [t - 3e-6], [2e-6], t - 4e-6),
        _trial("one", 2, 1, [t], [t, t + 1e-3], [1e-6, 1e-6], t),   # extra path
        _trial("two", 0, 2, [t, t + 5e-4], [t + 5e-4 + 2e-6, t + 1e-6],
               [1e-6, 1e-6], t + 3e-6, amps=[0.5, 1.0], sp=0.5, a=0.5),
        _trial("two", 1, 2, [t, t + 5e-4], [t], [1e-6], t - 3e-6,
               amps=[0.5, 1.0], sp=0.5, a=0.5),
    ]
    s = {r["case"]: r for r in fs.summarise(trials)}
    one, two = s["one"], s["two"]
    assert one["count_correct"] == pytest.approx(2 / 3, abs=1e-12)
    assert one["false_extra"] == pytest.approx(1 / 3, abs=1e-12)
    assert one["rms_err_s"][0] == pytest.approx(math.sqrt((1 + 9 + 0) / 3) * 1e-6, abs=1e-12)
    assert one["bias_s"][0] == pytest.approx(-2 / 3 * 1e-6, abs=1e-12)
    # z = 1, -1.5, 0 -> rms sqrt(3.25 / 3)
    assert one["honesty"] == pytest.approx(math.sqrt(3.25 / 3), abs=1e-12)
    assert one["v2_err_earliest_s"] == pytest.approx(math.sqrt((4 + 16 + 0) / 3) * 1e-6, abs=1e-12)
    assert two["count_correct"] == 0.5
    # trial 1 matches both; trial 2 has one fit path, matched to the nearer one
    assert two["rms_err_s"][0] == pytest.approx(math.sqrt((1 + 0) / 2) * 1e-6, abs=1e-12)
    assert two["rms_err_s"][1] == pytest.approx(math.sqrt((2 ** 2 + 500 ** 2) / 2) * 1e-6, abs=1e-12)
    # v2 against the strongest (the later path, +0.5 ms)
    assert two["v2_err_strongest_s"] > 4.9e-4


def _s1_summary(correct):
    rows = []
    for sp in (0.5, 0.8):
        for a in (0.3, 0.5):
            rows.append(dict(case=f"s1_{sp}_{a}", n_true=2, snr_db=20.0,
                             spacing_ms=sp, amp2=a, count_correct=correct,
                             rms_err_s=[5e-6, 6e-6], honesty=1.0,
                             false_extra=0.0, v2_err_earliest_s=1e-5))
    return rows


def test_marks_pass_and_fail():
    good = {n: ok for n, ok, _ in fs.marks(_s1_summary(0.9))}
    assert good["S1"] and good["S4"]
    bad = {n: ok for n, ok, _ in fs.marks(_s1_summary(0.8))}   # one trial short
    assert not bad["S1"]
    assert not good["S2"] and not good["S3"]     # no cases: not a pass


def test_quick_run_writes_outputs(tmp_path):
    rc = fs.main(["run", "--out", str(tmp_path), "--quick", "--workers", "1"])
    assert rc == 0
    assert (tmp_path / "cases.csv").exists() and (tmp_path / "synth.md").exists()
    trials = fs.read_trials(tmp_path / "cases.csv")
    assert len(trials) == 4
    assert "S1" in (tmp_path / "synth.md").read_text()
    # a rerun resumes: nothing new
    fs.main(["run", "--out", str(tmp_path), "--quick", "--workers", "1"])
    assert len(fs.read_trials(tmp_path / "cases.csv")) == 4


def test_marks_name_every_failing_case():
    rows = _s1_summary(1.0)
    for i in range(8):
        rows.append(dict(rows[0], case=f"extra_{i}", honesty=0.5 + 0.01 * i))
    detail = {n: d for n, _, d in fs.marks(rows)}["S4"]
    assert "failing 8" in detail
    for i in range(8):
        assert f"extra_{i} ({0.5 + 0.01 * i:.2f})" in detail


def test_case_filter_selects_exactly_the_named_cases():
    names = ["n1_snr20", "n2_snr20_sp0.8_a0.5_d0.5_weaker_later"]
    got = fs.select_cases(fs.grid(), names)
    assert [c["case"] for c in got] == names
    with pytest.raises(ValueError, match="n1_snr99"):
        fs.select_cases(fs.grid(), ["n1_snr20", "n1_snr99"])


def test_s4_case_list_is_derived():
    names = fs.s4_case_names()
    assert len(names) == 101
    assert sum(n.startswith("n1_") for n in names) == 5 and "n1_snr-10" not in names


def test_unknown_case_is_an_error_naming_it(tmp_path, capsys):
    with pytest.raises(SystemExit):
        fs.main(["run", "--out", str(tmp_path), "--cases", "n1_snr20,nope_x"])
    assert "nope_x" in capsys.readouterr().err
    assert not (tmp_path / "cases.csv").exists()


def test_restricted_run_reports_other_marks_not_run(tmp_path):
    lst = tmp_path / "list.txt"
    lst.write_text("n1_snr20\n")
    out = tmp_path / "o"
    rc = fs.main(["run", "--out", str(out), "--seeds", "2", "--workers", "1",
                  "--cases-from", str(lst)])
    assert rc == 0
    md = (out / "synth.md").read_text()
    for m in ("S1", "S2", "S3"):
        assert f"- {m}: NOT RUN" in md
    assert "- S4:" in md and "- S4: NOT RUN" not in md
    assert len(fs.read_trials(out / "cases.csv")) == 2
