"""The evaluation report (tools/fit_report.py): parsers, measures, verdicts."""

import json
import sys
from pathlib import Path

import pytest

_TOOLS = Path(__file__).resolve().parent.parent / "tools"
sys.path.insert(0, str(_TOOLS))
import fit_report as fr  # noqa: E402

BASE = Path("/home/mjh/hamsci/tasks/hfdl-timing/fit-eval/baseline")
needs_baseline = pytest.mark.skipif(not BASE.exists(), reason="devbox baselines")


@needs_baseline
def test_parse_jumprule_baseline():
    out = fr.parse_jumprule((BASE / "jumprule.txt").read_text())
    assert out["Riverhead"]["false_jumps"] == 141        # 70 + 70 + 1
    assert out["Riverhead"]["rsd_l1"] == 0.15
    assert out["Molokai"]["false_jumps"] == 57
    assert out["Molokai"]["rsd_l1"] == 0.23


@needs_baseline
def test_parse_check4b_baseline():
    out = fr.parse_check4b((BASE / "check4b.txt").read_text())
    assert out["ac0g-nd"]["p95"] == 4.90
    assert out["ac0g-nd"]["rsd"] == 0.65
    assert out["b4"]["p95"] == 5.29
    assert out["wb6cxc"]["rsd"] == 0.91                  # the uncal line, not cal


def test_parse_crossview():
    text = ("\nlatency 1 frames\n"
            "  b4      ->k3lr     6661: n  3621  path diff  -4.20 ms  robust sd  1.37  <1ms 0.52\n"
            "\nlatency 19 frames\n"
            "  b4      ->k3lr     6661: n  3000  path diff  -4.10 ms  robust sd  2.00  <1ms 0.30\n")
    out = fr.parse_crossview(text)
    assert out[(1, "b4", "k3lr", "6661")] == {"n": 3621, "path_diff_ms": -4.20,
                                              "rsd_ms": 1.37, "within_1ms": 0.52}
    assert out[(19, "b4", "k3lr", "6661")]["n"] == 3000


def _row(station="b4", delta=None, sigma=None, delay=0.1, sig=1e-5, t=1000.0,
         gs=4, freq=6661, paths=None, **kw):
    r = dict(station=station, found=True, split_delta_s=delta, split_sigma_s=sigma,
             delay_s=delay, delay_sigma_s=sig, nominal_utc=t, gs_id=gs,
             gs_name="Riverhead, New York" if gs == 4 else "San Francisco, California",
             freq_khz=freq, paths=json.dumps(paths) if paths else "[]")
    r.update(kw)
    return r


def test_honesty_on_known_rows():
    # split deltas of exactly 2 sigma and 0 sigma: rms = sqrt((4 + 0) / 2)
    rows = [_row(delta=2e-5, sigma=1e-5), _row(delta=0.0, sigma=1e-5, t=1032.0),
            _row(delta=None, sigma=None, t=1064.0),
            _row(station="k3lr", delta=1e-5, sigma=1e-5)]
    h = fr.honesty(rows, synthetic=1.02)
    assert h["split"]["b4"]["rms"] == pytest.approx(2 ** 0.5)
    assert h["split"]["b4"]["n"] == 2
    assert h["split"]["b4"]["robust"] == pytest.approx(1.4826)       # median |z| = 1
    assert h["split"]["k3lr"]["rms"] == pytest.approx(1.0)
    assert h["synthetic"] == 1.02
    # t6_literal: the row against the median of its neighbours within 5 min
    rows = [_row(delay=0.1000, t=1000.0 + 30 * i) for i in range(5)]
    rows.append(_row(delay=0.1001, t=1100.0, sig=5e-5))         # 100 us off, sigma 50 us
    t6 = fr.honesty(rows)["t6_literal"]["b4"]
    assert t6["n"] == 6
    assert t6["rms"] == pytest.approx((4 / 6) ** 0.5)


def test_t6_literal_excludes_self_and_other_frequencies():
    rows = [_row(delay=0.1, t=1000.0 + 30 * i, sig=1e-5) for i in range(4)]
    rows.append(_row(delay=9.9, t=1050.0, freq=8912, sig=1e-5))    # other frequency
    rows.append(_row(delay=0.1002, t=1060.0, sig=1e-4))
    t6 = fr.honesty(rows)["t6_literal"]["b4"]
    assert t6["n"] == 5                                    # lone 8912 row has no neighbours
    # last row: neighbours all 0.1, error 200 us, sigma 100 us -> z = 2
    assert t6["rms"] == pytest.approx((2.0 ** 2 / 5) ** 0.5)


def _two(rel, **kw):
    return _row(paths=[dict(rel_delay_s=0.0), dict(rel_delay_s=rel)], **kw)


def test_spacing_on_known_rows():
    night = 1794200000.0
    rows = [_two(0.0010, t=night + 30 * i) for i in range(6)]
    rows += [_two(0.0010 + (1e-5 if i % 2 else -1e-5), t=night + 200 + 30 * i)
             for i in range(6)]
    rows.append(_row(t=night))                                  # one path: ignored
    out = fr.spacing_stability(rows)
    ser = [o for o in out if o["kind"] == "series"]
    assert len(ser) == 1
    assert ser[0]["n"] == 12
    assert ser[0]["median_s"] == pytest.approx(0.0010, abs=1e-9)
    assert ser[0]["rsd_s"] < 2e-5
    assert ser[0]["station"] == "b4" and ser[0]["gs"] == 4 and ser[0]["freq_khz"] == 6661


def test_spacing_pairs_need_close_midpoints():
    night = 1794200000.0
    here = {"b4": (38.5, -92.0), "near": (38.6, -92.1), "far": (45.0, -75.0)}
    rows = []
    for st, rel in (("b4", 0.0010), ("near", 0.00104), ("far", 0.0030)):
        rows += [_two(rel, station=st, t=night + 30 * i) for i in range(6)]
    out = fr.spacing_stability(rows, stations=here)
    pairs = [o for o in out if o["kind"] == "pair"]
    assert len(pairs) == 1
    assert {pairs[0]["a"], pairs[0]["b"]} == {"b4", "near"}
    assert abs(pairs[0]["diff_s"]) == pytest.approx(4e-5, abs=1e-9)
    assert pairs[0]["midpoint_km"] < 250


def _sf(key, frame, delay, st="b4", freq=13276, found=True):
    return dict(window_key=key, station=st, gs_name="San Francisco, California",
                gs_id=1, freq_khz=freq, nominal_utc=32.0 * frame + 5, found=found,
                delay_counter_s=delay, delay_s=delay)


def test_san_francisco_labels():
    # frames 10..13.  v2 steps: 10->11 +3 ms (fit also +3: keying/path),
    # 11->12 +2 ms (fit flat: mode hop), 12->13 +0.5 ms (under 1 ms: not a step)
    v2 = [_sf("a", 10, 0.0100), _sf("b", 11, 0.0130), _sf("c", 12, 0.0150),
          _sf("d", 13, 0.0155)]
    fit = [_sf("a", 10, 0.0100), _sf("b", 11, 0.0130), _sf("c", 12, 0.0131),
           _sf("d", 13, 0.0136)]
    out = fr.san_francisco(v2, fit)
    assert out["b4"]["steps"] == 2
    assert out["b4"]["mode hop"] == 1
    assert out["b4"]["keying or path"] == 1
    # a gap in the frame numbers is not a consecutive pair
    out = fr.san_francisco([_sf("a", 10, 0.0), _sf("b", 12, 0.02)],
                           [_sf("a", 10, 0.0), _sf("b", 12, 0.02)])
    assert out.get("b4", {"steps": 0})["steps"] == 0


def test_san_francisco_ignores_other_ground_stations():
    r = _sf("a", 10, 0.0)
    r2 = _sf("b", 11, 0.02)
    for x in (r, r2):
        x["gs_name"], x["gs_id"] = "Riverhead, New York", 4
    assert fr.san_francisco([r, r2], [r, r2]) == {}


def test_verdict_marks_just_inside_and_outside():
    assert fr.verdict_false_jumps(100, 50)
    assert not fr.verdict_false_jumps(100, 51)
    assert fr.verdict_p95(5.0, 4.99)
    assert not fr.verdict_p95(5.0, 5.0)
    assert fr.verdict_no_worse(1.0, 1.05)
    assert not fr.verdict_no_worse(1.0, 1.0501)
    assert fr.verdict_honesty(0.7) and fr.verdict_honesty(1.5)
    assert not fr.verdict_honesty(0.699) and not fr.verdict_honesty(1.501)
    assert not fr.verdict_honesty(None)


def _measures(**over):
    m = dict(
        false_jumps={"Riverhead": dict(v2=141, fit=70), "Molokai": dict(v2=57, fit=28)},
        p95={"b4": dict(v2=5.3, fit=5.0), "ac0g-nd": dict(v2=4.9, fit=4.8)},
        rsd={"b4": dict(v2=0.62, fit=0.64), "ac0g-nd": dict(v2=0.65, fit=0.60)},
        keying={"Riverhead": dict(v2=0.15, fit=0.15), "Molokai": dict(v2=0.23, fit=0.24)},
        check3={(4, "ac0g-nd", "b4"): dict(v2=(0.5e-3, 100), fit=(0.5e-3, 100)),
                (1, "ac0g-nd", "b4"): dict(v2=(0.5e-3, 100), fit=(0.9e-3, 100)),
                (4, "b4", "k3lr"): dict(v2=(0.5e-3, 49), fit=(0.9e-3, 49))},
        honesty={"split": {"b4": dict(rms=1.0, n=10)}, "synthetic": 1.0},
    )
    m.update(over)
    return m


def test_verdicts():
    v = fr.verdicts(_measures())
    assert v["false_jumps"] == {"Riverhead": "pass", "Molokai": "pass"}
    assert v["p95"] == {"b4": "pass", "ac0g-nd": "pass"}
    assert v["rsd"] == {"b4": "pass", "ac0g-nd": "pass"}      # 0.64 <= 0.62 * 1.05
    assert v["keying"] == {"Riverhead": "pass", "Molokai": "pass"}
    assert v["check3"][(4, "ac0g-nd", "b4")] == "pass"
    assert v["check3"][(1, "ac0g-nd", "b4")] == "not scored"   # San Francisco
    assert v["check3"][(4, "b4", "k3lr")] == "n < 50"
    assert v["honesty"] == {"split:b4": "pass", "synthetic": "pass"}
    assert v["overall"]["fail"] == 0


def test_verdicts_outside():
    m = _measures(
        false_jumps={"Riverhead": dict(v2=141, fit=71)},
        p95={"b4": dict(v2=5.3, fit=5.3)},
        rsd={"b4": dict(v2=0.62, fit=0.66)},
        keying={"Molokai": dict(v2=0.23, fit=0.25)},
        honesty={"split": {"b4": dict(rms=1.6, n=10)}, "synthetic": 0.6})
    v = fr.verdicts(m)
    assert v["false_jumps"]["Riverhead"] == "fail"
    assert v["p95"]["b4"] == "fail"
    assert v["rsd"]["b4"] == "fail"
    assert v["keying"]["Molokai"] == "fail"
    assert v["honesty"] == {"split:b4": "fail", "synthetic": "fail"}
    assert v["overall"]["fail"] >= 6


def test_load_rows_dedups_by_window_key(tmp_path):
    p = tmp_path / "x.fit.jsonl"
    lines = [dict(window_key="k1", a=1), dict(window_key="k2", a=2), dict(window_key="k1", a=3)]
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n{torn")
    rows, dups, bad = fr.load_rows_dedup(p)
    assert dups == 1 and bad == 1
    assert {r["window_key"]: r["a"] for r in rows} == {"k1": 3, "k2": 2}   # last wins
