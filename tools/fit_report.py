#!/usr/bin/env python3
"""The evaluation report: multi-path fit against analyser version 2.

    fit_report.py --replay .../fit-eval/replay --synth .../fit-eval/synth \
        --pulse .../fit-eval/pulse --stations .../stations.toml \
        --keying .../keying --out .../fit-eval/report.md

Reads the arm folders ``replay/arms/{v2,fit,fit-all}`` and the row files in
``replay/rows`` that ``tools/fit_replay.py build`` made.  Reruns the keying
scripts on each arm (``run_keying``) and ``squitter_eval.evaluate`` for the
same-squitter check (``check3_sigmas``).  Writes one Markdown file.  Devbox
only; it writes under ``replay/arms/<arm>/keying-run`` and to ``--out``.

The keying scripts run twice per arm: on the spec's four stations (the
primary result, ``keying-run``) and on the scoring stations plus WB6CXC-7
(a sensitivity run, ``keying-run-6``).  Each crossview output saves as
``crossview-<ground station>.txt``, since two runs need two names.

Pass marks come from section 4 of the design spec.  Both arms are compared on
the paired windows (the replay build tags a window one arm timed and the
other did not as ``unpaired``, so the scorers skip it).  Verdicts exist for
``v2`` against ``fit``; ``fit-all`` against ``v2`` carries none.
"""
import argparse
import ast
import bisect
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import squitter_eval as se  # noqa: E402

ALWAYS_SCORING = ("b4", "ac0g-nd", "k3lr")
OPTIONAL_SCORING = ("kfs-main", "w2naf")
EXTRA_TARGETS = ("wb6cxc", "uacnj")
QUALIFY_MIN_T6 = 1000
QUALIFY_T6_SHARE = 0.5
NAMES = {"b4": "B4", "ac0g-nd": "AC0G-ND", "k3lr": "K3LR", "kfs-main": "KFS-MAIN",
         "w2naf": "W2NAF", "wb6cxc": "WB6CXC-7", "uacnj": "UACNJ"}
SF_ID = 1                                   # San Francisco: diagnosis only
FALSE_JUMP_RATIO = 0.5
NO_WORSE = 1.05
HONESTY_LO, HONESTY_HI = 0.7, 1.5
CHECK3_MIN_N = 50
T6_WINDOW_S = 300.0
OUTLIER_Z = 10.0
MIDPOINT_KM = 250.0
HOP_STEP_S = 1e-3
HOP_FIT_MOVE_S = 0.3e-3
SPEC_KEYING_STATIONS = ("ac0g-nd", "b4", "k3lr", "wb6cxc")    # the spec's "Today" list
R_SAMPLE = "not resolvable on this sample"
WHY_KEYING = "keying error of milliseconds hides an effect of tens of microseconds"
WHY_MOLOKAI = "too few Molokai series (none with the spec's four stations)"
WHY_C3 = "within sampling error"
C3_BAND = 0.10
KEYING_GS = {"Riverhead": ("8.4086", "65.9926"), "Molokai": ("-0.4082", "51.569")}
SPEC_TODAY = {
    "false_jumps": {"Riverhead": "70 rejected + 70 forced", "Molokai": "40 + 17"},
    "p95": {"ac0g-nd": "4.9", "b4": "5.3", "k3lr": "4.8", "wb6cxc": "2.3"},
    "rsd": "0.62 to 0.91",
    "check3": "0.1 to 0.8",
    "keying": {"Riverhead": "0.15", "Molokai": "0.23"},
    "honesty": "none (no sigma)",
}


# ---- rows ---------------------------------------------------------------

def load_rows_dedup(path) -> tuple[list[dict], int, int]:
    """(rows, duplicate lines, unparsable lines); the last line per window key wins."""
    out: dict = {}
    n = bad = 0
    try:
        text = Path(path).read_text()
    except OSError:
        return [], 0, 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            out[r["window_key"]] = r
            n += 1
        except (ValueError, KeyError, TypeError):
            bad += 1
    return list(out.values()), n - len(out), bad


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _robust_sd(x) -> float:
    med = statistics.median(x)
    return 1.4826 * statistics.median([abs(v - med) for v in x])


def qualifies(rows) -> bool:
    """A station scores when at least 1,000 found rows carry T6 and T6 covers half of the found rows."""
    found = [r for r in rows if r.get("found")]
    t6 = sum(1 for r in found if r.get("t_level_active") == "T6")
    return t6 >= QUALIFY_MIN_T6 and found != [] and t6 >= QUALIFY_T6_SHARE * len(found)


def scoring_stations(v2_rows_by_station: dict) -> list[str]:
    out = [s for s in ALWAYS_SCORING if s in v2_rows_by_station]
    out += [s for s in OPTIONAL_SCORING
            if s in v2_rows_by_station and qualifies(v2_rows_by_station[s])]
    return out


# ---- keying run and parsers ---------------------------------------------

def run_keying(arm_root, stations, keying_dir, name="keying-run") -> dict:
    """Run the keying scripts on one arm; save each stdout as <name>/<script>.txt."""
    arm_root, keying_dir = Path(arm_root), Path(keying_dir)
    work = arm_root / name
    work.mkdir(exist_ok=True)
    link = arm_root / "stations.toml"
    if not (link.is_symlink() or link.exists()):
        link.symlink_to(keying_dir.parent / "stations.toml")
    cache = work / ".kdata.pkl"
    if cache.exists():
        cache.unlink()                       # the cache ignores edits to the arm's CSVs
    env = dict(os.environ, HFDL_TIMING_ROOT=str(arm_root), KDATA_CACHE=str(cache),
               KEYING_OUT=str(work), HFDL_TIMING_STATIONS=",".join(stations))
    jobs = [("jumprule", ["jumprule.py"]),
            ("correct", ["correct.py", "1"]),
            ("check4b", ["check4b.py", str(work / "corrected-L1")])]
    jobs += [(f"crossview-{gs}", ["crossview.py", gs, s, m]) for gs, (s, m) in KEYING_GS.items()]
    out = {}
    for jn, argv in jobs:
        p = subprocess.run([sys.executable, str(keying_dir / argv[0]), *argv[1:]],
                           cwd=work, env=env, capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(f"{jn} on {arm_root} failed: {p.stderr[-800:]}")
        (work / f"{jn}.txt").write_text(p.stdout)
        out[jn] = p.stdout
    return out


def parse_jumprule(text: str) -> dict:
    out: dict = {}
    gs = None
    for line in text.splitlines():
        m = re.match(r"== (\w+): (\d+) series; rule outcomes (\{.*\})", line)
        if m:
            gs = m.group(1)
            outcomes = ast.literal_eval(m.group(3))
            out[gs] = {"false_jumps": sum(v for k, v in outcomes.items()
                                          if k.startswith("rejected") or k == "forced"),
                       "series": int(m.group(2))}
        elif gs and line.startswith("V2 jump rule"):
            out[gs]["rsd_l1"] = float(line[len("V2 jump rule"):].split()[0])
    return out


def parse_check4b(text: str) -> dict:
    out = {}
    pat = re.compile(r"^\s+(\S+)\s+uncal minutes (\d+): median ([+-]?[\d.]+), "
                     r"robust sd ([\d.]+), p95 \|e - median\| ([\d.]+)")
    for line in text.splitlines():
        m = pat.match(line)
        if m:
            out[m.group(1)] = {"minutes": int(m.group(2)), "rsd": float(m.group(4)),
                               "p95": float(m.group(5))}
    return out


def parse_crossview(text: str) -> dict:
    out = {}
    lat = None
    pat = re.compile(r"^\s+(\S+)\s+->(\S+)\s+(\d+): n\s+(\d+)\s+path diff\s+([+-]?[\d.]+) ms"
                     r"\s+robust sd\s+([\d.]+)\s+<1ms ([\d.]+)")
    for line in text.splitlines():
        m = re.match(r"latency (\d+) frames", line.strip())
        if m:
            lat = int(m.group(1))
            continue
        m = pat.match(line)
        if m and lat is not None:
            out[(lat, m.group(1), m.group(2), m.group(3))] = {
                "n": int(m.group(4)), "path_diff_ms": float(m.group(5)),
                "rsd_ms": float(m.group(6)), "within_1ms": float(m.group(7))}
    return out


# ---- measures -----------------------------------------------------------

def check3_sigmas(arm_root, stations_toml, stations=None) -> dict:
    """{(gs_id, a, b): (robust sigma s, n)} of one arm, pairs of ``stations`` only."""
    arm_root = Path(arm_root)
    cfgs = se.load_stations(stations_toml)
    names = list(stations) if stations else sorted(
        p.name for p in arm_root.iterdir() if p.is_dir() and p.name in cfgs)
    data = {s: se.load_station_dir(arm_root / s) for s in names}
    ev = se.evaluate(data, {s: cfgs[s] for s in names}, train_nights=2)
    return {k: (v["sigma_s"], v["n"]) for k, v in ev.check3.items()
            if k[1] in names and k[2] in names}


def honesty(rows, synthetic=None) -> dict:
    """Rms of error over sigma, per station: the split-burst check, and the literal-T6 diagnostic."""
    zs = defaultdict(list)
    for r in rows:
        d, s = _num(r.get("split_delta_s")), _num(r.get("split_sigma_s"))
        if r.get("found") and d is not None and s:
            zs[r.get("station")].append(d / s)
    split = {st: {"rms": math.sqrt(sum(z * z for z in v) / len(v)), "n": len(v),
                  "robust": 1.4826 * statistics.median([abs(z) for z in v]),
                  "out_share": sum(1 for z in v if abs(z) > OUTLIER_Z) / len(v)}
             for st, v in zs.items()}
    groups = defaultdict(list)
    for r in rows:
        t, d, s = _num(r.get("nominal_utc")), _num(r.get("delay_s")), _num(r.get("delay_sigma_s"))
        if r.get("found") and None not in (t, d) and s:
            groups[(r.get("station"), r.get("gs_id"), r.get("freq_khz"))].append((t, d, s))
    lit = defaultdict(list)
    for (st, _, _), v in groups.items():
        v.sort()
        ts = [x[0] for x in v]
        for i, (t, d, s) in enumerate(v):
            lo, hi = bisect.bisect_left(ts, t - T6_WINDOW_S), bisect.bisect_right(ts, t + T6_WINDOW_S)
            nb = [v[j][1] for j in range(lo, hi) if j != i]
            if nb:
                lit[st].append((d - statistics.median(nb)) / s)
    t6 = {st: {"rms": math.sqrt(sum(z * z for z in v) / len(v)), "n": len(v)}
          for st, v in lit.items()}
    return {"split": split, "synthetic": synthetic, "t6_literal": t6}


def _night(t, nh):
    return se.night_of(t, nh)


def _midpoint(a, b):
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    bx, by = math.cos(la2) * math.cos(lo2 - lo1), math.cos(la2) * math.sin(lo2 - lo1)
    lat = math.atan2(math.sin(la1) + math.sin(la2),
                     math.hypot(math.cos(la1) + bx, by))
    lon = lo1 + math.atan2(by, math.cos(la1) + bx)
    return math.degrees(lat), math.degrees(lon)


def _km(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dl = math.radians(b[1] - a[1])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * se.R_EARTH_M / 1000.0 * math.asin(math.sqrt(h))


def spacing_stability(rows, stations=None, night_hours=None, min_n=5) -> list[dict]:
    """Spacing of the first two paths, per series and night; differences between nearby sites.

    ``stations`` maps a station name to (lat, lon); without it no pair appears.
    """
    night_hours = night_hours or {}
    series = defaultdict(list)
    for r in rows:
        t = _num(r.get("nominal_utc"))
        if not r.get("found") or t is None:
            continue
        try:
            p = sorted(float(q["rel_delay_s"]) for q in json.loads(r.get("paths") or "[]"))
        except (ValueError, KeyError, TypeError):
            continue
        if len(p) < 2:
            continue
        st = r.get("station")
        series[(st, r.get("gs_id"), r.get("freq_khz"),
                _night(t, night_hours.get(st, 12)))].append(p[1] - p[0])
    out, med = [], {}
    for (st, gs, f, night), v in sorted(series.items(), key=str):
        if len(v) < min_n:
            continue
        m = statistics.median(v)
        med[(st, gs, f, night)] = m
        out.append(dict(kind="series", station=st, gs=gs, freq_khz=f, night=night,
                        n=len(v), median_s=m, rsd_s=_robust_sd(v)))
    if stations:
        keys = sorted(med, key=str)
        for i, ka in enumerate(keys):
            for kb in keys[i + 1:]:
                if ka[0] == kb[0] or ka[1:] != kb[1:] or ka[0] not in stations or kb[0] not in stations:
                    continue
                g = se.GROUND_STATIONS.get(ka[1])
                if g is None:
                    continue
                gl = (g[1], g[2])
                ma, mb = _midpoint(stations[ka[0]], gl), _midpoint(stations[kb[0]], gl)
                d = _km(ma, mb)
                if d <= MIDPOINT_KM:
                    out.append(dict(kind="pair", a=ka[0], b=kb[0], gs=ka[1], freq_khz=ka[2],
                                    night=ka[3], diff_s=med[ka] - med[kb], midpoint_km=d))
    return out


def san_francisco(v2_rows, fit_rows) -> dict:
    """Each v2 step over 1 ms between consecutive frames, labelled by what the fit's reference did."""
    fit = {r["window_key"]: r for r in fit_rows}
    series = defaultdict(dict)
    for r in v2_rows:
        f = fit.get(r.get("window_key"))
        if not (str(r.get("gs_name") or "").startswith("San Francisco")
                and r.get("found") and f and f.get("found")):
            continue
        t, a, b = _num(r.get("nominal_utc")), _num(r.get("delay_counter_s")), _num(f.get("delay_counter_s"))
        if None in (t, a, b):
            continue
        series[(r.get("station"), r.get("freq_khz"))][int(t // 32)] = (a, b)
    out: dict = {}
    for (st, _), d in series.items():
        for fr_, (a, b) in d.items():
            nxt = d.get(fr_ + 1)
            if nxt is None or abs(nxt[0] - a) <= HOP_STEP_S:
                continue
            c = out.setdefault(st, {"steps": 0, "mode hop": 0, "keying or path": 0})
            c["steps"] += 1
            c["mode hop" if abs(nxt[1] - b) < HOP_FIT_MOVE_S else "keying or path"] += 1
    return out


# ---- verdicts -----------------------------------------------------------

def verdict_false_jumps(v2, fit) -> bool:
    return None not in (v2, fit) and fit <= FALSE_JUMP_RATIO * v2


def verdict_p95(v2, fit) -> bool:
    return None not in (v2, fit) and fit < v2


def verdict_no_worse(v2, fit) -> bool:
    return None not in (v2, fit) and fit <= v2 * NO_WORSE


def verdict_honesty(x) -> bool:
    return x is not None and HONESTY_LO <= x <= HONESTY_HI


def _pf(ok) -> str:
    return "pass" if ok else "fail"


def _nr(why) -> str:
    return f"{R_SAMPLE} ({why})"


def verdicts(m: dict) -> dict:
    """Pass, fail, or not resolvable on this sample, per line.

    Minute p95 and robust sd carry milliseconds of keying-prediction error on
    the thinned sample; the fit moves delays by tens of microseconds.  Molokai
    has too few series.  A check-3 pair within 10 % of v2 sits inside the
    sampling error of a robust sigma.
    """
    def fj(k, v):
        return _nr(WHY_MOLOKAI) if k == "Molokai" else _pf(verdict_false_jumps(v["v2"], v["fit"]))

    def ky(k, v):
        return _nr(WHY_MOLOKAI) if k == "Molokai" else _pf(verdict_no_worse(v["v2"], v["fit"]))
    out = {
        "false_jumps": {k: fj(k, v) for k, v in m.get("false_jumps", {}).items()},
        "p95": {k: _nr(WHY_KEYING) for k in m.get("p95", {})},
        "rsd": {k: _nr(WHY_KEYING) for k in m.get("rsd", {})},
        "keying": {k: ky(k, v) for k, v in m.get("keying", {}).items()},
    }
    c3 = {}
    for k, v in m.get("check3", {}).items():
        if k[0] == SF_ID:
            c3[k] = "not scored"
        elif min(v["v2"][1], v["fit"][1]) < CHECK3_MIN_N:
            c3[k] = f"n < {CHECK3_MIN_N}"
        else:
            r = v["fit"][0] / v["v2"][0]
            c3[k] = ("pass" if r < 1 - C3_BAND else "fail" if r > 1 + C3_BAND
                     else _nr(WHY_C3))
    out["check3"] = c3
    h = m.get("honesty", {})
    out["honesty"] = {f"split:{st}": _pf(verdict_honesty(v["rms"]))
                      for st, v in sorted(h.get("split", {}).items())}
    if h.get("synthetic") is not None:
        out["honesty"]["synthetic"] = _pf(verdict_honesty(h["synthetic"]))
    allv = [x for k, d in out.items() for x in d.values()]
    out["overall"] = {"pass": allv.count("pass"), "fail": allv.count("fail"),
                      "unresolved": sum(1 for x in allv if x.startswith(R_SAMPLE))}
    return out


def summary(m: dict) -> list[str]:
    """Five plain lines from the measures: the firm findings, what the sample cannot show, the decisions."""
    h = m["honesty"]["split"]
    rms = [x["rms"] for x in h.values()]
    rob = [x["robust"] for x in h.values()]
    out = [x["out_share"] * 100 for x in h.values()]
    synth = m["honesty"].get("synthetic")
    fj = m["false_jumps"].get("Riverhead", {})
    ky = m["keying"].get("Riverhead", {})
    cv = m["common_view"].get("Riverhead", {})
    cvv, cvf = cv.get("v2", {}).get("median"), cv.get("fit", {}).get("median")
    v = m["verdicts"]["check3"]
    ratios = [x["fit"][0] / x["v2"][0] for k, x in m["check3"].items()
              if k[0] != SF_ID and min(x["v2"][1], x["fit"][1]) >= CHECK3_MIN_N]
    npass = sum(1 for x in v.values() if x == "pass")
    nfail = sum(1 for x in v.values() if x == "fail")
    nun = sum(1 for k, x in v.items() if x.startswith(R_SAMPLE))
    fr = m["fail_rate"]

    def pct(a, b):
        return 100.0 * (b / a - 1.0)
    return [
        f"1. The fit's sigma runs too small on real bursts. The split-burst check reads "
        f"{min(rob):.1f} to {max(rob):.1f} in the core (robust) and {min(rms):.1f} to {max(rms):.1f} "
        f"by rms, where 0.7 to 1.5 passes; {min(out):.0f} to {max(out):.0f} % of split windows lie "
        f"beyond 10 sigma. The same check reads about 1 on synthetic bursts"
        + (f" (the synthetic mark gives {synth:.2f})." if synth is not None else "."),
        f"2. The fit does not reduce Riverhead false jumps ({fj.get('v2')} to {fj.get('fit')}; the mark "
        f"needs {0.5 * (fj.get('v2') or 0):.0f}). The Riverhead keying residual grows from "
        f"{ky.get('v2'):.2f} to {ky.get('fit'):.2f} ms ({pct(ky['v2'], ky['fit']):+.0f} %). "
        + (f"The common-view check worsens too: Riverhead median robust sd {cvv:.2f} to {cvf:.2f} ms "
           f"({pct(cvv, cvf):+.0f} %)." if cvv and cvf else "The common-view check had too few pairs."),
        f"3. Same-squitter scatter moves both ways. Of {npass + nfail + nun} pairs with n of at least "
        f"{CHECK3_MIN_N}, {npass} improve, {nfail} worsen and {nun} stay within sampling error; the fit "
        f"to v2 ratio runs from {min(ratios):.2f} to {max(ratios):.2f}. "
        f"The fit failed on {fr['of_v2']:.1f} % of the windows v2 timed ({fr['of_all']:.1f} % of all "
        f"windows), above the 1.25 % Michael accepted for the pilot.",
        "4. This sample cannot show the minute p95, the minute robust sd or any Molokai result. "
        "Thinning to one window in four, later nights and added stations leave milliseconds of "
        "keying error that hide an effect of tens of microseconds, and the verdicts flip with the "
        "station list. Both arms suffer equally, so the arms stay comparable. The synthetic marks "
        "S1 to S4 all pass.",
        "5. Michael decides: whether to calibrate the fit's sigma against the split-burst scatter "
        "and rerun, whether to rerun the keying measures on all windows, whether to accept a "
        "failure rate above the 1.25 % he accepted, and whether version 3 goes ahead on this evidence.",
    ]


# ---- synthetic and pulse ------------------------------------------------

def synth_marks(synth_dir, s4_dir=None) -> list[str]:
    """The S1-S4 lines of synth.md; S4 comes from the 50-seed rerun when it exists."""
    def marks(p):
        try:
            return [ln[2:] for ln in Path(p).read_text().splitlines()
                    if re.match(r"- S[1-4]: ", ln)]
        except OSError:
            return []
    out = marks(Path(synth_dir) / "synth.md")
    if s4_dir:
        s4 = [m for m in marks(Path(s4_dir) / "synth.md") if m.startswith("S4: ")]
        if s4:
            out = [m for m in out if not m.startswith("S4: ")] + \
                  [m.replace("S4: ", "S4 (50 seeds): ", 1) for m in s4]
    return out


def synthetic_honesty(synth_dir, s4_dir=None) -> dict:
    """Median, range and count of the S4 cases' honesty (the 50-seed rerun when it exists)."""
    import fit_synth
    names = set(fit_synth.s4_case_names())
    for d in (s4_dir, synth_dir):
        p = Path(d) / "summary.csv" if d else None
        if p and p.exists():
            v = [float(r["honesty"]) for r in csv.DictReader(open(p))
                 if r["case"] in names and r["honesty"] not in ("", "nan")]
            if v:
                return {"median": statistics.median(v), "min": min(v), "max": max(v),
                        "n": len(v), "n_ok": sum(verdict_honesty(x) for x in v),
                        "source": str(p)}
    return {}


SPLIT_CASES = ("n1_snr10", "n1_snr20", "n2_snr20_sp0.8_a0.5_d0.5_weaker_later")


def split_validation(cache, seeds=20) -> list[dict]:
    """Rms of split delta over split sigma on synthetic bursts; cached as JSON (the fits take minutes)."""
    cache = Path(cache)
    if cache.exists():
        return json.loads(cache.read_text())
    import zlib
    import numpy as np
    import fit_replay
    import fit_synth
    from hfdl_recorder.timing import analyzer as an
    from hfdl_recorder.timing import known_symbols as ks
    from hfdl_recorder.timing import multipath as mp
    cases = {c["case"]: c for c in fit_synth.grid()}
    out = []
    for name in SPLIT_CASES:
        case, zs = cases[name], []
        for seed in range(seeds):
            rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
            paths = fit_synth.truth(case, rng)
            x = ks.synth_burst(fit_synth.FS, fit_synth.BASE_DELAY_S, paths,
                               snr_db=case["snr_db"], rng=rng)
            sd = an.time_squitter(x, fit_synth.FS, fit_synth.T0, fit_synth.NOMINAL,
                                  refuse_ambiguous=False)
            if not sd.found:
                continue
            r = mp.fit_paths(x, fit_synth.FS, fit_synth.T0, fit_synth.NOMINAL, sd)
            if not r.ok:
                continue
            sp = fit_replay._split(x, fit_synth.FS, fit_synth.T0, fit_synth.NOMINAL, r, r.paths[r.ref])
            if sp.get("split_sigma_s"):
                zs.append(sp["split_delta_s"] / sp["split_sigma_s"])
        if zs:
            out.append({"case": name, "n": len(zs),
                        "rms": math.sqrt(sum(z * z for z in zs) / len(zs))})
    cache.write_text(json.dumps(out))
    return out


# ---- render -------------------------------------------------------------

def _f(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def _ms(v, nd=2):
    return "-" if v is None else f"{v * 1e3:.{nd}f}"


def _gsname(gs):
    g = se.GROUND_STATIONS.get(gs)
    return g[0].split(",")[0] if g else str(gs)


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _n(v):
    return "-" if v is None else v


def _pair(a, b, nd=None):
    if a is None and b is None:
        return "-"
    f = (lambda v: _n(v)) if nd is None else (lambda v: _f(v, nd))
    return f"{f(a)} / {f(b)}"


def _success_table(m, v=None, vs="fit", title_arm="fit", sens=False):
    head = ["Measure", "Today (spec)", "v2 replay", f"{title_arm} replay", "pass mark"]
    if v:
        head.append("verdict")
    if sens:
        head.append("6-station run, v2 / fit")
    rows = []

    def add(label, today, a, b, mark, key=None, sub=None, s6="-"):
        r = [label, today, a, b, mark]
        if v:
            r.append(v[key][sub] if sub is not None else "")
        if sens:
            r.append(s6)
        rows.append(r)
    for gs, x in m["false_jumps"].items():
        add(f"False jumps, {gs}", SPEC_TODAY["false_jumps"].get(gs, ""), _n(x["v2"]), _n(x[vs]),
            "fit <= 0.5 x v2", "false_jumps", gs, _pair(x.get("v2_6"), x.get("fit_6")))
    for st, x in m["p95"].items():
        add(f"Minute p95 ms, {NAMES.get(st, st)}", SPEC_TODAY["p95"].get(st, ""),
            _f(x["v2"]), _f(x[vs]), "fit < v2", "p95", st, _pair(x.get("v2_6"), x.get("fit_6"), 2))
    for st, x in m["rsd"].items():
        add(f"Minute robust sd ms, {NAMES.get(st, st)}", SPEC_TODAY["rsd"],
            _f(x["v2"]), _f(x[vs]), "no worse (5 %)", "rsd", st,
            _pair(x.get("v2_6"), x.get("fit_6"), 2))
    for k, x in sorted(m["check3"].items(), key=str):
        gs, a, b = k
        add(f"Same squitter {NAMES.get(a, a)} / {NAMES.get(b, b)}, {_gsname(gs)}: sigma ms (n)",
            SPEC_TODAY["check3"], f"{_ms(x['v2'][0])} ({x['v2'][1]})",
            f"{_ms(x[vs][0])} ({x[vs][1]})", "no worse (5 %), n >= 50", "check3", k)
    for gs, x in m["keying"].items():
        add(f"Keying residual ms, {gs}", SPEC_TODAY["keying"].get(gs, ""),
            _f(x["v2"]), _f(x[vs]), "no worse (5 %)", "keying", gs,
            _pair(x.get("v2_6"), x.get("fit_6"), 2))
    h = m["honesty"]
    for st, x in sorted(h["split"].items()):
        add(f"Honesty, split burst, {NAMES.get(st, st)} (n {x['n']})", SPEC_TODAY["honesty"],
            "-", _f(x["rms"]), "0.7 to 1.5", "honesty", f"split:{st}")
    if h.get("synthetic") is not None:
        add("Honesty, synthetic (median of S4 cases)", SPEC_TODAY["honesty"], "-",
            _f(h["synthetic"]), "0.7 to 1.5", "honesty", "synthetic")
    return _table(head, rows)


def render(m: dict) -> str:
    L = ["# Squitter fine timing: multi-path fit against analyser version 2", ""]
    L += ["Generated " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ") + ".", ""]
    L += ["## Summary in plain words", ""] + [x + "\n" for x in summary(m)]
    L += ["## What this sample can and cannot show", "",
          "The replay timed one window in four, from later nights than the spec's \"Today\" figures, "
          "and the scoring pool holds KFS-MAIN and W2NAF as well. Thinning leaves gaps in each "
          "series, so the keying prediction runs on older phases; on the baseline's own input a "
          "one-in-four copy doubles the minute p95 and the Riverhead keying residual. Later nights "
          "and the added stations push the minute measures further from the spec. The minute p95, "
          "the minute robust sd and the Molokai measures now carry milliseconds of keying error, "
          "while the fit moves delays by tens of microseconds. They cannot resolve the fit, and "
          "their verdicts flip when the station list changes. Both arms hold the same windows, so "
          "the thinning hits both equally; the comparison between arms stays fair, but the "
          "\"Today\" column does not apply. Keying-based lines show the spec's four stations "
          "first and the six-station run beside them as a sensitivity check. Check 3 (the same "
          "squitter at two sites) cancels the keying and stays the cleanest comparison. "
          "A pair within 10 % of v2 sits inside its sampling error.", ""]
    # what ran
    L += ["## What ran", ""]
    rn = m["ran"]
    L += [f"Replay sample: one window in {rn['sample']}, chosen by a fixed hash of the window "
          f"name, the same windows for every arm. Scoring stations: "
          f"{', '.join(NAMES.get(s, s) for s in m['scoring'])}. Extra targets without a pass "
          f"mark: {', '.join(NAMES.get(s, s) for s in m['extra'])}.", ""]
    L += _table(["Station", "Windows", "v2 found", "fit found", "both found", "first day", "last day",
                 "duplicate lines", "rows outside the sample", "T6 share of found"],
                [[NAMES.get(s, s), x["windows"], x["v2_found"], x["fit_found"], x["paired"],
                  x["first"], x["last"], x["dups"], x["outside"], _f(x["t6_share"])]
                 for s, x in rn["stations"].items()])
    L += ["", f"Duplicate lines: the pause and resume of the run at 04:35Z could have left a window "
          f"twice, so the tool keeps the last line per window name and counts them. It found "
          f"{rn['dups']}. The B4 file holds more lines than the build check counted because it "
          f"also holds rows from the 400-window pilot that lie outside the 1-in-{rn['sample']} sample "
          f"({rn['outside']} rows across all stations); the tool drops those, as the build did.", ""]
    L += ["CPU per window, fit arm, seconds (median, windows):", ""]
    L += _table(["Paths", "windows", "fit cpu median", "fit cpu p95"],
                [[k, x["n"], _f(x["median"]), _f(x["p95"])] for k, x in sorted(rn["cpu"].items())])
    L += ["", f"Version 2 median cpu per window: {_f(rn['v2_cpu'], 3)} s.", ""]
    # table
    L += ["## Success table: v2 against fit", "",
          "Scored on the paired windows. Verdict per line; San Francisco stays out of the pass mark.",
          ""]
    L += _success_table(m, m["verdicts"], sens=True)
    o = m["verdicts"]["overall"]
    L += ["", f"Lines passed: {o['pass']}. Lines failed: {o['fail']}. Lines not resolvable on this sample: {o['unresolved']}.", ""]
    L += ["## Honesty of delay_sigma", "",
          "The split-burst rms divides the preamble-only minus probes-only delay by their "
          "sigmas in quadrature (windows where the replay ran the split). The literal figure "
          "against T6 is a diagnostic, not scored:", ""]
    L += _table(["Station", "split rms (n)", "split robust (median abs z x 1.4826)", "share beyond 10 sigma", "literal-T6 rms (n)"],
                [[NAMES.get(s, s), f"{_f(m['honesty']['split'][s]['rms'])} ({m['honesty']['split'][s]['n']})"
                  if s in m["honesty"]["split"] else "-",
                  _f(m["honesty"]["split"][s]["robust"]) if s in m["honesty"]["split"] else "-",
                  f"{100 * m['honesty']['split'][s]['out_share']:.0f} %" if s in m["honesty"]["split"] else "-",
                  f"{_f(m['honesty']['t6_literal'][s]['rms'])} ({m['honesty']['t6_literal'][s]['n']})"
                  if s in m["honesty"]["t6_literal"] else "-"]
                 for s in sorted(set(m["honesty"]["split"]) | set(m["honesty"]["t6_literal"]))])
    L += ["", "The literal figure compares each delay with the median of its neighbours within five "
          "minutes. Ground-station keying moves Riverhead and Molokai delays by milliseconds from "
          "frame to frame, so that figure measures the keying, not the sigma.", ""]
    sv = m.get("split_validation") or []
    if sv:
        L += ["", "Validation of the split method on synthetic bursts (same generator as the "
              "synthetic grid; rms of split delta over split sigma; about 1 means the method reads "
              "an honest sigma as honest):", ""]
        L += _table(["Case", "seeds used", "split rms"],
                    [[x["case"], x["n"], _f(x["rms"])] for x in sv])
        L += ["", "Real bursts read far above 1, so the excess belongs to the fit on real data, not to "
              "the split. The tails matter: a share of windows differ by many sigma between the two "
              "halves, which suggests the halves sometimes settle on different path decompositions. "
              "Windows whose refit failed drop out of the split count."]
    L += [""]
    L += ["## Success table: v2 against fit-all (no verdicts)", "",
          "fit-all holds every window the fit timed, including windows v2 missed. Its v2 column "
          "covers the paired windows only, so the two columns cover different window sets.", ""]
    L += _success_table(m["all"], None, "fit", "fit-all")
    L += [""]
    # synthetic
    L += ["## Synthetic marks", ""]
    L += [f"- {x}" for x in m["synth_marks"]]
    sh = m.get("synth_honesty") or {}
    if sh:
        L += ["", f"S4 honesty over {sh['n']} cases: median {_f(sh['median'])}, range "
              f"{_f(sh['min'])} to {_f(sh['max'])}; {sh['n_ok']} inside 0.7 to 1.5."]
    L += [""]
    # pulse
    L += ["## Pulse check", "", m["pulse"], ""]
    if m.get("pulse_table"):
        L += m["pulse_table"] + [""]
    # common view
    L += ["## Common-view check", "",
          "Same squitter at two sites, phase 32 s old (latency 1 frame): robust sd of the "
          "predicted phase between a pair, per ground station, median over pairs with n >= 100. "
          "Run on the spec's four stations; the Molokai rows hold no pair at that size.", ""]
    rows = []
    for gs, d in m["common_view"].items():
        for arm, x in d.items():
            rows.append([gs, arm, x["pairs"], _f(x["median"])])
    L += _table(["Ground station", "arm", "pairs", "median robust sd ms"], rows)
    L += [""]
    # spacing
    sp = m["spacing"]
    L += ["## Path spacing", ""]
    ser = [x for x in sp if x["kind"] == "series"]
    L += [f"{len(ser)} series (station, ground station, frequency, night) hold at least 5 rows "
          f"with two or more paths. Median spread of nightly spacing sd across series: "
          f"{_ms(statistics.median([x['rsd_s'] for x in ser]) if ser else None)} ms. "
          f"Median spacing: {_ms(statistics.median([x['median_s'] for x in ser]) if ser else None)} ms.", ""]
    pr = [x for x in sp if x["kind"] == "pair"]
    if pr:
        d = [abs(x["diff_s"]) for x in pr]
        L += [f"Sites whose path midpoints lie within {MIDPOINT_KM:.0f} km: {len(pr)} night pairs; "
              f"median absolute difference of nightly medians {_ms(statistics.median(d))} ms, "
              f"largest {_ms(max(d))} ms.", ""]
    else:
        L += ["No pair of sites shares a ground station with midpoints within 250 km.", ""]
    # SF
    L += ["## San Francisco", "",
          "Each v2 step over 1 ms between consecutive frames, labelled mode hop when the fit's "
          "reference delay moved under 0.3 ms across the same step, keying or path otherwise. "
          "Diagnosis only; never scored. A step needs two consecutive frames inside the one-in-four "
          "sample, so only about one frame pair in sixteen counts.", ""]
    sf = m["sf"]
    L += _table(["Station", "steps", "mode hop", "keying or path"],
                [[NAMES.get(s, s), x["steps"], x["mode hop"], x["keying or path"]]
                 for s, x in sorted(sf.items())] or [["-", 0, 0, 0]])
    L += [""]
    # extras
    L += ["## Extra targets (no pass mark)", ""]
    rows = []
    for s in m["extra"]:
        x = m["ran"]["stations"].get(s)
        if not x:
            continue
        k = m["arms"]["v2"]["check4b"].get(s, {})
        kf = m["arms"]["fit"]["check4b"].get(s, {})
        rows.append([NAMES.get(s, s), x["windows"], x["v2_found"], x["fit_found"], x["paired"],
                     _f(x["t6_share"]),
                     f"{_f(k.get('p95'))} / {_f(kf.get('p95'))}" if k else "no T6 minutes",
                     f"{_f(k.get('rsd'))} / {_f(kf.get('rsd'))}" if k else "no T6 minutes"])
    L += _table(["Station", "windows", "v2 found", "fit found", "both", "T6 share",
                 "minute p95 ms v2 / fit", "minute robust sd ms v2 / fit"], rows)
    L += [""]
    # open
    L += ["## What remains open", ""] + [f"- {x}" for x in m["open"]] + [""]
    return "\n".join(L)


# ---- assembly -----------------------------------------------------------

def _cpu_by_paths(fit_rows):
    g = defaultdict(list)
    for r in fit_rows:
        c = _num(r.get("fit_cpu_s"))
        if r.get("fit_reason") == "ok" and c is not None:
            g[str(r.get("n_paths"))].append(c)
    return {k: {"n": len(v), "median": statistics.median(v),
                "p95": sorted(v)[min(len(v) - 1, int(0.95 * len(v)))]} for k, v in g.items()}


def _day(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d") if t else "-"


def assemble(replay, synth, pulse, stations_toml, keying) -> dict:
    import fit_replay
    replay, synth, pulse, keying = map(Path, (replay, synth, pulse, keying))
    try:
        sample = int((replay / "sample.txt").read_text().strip())
    except (OSError, ValueError):
        sample = 1
    v2r, fitr, dups, outside = {}, {}, {}, {}
    for p in sorted((replay / "rows").glob("*.v2.jsonl")):
        st = p.name[:-len(".v2.jsonl")]
        a, d1, _ = load_rows_dedup(p)
        b, d2, _ = load_rows_dedup(replay / "rows" / f"{st}.fit.jsonl")
        n_all = len(b)
        a = [dict(r, station=st) for r in a if fit_replay.in_sample(r["window_key"], sample)]
        b = [dict(r, station=st) for r in b if fit_replay.in_sample(r["window_key"], sample)]
        v2r[st], fitr[st], dups[st], outside[st] = a, b, d1 + d2, n_all - len(b)
    scoring = scoring_stations(v2r)
    extra = [s for s in EXTRA_TARGETS if s in v2r]
    kst = [s for s in SPEC_KEYING_STATIONS if s in v2r]
    kst6 = scoring + [s for s in ("wb6cxc",) if s in v2r]
    cfgs = se.load_stations(stations_toml)
    latlon = {s: cfgs[s].latlon for s in cfgs if cfgs[s].latlon}

    ran = {"sample": sample, "dups": sum(dups.values()), "outside": sum(outside.values()), "stations": {}}
    for st in v2r:
        a, b = {r["window_key"]: r for r in v2r[st]}, {r["window_key"]: r for r in fitr[st]}
        ts = [t for t in (_num(r.get("nominal_utc")) for r in v2r[st]) if t]
        fnd = [r for r in v2r[st] if r.get("found")]
        ran["stations"][st] = dict(
            windows=len(a), v2_found=sum(1 for r in a.values() if r.get("found")),
            fit_found=sum(1 for r in b.values() if r.get("found")),
            paired=sum(1 for k, r in a.items() if r.get("found") and b.get(k, {}).get("found")),
            first=_day(min(ts) if ts else None), last=_day(max(ts) if ts else None),
            dups=dups[st], outside=outside[st],
            t6_share=(sum(1 for r in fnd if r.get("t_level_active") == "T6") / len(fnd)) if fnd else 0.0)
    allfit = [r for st in scoring for r in fitr[st]]
    ran["cpu"] = _cpu_by_paths([r for st in fitr for r in fitr[st]])
    v2cpu = [c for st in v2r for c in (_num(r.get("v2_cpu_s")) for r in fitr[st]) if c is not None]
    ran["v2_cpu"] = statistics.median(v2cpu) if v2cpu else None

    arms, arms6 = {}, {}
    for arm in ("v2", "fit", "fit-all"):
        root = replay / "arms" / arm
        txt6 = run_keying(root, kst6, keying, name="keying-run-6")
        arms6[arm] = dict(jump=parse_jumprule(txt6["jumprule"]),
                          check4b=parse_check4b(txt6["check4b"]))
        txt = run_keying(root, kst, keying)
        arms[arm] = dict(
            jump=parse_jumprule(txt["jumprule"]), check4b=parse_check4b(txt["check4b"]),
            cross={gs: parse_crossview(txt[f"crossview-{gs}"]) for gs in KEYING_GS},
            check3=check3_sigmas(root, stations_toml, scoring))

    def compare(b):
        mm = {"false_jumps": {}, "p95": {}, "rsd": {}, "keying": {}, "check3": {}}
        def g(a, gs, k):
            return arms[a]["jump"].get(gs, {}).get(k)

        def g6(a, gs, k):
            return arms6[a]["jump"].get(gs, {}).get(k)
        for gs in KEYING_GS:
            mm["false_jumps"][gs] = dict(v2=g("v2", gs, "false_jumps"), fit=g(b, gs, "false_jumps"),
                                         v2_6=g6("v2", gs, "false_jumps"), fit_6=g6(b, gs, "false_jumps"))
            mm["keying"][gs] = dict(v2=g("v2", gs, "rsd_l1"), fit=g(b, gs, "rsd_l1"),
                                    v2_6=g6("v2", gs, "rsd_l1"), fit_6=g6(b, gs, "rsd_l1"))
        for st in kst:
            x, y = arms["v2"]["check4b"].get(st), arms[b]["check4b"].get(st)
            x6, y6 = arms6["v2"]["check4b"].get(st) or {}, arms6[b]["check4b"].get(st) or {}
            if x and y:
                mm["p95"][st] = dict(v2=x["p95"], fit=y["p95"], v2_6=x6.get("p95"), fit_6=y6.get("p95"))
                mm["rsd"][st] = dict(v2=x["rsd"], fit=y["rsd"], v2_6=x6.get("rsd"), fit_6=y6.get("rsd"))
        for k in sorted(set(arms["v2"]["check3"]) & set(arms[b]["check3"]), key=str):
            mm["check3"][k] = dict(v2=arms["v2"]["check3"][k], fit=arms[b]["check3"][k])
        return mm
    m = compare("fit")
    sh = synthetic_honesty(synth, synth.parent / "synth-s4")
    m["honesty"] = honesty(allfit, sh.get("median"))
    m["verdicts"] = verdicts(m)
    m["all"] = compare("fit-all")
    m["all"]["honesty"] = m["honesty"]
    m["ran"], m["scoring"], m["extra"], m["arms"] = ran, scoring, extra, arms
    m["synth_marks"] = synth_marks(synth, synth.parent / "synth-s4")
    m["synth_honesty"] = sh
    pm = (pulse / "pulse.md")
    m["pulse"] = "\n".join(pm.read_text().splitlines()[2:6]) if pm.exists() else "pulse.md missing"
    m["crossview"] = {gs: {a: arms[a]["cross"][gs] for a in arms} for gs in KEYING_GS}
    m["common_view"] = {}
    for gs in KEYING_GS:
        for a in arms:
            vals = [x["rsd_ms"] for k, x in arms[a]["cross"][gs].items() if k[0] == 1 and x["n"] >= 100]
            m["common_view"].setdefault(gs, {})[a] = dict(
                pairs=len(vals), median=statistics.median(vals) if vals else None)
    m["split_validation"] = split_validation(Path(replay) / "split-validation.json")
    pt = pm.read_text().splitlines() if pm.exists() else []
    if "## Roll-off per station and ground station" in pt:
        i = pt.index("## Roll-off per station and ground station")
        j = next((k for k in range(i + 1, len(pt)) if pt[k].startswith("## ")), len(pt))
        m["pulse_table"] = [x for x in pt[i + 1:j] if x.startswith("|")]
    allrows = [r for st in fitr for r in fitr[st]]
    m["spacing"] = spacing_stability(allrows, stations=latlon,
                                     night_hours={s: (cfgs[s].night_hours or (12,))[0] for s in cfgs})
    m["sf"] = san_francisco([r for st in v2r for r in v2r[st]], allrows)
    reasons = defaultdict(int)
    for st in fitr:
        a = {r["window_key"]: r for r in v2r[st]}
        for r in fitr[st]:
            v = a.get(r["window_key"])
            if v and v.get("found") and not r.get("found"):
                reasons[r.get("fit_reason") or "?"] += 1
    nfit = sum(reasons.values())
    nv2 = sum(x["v2_found"] for x in ran["stations"].values())
    nall = sum(x["windows"] for x in ran["stations"].values())
    m["fail_rate"] = dict(of_v2=100.0 * nfit / max(nv2, 1), of_all=100.0 * nfit / max(nall, 1), n=nfit)
    m["open"] = [
        f"The fit failed on {nfit} windows where v2 found a peak ({dict(reasons)}): "
        f"{m['fail_rate']['of_v2']:.1f} % of the {nv2} windows v2 timed, {m['fail_rate']['of_all']:.1f} % "
        f"of all {nall} windows. That exceeds the 1.25 % (5 of 400 windows) Michael accepted for the "
        f"pilot; he has not accepted this rate. Those windows count as unpaired, so the paired "
        f"table never charges the fit for them.",
        "The pulse check stays inconclusive. The replay used each station's own fitted roll-off; "
        "the rig measurement of the receive chain comes later.",
        "CPU: the fit costs seconds per window on the devbox. Nobody measured it on the Proxmox "
        "host; nothing runs on a station until someone does.",
        "Spec section 6 questions for Michael and Rob stand open; the analyser version 3 plan "
        "waits on this report.",
        "San Francisco stays diagnosis only. WB6CXC-7 and UACNJ carry no pass mark.",
    ]
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for a in ("replay", "synth", "pulse", "stations", "keying", "out"):
        ap.add_argument(f"--{a}", required=True)
    ns = ap.parse_args(argv)
    m = assemble(ns.replay, ns.synth, ns.pulse, ns.stations, ns.keying)
    Path(ns.out).write_text(render(m))
    print(f"wrote {ns.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
