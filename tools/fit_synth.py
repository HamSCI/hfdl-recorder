#!/usr/bin/env python3
"""Synthetic grid: the multi-path fit against analyser version 2.

    fit_synth.py run --out DIR [--seeds 10] [--workers 4] [--quick]

Writes ``DIR/cases.csv`` (one row per trial, appended as each trial ends, so
a stopped run keeps its rows and ``run`` resumes by skipping the (case, seed)
pairs already there), ``DIR/summary.csv`` and ``DIR/synth.md`` (the four
synthetic pass marks S1-S4).  Devbox only.  Bursts run at 0 ppm clock rate.
"""
import os

# Before numpy loads: BLAS threading inflates cpu_s 2-3x and oversubscribes.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import csv
import itertools
import math
import shutil
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FS = 6000.0
NOMINAL = 1_793_000_000.0
T0 = NOMINAL - 0.03
BASE_DELAY_S = 0.0123

SNRS = (-10, 0, 10, 20, 30, 40)
SPACINGS_MS = (0.3, 0.4, 0.5, 0.8, 1.3, 2.5)
AMPS = (0.1, 0.3, 0.5, 0.7, 0.9)
DDOPS = (0.0, 0.5, 1.0)
ORDERS = ("weaker_later", "weaker_earlier")

MIN_START_FREE_B = int(1.5e9)
MIN_RUN_FREE_B = int(0.75e9)

KEYS = ("case", "n_true", "snr_db", "spacing_ms", "amp2", "ddop_hz", "order")
LIST_COLS = ("truth_delays_s", "truth_amps", "fit_delays_s", "fit_sigmas_s",
             "fit_confirmed")
COLUMNS = KEYS + ("seed",) + LIST_COLS + (
    "ok", "reason", "n_paths", "n_confirmed", "v2_found", "v2_delay_s", "cpu_s")


def grid() -> list[dict]:
    cases = []
    for snr in SNRS:
        cases.append(dict(case=f"n1_snr{snr}", n_true=1, snr_db=float(snr),
                          spacing_ms=0.0, amp2=0.0, ddop_hz=0.0, order=""))
    for snr, sp, a, d, o in itertools.product(SNRS, SPACINGS_MS, AMPS, DDOPS, ORDERS):
        cases.append(dict(case=f"n2_snr{snr}_sp{sp}_a{a}_d{d}_{o}", n_true=2,
                          snr_db=float(snr), spacing_ms=sp, amp2=a, ddop_hz=d,
                          order=o))
    return cases


def quick_grid() -> list[dict]:
    g = grid()
    pick = ("n1_snr20", "n2_snr20_sp0.8_a0.5_d0.5_weaker_later")
    return [c for c in g if c["case"] in pick]


def truth(case: dict, rng) -> list[tuple[float, complex, float]]:
    """Paths (extra_delay_s, amplitude, doppler_hz) as synth_burst takes them.

    The strong path has amplitude 1 and Doppler 0; the weaker path has the
    case's amplitude, a carrier phase uniform from the seed, and the case's
    Doppler difference.
    """
    if case["n_true"] == 1:
        return [(0.0, 1.0 + 0j, 0.0)]
    weak = case["amp2"] * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))
    sp = case["spacing_ms"] * 1e-3
    if case["order"] == "weaker_later":
        return [(0.0, 1.0 + 0j, 0.0), (sp, weak, case["ddop_hz"])]
    return [(0.0, weak, case["ddop_hz"]), (sp, 1.0 + 0j, 0.0)]


def run_trial(args: tuple) -> dict:
    """One (case, seed): synthesise, time with v2, fit.  Runs in a worker."""
    case, seed = args
    from hfdl_recorder.timing import analyzer as an
    from hfdl_recorder.timing import known_symbols as ks
    from hfdl_recorder.timing import multipath as mp

    rng = np.random.default_rng([seed, zlib.crc32(case["case"].encode())])
    paths = truth(case, rng)
    x = ks.synth_burst(FS, BASE_DELAY_S, paths, snr_db=case["snr_db"], rng=rng)
    tdel = [BASE_DELAY_S + p[0] for p in paths]
    tamp = [abs(p[1]) for p in paths]
    s = an.time_squitter(x, FS, T0, NOMINAL, refuse_ambiguous=False)
    v2 = an.v2_view(s)
    row = {k: case[k] for k in KEYS}
    row.update(seed=seed, truth_delays_s=tdel, truth_amps=tamp,
               v2_found=bool(v2.found),
               v2_delay_s=float(v2.delay_s) if v2.found else float("nan"))
    r = mp.fit_paths(x, FS, T0, NOMINAL, s) if s.found else None
    if r is None:
        row.update(ok=False, reason="no_seed", n_paths=0, n_confirmed=0,
                   fit_delays_s=[], fit_sigmas_s=[], fit_confirmed=[],
                   cpu_s=float("nan"))
    else:
        row.update(ok=bool(r.ok), reason=r.reason, n_paths=len(r.paths),
                   n_confirmed=sum(p.confirmed for p in r.paths),
                   fit_delays_s=[p.delay_s for p in r.paths],
                   fit_sigmas_s=[p.sigma_s for p in r.paths],
                   fit_confirmed=[int(p.confirmed) for p in r.paths],
                   cpu_s=r.cpu_s)
    return row


# ---- CSV ----------------------------------------------------------------

def _enc(row: dict) -> list:
    out = []
    for c in COLUMNS:
        v = row[c]
        out.append(";".join(repr(float(t)) for t in v) if c in LIST_COLS else
                   (int(v) if isinstance(v, bool) else v))
    return out


def _dec(rec: dict) -> dict:
    row = dict(rec)
    for c in LIST_COLS:
        row[c] = [float(t) for t in rec[c].split(";")] if rec[c] else []
    for c in ("n_true", "seed", "n_paths", "n_confirmed"):
        row[c] = int(rec[c])
    for c in ("snr_db", "spacing_ms", "amp2", "ddop_hz", "v2_delay_s", "cpu_s"):
        row[c] = float(rec[c])
    for c in ("ok", "v2_found"):
        row[c] = rec[c] in ("1", "True")
    return row


def read_trials(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [_dec(r) for r in csv.DictReader(f)]


# ---- summary ------------------------------------------------------------

def _rms(v) -> float:
    v = [t for t in v if math.isfinite(t)]
    return math.sqrt(sum(t * t for t in v) / len(v)) if v else float("nan")


def _median(v) -> float:
    v = sorted(t for t in v if math.isfinite(t))
    if not v:
        return float("nan")
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


def summarise(trials: list[dict]) -> list[dict]:
    """One row per case.  Fit paths match truth paths by nearest delay.

    ``rms_err_s`` and ``bias_s`` are lists, one entry per truth path, earliest
    first (bias is fit minus truth).  ``honesty`` is the rms of err / sigma
    over every matched path.  ``v2_err_*`` are rms over trials where v2 found
    a path, against the earliest and the strongest truth path.
    """
    cases: dict[str, list[dict]] = {}
    for t in trials:
        cases.setdefault(t["case"], []).append(t)
    out = []
    for name, ts in cases.items():
        n_true = ts[0]["n_true"]
        errs = [[] for _ in range(n_true)]
        zs = []
        e_early, e_strong = [], []
        for t in ts:
            td = t["truth_delays_s"]
            order = sorted(range(len(td)), key=lambda i: td[i])
            if t["fit_delays_s"]:
                for rank, i in enumerate(order):
                    j = min(range(len(t["fit_delays_s"])),
                            key=lambda k: abs(t["fit_delays_s"][k] - td[i]))
                    e = t["fit_delays_s"][j] - td[i]
                    errs[rank].append(e)
                    sg = t["fit_sigmas_s"][j]
                    if math.isfinite(sg) and sg > 0:
                        zs.append(e / sg)
            if t["v2_found"] and math.isfinite(t["v2_delay_s"]):
                strong = max(range(len(td)), key=lambda i: t["truth_amps"][i])
                e_early.append(t["v2_delay_s"] - td[order[0]])
                e_strong.append(t["v2_delay_s"] - td[strong])
        row = {k: ts[0][k] for k in KEYS}
        row.update(
            n_trials=len(ts),
            count_correct=sum(t["n_paths"] == n_true for t in ts) / len(ts),
            confirmed_correct=sum(t["n_confirmed"] == n_true for t in ts) / len(ts),
            false_extra=sum(t["n_paths"] > n_true for t in ts) / len(ts),
            rms_err_s=[_rms(e) for e in errs],
            bias_s=[sum(e) / len(e) if e else float("nan") for e in errs],
            v2_err_earliest_s=_rms(e_early),
            v2_err_strongest_s=_rms(e_strong),
            v2_found=sum(t["v2_found"] for t in ts) / len(ts),
            honesty=_rms(zs),
            cpu_s=_median([t["cpu_s"] for t in ts]),
        )
        out.append(row)
    return out


# ---- marks --------------------------------------------------------------

def _ok(x, lo=-math.inf, hi=math.inf) -> bool:
    return math.isfinite(x) and lo <= x <= hi


def _is_s1(r) -> bool:
    return (r["n_true"] == 2 and r["snr_db"] == 20
            and r["spacing_ms"] >= 0.5 and r["amp2"] >= 0.3)


def _is_s4(r) -> bool:
    """S4's cases: one path at SNR 0 dB and above, and S1's cases."""
    return (r["n_true"] == 1 and r["snr_db"] >= 0) or _is_s1(r)


def s4_case_names() -> list[str]:
    """Names of the grid's S4 cases, in grid order."""
    return [c["case"] for c in grid() if _is_s4(c)]


def _s1_rows(summary):
    return [r for r in summary if _is_s1(r)]


def marks(summary: list[dict], only: tuple[str, ...] | None = None
          ) -> list[tuple[str, bool | None, str]]:
    """The four synthetic pass marks (spec section 1): (name, passed, detail).

    With ``only``, a mark outside it comes back ``(name, None, "not run")``:
    a restricted run lacks the case sets those marks need.
    """
    out = _marks(summary)
    if only is None:
        return out
    return [m if m[0] in only else (m[0], None, "not run: needs the full case set")
            for m in out]


def _marks(summary: list[dict]) -> list[tuple[str, bool, str]]:
    out = []

    s1 = _s1_rows(summary)
    bad = [r["case"] for r in s1
           if not (r["count_correct"] >= 0.9
                   and all(_ok(e, hi=20e-6) for e in r["rms_err_s"]))]
    out.append(("S1", bool(s1) and not bad,
                f"{len(s1) - len(bad)}/{len(s1)} cases meet count_correct >= 0.9 "
                f"and rms <= 20 us per path" + (f"; failing {len(bad)}" if bad else "")))

    s2 = [r for r in summary if r["n_true"] == 2 and r["snr_db"] == 30
          and r["spacing_ms"] == 0.4 and r["amp2"] >= 0.5]
    bad = [r["case"] for r in s2 if not r["count_correct"] >= 0.8]
    out.append(("S2", bool(s2) and not bad,
                f"{len(s2) - len(bad)}/{len(s2)} cases meet count_correct >= 0.8"
                + (f"; failing {len(bad)}" if bad else "")))

    one = [r for r in summary if r["n_true"] == 1]
    extra = [r["snr_db"] for r in one if r["false_extra"] > 0.05]
    worse = [r["snr_db"] for r in one if r["snr_db"] >= 0 and not (
        _ok(r["rms_err_s"][0]) and _ok(r["v2_err_earliest_s"])
        and r["rms_err_s"][0] <= 1.2 * r["v2_err_earliest_s"])]
    out.append(("S3", bool(one) and not extra and not worse,
                f"false-extra > 5 % at SNR {sorted(extra)}; "
                f"rms > 1.2 x v2 at SNR {sorted(worse)}"))

    h = [r for r in summary if _is_s4(r)]
    bad = [(r["case"], r["honesty"]) for r in h
           if not _ok(r["honesty"], 0.7, 1.5)]
    out.append(("S4", bool(h) and not bad,
                f"{len(h) - len(bad)}/{len(h)} cases with honesty in [0.7, 1.5]"
                + (f"; failing {len(bad)}: "
                   + ", ".join(f"{c} ({v:.2f})" for c, v in bad) if bad else "")))
    return out


# ---- report -------------------------------------------------------------

def _us(v) -> str:
    return "nan" if not math.isfinite(v) else f"{v * 1e6:.1f}"


def write_report(out: Path, trials: list[dict],
                 only_marks: tuple[str, ...] | None = None) -> None:
    summ = summarise(trials)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = list(summ[0]) if summ else []
        w.writerow(cols)
        for r in summ:
            w.writerow([";".join(f"{t:.6g}" for t in r[c]) if isinstance(r[c], list)
                        else r[c] for c in cols])
    cpu = [t["cpu_s"] for t in trials]
    L = ["# Synthetic grid: multi-path fit against analyser v2", "",
         f"{len(trials)} trials, {len(summ)} cases, 0 ppm clock rate. "
         f"Median cpu per fit {_median(cpu):.2f} s.", ""]
    if only_marks is not None:
        L += [f"Restricted run: marks {', '.join(only_marks)} only.", ""]
    L += ["## Marks", ""]
    for name, ok, detail in marks(summ, only_marks):
        word = "NOT RUN" if ok is None else "PASS" if ok else "FAIL"
        L.append(f"- {name}: {word}. {detail}")
    L += ["", "## One path", "",
          "| SNR dB | n | v2 found | count_correct | false extra | fit rms us | "
          "v2 rms us | honesty | cpu s |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in summ if r["n_true"] == 1), key=lambda r: r["snr_db"]):
        L.append(f"| {r['snr_db']:.0f} | {r['n_trials']} | {r['v2_found']:.2f} | "
                 f"{r['count_correct']:.2f} | {r['false_extra']:.2f} | "
                 f"{_us(r['rms_err_s'][0])} | {_us(r['v2_err_earliest_s'])} | "
                 f"{r['honesty']:.2f} | {r['cpu_s']:.2f} |")
    two = [r for r in summ if r["n_true"] == 2]
    if only_marks is None:
        L += ["", "## Two paths, count_correct by SNR, spacing and amplitude "
              "(mean over Doppler difference and order)", ""]
    for snr in SNRS if only_marks is None else ():
        L += [f"SNR {snr} dB (all returned paths; confirmed-only in brackets)", "",
              "| spacing ms | " + " | ".join(f"a={a}" for a in AMPS) + " |",
              "|---|" + "---|" * len(AMPS)]
        for sp in SPACINGS_MS:
            cells = []
            for a in AMPS:
                rs = [r for r in two if r["snr_db"] == snr
                      and r["spacing_ms"] == sp and r["amp2"] == a]
                if rs:
                    cells.append(f"{np.mean([r['count_correct'] for r in rs]):.2f} "
                                 f"({np.mean([r['confirmed_correct'] for r in rs]):.2f})")
                else:
                    cells.append("-")
            L.append(f"| {sp} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## S1 and S2 cases", "",
          "| case | count_correct | rms us (early, late) | honesty | v2 early us |",
          "|---|---|---|---|---|"]
    s2 = [r for r in two if r["snr_db"] == 30 and r["spacing_ms"] == 0.4
          and r["amp2"] >= 0.5]
    for r in _s1_rows(summ) + s2:
        L.append(f"| {r['case']} | {r['count_correct']:.2f} | "
                 f"{', '.join(_us(e) for e in r['rms_err_s'])} | "
                 f"{r['honesty']:.2f} | {_us(r['v2_err_earliest_s'])} |")
    (out / "synth.md").write_text("\n".join(L) + "\n")


# ---- run ----------------------------------------------------------------

def _free(path: Path) -> int:
    return shutil.disk_usage(path).free


def select_cases(cases: list[dict], names: list[str]) -> list[dict]:
    """The grid cases named, in grid order; an unknown name raises ValueError."""
    known = {c["case"] for c in cases}
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError("unknown case name(s): " + ", ".join(unknown))
    want = set(names)
    return [c for c in cases if c["case"] in want]


def run(out: Path, seeds: int, workers: int, quick: bool,
        names: list[str] | None = None,
        only_marks: tuple[str, ...] | None = None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    if _free(out) < MIN_START_FREE_B:
        print(f"refusing to start: {_free(out) / 1e9:.2f} GB free on {out}, "
              f"need {MIN_START_FREE_B / 1e9:.1f}", file=sys.stderr)
        return 2
    cases = quick_grid() if quick else grid()
    if names is not None:
        cases = select_cases(cases, names)
    nseeds = 2 if quick else seeds
    path = out / "cases.csv"
    have = {(t["case"], t["seed"]) for t in read_trials(path)}
    todo = [(c, s) for c in cases for s in range(nseeds)
            if (c["case"], s) not in have]
    # Slow pulses and the like run long: interleave seeds so a stop leaves
    # every case with some trials.
    todo.sort(key=lambda cs: cs[1])
    new = not path.exists() or path.stat().st_size == 0
    stopped = False
    print(f"{len(todo)} trials to run, {len(have)} already in {path}", flush=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(COLUMNS)
        if workers <= 1:
            it = map(run_trial, todo)
            pool = None
        else:
            import multiprocessing as mpc
            pool = ProcessPoolExecutor(workers, mp_context=mpc.get_context("spawn"))
            it = pool.map(run_trial, todo, chunksize=4)
        done = 0
        try:
            for row in it:
                w.writerow(_enc(row))
                f.flush()
                done += 1
                if done % 50 == 0:
                    print(f"{done}/{len(todo)}", flush=True)
                if _free(out) < MIN_RUN_FREE_B:
                    print("stopping: disk below 0.75 GB; rerun resumes",
                          file=sys.stderr)
                    stopped = True
                    break
        finally:
            if pool is not None:
                pool.shutdown(wait=not stopped, cancel_futures=True)
    trials = read_trials(path)
    if trials:
        write_report(out, trials, only_marks)
    return 3 if stopped else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--seeds", type=int, default=10)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--quick", action="store_true")
    r.add_argument("--cases", help="comma-separated case names; restricts the grid")
    r.add_argument("--cases-from", help="file of case names, one per line")
    r.add_argument("--marks", help="comma-separated marks to judge (default: "
                   "all, or S4 only when --cases/--cases-from restrict the grid)")
    c = sub.add_parser("s4-cases", help="write the S4 case names, one per line")
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "s4-cases":
        Path(a.out).write_text("\n".join(s4_case_names()) + "\n")
        return 0
    names = None
    if a.cases or a.cases_from:
        names = [n.strip() for n in (a.cases or "").split(",") if n.strip()]
        if a.cases_from:
            names += [ln.strip() for ln in Path(a.cases_from).read_text().splitlines()
                      if ln.strip()]
        try:
            select_cases(grid(), names)
        except ValueError as e:
            ap.error(str(e))
    only = tuple(m.strip() for m in a.marks.split(",")) if a.marks else (
        ("S4",) if names is not None else None)
    return run(Path(a.out), a.seeds, min(a.workers, 4), a.quick, names, only)


if __name__ == "__main__":
    sys.exit(main())
