#!/usr/bin/env python3
"""Pulse check: the transmit pulse shape on strong real windows.

    pulse_check.py run --data DIR --stations b4,ac0g-nd,k3lr --out OUT
                       [--workers 4] [--stop-utc HH:MM]

Per station and ground station, takes the strongest real windows, fits one
path with each raised-cosine family (``rc``, ``rrc``) over a roll-off grid,
and reports the family and the median roll-off with a bootstrap interval.
Writes ``OUT/pulse.toml`` and ``OUT/pulse.md``; keeps ``OUT/scan.csv`` (one
row per window timed) and ``OUT/fits.csv`` (one row per window fitted) so a
stopped run resumes.  Reads the window trees and writes nowhere in them.
Devbox only.
"""
import os

# Before numpy loads: BLAS threading inflates cpu time and oversubscribes.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import csv
import datetime as dt
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MIN_START_FREE_B = int(1.5e9)
MIN_RUN_FREE_B = int(0.75e9)

FAMILIES = ("rc", "rrc")
ROLLOFFS = tuple(round(0.10 + 0.05 * i, 2) for i in range(13))   # 0.10 .. 0.70
SNR_FLOOR_DB = 30.0
MIN_AT_FLOOR = 30
FALLBACK_TAKE = 100
MAX_WINDOWS = 200
N_DAYS = 2
N_BOOT = 1000

SCAN_COLS = ("station", "path", "day", "t0_utc", "gs", "found", "snr_db")
FIT_COLS = ("station", "gs", "path", "rc_rolloff", "rc_ratio",
            "rrc_rolloff", "rrc_ratio")


# ---- the fit ------------------------------------------------------------

def _refine(grid, ratios) -> float:
    """Roll-off at the minimum, refined by a parabola through the minimum
    grid point and its two neighbours.  An edge minimum stays on the grid."""
    r = np.asarray(ratios, dtype=float)
    if not np.isfinite(r).any():
        return float("nan")
    i = int(np.nanargmin(r))
    if i == 0 or i == len(grid) - 1 or not np.isfinite(r[i - 1:i + 2]).all():
        return float(grid[i])
    a, b, _ = np.polyfit(grid[i - 1:i + 2], r[i - 1:i + 2], 2)
    if a <= 0:
        return float(grid[i])
    v = -b / (2.0 * a)
    return float(min(max(v, grid[i - 1]), grid[i + 1]))


def best_per_family(x, fs, t0_utc, nominal_utc, seed) -> dict:
    """{family: (Pulse, resid_ratio)}: the one-path fit over the roll-off
    grid, minimum refined by a parabola.  The ratio is the grid minimum."""
    from hfdl_recorder.timing import multipath as mp
    from hfdl_recorder.timing.known_symbols import Pulse
    out = {}
    for fam in FAMILIES:
        ratios = []
        for b in ROLLOFFS:
            r = mp.fit_paths(x, fs, t0_utc, nominal_utc, seed,
                             pulse=Pulse(fam, b), max_paths=1)
            ratios.append(float(r.resid_ratio) if r.ok else float("nan"))
        roll = _refine(ROLLOFFS, ratios)
        ratio = float(np.nanmin(ratios)) if np.isfinite(ratios).any() else float("nan")
        out[fam] = (Pulse(fam, roll), ratio)
    return out


def best_pulse(x, fs, t0_utc, nominal_utc, seed):
    """(Pulse, resid_ratio) with the lowest ratio over both families and the
    roll-off grid.  (Pulse("rc", nan), nan) when no fit converged."""
    from hfdl_recorder.timing.known_symbols import Pulse
    per = best_per_family(x, fs, t0_utc, nominal_utc, seed)
    ok = {f: v for f, v in per.items() if math.isfinite(v[1])}
    if not ok:
        return Pulse("rc", float("nan")), float("nan")
    return min(ok.values(), key=lambda v: v[1])


# ---- the verdict --------------------------------------------------------

def _overlap(a, b) -> bool:
    return a[1] <= b[2] and b[1] <= a[2]


def verdict(table: dict) -> str:
    """table = {station: {gs: (median, ci_lo, ci_hi, n)}}."""
    if not table:
        return "inconclusive"
    split = False
    for st in table.values():
        for a, b in _pairs(list(st.values())):
            if not _overlap(a, b):
                split = True
    if not split:
        return "receive chain"
    by_gs: dict = {}
    for st in table.values():
        for gs, v in st.items():
            by_gs.setdefault(gs, []).append(v)
    if all(_overlap(a, b) for vs in by_gs.values() for a, b in _pairs(vs)):
        return "transmitters"
    return "inconclusive"


def _pairs(vs):
    return [(vs[i], vs[j]) for i in range(len(vs)) for j in range(i + 1, len(vs))]


# ---- window trees (read only) -------------------------------------------

def list_windows(data: Path, station: str) -> list[tuple[str, str]]:
    """(day, path) of every window in the station's first N_DAYS UTC days."""
    root = data / station / "squitters"
    days: dict[str, list[Path]] = {}
    if root.is_dir():
        for rx in sorted(p for p in root.iterdir() if p.is_dir()):
            for d in sorted(p for p in rx.iterdir() if p.is_dir()):
                days.setdefault(d.name, []).append(d)
    out = []
    for day in sorted(days)[:N_DAYS]:
        for d in days[day]:
            out += [(day, str(p)) for p in sorted(d.glob("*.npz"))]
    return out


def scan_one(args: tuple) -> dict:
    """Time one window with version 2.  Runs in a worker."""
    station, day, path = args
    from hfdl_recorder.timing import analyzer as an
    from hfdl_recorder.timing.batch import load_window
    row = dict(station=station, path=path, day=day, t0_utc=float("nan"),
               gs=-1, found=False, snr_db=float("nan"))
    try:
        x, meta = load_window(Path(path))
        row["t0_utc"] = float(meta["t0_utc"])
        row["gs"] = int(meta["gs_id"])
        s = an.time_squitter(x, float(meta["fs"]), float(meta["t0_utc"]),
                             float(meta["nominal_utc"]), refuse_ambiguous=False)
        v2 = an.v2_view(s)
        row.update(found=bool(v2.found), snr_db=float(v2.snr_db))
    except Exception:
        pass
    return row


def fit_one(args: tuple) -> dict:
    """Fit one window over the grid.  Runs in a worker."""
    station, gs, path = args
    from hfdl_recorder.timing import analyzer as an
    from hfdl_recorder.timing.batch import load_window
    nan = float("nan")
    row = dict(station=station, gs=gs, path=path, rc_rolloff=nan, rc_ratio=nan,
               rrc_rolloff=nan, rrc_ratio=nan)
    try:
        x, meta = load_window(Path(path))
        fs, t0, nom = float(meta["fs"]), float(meta["t0_utc"]), float(meta["nominal_utc"])
        s = an.time_squitter(x, fs, t0, nom, refuse_ambiguous=False)
        if s.found:
            for fam, (p, ratio) in best_per_family(x, fs, t0, nom, s).items():
                row[f"{fam}_rolloff"] = p.rolloff
                row[f"{fam}_ratio"] = ratio
    except Exception:
        pass
    return row


# ---- selection and summary ----------------------------------------------

def select(scan: list[dict]) -> dict:
    """{(station, gs): (paths, floor_used, fallback)} per the window rule."""
    groups: dict = {}
    for r in scan:
        if r["found"] and math.isfinite(r["snr_db"]) and r["gs"] >= 0:
            groups.setdefault((r["station"], r["gs"]), []).append(r)
    out = {}
    for key, rs in groups.items():
        strong = sorted((r for r in rs if r["snr_db"] >= SNR_FLOOR_DB),
                        key=lambda r: (r["day"], r["t0_utc"]))
        if len(strong) >= MIN_AT_FLOOR:
            if len(strong) > MAX_WINDOWS:
                idx = np.linspace(0, len(strong) - 1, MAX_WINDOWS).round().astype(int)
                strong = [strong[i] for i in idx]
            out[key] = ([r["path"] for r in strong], SNR_FLOOR_DB, False)
        else:
            top = sorted(rs, key=lambda r: -r["snr_db"])[:FALLBACK_TAKE]
            out[key] = ([r["path"] for r in top],
                        min(r["snr_db"] for r in top), True)
    return out


def bootstrap_ci(v, seed: int = 0) -> tuple[float, float, float]:
    """(median, lo, hi): 95 % interval of the median, N_BOOT resamples."""
    v = np.asarray(v, dtype=float)
    rng = np.random.default_rng(seed)
    meds = np.median(v[rng.integers(0, len(v), (N_BOOT, len(v)))], axis=1)
    return (float(np.median(v)), float(np.percentile(meds, 2.5)),
            float(np.percentile(meds, 97.5)))


def summarise(sel: dict, fits: list[dict]) -> dict:
    """{(station, gs): dict(family, rolloff, ci_lo, ci_hi, n, snr_floor, ...)}."""
    by_path = {f["path"]: f for f in fits}
    out = {}
    for (st, gs), (paths, floor, fallback) in sorted(sel.items()):
        rows = [by_path[p] for p in paths if p in by_path]
        rows = [r for r in rows if math.isfinite(r["rc_ratio"])
                and math.isfinite(r["rrc_ratio"])]
        if not rows:
            continue
        rc_wins = sum(r["rc_ratio"] < r["rrc_ratio"] for r in rows)
        fam = "rc" if rc_wins * 2 > len(rows) else "rrc"
        v = [r[f"{fam}_rolloff"] for r in rows]
        med, lo, hi = bootstrap_ci(v)
        out[(st, gs)] = dict(family=fam, rolloff=med, ci_lo=lo, ci_hi=hi,
                             n=len(rows), snr_floor=floor, fallback=fallback,
                             rc_wins=rc_wins / len(rows),
                             n_selected=len(paths))
    return out


def vtable(summ: dict, min_n: int = 1) -> dict:
    t: dict = {}
    for (st, gs), e in summ.items():
        if e["n"] >= min_n:
            t.setdefault(st, {})[gs] = (e["rolloff"], e["ci_lo"], e["ci_hi"], e["n"])
    return t


def write_outputs(out: Path, summ: dict, stations_listing: dict,
                  wall_s: float | None, notes: list[str]) -> str:
    lines = []
    for (st, gs), e in sorted(summ.items()):
        lines += [f"[{st}.{gs}]", f'family = "{e["family"]}"',
                  f'rolloff = {e["rolloff"]:.4f}', f'n = {e["n"]}',
                  f'ci_lo = {e["ci_lo"]:.4f}', f'ci_hi = {e["ci_hi"]:.4f}',
                  f'snr_floor = {e["snr_floor"]:.2f}', ""]
    (out / "pulse.toml").write_text("\n".join(lines))
    v = verdict(vtable(summ))
    v10 = verdict(vtable(summ, 10))
    L = ["# Pulse check", "", f"Verdict: {v}", "",
         f"Same rule with ground stations of fewer than 10 windows left out: {v10}.",
         "", "## Stations", ""]
    for st, (n_win, days) in stations_listing.items():
        L.append(f"- {st}: {n_win} windows in its first {len(days)} UTC days "
                 f"({', '.join(days) or 'none'})")
    L += ["", "A station with no qualifying window for a ground station has no "
          "entry below.", "",
          "## Roll-off per station and ground station", "",
          "| station | gs | family | rolloff | ci_lo | ci_hi | n | snr floor dB "
          "| fallback | rc wins |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (st, gs), e in sorted(summ.items()):
        L.append(f"| {st} | {gs} | {e['family']} | {e['rolloff']:.3f} | "
                 f"{e['ci_lo']:.3f} | {e['ci_hi']:.3f} | {e['n']} | "
                 f"{e['snr_floor']:.1f} | {'yes' if e['fallback'] else 'no'} | "
                 f"{e['rc_wins']:.2f} |")
    L += ["", "The roll-off column is the median over the windows of the "
          "family's own best roll-off.  Families differ in meaning: an rrc "
          "roll-off and an rc roll-off compare only loosely.", ""]
    if wall_s is not None:
        L.append(f"Wall time of this invocation: {wall_s / 60:.1f} min.")
    L += notes
    (out / "pulse.md").write_text("\n".join(L) + "\n")
    return v


# ---- csv ----------------------------------------------------------------

def _read(path: Path, cols, num, ints=(), bools=()) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        rows = []
        for rec in csv.DictReader(f):
            r = dict(rec)
            for c in num:
                r[c] = float(rec[c])
            for c in ints:
                r[c] = int(rec[c])
            for c in bools:
                r[c] = rec[c] in ("1", "True")
            rows.append(r)
        return rows


def read_scan(p):
    return _read(p, SCAN_COLS, ("t0_utc", "snr_db"), ("gs",), ("found",))


def read_fits(p):
    return _read(p, FIT_COLS, ("rc_rolloff", "rc_ratio", "rrc_rolloff", "rrc_ratio"),
                 ("gs",))


# ---- run ----------------------------------------------------------------

def _free(path: Path) -> int:
    return shutil.disk_usage(path).free


class _Stop(Exception):
    pass


def _stream(fn, todo, workers, writer, f, cols, free_path, stop_at, label):
    """Run fn over todo, appending each result row; raise _Stop on guard."""
    if not todo:
        return
    pool = None
    if workers <= 1:
        it = map(fn, todo)
    else:
        import multiprocessing as mpc
        pool = ProcessPoolExecutor(workers, mp_context=mpc.get_context("spawn"))
        it = pool.map(fn, todo, chunksize=2 if label == "fit" else 16)
    done, stopped = 0, False
    try:
        for row in it:
            writer.writerow([int(row[c]) if isinstance(row[c], bool) else row[c]
                             for c in cols])
            f.flush()
            done += 1
            if done % 100 == 0:
                print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} "
                      f"{label} {done}/{len(todo)}", flush=True)
            if _free(free_path) < MIN_RUN_FREE_B:
                print("stopping: disk below 0.75 GB; rerun resumes", file=sys.stderr)
                stopped = True
                raise _Stop("disk")
            if stop_at is not None and time.time() >= stop_at:
                print("stopping: stop time reached; rerun resumes", file=sys.stderr)
                stopped = True
                raise _Stop("clock")
    finally:
        if pool is not None:
            pool.shutdown(wait=not stopped, cancel_futures=True)


def run(data: Path, stations: list[str], out: Path, workers: int,
        stop_utc: str | None) -> int:
    t_start = time.time()
    out.mkdir(parents=True, exist_ok=True)
    if _free(out) < MIN_START_FREE_B:
        print(f"refusing to start: {_free(out) / 1e9:.2f} GB free on {out}, "
              f"need {MIN_START_FREE_B / 1e9:.1f}", file=sys.stderr)
        return 2
    stop_at = None
    if stop_utc:
        h, m = map(int, stop_utc.split(":"))
        now = dt.datetime.now(dt.timezone.utc)
        tgt = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if tgt <= now:
            tgt += dt.timedelta(days=1)
        stop_at = tgt.timestamp()

    listing, wins = {}, []
    for st in stations:
        w = list_windows(data, st)
        listing[st] = (len(w), sorted({d for d, _ in w}))
        wins += [(st, d, p) for d, p in w]
        print(f"{st}: {len(w)} windows, days {listing[st][1]}", flush=True)

    scan_p, fit_p = out / "scan.csv", out / "fits.csv"
    stopped = 0
    try:
        have = {r["path"] for r in read_scan(scan_p)}
        todo = [w for w in wins if w[2] not in have]
        print(f"{len(todo)} windows to scan, {len(have)} already scanned", flush=True)
        new = not scan_p.exists() or scan_p.stat().st_size == 0
        with open(scan_p, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(SCAN_COLS)
            _stream(scan_one, todo, workers, w, f, SCAN_COLS, out, stop_at, "scan")

        in_scope = {p for _, _, p in wins}
        scan = [r for r in read_scan(scan_p) if r["path"] in in_scope]
        sel = select(scan)
        for (st, gs), (paths, floor, fb) in sorted(sel.items()):
            print(f"{st} gs {gs}: {len(paths)} windows, floor {floor:.1f}"
                  f"{' (fallback)' if fb else ''}", flush=True)
        have = {r["path"] for r in read_fits(fit_p)}
        todo = [(st, gs, p) for (st, gs), (paths, _, _) in sorted(sel.items())
                for p in paths if p not in have]
        # Interleave so a stop leaves every group some windows.
        todo.sort(key=lambda t: t[2][-30:])
        print(f"{len(todo)} windows to fit, {len(have)} already fitted", flush=True)
        new = not fit_p.exists() or fit_p.stat().st_size == 0
        with open(fit_p, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(FIT_COLS)
            _stream(fit_one, todo, workers, w, f, FIT_COLS, out, stop_at, "fit")
    except _Stop:
        stopped = 3
        scan = [r for r in read_scan(scan_p) if r["path"] in {p for _, _, p in wins}]
        sel = select(scan)

    fits = read_fits(fit_p)
    summ = summarise(sel, fits)
    notes = ["", "The run stopped early (disk or clock); the table covers the "
             "windows fitted so far."] if stopped else []
    v = write_outputs(out, summ, listing, time.time() - t_start, notes)
    print(f"verdict: {v}", flush=True)
    return stopped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--stations", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--stop-utc", default=None, help="HH:MM UTC; stop cleanly then")
    a = ap.parse_args(argv)
    return run(Path(a.data), [s for s in a.stations.split(",") if s],
               Path(a.out), min(a.workers, 4), a.stop_utc)


if __name__ == "__main__":
    sys.exit(main())
