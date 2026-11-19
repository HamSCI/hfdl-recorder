#!/usr/bin/env python3
"""Streaming replay: time every saved window with analyser v2 and the multi-path fit.

    fit_replay.py run   --data DIR --station b4 --out OUT --pulse pulse.toml
                        [--workers 4] [--split-every 10] [--limit N] [--sample N]
    fit_replay.py build --out OUT --data DIR [--sample N]

``run`` walks ``DIR/<station>/squitters/*/*/*.npz`` in sorted order and times
each window twice: the v2 row is the batch's own row, the fit row takes its
delay from the earliest confirmed path of ``fit_paths``.  Rows append to
``OUT/rows/<station>.{v2,fit}.jsonl``.  Every 100 windows both files are
flushed and fsynced, and only then do the windows' absolute paths join
``OUT/consumed-<station>.txt``; a run killed in between repeats those
windows, and ``build`` keeps the last row per window key.

``--sample N`` keeps one window in N, chosen by a fixed hash of the window
key (``in_sample``).  ``run`` never times the others and ``build`` drops
their rows.  The first ``run`` writes N to ``OUT/sample.txt``; a different N
later refuses, in ``run`` and in ``build``.  A missing file counts as unset.

``build`` writes
``OUT/arms/{v2,fit,fit-all}/<station>/squitter-part1.csv`` and links the
station's T3 shadow files beside each.  Devbox only; it never writes under
``DIR``.
"""
import os

# Before numpy loads: BLAS threading inflates cpu_s 2-3x and oversubscribes.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import dataclasses
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np

try:
    import tomllib
except ModuleNotFoundError:          # Python 3.10
    import tomli as tomllib

MIN_START_FREE_B = int(1.5e9)
MIN_RUN_FREE_B = int(0.75e9)
FLUSH_EVERY = 100
CHUNK = 8
MAX_WORKERS = 4

# The HFDL standard (ITU-R M.1458 section 5) fixes the transmit pulse as
# root-raised-cosine with roll-off 0.31.  A window with no table entry gets it.
DEFAULT_FAMILY = "rrc"
DEFAULT_ROLLOFF = 0.31
FAMILIES = ("rc", "rrc")


def in_sample(window_key: str, n: int) -> bool:
    """True for a fixed 1-in-n subset of window keys; n = 1 keeps every one."""
    return int(hashlib.sha256(window_key.encode()).hexdigest()[:16], 16) % n == 0


def sampled_windows(windows: list[Path], n: int) -> list[Path]:
    return [p for p in windows if in_sample(window_key(p), n)]


def check_sample(out: Path, n: int, write: bool) -> None:
    """Refuse when ``out/sample.txt`` holds another N; ``write`` records n
    when the file is missing (an unset pilot directory)."""
    if n < 1:
        raise SystemExit(f"--sample must be at least 1, got {n}")
    f = Path(out) / "sample.txt"
    try:
        have = int(f.read_text().strip())
    except FileNotFoundError:
        have = None
    except ValueError:
        raise SystemExit(f"{f} does not hold an integer; fix or remove it")
    if have is not None and have != n:
        raise SystemExit(f"sample mismatch: {f} holds N={have}, this call has "
                         f"--sample {n}; use --sample {have} or a new --out")
    if have is None and write:
        Path(out).mkdir(parents=True, exist_ok=True)
        f.write_text(f"{n}\n")


def check_space(path, start: bool) -> None:
    """Exit below 1.5 GB free at start, below 0.75 GB free mid-run."""
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    free = shutil.disk_usage(p).free
    need = MIN_START_FREE_B if start else MIN_RUN_FREE_B
    if free < need:
        what = "refusing to start" if start else "stopping"
        raise SystemExit(f"{what}: {free / 1e9:.2f} GB free on {p}, "
                         f"need {need / 1e9:.2f}")


def window_key(path: Path) -> str:
    """``<radiod_id>/<YYYYMMDD>/<name>``; the day comes from the folder."""
    path = Path(path)
    return f"{path.parent.parent.name}/{path.parent.name}/{path.name}"


def _clean(v):
    from hfdl_recorder.timing.batch import _clean as c
    return c(v)


def _all_clean(row: dict) -> dict:
    return {k: _clean(v) for k, v in row.items()}


# ---- pulse --------------------------------------------------------------

def load_pulses(path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def pulse_for(table: dict, station: str, gs_id):
    """(Pulse, source): the (station, ground station) entry's own family and
    roll-off, else the standard's pulse when no entry exists.  An entry that
    exists but cannot be read raises ValueError: no silent default."""
    from hfdl_recorder.timing.known_symbols import Pulse
    e = table.get(station, {}).get(str(gs_id))
    if e is None:
        return Pulse(DEFAULT_FAMILY, DEFAULT_ROLLOFF), "default"
    where = f"pulse entry [{station}.{gs_id}]"
    if not isinstance(e, dict):
        raise ValueError(f"{where} is not a table")
    if e.get("family") not in FAMILIES:
        raise ValueError(f"{where}: unknown family {e.get('family')!r}")
    r = e.get("rolloff")
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r):
        raise ValueError(f"{where}: roll-off {r!r} is not a number")
    return Pulse(e["family"], float(r)), "table"


# ---- one window ---------------------------------------------------------

_FIT_DEFAULTS = dict(fit_reason=None, n_paths=0, ref_path=None,
                     strongest_path=None, delay_sigma_s=None,
                     fit_resid_ratio=None, fit_n_mask=None, paths="[]",
                     fit_cpu_s=None)


def _paths_json(r) -> str:
    ref = r.paths[r.ref]
    out = []
    for q in r.paths:
        out.append({
            "rel_delay_s": q.delay_s - ref.delay_s,
            "rel_level_db": 20.0 * math.log10(abs(q.amp) / abs(ref.amp))
            if abs(q.amp) > 0 and abs(ref.amp) > 0 else None,
            "doppler_hz": q.doppler_hz - ref.doppler_hz,
            "sigma_s": q.sigma_s,
            "snr_db": q.snr_db,
        })
    return json.dumps([{k: _clean(v) for k, v in d.items()} for d in out])


def replay_one(path: Path, regs, pulse, split: bool, *,
               pulse_source: str = "default") -> tuple[dict, dict]:
    """(v2 row, fit row) of one window; both carry ``window_key``."""
    from hfdl_recorder.timing import analyzer as an
    from hfdl_recorder.timing import multipath as mp
    from hfdl_recorder.timing.batch import load_window, window_row

    path = Path(path)
    x, meta = load_window(path)
    fs, t0, nominal = float(meta["fs"]), float(meta["t0_utc"]), float(meta["nominal_utc"])

    c0 = time.process_time()
    a = an.time_squitter(x, fs, t0, nominal, refuse_ambiguous=False)
    v2_cpu = time.process_time() - c0
    key = window_key(path)

    v2_row, _ = window_row(path, meta, an.v2_view(a), regs)
    v2_row["window_key"] = key

    extra = dict(_FIT_DEFAULTS, pulse_family=pulse.family, rolloff=pulse.rolloff,
                 pulse_source=pulse_source, v2_cpu_s=v2_cpu)
    if split:
        extra.update(split_delta_s=None, split_sigma_s=None)

    flags = a.flags.split(",")
    if "ambiguous_far" in flags:
        # Stays not found in both arms; the fit is not tried.
        base = an.v2_view(a)
        extra["fit_reason"] = "ambiguous_far"
    else:
        r = mp.fit_paths(x, fs, t0, nominal, a, pulse=pulse)
        extra.update(fit_reason=r.reason, fit_cpu_s=r.cpu_s,
                     fit_n_mask=r.n_mask, fit_resid_ratio=r.resid_ratio,
                     n_paths=len(r.paths))
        if not r.ok:
            # Never version 2's numbers: a NaN-timed arrival, even its SNR.
            base = an._not_found(f"fit_{r.reason}")
        else:
            ref = r.paths[r.ref]
            base = dataclasses.replace(
                a, delay_s=ref.delay_s, arrival_utc=t0 + ref.arrival_offset_s,
                a1_utc=t0 + ref.a1_s, arrival_offset_s=ref.arrival_offset_s,
                doppler_hz=ref.doppler_hz)
            extra.update(ref_path=r.ref, strongest_path=r.strongest,
                         delay_sigma_s=ref.sigma_s, paths=_paths_json(r))
            if split:
                extra.update(_split(x, fs, t0, nominal, r, ref))

    fit_row, _ = window_row(path, meta, base, regs)
    fit_row.update(_all_clean(extra))
    fit_row["window_key"] = key
    return v2_row, fit_row


def _split(x, fs, t0, nominal, r, ref) -> dict:
    """Preamble-only minus probes-only reference delay, sigmas in quadrature."""
    from hfdl_recorder.timing import multipath as mp
    pre = mp.refit_paths(x, fs, t0, nominal, r, segments="preamble")
    prb = mp.refit_paths(x, fs, t0, nominal, r, segments="probes")
    if not (pre.ok and prb.ok):
        return dict(split_delta_s=None, split_sigma_s=None)
    a, b = pre.paths[pre.ref], prb.paths[prb.ref]
    return dict(split_delta_s=a.delay_s - b.delay_s,
                split_sigma_s=math.hypot(a.sigma_s, b.sigma_s))


# ---- workers ------------------------------------------------------------

_G: dict = {}


def _init(station: str, reg_dir: str, pulse_path: str) -> None:
    from hfdl_recorder.timing.batch import Registrations
    _G.update(station=station, regs=Registrations(Path(reg_dir)),
              table=load_pulses(pulse_path))


def _work(task: tuple) -> tuple[str, dict, dict]:
    path, split = Path(task[0]), task[1]
    key = window_key(path)
    try:
        with np.load(path, allow_pickle=False) as z:
            gs = json.loads(str(z["meta"])).get("gs_id")
        pulse, src = pulse_for(_G["table"], _G["station"], gs)
        v2, fit = replay_one(path, _G["regs"], pulse, split, pulse_source=src)
    except Exception as exc:                     # one bad window never stops a run
        from hfdl_recorder.timing.batch import _error_row
        v2, fit = _error_row(path, exc), _error_row(path, exc)
        v2["window_key"] = fit["window_key"] = key
        fit["fit_reason"] = "error"
    return key, _all_clean(v2), _all_clean(fit)


# ---- run ----------------------------------------------------------------

def list_windows(data: Path, station: str) -> list[Path]:
    root = Path(data) / station / "squitters"
    try:
        found = sorted(root.glob("*/*/*.npz"))
    except FileNotFoundError:
        return []
    return [p for p in found if not p.name.endswith(".tmp")]


def _consumed(path: Path) -> set[str]:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return set()
    return {window_key(Path(s)) for s in lines if s.strip()}


def _truncate_to_newline(path: Path) -> None:
    """Drop a torn last line left by a killed run, so the next append starts
    on a fresh line.  Its window has no manifest line yet, so it is re-timed."""
    try:
        data = path.read_bytes()
    except OSError:
        return
    if data and not data.endswith(b"\n"):
        with open(path, "r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)
            f.flush()
            os.fsync(f.fileno())


def _dump(f, rows: list[dict]) -> None:
    for r in rows:
        f.write(json.dumps(r, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())


def run(data: Path, station: str, out: Path, pulse_path: Path, workers: int = 4,
        split_every: int = 10, limit: int | None = None,
        sample: int = 1) -> int:
    data, out = Path(data), Path(out)
    check_space(out, True)
    check_sample(out, sample, write=False)    # refuse a mismatch before any write
    for gs in load_pulses(pulse_path).get(station, {}):
        pulse_for(load_pulses(pulse_path), station, gs)    # raises on a bad entry
    rows_dir = out / "rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    for arm in ("v2", "fit"):
        _truncate_to_newline(rows_dir / f"{station}.{arm}.jsonl")
    manifest = out / f"consumed-{station}.txt"
    check_sample(out, sample, write=True)     # record N once the pulse table is valid
    windows = sampled_windows(list_windows(data, station), sample)
    done = _consumed(manifest)
    todo = [(str(p), split_every > 0 and i % split_every == 0)
            for i, p in enumerate(windows) if window_key(p) not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"{station}: {len(windows)} windows, {len(done)} consumed, "
          f"{len(todo)} to do", flush=True)
    if not todo:
        return 0

    init = (station, str(data / station / "t3_shadow"), str(pulse_path))
    workers = max(1, min(workers, MAX_WORKERS))
    pool = None
    if workers == 1:
        _init(*init)
        it = map(_work, todo)
    else:
        import multiprocessing as mpc
        pool = mpc.get_context("spawn").Pool(workers, _init, init)
        it = pool.imap_unordered(_work, todo, chunksize=CHUNK)

    stopped = 0
    n = 0
    buf: list[tuple[str, dict, dict]] = []
    paths = {window_key(Path(p)): p for p, _ in todo}
    try:
        with open(rows_dir / f"{station}.v2.jsonl", "a") as f2, \
                open(rows_dir / f"{station}.fit.jsonl", "a") as ff, \
                open(manifest, "a") as fm:
            def flush() -> None:
                _dump(f2, [b[1] for b in buf])
                _dump(ff, [b[2] for b in buf])
                _dump_lines(fm, [paths[b[0]] for b in buf])    # only after both rows
                buf.clear()

            for res in it:
                buf.append(res)
                n += 1
                if len(buf) >= FLUSH_EVERY:
                    flush()
                    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} "
                          f"{n}/{len(todo)}", flush=True)
                    try:
                        check_space(out, False)
                    except SystemExit as e:
                        print(f"{e}; rerun resumes", file=sys.stderr)
                        stopped = 3
                        break
            if buf:
                flush()
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
    return stopped


def _dump_lines(f, lines: list[str]) -> None:
    for s in lines:
        f.write(os.path.abspath(s) + "\n")
    f.flush()
    os.fsync(f.fileno())


# ---- build --------------------------------------------------------------

def _read_rows(path: Path) -> tuple[dict[str, dict], int]:
    """(rows by window key, the last one written winning; unparsable lines)."""
    out: dict[str, dict] = {}
    bad = 0
    try:
        text = path.read_text()
    except OSError:
        return out, bad
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            out[r["window_key"]] = r
        except (ValueError, KeyError, TypeError):
            bad += 1
    return out, bad


def _tag_unpaired(row: dict) -> dict:
    row = dict(row)
    row["excluded"] = ",".join(t for t in (row.get("excluded") or "", "unpaired") if t)
    return row


def build(out: Path, data: Path, sample: int = 1) -> int:
    from hfdl_recorder.timing.batch import _write_csv
    out, data = Path(out), Path(data)
    check_sample(out, sample, write=False)
    stations = sorted(p.name[:-len(".v2.jsonl")]
                      for p in (out / "rows").glob("*.v2.jsonl"))
    for st in stations:
        v2, bad2 = _read_rows(out / "rows" / f"{st}.v2.jsonl")
        fit, badf = _read_rows(out / "rows" / f"{st}.fit.jsonl")
        v2 = {k: r for k, r in v2.items() if in_sample(k, sample)}
        fit = {k: r for k, r in fit.items() if in_sample(k, sample)}
        keys = sorted(set(v2) & set(fit))
        one_arm = len(set(v2) ^ set(fit))
        print(f"{st}: skipped {bad2} unparsable v2 lines, {badf} fit lines; "
              f"{one_arm} keys in only one arm", flush=True)
        arms = {"v2": [], "fit": [], "fit-all": []}
        for k in keys:
            a, b = v2[k], fit[k]
            unpaired = bool(a.get("found")) != bool(b.get("found"))
            arms["v2"].append(_tag_unpaired(a) if unpaired else a)
            arms["fit"].append(_tag_unpaired(b) if unpaired else b)
            arms["fit-all"].append(b)
        for arm, rows in arms.items():
            d = out / "arms" / arm / st
            d.mkdir(parents=True, exist_ok=True)
            _write_csv(d / "squitter-part1.csv", rows)
            for src in sorted((data / st / "t3_shadow").glob("*.jsonl")):
                dst = d / src.name
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                dst.symlink_to(src.resolve())
        print(f"{st}: {len(keys)} windows", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data", required=True)
    r.add_argument("--station", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--pulse", required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--split-every", type=int, default=10)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--sample", type=int, default=1,
                   help="keep 1 window in N; a run without --sample records "
                        "N=1 in sample.txt")
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--data", required=True)
    b.add_argument("--sample", type=int, default=1)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(Path(a.data), a.station, Path(a.out), Path(a.pulse),
                   a.workers, a.split_every, a.limit, a.sample)
    return build(Path(a.out), Path(a.data), a.sample)


if __name__ == "__main__":
    sys.exit(main())
