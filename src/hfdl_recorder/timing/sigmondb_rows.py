"""Squitter rows to sigmondb arrival and capture rows.

The mapping follows wsprdaemon-server's sigmondb/backfill_hfdl.py, which wrote the rows already
in sigmondb.  A shared parity fixture (tests/fixtures/sigmondb/parity-arrivals.jsonl, also in
wsprdaemon-server) holds the two to the same arrivals.  This module imports nothing from
wsprdaemon-server, so ARRIVAL_COLUMNS and CAPTURE_COLUMNS copy ddl.COLUMNS, less received_at,
which the server stamps.

Three choices differ from the back-fill on purpose:
- One capture per batch run and (frequency, analyzer version), not per UTC hour.  Its time is
  the run's earliest nominal frame time; its duration runs to the last frame's end.  The host
  clock never enters a timing field.
- A label-timed arrival (no delay_counter_s) has engineering delay_basis "label".  Since
  2026-11-14 (Michael: "a station can report squitters as it hears them, reporting the timing
  authority it has at the time") it names the ruler that labelled it: origin is the row's
  label_origin ("t5", "t4", "t3", "t2", "t1", "t6" for a T6 authority whose counter anchor
  never came, "coast" for an A0 station coasting on the offset it last held, "host" when no
  authority offset entered the label, "unknown" when the authority history could not say),
  u_epoch_ns the sigma hf-timestd published for that tier, or for a coast its U / 2 (k 1,
  a_level_provenance "attested"), or null with no sigma.  A row without label_origin (one
  written before then, or the back-fill's) keeps the null block.
- A T6 counter arrival carries the assumed block: u_epoch_ns 230.0, k 2.0, provenance
  "assumed", origin "t6_anchor".

Rows arrive typed as batch._row_for builds them: counter_map a JSON string or None.

hfdl_squitter (2026-12-14, Michael: the squitter rows go upstream too).  One row per analysed
window, found or not: the local squitter_timing row in sigmondb form.  The sink deletes a
shipped row on ack and never ships a local one, so the batch writes two rows per window: the
local one (pruned at 7 days by `storage expire`) and this one, which hs-uploader ships and
deletes.  SQUITTER_COLUMNS hold the fields worth a typed column; every other field of the
local row rides in ``engineering`` as text, so a new window-meta key reaches wd30 without a
schema change.  Booleans go as 0/1: wd30's ingest refuses a bool in a UInt8 column.
"""
import json
from datetime import datetime, timedelta
from typing import Optional

from hfdl_recorder.timing.frame_grid import FRAME_S

SCHEMA_VERSION = 1
U_EPOCH_NS = 230.0
K = 2.0
ORIGIN = "t6_anchor"

ARRIVAL_COLUMNS = (
    "time", "reporter_id", "tx_id", "group_key", "centre_hz", "rate_hz_per_s", "delay_ns",
    "delay_sigma_ns", "freq_hz", "level_db", "margin_db", "half_band_db", "clean_tag", "doppler_hz",
    "phase_rate", "carrier_phase_rad", "s4", "sigma_phi_rad", "detector_version",
    "schema_version", "u_epoch_ns", "k", "p", "a_level", "a_level_provenance",
    "counter_epoch_id", "origin", "engineering")
CAPTURE_COLUMNS = (
    "time", "reporter_id", "centre_hz", "rate_hz_per_s", "duration_s", "n_sweeps", "expected",
    "null_max_db", "null_median_db", "n_expected", "n_found", "detector_version", "ring_ref",
    "schema_version", "u_epoch_ns", "k", "p", "a_level", "a_level_provenance",
    "counter_epoch_id", "origin", "engineering")

_EPOCH = datetime(1970, 1, 1)
_ENG_KEYS = ("frame_index", "frame_offset", "flags", "second_peak_ratio", "second_peak_delay_s",
             "peak_width_s", "lobe_distortion", "t_level_active")
_INT_ENG = ("frame_index", "frame_offset")


def utc_iso(epoch_s: float) -> str:
    """ISO-8601 UTC with microseconds and a Z, rounded as the back-fill rounds."""
    t = _EPOCH + timedelta(microseconds=round(epoch_s * 1e6))
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _null_provenance() -> dict:
    return dict(u_epoch_ns=None, k=None, p=None, a_level="", a_level_provenance="",
                counter_epoch_id="", origin="")


def _assumed_provenance(counter_epoch_id: str) -> dict:
    return dict(u_epoch_ns=U_EPOCH_NS, k=K, p=None, a_level="", a_level_provenance="assumed",
                counter_epoch_id=counter_epoch_id or "", origin=ORIGIN)


def _label_provenance(row: dict) -> dict:
    """The block for a label-timed row: the tier that labelled it, with that tier's
    published sigma.  The null block for a row that names no label origin."""
    origin = row.get("label_origin")
    if not origin:
        return _null_provenance()
    sigma = row.get("label_sigma_ns")
    has = sigma is not None
    return dict(u_epoch_ns=float(sigma) if has else None, k=1.0 if has else None, p=None,
                a_level="", a_level_provenance="attested" if has else "",
                counter_epoch_id="", origin=str(origin))


def _counter_map(v) -> Optional[dict]:
    if isinstance(v, dict):
        return v
    if not v:
        return None
    try:
        d = json.loads(v)
    except (TypeError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _provenance(row: dict) -> dict:
    """Assumed block for a T6 row with a counter_map, else null."""
    cm = _counter_map(row.get("counter_map"))
    if row.get("t_level_active") == "T6" and cm is not None:
        g = cm.get("input_epoch_gps_s")
        return _assumed_provenance(f"ep-{int(float(g))}" if g not in (None, "") else "")
    return _null_provenance()


def _detector(row: dict) -> str:
    return f"hfdl-analyzer-{row['analyzer_version']}"


def _eng(v, key: str) -> str:
    if v is None:
        return ""
    return str(int(v)) if key in _INT_ENG else str(v)


def arrival_for(row: dict, reporter_id: str) -> Optional[dict]:
    """The sigmondb arrival for one squitter row, or None.

    None unless the row is found, not excluded, and carries a delay.  delay_counter_s gives
    basis "counter"; without it, delay_s gives basis "label" and the null block.
    """
    if not row.get("found") or row.get("excluded") or row.get("nominal_utc") is None:
        return None
    counter = row.get("delay_counter_s") is not None
    delay = row["delay_counter_s"] if counter else row.get("delay_s")
    if delay is None:
        return None
    prov = _provenance(row) if counter else _label_provenance(row)
    eng = {k: _eng(row.get(k), k) for k in _ENG_KEYS}
    eng["delay_basis"] = "counter" if counter else "label"
    doppler = row.get("doppler_hz")
    a = dict(
        time=utc_iso(row["nominal_utc"]), reporter_id=reporter_id,
        tx_id=f"hfdl:{int(row['gs_id'])}", group_key=f"hfdl {int(row['freq_khz'])} kHz",
        centre_hz=row["freq_khz"] * 1e3, rate_hz_per_s=0, delay_ns=round(delay * 1e9),
        delay_sigma_ns=None, freq_hz=None, level_db=float(row["snr_db"]), margin_db=None, half_band_db=None,
        clean_tag="squitter", doppler_hz=None if doppler is None else float(doppler),
        phase_rate=None, carrier_phase_rad=None, s4=None, sigma_phi_rad=None,
        detector_version=_detector(row), schema_version=SCHEMA_VERSION, engineering=eng,
        **prov)
    return {c: a[c] for c in ARRIVAL_COLUMNS}


SQUITTER_COLUMNS = (
    "time", "reporter_id", "tx_id", "centre_hz", "detector_version", "schema_version",
    "radiod_id", "window_file", "found", "reason", "excluded", "flags",
    "t0_utc", "nominal_utc", "arrival_utc", "a1_utc", "delay_s", "delay_counter_s",
    "label_diff_s", "arrival_offset_s", "arrival_input_index",
    "snr_db", "peak_width_s", "second_peak_ratio", "second_peak_delay_s", "doppler_hz",
    "lobe_distortion", "prekey_lead_s", "m1_shift",
    "frame_index", "frame_offset", "t_level_active", "utc_sync", "offset_ns",
    "anchor_source", "anchor_age_s", "label_origin", "label_sigma_ns", "label_tier_utc",
    "engineering")
# Copied as they stand (None stays None).
_SQ_PLAIN = ("radiod_id", "window_file", "t0_utc", "nominal_utc", "arrival_utc", "a1_utc",
             "delay_s", "delay_counter_s", "label_diff_s", "arrival_offset_s",
             "arrival_input_index", "snr_db", "peak_width_s", "second_peak_ratio",
             "second_peak_delay_s", "doppler_hz", "lobe_distortion", "prekey_lead_s",
             "anchor_age_s", "label_sigma_ns")
_SQ_TEXT = ("reason", "excluded", "flags", "t_level_active", "anchor_source", "label_origin",
            "label_tier_utc")                            # None becomes ""
_SQ_INT = ("m1_shift", "frame_index", "frame_offset", "offset_ns")
_SQ_FOLDED = ("gs_id", "freq_khz", "analyzer_version")  # into tx_id, centre_hz, detector


def _int_or_none(v):
    return None if v is None else int(round(float(v)))


def _bit(v):
    return None if v is None else int(bool(v))


def _eng_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True)
    return str(v)


def squitter_for(row: dict, reporter_id: str) -> Optional[dict]:
    """The sigmondb hfdl_squitter row for one analysed window, or None.

    None when the window has no nominal time, ground station or frequency (a batch error
    row): nothing would place it.
    """
    if row.get("nominal_utc") is None or row.get("gs_id") is None \
            or row.get("freq_khz") is None:
        return None
    s = dict(
        time=utc_iso(row["nominal_utc"]), reporter_id=reporter_id,
        tx_id=f"hfdl:{int(row['gs_id'])}", centre_hz=float(row["freq_khz"]) * 1e3,
        detector_version=_detector(row), schema_version=SCHEMA_VERSION,
        found=int(bool(row.get("found"))), utc_sync=_bit(row.get("utc_sync")))
    for k in _SQ_PLAIN:
        s[k] = row.get(k)
    for k in _SQ_TEXT:
        v = row.get(k)
        s[k] = "" if v is None else str(v)
    for k in _SQ_INT:
        s[k] = _int_or_none(row.get(k))
    s["engineering"] = {k: _eng_text(v) for k, v in row.items()
                        if k not in SQUITTER_COLUMNS and k not in _SQ_FOLDED}
    return {c: s[c] for c in SQUITTER_COLUMNS}


def captures_for(rows: list, reporter_id: str) -> list:
    """One capture per (frequency, analyzer version) over this run's rows that have a time.

    time is the earliest nominal frame time and duration_s runs to the last frame's end.
    expected maps "hfdl:<gs>" to that ground station's found fraction; n_expected counts the
    rows, n_found the rows that give an arrival.  A row without nominal_utc (a batch error)
    counts nowhere.
    """
    groups: dict = {}
    for r in rows:
        if r.get("nominal_utc") is None:
            continue
        groups.setdefault((int(r["freq_khz"]), r["analyzer_version"]), []).append(r)
    caps = []
    for (khz, _), rs in groups.items():
        times = [r["nominal_utc"] for r in rs]
        per_gs: dict = {}
        prov, n_found, n_anchored = None, 0, 0
        for r in rs:
            counts = per_gs.setdefault(f"hfdl:{int(r['gs_id'])}", [0, 0])
            counts[0] += 1
            p = _provenance(r)
            if p["origin"]:
                n_anchored += 1
                if prov is None:
                    prov = p
            if arrival_for(r, reporter_id) is not None:
                counts[1] += 1
                n_found += 1
        eng = {"source": "squitter-batch", "n_rows": str(len(rs)), "n_anchored": str(n_anchored)}
        for o in sorted({r.get("label_origin") for r in rs} - {None, ""}):
            eng[f"n_origin:{o}"] = str(sum(r.get("label_origin") == o for r in rs))
        for tx, (n, f) in per_gs.items():
            eng[f"n_rows:{tx}"] = str(n)
            eng[f"n_found:{tx}"] = str(f)
        c = dict(
            time=utc_iso(min(times)), reporter_id=reporter_id, centre_hz=khz * 1e3,
            rate_hz_per_s=0.0, duration_s=float(max(times) - min(times) + FRAME_S),
            n_sweeps=None, expected={tx: f / n for tx, (n, f) in per_gs.items()},
            null_max_db=None, null_median_db=None, n_expected=len(rs), n_found=n_found,
            detector_version=_detector(rs[0]), ring_ref="", schema_version=SCHEMA_VERSION,
            engineering=eng, **(prov or _null_provenance()))
        caps.append({k: c[k] for k in CAPTURE_COLUMNS})
    return caps
