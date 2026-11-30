"""Map dumphfdl JSON frames to hfdl_frame and hfdl_heard rows for sigmondb.

Pure functions, no I/O.  No message content leaves the station: no ACARS text, flight number or
registration.  The ICAO address goes as sent, uppercase hex.  Positions are aircraft positions
as the frame reports them; they are never logged here.
"""
from datetime import datetime, timedelta, timezone
from typing import Optional

from hfdl_recorder.timing.sigmondb_rows import utc_iso

DETECTOR_VERSION = "hfdl-probe-1"
SCHEMA_VERSION = 1

FRAME_COLUMNS = (
    "time", "reporter_id", "band", "freq_hz", "direction", "gs_id", "ac_icao", "lpdu_seq", "pdu_type", "slot",
    "bit_rate", "sig_level_db", "noise_level_db", "freq_skew_hz", "lat", "lon", "alt_ft",
    "pos_time", "detector_version", "schema_version")
HEARD_COLUMNS = (
    "time", "reporter_id", "ac_icao", "lat", "lon", "pos_time", "gs_id", "freq_hz", "heard",
    "report_freq_hz", "detector_version", "schema_version")
LISTEN_COLUMNS = (
    "time", "reporter_id", "band", "span_s", "covered_s", "frames", "squitters",
    "aircraft_frames", "detector_version", "schema_version")


def _d(x) -> dict:
    return x if isinstance(x, dict) else {}


def _icao(x) -> str:
    return x.strip().upper() if isinstance(x, str) else ""


def ac_icao(lpdu: dict) -> str:
    """First non-empty of lpdu.ac_info.icao, then the aircraft endpoint's ac_info.icao."""
    lpdu = _d(lpdu)
    found = _icao(_d(lpdu.get("ac_info")).get("icao"))
    if found:
        return found
    for end in ("src", "dst"):
        ep = _d(lpdu.get(end))
        if ep.get("type") == "Aircraft":
            found = _icao(_d(ep.get("ac_info")).get("icao"))
            if found:
                return found
    return ""


def pos_time_iso(frame_epoch_s: float, hms: dict) -> Optional[str]:
    """Resolve an hour/min/sec time to the UTC date within 12 h of the frame time."""
    try:
        h, m, s = int(hms["hour"]), int(hms["min"]), int(hms["sec"])
        frame = datetime.fromtimestamp(frame_epoch_s, tz=timezone.utc)
        base = frame.replace(hour=h, minute=m, second=s, microsecond=0)
    except (TypeError, KeyError, ValueError, OverflowError, OSError):
        return None
    best = min((base + timedelta(days=d) for d in (-1, 0, 1)),
               key=lambda c: abs((c - frame).total_seconds()))
    return best.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _usable(pos) -> Optional[tuple]:
    pos = _d(pos)
    try:
        lat, lon = float(pos["lat"]), float(pos["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (abs(lat) <= 90 and abs(lon) <= 180) or (lat == 0 and lon == 0):
        return None
    return lat, lon


def _epoch(h: dict) -> Optional[float]:
    t = _d(h.get("t"))
    try:
        return float(t["sec"]) + float(t.get("usec", 0)) / 1e6
    except (KeyError, TypeError, ValueError):
        return None


def _position(hfnpdu: dict, epoch: float) -> tuple:
    """(lat, lon, alt_ft, pos_time) with None for anything unusable."""
    ll = _usable(hfnpdu.get("pos"))
    if ll is None:
        return None, None, None, None
    hms = hfnpdu.get("utc_time") or hfnpdu.get("time")
    alt = _d(hfnpdu.get("pos")).get("alt")
    try:
        alt = float(alt) if alt is not None else None
    except (TypeError, ValueError):
        alt = None
    return ll[0], ll[1], alt, pos_time_iso(epoch, hms) if hms else None


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def frame_row(obj: dict, *, band: str, reporter_id: str) -> Optional[dict]:
    """One hfdl_frame row, or None for an unusable or errored frame."""
    try:
        h = _d(_d(obj).get("hfdl"))
        epoch = _epoch(h)
        if epoch is None:
            return None
        spdu, lpdu = _d(h.get("spdu")), _d(h.get("lpdu"))
        hfnpdu = _d(lpdu.get("hfnpdu"))
        if spdu:
            if spdu.get("err"):
                return None
            direction, gs, icao, pdu_type = "squitter", _d(spdu.get("src")), "", "squitter"
        elif lpdu:
            if lpdu.get("err") or hfnpdu.get("err"):
                return None
            src, dst = _d(lpdu.get("src")), _d(lpdu.get("dst"))
            if src.get("type") == "Ground station":
                direction, gs = "ground_to_air", src
            elif src.get("type") == "Aircraft":
                direction, gs = "air_to_ground", dst if dst.get("type") == "Ground station" else {}
            else:
                return None
            icao = ac_icao(lpdu)
            pdu_type = str(_d(hfnpdu.get("type")).get("name") or "")
        else:
            return None
        lat, lon, alt, pos_time = _position(hfnpdu, epoch) if hfnpdu else (None,) * 4
        return {
            "time": utc_iso(epoch),
            "reporter_id": reporter_id,
            "band": band,
            "freq_hz": float(h["freq"]),
            "direction": direction,
            "gs_id": int(gs.get("id", 0)),
            "ac_icao": icao,
            "lpdu_seq": 0,      # the emitter numbers messages that share a burst
            "pdu_type": pdu_type,
            "slot": str(h.get("slot") or ""),
            "bit_rate": int(h.get("bit_rate") or 0),
            "sig_level_db": _num(h.get("sig_level")),
            "noise_level_db": _num(h.get("noise_level")),
            "freq_skew_hz": _num(h.get("freq_skew")),
            "lat": lat, "lon": lon, "alt_ft": alt, "pos_time": pos_time,
            "detector_version": DETECTOR_VERSION,
            "schema_version": SCHEMA_VERSION,
        }
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def heard_rows(obj: dict, *, reporter_id: str) -> list:
    """hfdl_heard rows from a Frequency data report; [] unless it names its aircraft."""
    try:
        h = _d(_d(obj).get("hfdl"))
        epoch = _epoch(h)
        lpdu = _d(h.get("lpdu"))
        hfnpdu = _d(lpdu.get("hfnpdu"))
        if epoch is None or lpdu.get("err") or hfnpdu.get("err"):
            return []
        if _d(hfnpdu.get("type")).get("name") != "Frequency data":
            return []
        icao = ac_icao(lpdu)
        if not icao:
            return []
        lat, lon, _alt, pos_time = _position(hfnpdu, epoch)
        t, report_hz = utc_iso(epoch), float(h["freq"])
        rows = []
        for entry in hfnpdu.get("freq_data") or []:
            entry = _d(entry)
            gs_id = int(_d(entry.get("gs")).get("id", 0))
            heard_ids = {_d(f).get("id") for f in entry.get("heard_on_freqs") or []}
            for f in entry.get("listening_on_freqs") or []:
                f = _d(f)
                rows.append({
                    "time": t, "reporter_id": reporter_id, "ac_icao": icao,
                    "lat": lat, "lon": lon, "pos_time": pos_time, "gs_id": gs_id,
                    "freq_hz": float(f["freq"]) * 1000.0,
                    "heard": 1 if f.get("id") in heard_ids else 0,
                    "report_freq_hz": report_hz,
                    "detector_version": DETECTOR_VERSION,
                    "schema_version": SCHEMA_VERSION,
                })
        return rows
    except (KeyError, TypeError, ValueError, AttributeError):
        return []
