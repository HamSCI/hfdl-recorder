"""Retention for hfdl-recorder's local squitter_timing rows (contract 17.7 `storage expire`).

The squitter batch (``timing/batch.py``) writes one ``squitter_timing`` row
per analysed window into sigmond's shared sink: table ``pending_uploads``,
``target_db`` ``hfdl``, ``producer`` ``hfdl-recorder``, ``local`` 1.  The
uploader skips local rows and so never deletes them; this verb does.

sigmond's hourly pass (``smd storage expire``) runs, as root::

    hfdl-recorder storage expire --target hfdl.squitter_timing --days N \\
        --max-seconds S --json

N comes from the inventory sink's ``retention_days`` (``RETENTION_DAYS``),
or from ``/etc/sigmond/storage.toml [retention]
"hfdl-recorder:hfdl.squitter_timing"`` when the operator sets one.

The sink holds every client's rows, so the kit's ``prune_rows`` (one table,
one time column, every row) cannot serve here.  This module deletes in its
own short batches, each one its own commit, and every DELETE names all four
of target_db, target_table, producer and local = 1.  No other row can go.

Row age: ``queued_at``, the writer's wall clock at flush,
``datetime.now(timezone.utc).isoformat()`` ("2026-11-09T12:00:00.123456+00:00").
That text sorts lexically against a cut written "YYYY-MM-DDTHH:MM:SS".  The
window's own time sits a few days before it at most (windows live 5 days),
which is small against the retention.  A row whose queued_at does not start in that
form never goes.

A second pass, a safety net: the batch also writes shipped rows
(``sigmondb.hfdl_squitter``, ``local`` 0).  hs-uploader deletes a row once
sent, so a shipped row still here after ``STALE_SHIPPED_DAYS`` (a fixed 7,
whatever ``--days`` says) has not gone out.  Whether it ever will turns on
hs-uploader, asked as the batch asks (``uploader_features``), and only when
such rows exist:

- feature definitely absent (or an older hs-uploader): nothing will send
  them; they go, counted in ``stale_shipped_deleted`` and logged.
- feature present: they are held on purpose (hold or fill mode, a wd30
  outage); unknown: no one can say.  Either way they stay, counted in
  ``stale_shipped_held``, and a WARNING gives their count and oldest age.

``deleted`` stays the local rows of the target sigmond named.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

RETENTION_DAYS = 7      # Michael, 2026-12-14
TARGET_DB = "hfdl"              # timing/batch.py MODE
TARGET_TABLE = "squitter_timing"  # timing/batch.py TABLE
TARGET = f"{TARGET_DB}.{TARGET_TABLE}"
PRODUCER = "hfdl-recorder"
SHIPPED_DB = "sigmondb"           # timing/batch.py SIGMONDB_MODE
SHIPPED_TABLE = "hfdl_squitter"   # timing/batch.py SQUITTER_TABLE
STALE_SHIPPED_DAYS = 7            # unsent this long: no uploader will send it
SIGMOND_LIB = "/opt/git/sigmond/sigmond/lib"
NO_SUCH_TABLE = "no such table"   # the kit's word; sigmond logs it once at INFO
_ISO_GLOB = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T*"

logger = logging.getLogger(__name__)


def load_kit():
    """Import sigmond's client kit, or return None when it cannot load."""
    try:
        from sigmond.storage import client_kit
        return client_kit
    except ImportError:
        pass
    mod = sys.modules.get("sigmond")
    if mod is not None and getattr(mod, "__file__", None) is None:
        for k in [k for k in sys.modules if k == "sigmond" or k.startswith("sigmond.")]:
            del sys.modules[k]
    if SIGMOND_LIB not in sys.path:
        sys.path.append(SIGMOND_LIB)
    try:
        from sigmond.storage import client_kit
        return client_kit
    except ImportError:
        return None


def _find_sink() -> Optional[str]:
    """The sink the batch's writer uses, by the writer's own rule (env,
    sink.toml, legacy, state dir): the same module Writer.from_env reads."""
    from sigmond import hamsci_sink
    return hamsci_sink.writer.sink_path()


def _answer(target: str, days: int, deleted: int = 0, complete: bool = False,
            refused: bool = False, reason: str = "", stale_shipped: int = 0,
            stale_held: int = 0) -> dict:
    return {"target": target, "days": days, "deleted": deleted, "unit": "rows",
            "complete": complete, "refused": refused, "reason": reason,
            "stale_shipped_deleted": stale_shipped, "stale_shipped_held": stale_held}


def _cutoff(now: float, days: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now - days * 86400))


def _delete_batch(con, cutoff: str, batch_rows: int) -> int:
    """Delete at most batch_rows of our own local rows older than cutoff."""
    cur = con.execute(
        "DELETE FROM pending_uploads WHERE id IN ("
        " SELECT id FROM pending_uploads"
        " WHERE target_db = ? AND target_table = ? AND producer = ? AND local = 1"
        "   AND typeof(queued_at) = 'text' AND queued_at GLOB ? AND queued_at < ?"
        " ORDER BY id LIMIT ?)",
        (TARGET_DB, TARGET_TABLE, PRODUCER, _ISO_GLOB, cutoff, int(batch_rows)))
    return cur.rowcount


def _delete_stale_shipped_batch(con, cutoff: str, batch_rows: int) -> int:
    """Delete at most batch_rows of our own shipped hfdl_squitter rows,
    still unsent, older than cutoff."""
    cur = con.execute(
        "DELETE FROM pending_uploads WHERE id IN ("
        " SELECT id FROM pending_uploads"
        " WHERE target_db = ? AND target_table = ? AND producer = ? AND local = 0"
        "   AND typeof(queued_at) = 'text' AND queued_at GLOB ? AND queued_at < ?"
        " ORDER BY id LIMIT ?)",
        (SHIPPED_DB, SHIPPED_TABLE, PRODUCER, _ISO_GLOB, cutoff, int(batch_rows)))
    return cur.rowcount


def _stale_shipped(con, cutoff: str) -> tuple[int, Optional[str]]:
    """How many shipped rows _delete_stale_shipped_batch would take, and
    the oldest one's queued_at."""
    n, oldest = con.execute(
        "SELECT count(*), min(queued_at) FROM pending_uploads"
        " WHERE target_db = ? AND target_table = ? AND producer = ? AND local = 0"
        "   AND typeof(queued_at) = 'text' AND queued_at GLOB ? AND queued_at < ?",
        (SHIPPED_DB, SHIPPED_TABLE, PRODUCER, _ISO_GLOB, cutoff)).fetchone()
    return int(n), oldest


def _age_days(queued_at: Optional[str], now: float) -> float:
    try:
        ts = datetime.fromisoformat(queued_at)
    except (TypeError, ValueError):
        return float("nan")
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return (now - ts.timestamp()) / 86400


def _is_locked(exc: sqlite3.OperationalError) -> bool:
    m = str(exc).lower()
    return "locked" in m or "busy" in m


def expire_target(target: str, days: int, max_seconds: int, *,
                  sink: Optional[str] = None,
                  sink_finder: Optional[Callable[[], Optional[str]]] = None,
                  kit=None, kit_loader: Optional[Callable] = None,
                  now: Optional[float] = None, batch_rows: int = 2000,
                  pause_s: float = 0.05, busy_s: float = 0.25,
                  clock: Callable[[], float] = time.monotonic,
                  sleep: Callable[[float], None] = time.sleep,
                  features_probe: Optional[Callable] = None) -> dict:
    """Delete hfdl-recorder's local squitter_timing rows older than `days`;
    then its shipped hfdl_squitter rows still unsent past STALE_SHIPPED_DAYS,
    but only when `features_probe` (default: uploader_features.probe) says
    hs-uploader definitely lacks the feature."""
    days = int(days)
    if target != TARGET:
        return _answer(target, days, refused=True,
                       reason=f"not an hfdl-recorder target: {target!r}")
    if days < 1:
        return _answer(target, days, refused=True, reason=f"days must be >= 1; got {days}")
    if kit is None:
        kit = (kit_loader or load_kit)()
        if kit is None:
            return _answer(target, days, refused=True,
                           reason="sigmond client kit not available")
    if sink is None:
        try:
            sink = (sink_finder or _find_sink)()
        except Exception as exc:
            return _answer(target, days, refused=True, reason=f"sink lookup failed: {exc}")
    if not sink or not os.path.isfile(sink):
        return _answer(target, days, complete=True, reason="no sink")
    t = now if now is not None else time.time()
    deadline = clock() + max(0, int(max_seconds))
    cutoff = _cutoff(t, days)
    try:
        # Become the sink's owner before any connection: a root-owned
        # -wal/-shm would lock every writer out.
        kit.drop_to_owner(sink)
        uri = Path(sink).resolve().as_uri() + "?mode=rw"
        con = sqlite3.connect(uri, uri=True, timeout=busy_s, isolation_level=None)
    except Exception as exc:
        return _answer(target, days, refused=True, reason=str(exc))
    counts = {"local": 0, "shipped": 0, "held": 0}

    def drain(key: str, delete, cut: str) -> Optional[str]:
        """Delete in batches until none is left (None), or say why not."""
        while True:
            if clock() >= deadline:
                return "deadline"
            for attempt in range(6):
                try:
                    n = delete(con, cut, batch_rows)
                    break
                except sqlite3.OperationalError as exc:
                    if not _is_locked(exc):
                        raise
                    if attempt == 5:
                        return "database locked"
                    sleep(pause_s)
            counts[key] += n
            if n < batch_rows:
                return None
            sleep(pause_s)          # yield to the writers between batches

    def answer(**kw) -> dict:
        if counts["shipped"]:
            logger.warning("expired %d unsent %s.%s rows older than %d days: no "
                           "hs-uploader sent them", counts["shipped"], SHIPPED_DB,
                           SHIPPED_TABLE, STALE_SHIPPED_DAYS)
        return _answer(target, days, counts["local"],
                       stale_shipped=counts["shipped"], stale_held=counts["held"], **kw)

    def shipped_pass() -> Optional[str]:
        stale_cut = _cutoff(t, STALE_SHIPPED_DAYS)
        n, oldest = _stale_shipped(con, stale_cut)
        if not n:
            return None
        from hfdl_recorder import uploader_features as uf
        p = (features_probe or uf.probe)()
        if p.squitter == uf.ABSENT:
            return drain("shipped", _delete_stale_shipped_batch, stale_cut)
        counts["held"] = n
        why = ("hs-uploader offers " + uf.SQUITTER_FEATURE
               if p.squitter == uf.PRESENT
               else "cannot tell whether hs-uploader offers "
                    f"{uf.SQUITTER_FEATURE} ({p.cause})")
        logger.warning("%d unsent %s.%s rows older than %d days, oldest %.1f days; "
                       "kept: %s", n, SHIPPED_DB, SHIPPED_TABLE, STALE_SHIPPED_DAYS,
                       _age_days(oldest, t), why)
        return None

    try:
        if con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                       "AND name = 'pending_uploads'").fetchone() is None:
            return _answer(target, days, complete=True, reason=NO_SUCH_TABLE)
        why = drain("local", _delete_batch, cutoff)
        if why is None:
            why = shipped_pass()
        if why is not None:
            return answer(reason=why)
        return answer(complete=True)
    except Exception as exc:
        return answer(refused=True, reason=str(exc))
    finally:
        con.close()


def add_expire_verb(subparsers) -> None:
    """`storage expire --target T --days N [--max-seconds S] --json`, the kit's
    shape.  The kit loads only when the verb runs; without it the verb exits 2,
    which sigmond reads as "not supported"."""
    storage = subparsers.add_parser("storage", help="storage verbs (contract 17.7)")
    verbs = storage.add_subparsers(dest="storage_cmd")
    p = verbs.add_parser("expire", help="delete local squitter_timing rows past N days, and unsent hfdl_squitter rows past 7 no uploader will send")
    p.add_argument("--target", required=True)
    p.add_argument("--days", type=int, required=True)
    p.add_argument("--max-seconds", type=int, default=600)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_do_expire)


def _do_expire(args) -> int:
    kit = load_kit()
    if kit is None:
        print("sigmond client kit not available", file=sys.stderr)
        return 2
    print(json.dumps(expire_target(args.target, args.days, args.max_seconds, kit=kit)))
    return 0
