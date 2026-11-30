"""Emit hfdl_frame, hfdl_heard and hfdl_listen rows to the sigmondb sink.

Every band's tailer thread calls one emitter, so one lock guards the writers and the counts.
Listening spans run [k*600, (k+1)*600) on the host clock.  Their counts come from the parsed
line itself, never from the row mapper, so the proof of listening does not depend on the
mapper's choices.  Nothing here logs a position or an ICAO address.
"""
from __future__ import annotations

import json
import logging
import math
import threading
import time
from typing import Callable, Optional

from hfdl_recorder.probe.rows import (
    DETECTOR_VERSION, SCHEMA_VERSION, frame_row, heard_rows)
from hfdl_recorder.timing.sigmondb_rows import utc_iso

logger = logging.getLogger(__name__)

SPAN_S = 600
POLL_S = 1.0          # the tailer's poll interval; each tick covers this much listening
TABLES = ("hfdl_frame", "hfdl_heard", "hfdl_listen")


def _default_writer_factory(**kw):
    from sigmond.hamsci_sink import Writer
    return Writer.from_env(**kw)


class _Span:
    __slots__ = ("k", "first", "last", "frames", "squitters", "aircraft_frames")

    def __init__(self, k: int) -> None:
        self.k = k
        self.first: Optional[float] = None
        self.last: Optional[float] = None
        self.frames = self.squitters = self.aircraft_frames = 0


class ProbeEmitter:
    def __init__(self, reporter_id: str, *, writer_factory: Optional[Callable] = None,
                 span_s: int = SPAN_S, clock: Callable[[], float] = time.time) -> None:
        self._reporter_id = reporter_id
        self._factory = writer_factory or _default_writer_factory
        self._span_s = span_s
        self._clock = clock
        self._lock = threading.Lock()
        self._writers: dict = {}
        self._spans: dict[str, _Span] = {}
        self._seq: dict[str, tuple] = {}      # band -> ((sec, usec), last lpdu_seq)
        self.counts = {"frames": 0, "squitters": 0, "aircraft_frames": 0, "bad_lines": 0,
                       "frame_rows": 0, "heard_rows": 0, "listen_rows": 0}

    # -- writers (call with the lock held) --

    def _writer(self, table: str):
        if table in self._writers:
            return self._writers[table]
        w = None
        try:
            w = self._factory(table=table, mode="sigmondb", schema_version=SCHEMA_VERSION,
                              producer="hfdl-recorder", batch_rows=500)
            if getattr(w, "is_noop", False):
                logger.warning("probe: sink writer for %s is a no-op; rows are dropped", table)
                w = None
        except Exception as e:  # noqa: BLE001 - the probe never stops the recorder
            logger.warning("probe: no sink writer for %s (%s); rows are dropped", table, e)
            w = None
        self._writers[table] = w
        return w

    def _insert(self, table: str, rows: list) -> None:
        if not rows:
            return
        w = self._writer(table)
        if w is None:
            return
        try:
            w.insert(rows)
        except Exception as e:  # noqa: BLE001
            logger.warning("probe: insert into %s failed (%d rows): %s", table, len(rows), e)

    # -- public --

    def on_line(self, band: str, line: str) -> None:
        line = line.strip()
        if not line:
            return
        try:
            obj = json.loads(line)
        except (ValueError, TypeError):
            with self._lock:
                self.counts["bad_lines"] += 1
            return
        if not isinstance(obj, dict):
            with self._lock:
                self.counts["bad_lines"] += 1
            return
        h = obj.get("hfdl")
        if not isinstance(h, dict):
            return
        is_sq = isinstance(h.get("spdu"), dict)
        lpdu = h.get("lpdu")
        src = lpdu.get("src") if isinstance(lpdu, dict) else None
        is_ac = isinstance(src, dict) and src.get("type") == "Aircraft"
        frame = frame_row(obj, band=band, reporter_id=self._reporter_id)
        t = h.get("t")
        t_key = (t.get("sec"), t.get("usec")) if isinstance(t, dict) else None
        heard = heard_rows(obj, reporter_id=self._reporter_id)
        with self._lock:
            # Lines count in the band's current span; the tailer's tick closes spans.
            span = self._spans.get(band) or self._span_for(band, self._clock())
            span.frames += 1
            span.squitters += is_sq
            span.aircraft_frames += is_ac
            self.counts["frames"] += 1
            self.counts["squitters"] += is_sq
            self.counts["aircraft_frames"] += is_ac
            if frame is not None:
                # One burst can carry several messages, all with the same t.  The sequence
                # number keeps their rows apart under the table's ORDER BY key.
                prev = self._seq.get(band)
                seq = min(prev[1] + 1, 255) if prev and prev[0] == t_key else 0
                self._seq[band] = (t_key, seq)
                frame["lpdu_seq"] = seq
                self._insert("hfdl_frame", [frame])
                self.counts["frame_rows"] += 1
            if heard:
                self._insert("hfdl_heard", heard)
                self.counts["heard_rows"] += len(heard)

    def tick(self, band: str, now: float) -> None:
        with self._lock:
            span = self._span_for(band, now)
            if span.first is None:
                span.first = now
            span.last = now

    def flush(self) -> None:
        with self._lock:
            for table, w in self._writers.items():
                if w is None:
                    continue
                try:
                    w.flush()
                except Exception as e:  # noqa: BLE001
                    logger.warning("probe: flush of %s failed: %s", table, e)

    def close(self) -> None:
        """Flush and close the writers.  A partial span writes no row."""
        self.flush()
        with self._lock:
            for w in self._writers.values():
                if w is not None:
                    try:
                        w.close()
                    except Exception:  # noqa: BLE001
                        pass

    # -- spans (lock held) --

    def _span_for(self, band: str, now: float) -> _Span:
        k = math.floor(now / self._span_s)
        span = self._spans.get(band)
        if span is None:
            span = self._spans[band] = _Span(k)
        elif k > span.k:
            self._finish(band, span)
            span = self._spans[band] = _Span(k)
        return span

    def _finish(self, band: str, span: _Span) -> None:
        if span.first is None or span.last is None:
            covered = 0.0
        else:
            covered = max(0.0, min(float(self._span_s), span.last - span.first + POLL_S))
        self._insert("hfdl_listen", [{
            "time": utc_iso(span.k * self._span_s),
            "reporter_id": self._reporter_id,
            "band": band,
            "span_s": self._span_s,
            "covered_s": covered,
            "frames": span.frames,
            "squitters": span.squitters,
            "aircraft_frames": span.aircraft_frames,
            "detector_version": DETECTOR_VERSION,
            "schema_version": SCHEMA_VERSION,
        }])
        self.counts["listen_rows"] += 1
