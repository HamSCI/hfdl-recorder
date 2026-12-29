"""HfdlRecorder: orchestrates one radiod's per-band pipelines.

One ``HfdlRecorder`` per radiod (= one systemd unit). Provisions a
ka9q channel for each enabled band, groups them into ``MultiStream``
instances by multicast destination (typically all bands land on
``hfdl.local`` per the ka9q-radio HFDL fragment, so a single MultiStream),
and supervises one :class:`BandPipeline` per band.
"""

from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from typing import Optional

from hfdl_recorder.config import (
    get_enabled_bands,
    resolve_radiod_status,
)
from hfdl_recorder.core.band_pipeline import BandPipeline
from hfdl_recorder.core.ch_tailer import ChTailer
from hfdl_recorder.probe.emitter import ProbeEmitter
from hfdl_recorder.core.spool_rotation import DEFAULT_KEEP_DAYS, SpoolRotator
from hfdl_recorder.core.radiod import (
    F16_NO_SAMPLES_FALLBACK_SEC,
    HFDL_ENCODING,
    HFDL_PRESET,
    band_filter_edges,
    f16_fallback_due,
    f16_refused,
)

logger = logging.getLogger(__name__)


# Wait before each background retry of a band that radiod never confirmed:
# 5, 10, 20, 40, then 60 s for ever.
RETRY_BACKOFF_SEC = (5, 10, 20, 40, 60)


def retry_delay_sec(attempt: int) -> float:
    """Seconds to wait before retry ``attempt`` (0-based); caps at 60 s."""
    return RETRY_BACKOFF_SEC[min(attempt, len(RETRY_BACKOFF_SEC) - 1)]


def _provision_errors() -> tuple:
    """The errors ensure_channel documents that a retry can cure: radiod
    never confirmed the channel (TimeoutError) or a command failed
    (CommandError).  A band that raises one is skipped and retried.  A
    ValidationError (the band's own parameters are bad) fails the band for
    good; anything else stays fatal."""
    from ka9q import CommandError
    return (TimeoutError, CommandError)


class _JoinedBand:
    """What provisioning one band created; a late band's rollback undoes it."""

    __slots__ = ("pipeline", "multi", "key", "new_multi", "keeper_entry")

    def __init__(self, pipeline, multi, key, new_multi, keeper_entry):
        self.pipeline = pipeline
        self.multi = multi
        self.key = key
        self.new_multi = new_multi
        self.keeper_entry = keeper_entry


class HfdlRecorder:
    """Manages all enabled HFDL bands for a single radiod."""

    def __init__(
        self,
        config: dict,
        radiod_block: dict,
        *,
        reporter_id: Optional[str] = None,
    ):
        self._config = config
        self._radiod = radiod_block
        # Phase 6: canonical identifier is the mDNS status name.
        self._radiod_id = resolve_radiod_status(radiod_block)
        # Phase-5 (sigmond MULTI-INSTANCE-ARCHITECTURE.md §3): per-
        # instance reporter ID.  None on legacy single-instance hosts;
        # ChTailer falls back to radiod_id at row construction.
        self._reporter_id = reporter_id

        self._pipelines: list[BandPipeline] = []
        self._multi_streams: list = []
        # (MultiStream, ssrc) pairs for LIFETIME keep-alive — populated
        # at provisioning, consumed by the lifetime thread.
        # (MultiStream, BandPipeline): the keep-alive refreshes the slot's
        # CURRENT SSRC, which MultiStream may re-key on a restore.
        self._lifetime_entries: list[tuple[object, BandPipeline]] = []
        self._ch_tailers: list[ChTailer] = []
        self._probe: Optional[ProbeEmitter] = None
        self._probe_stop = threading.Event()
        self._probe_thread: Optional[threading.Thread] = None
        self._control = None
        self._running = False
        self._bands_started_mono = 0.0
        self._reexec_f32 = False

        # radiod LIFETIME tag (ka9q-python ≥3.13.0).  0 = an explicit
        # LIFETIME 0 (never expires) + no keep-alive; >0 = self-destruct after N frames,
        # refreshed at frames/4 cadence while we're alive.
        proc = config.get("processing", {})
        self._radiod_lifetime_frames: int = int(
            proc.get("radiod_lifetime_frames", 0)
        )
        self._lifetime_thread: threading.Thread | None = None

        # Squitter timing windows (off by default).  One keeper per band;
        # each entry: (keeper, ssrc, ChannelCounterMap).
        self._timing_cfg: dict = config.get("timing_squitters", {}) or {}
        self._keepers: list[tuple] = []
        self._timing_thread: threading.Thread | None = None
        self._authority_reader = None

        # Bands whose channel radiod has not confirmed yet; a background
        # thread retries them (RETRY_BACKOFF_SEC) until each joins.
        self._bands: list = []
        self._pending_bands: list = []
        # Bands ensure_channel refused with a ValidationError: their own
        # parameters are bad, so no retry can bring them up.
        self._failed_bands: list = []
        self._multi_by_group: dict[tuple, object] = {}
        self._lifetime_arg: int = self._radiod_lifetime_frames
        self._stop_event = threading.Event()
        # Waits ``sec``; True means shutdown was asked for.  Tests swap it.
        self._retry_wait = self._stop_event.wait
        self._retry_thread: threading.Thread | None = None
        self._join_lock = threading.Lock()
        self._retry_errors_seen: set = set()

    def run(self) -> None:
        self._running = True
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)

        try:
            self._provision()
            self._start()
            self._bands_started_mono = time.monotonic()
            self._start_lifetime_keepalive()
            self._start_spool_rotation()
            self._notify_ready()
            self._start_band_retry()
            self._main_loop()
        except Exception:
            logger.exception("Fatal error in hfdl-recorder")
            # Re-raise so the process exits non-zero and systemd sees a
            # failure, not a clean stop.
            raise
        finally:
            self._shutdown()
        if self._reexec_f32:
            self._exec_with_f32()

    def _check_f16_fallback(self) -> None:
        """Ask once per main-loop pass whether radiod has refused F16, or is
        silently failing it (see radiod.F16_NO_SAMPLES_FALLBACK_SEC); if so,
        stop and let run() re-execute this process with HFDL_IQ_ENCODING=f32."""
        if self._reexec_f32 or not self._bands_started_mono:
            return
        if f16_refused(HFDL_ENCODING, [p.granted_encoding for p in self._pipelines]):
            logger.error(
                "F16 IQ asked for, but radiod's status reports another encoding: "
                "radiod was likely built without float16 (x86 gcc < 12, e.g. "
                "Ubuntu 22.04).  Restarting hfdl-recorder with "
                "HFDL_IQ_ENCODING=f32; set it in the unit to skip this.")
            self._stop_for_f32()
            return
        if not f16_fallback_due(
            HFDL_ENCODING, self._bands_started_mono, time.monotonic(),
            [p.last_sample_mono for p in self._pipelines],
        ):
            return
        logger.error(
            "F16 IQ asked for, but none of %d bands has had a sample in %.0f s: "
            "radiod was likely built without float16 (x86 gcc < 12, e.g. "
            "Ubuntu 22.04) and queues F16 output without sending it, which "
            "grows radiod until the OOM killer stops it.  Restarting "
            "hfdl-recorder with HFDL_IQ_ENCODING=f32; set it in the unit to "
            "skip this wait.",
            len(self._pipelines), F16_NO_SAMPLES_FALLBACK_SEC,
        )
        self._stop_for_f32()

    def _stop_for_f32(self) -> None:
        self._reexec_f32 = True
        self._running = False
        self._stop_event.set()

    def _exec_with_f32(self) -> None:
        env = dict(os.environ)
        env["HFDL_IQ_ENCODING"] = "f32"
        argv = [sys.executable] + list(getattr(sys, "orig_argv", [sys.executable] + sys.argv)[1:])
        logger.info("re-executing with HFDL_IQ_ENCODING=f32: %s", argv)
        for handler in logging.getLogger().handlers:
            try:
                handler.flush()
            except Exception:
                pass
        os.execve(sys.executable, argv, env)

    # -- provisioning --

    def _provision(self) -> None:
        """Resolve radiod, ensure_channel per band, group MultiStreams."""
        from ka9q import RadiodControl

        status = resolve_radiod_status(self._radiod)
        logger.info("Connecting to radiod at %s", status)
        # client_id makes ka9q-python derive a per-(client, radiod)
        # multicast destination so HFDL bands never share a multicast
        # group with peer clients on the same radiod.  CONTRACT v0.3
        # §7 / ka9q-python ≥ 3.14.0.
        self._control = RadiodControl(status, client_id="hfdl-recorder")

        bands = get_enabled_bands(self._radiod)
        if not bands:
            raise ValueError(
                f"No HFDL bands enabled for radiod {self._radiod_id!r}"
            )

        # Always send an explicit LIFETIME: 0 means "never expires" to
        # radiod.  Omitting the tag (lifetime=None) would hand the channel
        # radiod's default for tagless dynamic channels, which ka9q-radio
        # PR #316 sets to 20 s.  Only a finite lifetime gets a keep-alive.
        self._lifetime_arg = self._radiod_lifetime_frames
        self._bands = list(bands)

        # One band that radiod never confirms must not stop the others:
        # skip it now, retry it in the background (_retry_pending_bands).
        # After the first timeout, defer every band not yet tried without
        # trying it: each timeout costs seconds (ensure_channel, then
        # attach's own), and twelve of them would outlast TimeoutStartSec
        # before READY=1.
        for i, band in enumerate(bands):
            joined, exc = self._try_provision_band(band, "will retry")
            if joined is not None:
                if joined.keeper_entry is not None:
                    self._keepers.append(joined.keeper_entry)
                continue
            if band not in self._failed_bands:
                self._pending_bands.append(band)
            if isinstance(exc, TimeoutError) and i + 1 < len(bands):
                rest = bands[i + 1:]
                self._pending_bands.extend(rest)
                logger.warning(
                    "radiod %s timed out on %s; deferring %d untried band(s) "
                    "(%s) to the background retry",
                    self._radiod_id, band.name, len(rest),
                    ", ".join(b.name for b in rest),
                )
                break

        if len(self._failed_bands) == len(bands):
            raise ValueError(
                f"Every enabled HFDL band on radiod {self._radiod_id!r} has "
                f"invalid parameters; check the config"
            )

        self._multi_streams = list(self._multi_by_group.values())
        logger.info(
            "Provisioned %d band(s) across %d multicast group(s) on radiod %s",
            len(self._pipelines), len(self._multi_streams), self._radiod_id,
        )
        if self._pending_bands:
            logger.warning(
                "%d band(s) not provisioned on radiod %s (%s); retrying in "
                "the background%s",
                len(self._pending_bands), self._radiod_id,
                ", ".join(b.name for b in self._pending_bands),
                "" if self._pipelines else "; no band is up yet",
            )

    def _try_provision_band(self, band, next_step: str):
        """Provision one band.  Returns ``(_JoinedBand, None)``, or
        ``(None, exc)`` after one log line: a WARNING naming the band, its
        frequency, the reason and ``next_step`` for an ensure_channel error;
        an ERROR for a ValidationError, which fails the band for good.
        Any other exception propagates."""
        from ka9q import ValidationError
        try:
            return self._provision_band(band), None
        except ValidationError as exc:
            logger.error(
                "%s (center=%d Hz): channel parameters rejected: %s; this "
                "band stays down and is not retried; check the config",
                band.name, band.center_hz, exc,
            )
            self._failed_bands.append(band)
            return None, exc
        except _provision_errors() as exc:
            logger.warning(
                "%s (center=%d Hz): channel not provisioned: %s: %s; %s",
                band.name, band.center_hz, type(exc).__name__, exc,
                next_step,
            )
            return None, exc

    def _provision_band(self, band) -> "_JoinedBand":
        """ensure_channel for one band, attach its BandPipeline to the
        MultiStream for its multicast group.  The squitter keeper, if any,
        is built but not registered: the caller registers it (a late band
        only after the keeper has started)."""
        from ka9q import MultiStream

        lifetime_arg = self._lifetime_arg
        logger.info(
            "Provisioning %s (center=%d Hz, sr=%d S/s)",
            band.name, band.center_hz, band.samprate_hz,
        )
        info = self._control.ensure_channel(
            frequency_hz=float(band.center_hz),
            preset=HFDL_PRESET,
            sample_rate=band.samprate_hz,
            agc_enable=0,
            gain=0.0,
            encoding=HFDL_ENCODING,
            lifetime=lifetime_arg,
        )
        # Defensive: ensure_channel can return an existing SSRC at
        # the right (freq, preset, sample_rate) but a stale
        # encoding.  Observed on bee1 after the 2026-04-27 switch
        # from HFDL_ENCODING=2 (s16be) → 4 (F32LE): five of seven
        # bands kept reporting encoding=2 to discover_channels
        # while the daemon believed it was running f32.  The
        # consumer (dumphfdl, --sample-format cf32) then read the
        # s16be bytes as float32 and produced silent garbage.
        # Force the encoding when ensure_channel's return diverges
        # from what we asked for, then re-read to confirm.
        current_enc = getattr(info, "encoding", None)
        if current_enc is not None and int(current_enc) != HFDL_ENCODING:
            logger.warning(
                "%s: ensure_channel returned ssrc=%d with "
                "encoding=%d, expected %d — forcing via "
                "set_output_encoding",
                band.name, info.ssrc, int(current_enc), HFDL_ENCODING,
            )
            try:
                self._control.set_output_encoding(
                    ssrc=info.ssrc, encoding=HFDL_ENCODING,
                )
            except Exception:
                logger.exception(
                    "%s: set_output_encoding(ssrc=%d, %d) failed",
                    band.name, info.ssrc, HFDL_ENCODING,
                )
        # Widen the "iq" preset's ±5 kHz filter to the whole band
        # (radiod.band_filter_edges).  attach() hands MultiStream the
        # same edges, so a channel it re-creates after a radiod restart
        # keeps them.
        low_edge, high_edge = band_filter_edges(band.samprate_hz)
        self._control.set_filter(
            ssrc=info.ssrc, low_edge=low_edge, high_edge=high_edge,
        )
        key = (info.multicast_address, info.port)
        multi = self._multi_by_group.get(key)
        new_multi = multi is None
        if new_multi:
            multi = MultiStream(control=self._control)

        pipeline = BandPipeline(
            band=band,
            radiod_id=self._radiod_id,
            config=self._config,
        )
        ssrc = pipeline.attach(multi, lifetime=lifetime_arg)
        # Register the group only once a channel is in it: a MultiStream
        # with no channel refuses to start.
        if new_multi:
            self._multi_by_group[key] = multi
        if lifetime_arg > 0:
            self._lifetime_entries.append((multi, pipeline))
        self._pipelines.append(pipeline)
        keeper_entry = None
        if self._timing_cfg.get("enabled"):
            try:
                keeper_entry = self._build_keeper(pipeline, ssrc)
            except Exception:
                logger.exception(
                    "%s: squitter window keeper not built; decoding "
                    "unaffected", band.name)
        return _JoinedBand(pipeline, multi, key, new_multi, keeper_entry)

    # -- background retry of bands radiod did not confirm --

    def _start_band_retry(self) -> None:
        if not self._pending_bands:
            return
        self._retry_thread = threading.Thread(
            target=self._retry_pending_bands, daemon=True, name="band-retry")
        self._retry_thread.start()

    def _retry_pending_bands(self) -> None:
        """Retry each pending band, waiting 5, 10, 20, 40, then 60 s between
        rounds, until every band has joined or shutdown is asked for."""
        attempt = 0
        while self._running and self._pending_bands:
            delay = retry_delay_sec(attempt)
            attempt += 1
            if self._retry_wait(delay) or not self._running:
                return
            next_delay = retry_delay_sec(attempt)
            pending = list(self._pending_bands)
            still = []
            for i, band in enumerate(pending):
                if self._stop_event.is_set() or not self._running:
                    still.extend(pending[i:])
                    break
                if not self._retry_band(band, attempt, next_delay):
                    if band not in self._failed_bands:
                        still.append(band)
            self._pending_bands = still

    def _retry_band(self, band, attempt: int, next_delay: float) -> bool:
        """One retry of one band; True once it has joined.  Holds the join
        lock so shutdown never tears down under a joining band, and never
        provisions once shutdown has begun."""
        next_step = f"retry {attempt} failed; next in {next_delay:g}s"
        with self._join_lock:
            if not self._running:
                return False
            try:
                joined, _exc = self._try_provision_band(band, next_step)
            except Exception as exc:
                self._log_retry_error(band, exc, next_step)
                return False
            if joined is None:
                return False
            try:
                self._activate_late_band(joined)
            except Exception:
                logger.exception(
                    "%s (center=%d Hz): channel up but the band failed to "
                    "start; rolled back, %s", band.name, band.center_hz,
                    next_step)
                self._roll_back_band(joined)
                return False
        logger.info("%s (center=%d Hz): channel up on retry %d; band joined",
                    band.name, band.center_hz, attempt)
        return True

    def _log_retry_error(self, band, exc: Exception, next_step: str) -> None:
        """A non-ka9q error on retry: the traceback the first time this
        band hits this error, a one-line WARNING after."""
        key = (band.name, type(exc).__name__, str(exc))
        first = key not in self._retry_errors_seen
        self._retry_errors_seen.add(key)
        logger.warning(
            "%s (center=%d Hz): channel not provisioned: %s: %s; %s",
            band.name, band.center_hz, type(exc).__name__, exc, next_step,
            exc_info=first,
        )

    def _activate_late_band(self, joined: "_JoinedBand") -> None:
        """Start what _start would have started for a band that joined
        after startup: its keeper, pipeline, MultiStream and tailer.
        The keeper joins _keepers only once it has started."""
        pipeline = joined.pipeline
        entry = joined.keeper_entry
        if entry is not None:
            try:
                entry[0].start()
            except Exception:
                logger.exception("squitter window keeper failed to start; "
                                 "decoding unaffected")
                pipeline.set_keeper(None)
                joined.keeper_entry = None
            else:
                self._keepers = self._keepers + [entry]
        if self._keepers and self._timing_thread is None:
            self._timing_thread = threading.Thread(
                target=self._timing_loop, daemon=True, name="squitter-timing")
            self._timing_thread.start()
        try:
            pipeline.start()
        except Exception:
            logger.exception("Failed to start pipeline %s", pipeline.name)
        if joined.new_multi and joined.multi not in self._multi_streams:
            self._multi_streams.append(joined.multi)
            try:
                joined.multi.start()
            except Exception:
                logger.exception("Failed to start MultiStream")
        self._start_ch_tailers([pipeline])
        if self._lifetime_entries and self._lifetime_thread is None:
            self._start_lifetime_keepalive()

    def _roll_back_band(self, joined: "_JoinedBand") -> None:
        """Undo a late band whose activation failed, so its next retry
        starts clean and the band never runs twice."""
        pipeline = joined.pipeline

        def quietly(fn, what):
            try:
                fn()
            except Exception:
                logger.debug("rollback %s: %s failed", pipeline.name, what,
                             exc_info=True)

        entry = joined.keeper_entry
        if entry is not None:
            quietly(entry[0].stop, "keeper stop")
            self._keepers = [e for e in self._keepers if e is not entry]
        for tailer in [t for t in self._ch_tailers
                       if getattr(t, "_band_name", None) == pipeline.name]:
            quietly(tailer.stop, "tailer stop")
            self._ch_tailers.remove(tailer)
        quietly(pipeline.stop, "pipeline stop")
        self._pipelines = [p for p in self._pipelines if p is not pipeline]
        self._lifetime_entries = [e for e in self._lifetime_entries
                                  if e[1] is not pipeline]
        multi = joined.multi
        if joined.new_multi:
            quietly(multi.stop, "MultiStream stop")
            if self._multi_by_group.get(joined.key) is multi:
                del self._multi_by_group[joined.key]
            self._multi_streams = [m for m in self._multi_streams
                                   if m is not multi]
        else:
            quietly(lambda: multi.prune_frequency(
                float(pipeline.band.center_hz)), "slot prune")

    # -- squitter timing windows --

    def _add_keeper(self, pipeline: BandPipeline, ssrc: int) -> None:
        """Build this band's WindowKeeper and register it in _keepers."""
        self._keepers.append(self._build_keeper(pipeline, ssrc))

    def _build_keeper(self, pipeline: BandPipeline, ssrc: int) -> tuple:
        """Build one WindowKeeper for this band and hand it to the pipeline.
        Returns its ``(keeper, pipeline, counter)`` entry, unregistered.

        Both labels come from the band channel's own status replies,
        gathered off the sample path: a passive listen first, then polls only
        to the slot's CURRENT SSRC and only while ``pipeline.may_poll`` holds.
        ``ssrc`` names the channel at build time, for the log.
        """
        from pathlib import Path as _Path

        from hamsci_dsp.timing import AuthorityReader

        from hfdl_recorder.timing.channel_status import (
            ChannelCounterMap,
            least_late_anchor,
        )
        from hfdl_recorder.timing.window_keeper import WindowKeeper

        if self._authority_reader is None:
            self._authority_reader = AuthorityReader()
        reader = self._authority_reader
        band = pipeline.band
        counter = ChannelCounterMap(band.name, band.samprate_hz, band.center_hz)
        counter.bind(ssrc)
        control = self._control

        def anchor_fn(rtp: int):
            live = pipeline.current_ssrc
            freq = pipeline.channel_freq_hz
            counter.bind(live, freq)
            return least_late_anchor(
                control, live, rtp, band.samprate_hz, freq_hz=freq,
                gate=pipeline.may_poll, authority_reader=reader, counter=counter,
                chain_delay_correction_ns=pipeline.chain_delay_correction_ns)

        def tier_fn():
            snap = reader.read()
            return snap.t_level_active if snap is not None else None

        ts = self._timing_cfg
        keeper = WindowKeeper(
            band=band, fs=band.samprate_hz,
            out_dir=_Path(ts["window_dir"]) / self._radiod_id,
            ground_stations=list(ts["ground_stations"]),
            anchor_fn=anchor_fn, counter_map_fn=counter.current,
            min_free_gb=float(ts["min_free_gb"]),
            retention_days=int(ts["retention_days"]),
            tier_fn=tier_fn,
        )
        pipeline.set_keeper(keeper)
        logger.info("%s: squitter windows on (ssrc=%d, dir=%s)",
                    band.name, ssrc, keeper.out_dir)
        return (keeper, pipeline, counter)

    def _note_squitter(self, frame: dict) -> None:
        # A squitter heard on one band announces frequencies on all of them.
        for keeper, _pipeline, _counter in self._keepers:
            keeper.note_squitter(frame)

    TIMING_POLL_SEC = 60.0
    TIMING_STATS_SEC = 600.0

    def _start_timing(self) -> None:
        if not self._keepers:
            return
        started = []
        for entry in self._keepers:
            keeper = entry[0]
            try:
                keeper.start()
                started.append(entry)
            except Exception:
                logger.exception("squitter window keeper failed to start; "
                                 "decoding unaffected")
                for pipeline in self._pipelines:
                    if pipeline._keeper is keeper:
                        pipeline.set_keeper(None)
        self._keepers = started
        if not self._keepers:
            return
        self._timing_thread = threading.Thread(
            target=self._timing_loop, daemon=True, name="squitter-timing")
        self._timing_thread.start()

    def _refresh_counter_maps(self) -> None:
        """One pass: each band's counter map hears its channel's status.

        A passive listen first; polls only to the slot's current SSRC while
        ``may_poll`` holds (see BandPipeline.may_poll for why).
        """
        from hfdl_recorder.timing.channel_status import gather_status

        for _keeper, pipeline, counter in self._keepers:
            ssrc = pipeline.current_ssrc
            if ssrc is None:
                continue
            freq = pipeline.channel_freq_hz
            counter.bind(ssrc, freq)
            band = pipeline.band
            for reply in gather_status(
                    self._control, ssrc, counter.polls_wanted,
                    rate=band.samprate_hz, freq_hz=freq,
                    gate=pipeline.may_poll):
                counter.add_reply(reply)

    def _timing_loop(self) -> None:
        """Keep each band's counter map fresh; log keeper stats.  Off the
        sample path; at most one status exchange per band per minute."""
        next_poll = 0.0
        next_stats = time.monotonic() + self.TIMING_STATS_SEC
        while self._running:
            now = time.monotonic()
            if now >= next_poll:
                next_poll = now + self.TIMING_POLL_SEC
                try:
                    self._refresh_counter_maps()
                except Exception:
                    logger.exception("counter map refresh failed")
            if now >= next_stats:
                next_stats = now + self.TIMING_STATS_SEC
                for keeper, _pipeline, _counter in self._keepers:
                    logger.info("%s", keeper.stats_line())
            time.sleep(1.0)

    def _start(self) -> None:
        self._start_timing()
        for pipeline in self._pipelines:
            try:
                pipeline.start()
            except Exception:
                logger.exception("Failed to start pipeline %s", pipeline.name)
        for multi in self._multi_streams:
            try:
                multi.start()
            except Exception:
                logger.exception("Failed to start MultiStream")
        self._start_ch_tailers()

    def _start_ch_tailers(self, pipelines=None) -> None:
        """Start one ChTailer per enabled band — CONTRACT v0.6 §17.

        Each tailer watches the per-band JSON spool dumphfdl writes and
        hands SPDU frames to the squitter keepers.  It does NOT stage
        decoded messages into `hfdl.spots` (Michael, 2026-11-13).  Tailers
        start when squitter keepers exist or the propagation probe is on
        (`[propagation_probe] enabled`); with neither, none start.  Failure to import / start
        is non-fatal: dumphfdl's own outputs (local JSON, optional
        airframes.io TCP) are unaffected.
        """
        probe_on = bool(
            (self._config.get("propagation_probe") or {}).get("enabled", False))
        if not self._keepers and not probe_on:
            logger.info(
                "ch_tailer: no squitter keepers and no propagation probe, so "
                "no tailers; decoded messages are not staged in the sink "
                "(Michael 2026-11-13); squitter timing is unaffected")
            return
        if pipelines is None:
            pipelines = self._pipelines
        if probe_on and pipelines and self._probe is None:
            try:
                self._probe = ProbeEmitter(self._reporter_id or "")
                self._probe_thread = threading.Thread(
                    target=self._probe_flush_loop, daemon=True, name="probe-flush")
                self._probe_thread.start()
            except Exception:
                logger.exception("propagation probe failed to start; "
                                 "squitter timing unaffected")
                self._probe = None
        logger.info(
            "ch_tailer: decoded messages are not staged in the sink "
            "(Michael 2026-11-13); squitter timing is unaffected")
        from pathlib import Path as _Path
        paths = self._config.get("paths", {})
        spool_dir = _Path(paths.get("spool_dir", "/var/lib/hfdl-recorder"))
        station = self._config.get("station", {})
        host_call = station.get("call") or station.get("station_id") or ""
        host_grid = station.get("grid_square") or station.get("grid") or ""

        try:
            from hfdl_recorder.version import GIT_INFO
            short = (GIT_INFO or {}).get("short", "")
        except Exception:
            short = ""
        try:
            from importlib.metadata import version as pkg_version
            ver = pkg_version("hfdl-recorder")
        except Exception:
            ver = "0.1.0"
        proc_version = f"{ver}+{short}" if short else ver

        for pipeline in pipelines:
            band_name = pipeline.name
            json_path = spool_dir / self._radiod_id / f"{band_name}.json"
            try:
                tailer = ChTailer(
                    json_path=json_path,
                    band_name=band_name,
                    radiod_id=self._radiod_id,
                    reporter_id=self._reporter_id,
                    station_id=station.get("station_id") or None,
                    host_call=host_call,
                    host_grid=host_grid,
                    processing_version=proc_version,
                    on_squitter=self._note_squitter if self._keepers else None,
                    on_line=self._probe.on_line if self._probe else None,
                    on_tick=self._probe.tick if self._probe else None,
                    stage_spots=False,
                )
                tailer.start()
                self._ch_tailers.append(tailer)
            except Exception:
                logger.exception(
                    "ch_tailer band=%s startup failed; dumphfdl outputs unaffected",
                    band_name,
                )

    PROBE_FLUSH_SEC = 30.0   # the tailers' own flush cadence

    def _probe_flush_loop(self) -> None:
        # Same cadence as the tailers' own flush.
        while not self._probe_stop.wait(self.PROBE_FLUSH_SEC):
            try:
                self._probe.flush()
            except Exception:
                logger.exception("propagation probe flush failed")

    # -- spool rotation --

    def _build_spool_rotator(self) -> SpoolRotator:
        from pathlib import Path as _Path
        paths = self._config.get("paths", {})
        spool_dir = _Path(paths.get("spool_dir", "/var/lib/hfdl-recorder"))
        try:
            keep = int(paths.get("spool_keep_days", DEFAULT_KEEP_DAYS))
        except (TypeError, ValueError):
            keep = DEFAULT_KEEP_DAYS
        return SpoolRotator(spool_dir / self._radiod_id,
                            [b.name for b in self._bands]
                            or [p.name for p in self._pipelines],
                            keep_days=keep)

    def _start_spool_rotation(self) -> None:
        """Rotate dumphfdl's per-band JSON spool once per UTC day.

        Runs at startup (a file left from an earlier day rotates now),
        then re-checks every 10 minutes.  Never fatal.
        """
        try:
            rotator = self._build_spool_rotator()
        except Exception:
            logger.exception("spool rotation not started; dumphfdl unaffected")
            return
        threading.Thread(target=self._spool_rotation_loop, args=(rotator,),
                         daemon=True, name="spool-rotation").start()

    def _spool_rotation_loop(self, rotator: SpoolRotator) -> None:
        while self._running:
            try:
                rotator.rotate_once()
            except Exception:
                logger.exception("spool rotation error; continuing")
            for _ in range(600):
                if not self._running:
                    return
                time.sleep(1.0)

    # -- LIFETIME keep-alive --

    def _start_lifetime_keepalive(self) -> None:
        """Refresh radiod's LIFETIME on every active SSRC at frames/4 cadence.

        No-op when radiod_lifetime_frames is 0 or no channels opted in.
        Failure to refresh (network blip, radiod restart) must not crash
        the daemon — log and continue; MultiStream's drop/restore path
        re-applies the slot's lifetime when reception resumes.
        """
        if not self._lifetime_entries:
            return
        # Refresh every quarter of the lifetime — gives 4× safety
        # margin against radiod self-destruct if a single refresh is
        # missed.  Floor at 1 s so absurd configs don't busy-loop.
        interval = max(self._radiod_lifetime_frames / 50.0 / 4.0, 1.0)
        logger.info(
            "lifetime keepalive: %d channels, %d frames, refresh every %.1fs",
            len(self._lifetime_entries),
            self._radiod_lifetime_frames,
            interval,
        )
        self._lifetime_thread = threading.Thread(
            target=self._lifetime_loop,
            args=(interval,),
            daemon=True,
            name="lifetime",
        )
        self._lifetime_thread.start()

    def _lifetime_loop(self, interval_sec: float) -> None:
        while self._running:
            time.sleep(interval_sec)
            if not self._running:
                break
            self._refresh_lifetimes()

    def _refresh_lifetimes(self) -> None:
        """One keep-alive pass, to each slot's current SSRC.  A build-time
        SSRC goes stale after a re-key: set_channel_lifetime no-ops for it,
        nothing refreshes the new channel, and radiod reaps it."""
        for multi, pipeline in self._lifetime_entries:
            ssrc = pipeline.current_ssrc
            if ssrc is None:
                continue
            try:
                multi.set_channel_lifetime(ssrc, self._radiod_lifetime_frames)
            except Exception as exc:
                logger.warning(
                    "lifetime keepalive failed (ssrc=%s): %s", ssrc, exc,
                )

    # -- systemd integration --

    def _notify_ready(self) -> None:
        self._sd_notify(b"READY=1")
        logger.info("sd_notify READY=1 sent")

    def _pet_watchdog(self) -> None:
        self._sd_notify(b"WATCHDOG=1")

    @staticmethod
    def _sd_notify(message: bytes) -> None:
        addr = os.environ.get("NOTIFY_SOCKET")
        if not addr:
            return
        try:
            import socket
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            try:
                if addr.startswith("@"):
                    addr = "\0" + addr[1:]
                sock.connect(addr)
                sock.sendall(message)
            finally:
                sock.close()
        except Exception:
            logger.debug("sd_notify failed", exc_info=True)

    # -- main loop --

    def _main_loop(self) -> None:
        watchdog_usec = os.environ.get("WATCHDOG_USEC")
        pet_interval = (
            int(watchdog_usec) / 1_000_000 / 2
            if watchdog_usec else 30.0
        )
        while self._running:
            time.sleep(min(pet_interval, 5.0))
            self._pet_watchdog()
            self._check_f16_fallback()

    def _on_signal(self, signum, frame) -> None:
        logger.info("Received signal %d, shutting down", signum)
        self._running = False
        self._stop_event.set()

    def _shutdown(self) -> None:
        logger.info("Shutting down...")
        self._running = False
        self._stop_event.set()
        # A band joining right now finishes before the teardown below.
        with self._join_lock:
            self._shutdown_locked()
        # Released: a retry waiting on the lock sees _running False and
        # returns.  Wait for it, so nothing provisions after teardown.
        thread = self._retry_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=15.0)

    def _shutdown_locked(self) -> None:
        for tailer in self._ch_tailers:
            try:
                tailer.stop()
            except Exception:
                logger.exception("Error stopping ch_tailer")
        self._probe_stop.set()
        if self._probe is not None:
            try:
                self._probe.close()
            except Exception:
                logger.exception("Error closing propagation probe")
        for multi in self._multi_streams:
            try:
                multi.stop()
            except Exception:
                logger.exception("Error stopping MultiStream")
        for pipeline in self._pipelines:
            try:
                pipeline.stop()
            except Exception:
                logger.exception("Error stopping pipeline %s", pipeline.name)
        for keeper, _pipeline, _counter in self._keepers:
            try:
                keeper.stop()
            except Exception:
                logger.exception("Error stopping window keeper")
        if self._control is not None:
            try:
                self._control.close()
            except Exception:
                pass
        logger.info("Shutdown complete")
