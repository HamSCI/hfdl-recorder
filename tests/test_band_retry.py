"""One band that radiod never confirms must not take the others down.

ensure_channel raises TimeoutError when radiod does not confirm a channel.
That used to raise out of _provision, the daemon died, systemd's StartLimit
tripped, and every HFDL band stayed down.  Now the band is skipped, retried
in the background with backoff 5, 10, 20, 40, 60, 60, ... s, and joins when
it comes up.  A fatal daemon error exits non-zero.
"""

from __future__ import annotations

import logging
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from hfdl_recorder.core.daemon import HfdlRecorder, retry_delay_sec

BANDS = [
    SimpleNamespace(name="8.9", center_hz=8_900_000, samprate_hz=36_000),
    SimpleNamespace(name="11.3", center_hz=11_300_000, samprate_hz=36_000),
    SimpleNamespace(name="13.3", center_hz=13_300_000, samprate_hz=36_000),
]


TWELVE = [SimpleNamespace(name=f"B{i}", center_hz=3_000_000 + i * 1_000_000,
                          samprate_hz=36_000) for i in range(12)]


def _recorder(config=None):
    return HfdlRecorder(
        config or {"paths": {}, "station": {}, "sinks": {}, "processing": {}},
        {"status": "host"},
    )


class _Harness:
    """Patches ka9q and BandPipeline; ``failing`` holds the center
    frequencies whose ensure_channel times out."""

    def __init__(self, failing, invalid=(), bands=BANDS, groups=None):
        self.failing = set(failing)
        self.invalid = set(invalid)
        # center_hz -> exception raised instead of a ChannelInfo
        self.raises: dict = {}
        # center_hz -> multicast address (default 239.1.1.1)
        self.groups = dict(groups or {})
        self.on_ensure = None
        self.control = mock.Mock()
        self.control.ensure_channel.side_effect = self._ensure
        self.multi = mock.Mock()
        self.multis = []
        self.pipelines = []
        self._patches = [
            mock.patch("ka9q.RadiodControl", return_value=self.control),
            mock.patch("ka9q.MultiStream", side_effect=self._multi),
            mock.patch("hfdl_recorder.core.daemon.get_enabled_bands",
                       return_value=list(bands)),
            mock.patch("hfdl_recorder.core.daemon.BandPipeline",
                       side_effect=self._pipeline),
        ]

    def _multi(self, **kw):
        m = self.multi if not self.multis else mock.Mock()
        self.multis.append(m)
        return m

    def _ensure(self, *, frequency_hz, **kw):
        if self.on_ensure is not None:
            self.on_ensure(int(frequency_hz))
        if int(frequency_hz) in self.raises:
            raise self.raises[int(frequency_hz)]
        if int(frequency_hz) in self.invalid:
            from ka9q import ValidationError
            raise ValidationError("bad sample rate")
        if int(frequency_hz) in self.failing:
            raise TimeoutError("radiod did not confirm")
        return SimpleNamespace(ssrc=int(frequency_hz) // 1000, encoding=None,
                               multicast_address=self.groups.get(
                                   int(frequency_hz), "239.1.1.1"),
                               port=5004)

    def _pipeline(self, *, band, radiod_id, config):
        p = mock.Mock()
        p.name = band.name
        p.band = band
        p.attach.return_value = band.center_hz // 1000
        self.pipelines.append(p)
        return p

    def __enter__(self):
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()


class OneBandFailsTests(unittest.TestCase):

    def test_other_bands_still_provisioned(self):
        rec = _recorder()
        with _Harness(failing={13_300_000}), \
                self.assertLogs("hfdl_recorder.core.daemon", "WARNING") as logs:
            rec._provision()
        self.assertEqual([p.name for p in rec._pipelines], ["8.9", "11.3"])
        self.assertEqual([b.name for b in rec._pending_bands], ["13.3"])
        text = "\n".join(logs.output)
        self.assertIn("13.3", text)
        self.assertIn("13300000", text)
        self.assertIn("radiod did not confirm", text)

    def test_command_error_does_not_defer_later_bands(self):
        from ka9q import CommandError
        rec = _recorder()
        with _Harness(failing=()) as h:
            h.raises[8_900_000] = CommandError("send failed")
            rec._provision()
        self.assertEqual([p.name for p in rec._pipelines], ["11.3", "13.3"])
        self.assertEqual([b.name for b in rec._pending_bands], ["8.9"])

    def test_after_one_timeout_later_bands_defer_untried(self):
        rec = _recorder()
        with _Harness(failing={8_900_000}) as h:
            rec._provision()
        tried = [c.kwargs["frequency_hz"]
                 for c in h.control.ensure_channel.call_args_list]
        self.assertEqual(tried, [8_900_000.0])
        self.assertEqual([b.name for b in rec._pending_bands],
                         ["8.9", "11.3", "13.3"])

    def test_twelve_refused_bands_cost_one_timeout_before_ready(self):
        rec = _recorder()
        calls_at_ready = []
        with _Harness(failing={b.center_hz for b in TWELVE},
                      bands=TWELVE) as h:
            rec._notify_ready = lambda: calls_at_ready.append(
                h.control.ensure_channel.call_count)
            rec._start_spool_rotation = lambda: None
            rec._start_band_retry = lambda: None
            rec._main_loop = lambda: None
            with mock.patch("signal.signal"):
                rec.run()
        self.assertEqual(calls_at_ready, [1])
        self.assertEqual(len(rec._pending_bands), 12)

    def test_all_bands_failing_does_not_raise(self):
        rec = _recorder()
        with _Harness(failing={b.center_hz for b in BANDS}):
            rec._provision()
        self.assertEqual(rec._pipelines, [])
        self.assertEqual(len(rec._pending_bands), 3)


class BackoffTests(unittest.TestCase):

    def test_schedule_grows_and_caps_at_60(self):
        self.assertEqual([retry_delay_sec(i) for i in range(8)],
                         [5, 10, 20, 40, 60, 60, 60, 60])

    def test_failed_band_retries_with_growing_waits_then_joins(self):
        rec = _recorder()
        waits = []
        with _Harness(failing={11_300_000}) as h:
            rec._provision()
            rec._running = True

            def fake_wait(sec):
                waits.append(sec)
                if len(waits) == 6:          # radiod comes back
                    h.failing.clear()
                return False                 # not stopping
            rec._retry_wait = fake_wait
            with self.assertLogs("hfdl_recorder.core.daemon", "INFO") as logs:
                rec._retry_pending_bands()
        self.assertEqual(waits, [5, 10, 20, 40, 60, 60])
        self.assertEqual(rec._pending_bands, [])
        self.assertIn("11.3", [p.name for p in rec._pipelines])
        joined = rec._pipelines[-1]
        joined.start.assert_called_once()
        warnings = [r for r in logs.records
                    if r.levelno == logging.WARNING and "11.3" in r.getMessage()]
        # One WARNING per failed attempt for the band, no more.
        self.assertEqual(len(warnings), 5)
        infos = [r for r in logs.records
                 if r.levelno == logging.INFO and "joined" in r.getMessage()
                 and "11.3" in r.getMessage()]
        self.assertEqual(len(infos), 1)

    def test_retry_loop_stops_on_shutdown(self):
        rec = _recorder()
        with _Harness(failing={11_300_000}):
            rec._provision()
            rec._running = True
            rec._retry_wait = lambda sec: True   # stop requested
            rec._retry_pending_bands()
        # 13.3 was deferred untried after 11.3 timed out.
        self.assertEqual([b.name for b in rec._pending_bands], ["11.3", "13.3"])


class ValidationErrorTests(unittest.TestCase):
    """A ValidationError means the band's own parameters are bad; a retry
    can never succeed, so the band fails for good and is never retried."""

    def test_invalid_band_logs_error_once_and_is_never_retried(self):
        rec = _recorder()
        waits = []
        with _Harness(failing={11_300_000}, invalid={13_300_000}) as h:
            with self.assertLogs("hfdl_recorder.core.daemon", "INFO") as logs:
                rec._provision()
                rec._running = True

                def fake_wait(sec):
                    waits.append(sec)
                    if len(waits) == 3:
                        h.failing.clear()
                    return len(waits) > 10   # bound the loop if it never ends
                rec._retry_wait = fake_wait
                rec._retry_pending_bands()
        self.assertEqual([p.name for p in rec._pipelines], ["8.9", "11.3"])
        self.assertEqual([b.name for b in rec._failed_bands], ["13.3"])
        self.assertEqual(rec._pending_bands, [])
        tried = [c.kwargs["frequency_hz"]
                 for c in h.control.ensure_channel.call_args_list]
        self.assertEqual(tried.count(13_300_000.0), 1)
        errors = [r for r in logs.records if r.levelno == logging.ERROR]
        self.assertEqual(len(errors), 1)
        msg = errors[0].getMessage()
        for part in ("13.3", "13300000", "bad sample rate", "check the config"):
            self.assertIn(part, msg)
        self.assertFalse(any("13.3 (center=" in r.getMessage()
                             for r in logs.records
                             if r.levelno == logging.WARNING))

    def test_every_band_invalid_is_a_config_error(self):
        rec = _recorder()
        with _Harness(failing=(), invalid={b.center_hz for b in BANDS}), \
                self.assertRaises(ValueError):
            rec._provision()

    def test_every_band_invalid_exits_nonzero_from_run(self):
        rec = _recorder()
        rec._main_loop = lambda: None
        rec._start_band_retry = lambda: None
        rec._notify_ready = lambda: None
        rec._start_spool_rotation = lambda: None
        with _Harness(failing=(), invalid={b.center_hz for b in BANDS}), \
                mock.patch("signal.signal"), self.assertRaises(ValueError):
            rec.run()

    def test_invalid_plus_timed_out_bands_keep_daemon_up(self):
        rec = _recorder()
        with _Harness(failing={11_300_000}, invalid={8_900_000}):
            rec._provision()
        self.assertEqual([b.name for b in rec._pending_bands], ["11.3", "13.3"])
        self.assertEqual([b.name for b in rec._failed_bands], ["8.9"])


def _pending_recorder(h, rec, failing_now=()):
    """Provision with every band timing out, then let radiod confirm all
    but ``failing_now``; leave the recorder running."""
    rec._provision()
    h.failing = set(failing_now)
    rec._running = True
    return rec


class RetryRobustnessTests(unittest.TestCase):

    def test_non_ka9q_error_traceback_only_first_time(self):
        rec = _recorder()
        waits = []
        with _Harness(failing={8_900_000}, bands=BANDS[:1]) as h:
            _pending_recorder(h, rec, failing_now=())
            h.raises[8_900_000] = OSError("socket gone")

            def fake_wait(sec):
                waits.append(sec)
                return len(waits) > 3
            rec._retry_wait = fake_wait
            with self.assertLogs("hfdl_recorder.core.daemon", "INFO") as logs:
                rec._retry_pending_bands()
        recs = [r for r in logs.records
                if "8.9" in r.getMessage() and r.levelno >= logging.WARNING]
        self.assertEqual(len(recs), 3)
        self.assertTrue(recs[0].exc_info)
        self.assertTrue(all(not r.exc_info for r in recs[1:]))
        self.assertTrue(all(r.levelno == logging.WARNING for r in recs[1:]))
        self.assertTrue(all("socket gone" in r.getMessage() for r in recs))

    def test_stop_during_a_provision_skips_the_next_band(self):
        rec = _recorder()
        with _Harness(failing={8_900_000}) as h:
            _pending_recorder(h, rec, failing_now={8_900_000})
            tried = []

            def on_ensure(freq):
                tried.append(freq)
                if freq == 8_900_000:       # shutdown arrives meanwhile
                    rec._running = False
                    rec._stop_event.set()
            h.on_ensure = on_ensure
            rec._retry_wait = lambda sec: False
            rec._retry_pending_bands()
        self.assertEqual(tried, [8_900_000])
        self.assertEqual(rec._pipelines, [])
        self.assertEqual([b.name for b in rec._pending_bands],
                         ["8.9", "11.3", "13.3"])

    def test_no_provision_once_not_running(self):
        rec = _recorder()
        with _Harness(failing={8_900_000}) as h:
            _pending_recorder(h, rec)
            before = h.control.ensure_channel.call_count
            rec._running = False
            self.assertFalse(rec._retry_band(BANDS[1], 1, 10))
            self.assertEqual(h.control.ensure_channel.call_count, before)

    def test_shutdown_joins_the_retry_thread(self):
        rec = _recorder()
        thread = mock.Mock()
        rec._retry_thread = thread
        rec._shutdown()
        thread.join.assert_called_once_with(timeout=15.0)

    def test_activation_error_rolls_back_then_band_joins_once(self):
        rec = _recorder()
        rec._timing_cfg = {"enabled": True}
        keepers = []

        def build_keeper(pipeline, ssrc):
            k = mock.Mock()
            keepers.append(k)
            return (k, pipeline, mock.Mock())
        rec._build_keeper = build_keeper
        rec._timing_loop = lambda: None
        calls = []

        def tailers(pipelines=None):
            calls.append(pipelines)
            if len(calls) == 1:
                raise RuntimeError("tailer exploded")
        rec._start_ch_tailers = tailers
        with _Harness(failing={8_900_000}, bands=BANDS[:1]) as h:
            _pending_recorder(h, rec)
            waits = []

            def fake_wait(sec):
                waits.append(sec)
                return len(waits) > 2
            rec._retry_wait = fake_wait
            with self.assertLogs("hfdl_recorder.core.daemon", "INFO") as logs:
                rec._retry_pending_bands()
        self.assertEqual([p.name for p in rec._pipelines], ["8.9"])
        self.assertEqual(len(rec._keepers), 1)
        self.assertIs(rec._keepers[0][0], keepers[1])
        self.assertEqual(rec._pending_bands, [])
        first, second = h.pipelines
        first.stop.assert_called_once()
        keepers[0].stop.assert_called_once()
        second.stop.assert_not_called()
        errors = [r for r in logs.records if r.levelno == logging.ERROR]
        self.assertEqual(len(errors), 1)

    def test_late_keeper_starts_before_others_can_see_it(self):
        rec = _recorder()
        rec._timing_cfg = {"enabled": True}
        rec._timing_loop = lambda: None
        seen = []

        def build_keeper(pipeline, ssrc):
            k = mock.Mock()
            k.start.side_effect = lambda: seen.append(
                any(e[0] is k for e in rec._keepers))
            return (k, pipeline, mock.Mock())
        rec._build_keeper = build_keeper
        rec._start_ch_tailers = lambda pipelines=None: None
        with _Harness(failing={8_900_000}, bands=BANDS[:1]) as h:
            _pending_recorder(h, rec)
            rec._retry_wait = lambda sec: False
            rec._retry_pending_bands()
        self.assertEqual(seen, [False])
        self.assertEqual(len(rec._keepers), 1)

    def test_late_band_gets_every_startup_resource(self):
        rec = _recorder({"paths": {}, "station": {}, "sinks": {},
                         "processing": {"radiod_lifetime_frames": 6000}})
        rec._timing_cfg = {"enabled": True}
        rec._timing_loop = lambda: None
        rec._lifetime_loop = lambda interval: None
        late_keeper = mock.Mock()

        def build_keeper(pipeline, ssrc):
            k = late_keeper if pipeline.name == "11.3" else mock.Mock()
            return (k, pipeline, mock.Mock())
        rec._build_keeper = build_keeper
        with _Harness(failing={11_300_000}, bands=BANDS[:2],
                      groups={11_300_000: "239.2.2.2"}) as h, \
                mock.patch("hfdl_recorder.core.daemon.ChTailer") as tailer_cls:
            rec._provision()
            rec._running = True
            rec._start()
            startup_multi = h.multis[0]
            h.failing.clear()
            rec._retry_wait = lambda sec: False
            rec._retry_pending_bands()
            rotator = rec._build_spool_rotator()
        late = h.pipelines[-1]
        self.assertEqual(late.name, "11.3")
        late_keeper.start.assert_called_once()
        self.assertIn(late_keeper, [e[0] for e in rec._keepers])
        self.assertIsNotNone(rec._timing_thread)
        late.start.assert_called_once()
        self.assertEqual(len(h.multis), 2)
        self.assertIsNot(h.multis[1], startup_multi)
        h.multis[1].start.assert_called_once()
        self.assertIn(h.multis[1], rec._multi_streams)
        tailed = [c.kwargs["band_name"] for c in tailer_cls.call_args_list]
        self.assertEqual(tailed, ["8.9", "11.3"])
        self.assertIn(late, [p for _m, p in rec._lifetime_entries])
        self.assertIsNotNone(rec._lifetime_thread)
        self.assertIn("11.3", rotator.bands)
        rec._running = False


class AllBandsFailTests(unittest.TestCase):

    def test_daemon_stays_alive_and_sends_ready(self):
        rec = _recorder()
        events = []
        rec._notify_ready = lambda: events.append("ready")
        rec._start_spool_rotation = lambda: None

        def main_loop():
            events.append(("main", len(rec._pending_bands)))
        rec._main_loop = main_loop
        started = []
        rec._start_band_retry = lambda: started.append(True)
        with _Harness(failing={b.center_hz for b in BANDS}), \
                mock.patch("signal.signal"):
            rec.run()
        self.assertEqual(events, ["ready", ("main", 3)])
        self.assertEqual(started, [True])


class FatalExitTests(unittest.TestCase):

    def test_run_reraises_fatal_error(self):
        rec = _recorder()
        rec._provision = mock.Mock(side_effect=RuntimeError("boom"))
        with mock.patch("signal.signal"), \
                self.assertRaises(RuntimeError):
            rec.run()

    def test_cli_daemon_crash_exits_nonzero(self):
        from hfdl_recorder import cli
        argv = ["hfdl-recorder", "daemon", "--config", "/nonexistent.toml"]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(cli, "_handle_daemon",
                                  side_effect=RuntimeError("boom")), \
                self.assertRaises(SystemExit) as cm:
            cli.main()
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIsNotNone(cm.exception.code)


if __name__ == "__main__":
    unittest.main()
