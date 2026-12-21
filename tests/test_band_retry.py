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


def _recorder(tmp_path=None):
    return HfdlRecorder(
        {"paths": {}, "station": {}, "sinks": {}, "processing": {}},
        {"status": "host"},
    )


class _Harness:
    """Patches ka9q and BandPipeline; ``failing`` holds the center
    frequencies whose ensure_channel times out."""

    def __init__(self, failing, invalid=()):
        self.failing = set(failing)
        self.invalid = set(invalid)
        self.control = mock.Mock()
        self.control.ensure_channel.side_effect = self._ensure
        self.multi = mock.Mock()
        self.pipelines = []
        self._patches = [
            mock.patch("ka9q.RadiodControl", return_value=self.control),
            mock.patch("ka9q.MultiStream", return_value=self.multi),
            mock.patch("hfdl_recorder.core.daemon.get_enabled_bands",
                       return_value=list(BANDS)),
            mock.patch("hfdl_recorder.core.daemon.BandPipeline",
                       side_effect=self._pipeline),
        ]

    def _ensure(self, *, frequency_hz, **kw):
        if int(frequency_hz) in self.invalid:
            from ka9q import ValidationError
            raise ValidationError("bad sample rate")
        if int(frequency_hz) in self.failing:
            raise TimeoutError("radiod did not confirm")
        return SimpleNamespace(ssrc=int(frequency_hz) // 1000, encoding=None,
                               multicast_address="239.1.1.1", port=5004)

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
        with _Harness(failing={11_300_000}), \
                self.assertLogs("hfdl_recorder.core.daemon", "WARNING") as logs:
            rec._provision()
        self.assertEqual([p.name for p in rec._pipelines], ["8.9", "13.3"])
        self.assertEqual([b.name for b in rec._pending_bands], ["11.3"])
        text = "\n".join(logs.output)
        self.assertIn("11.3", text)
        self.assertIn("11300000", text)
        self.assertIn("radiod did not confirm", text)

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
        self.assertGreaterEqual(len(warnings), 5)
        infos = [r for r in logs.records
                 if r.levelno == logging.INFO and "joined" in r.getMessage()]
        self.assertEqual(len(infos), 1)

    def test_retry_loop_stops_on_shutdown(self):
        rec = _recorder()
        with _Harness(failing={11_300_000}):
            rec._provision()
            rec._running = True
            rec._retry_wait = lambda sec: True   # stop requested
            rec._retry_pending_bands()
        self.assertEqual([b.name for b in rec._pending_bands], ["11.3"])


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
        self.assertFalse(any("13.3" in r.getMessage() for r in logs.records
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
        with _Harness(failing={8_900_000, 11_300_000},
                      invalid={13_300_000}):
            rec._provision()
        self.assertEqual([b.name for b in rec._pending_bands], ["8.9", "11.3"])
        self.assertEqual([b.name for b in rec._failed_bands], ["13.3"])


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
