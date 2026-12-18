"""A configured radiod_lifetime_frames of 0 sends an explicit LIFETIME 0.

ka9q-radio PR #316 gives a dynamic channel created without a LIFETIME
tag a 20 s default.  A configured 0 used to map to ``lifetime=None``,
so ka9q-python sent no tag.  0 must reach ka9q-python as the integer 0
(radiod's "never expires") on both the ensure_channel call and the
BandPipeline's MultiStream.add_channel, and must not register a
keep-alive.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from hfdl_recorder.core.daemon import HfdlRecorder


def _provision(lifetime_frames: int):
    rec = HfdlRecorder(
        {"paths": {}, "station": {}, "sinks": {},
         "processing": {"radiod_lifetime_frames": lifetime_frames}},
        {"status": "host"},
    )
    control = mock.Mock()
    control.ensure_channel.return_value = SimpleNamespace(
        ssrc=1, encoding=None, multicast_address="239.1.1.1", port=5004)
    multi = mock.Mock()
    multi.add_channel.return_value = SimpleNamespace(ssrc=1, frequency=8_900_000.0)
    band = SimpleNamespace(name="8.9", center_hz=8_900_000, samprate_hz=36_000)
    with mock.patch("ka9q.RadiodControl", return_value=control), \
         mock.patch("ka9q.MultiStream", return_value=multi), \
         mock.patch("hfdl_recorder.core.daemon.get_enabled_bands",
                    return_value=[band]), \
         mock.patch("hfdl_recorder.core.daemon.BandPipeline") as bp_cls:
        pipeline = mock.Mock()
        pipeline.attach.return_value = 1
        bp_cls.return_value = pipeline
        rec._provision()
    return rec, control, pipeline


class LifetimeExplicitZeroTests(unittest.TestCase):

    def test_zero_sends_explicit_lifetime_zero(self):
        _, control, pipeline = _provision(0)
        self.assertEqual(control.ensure_channel.call_args.kwargs["lifetime"], 0)
        self.assertEqual(pipeline.attach.call_args.kwargs["lifetime"], 0)

    def test_zero_registers_no_keepalive(self):
        rec, _, _ = _provision(0)
        self.assertEqual(rec._lifetime_entries, [])

    def test_finite_lifetime_registers_keepalive(self):
        rec, control, pipeline = _provision(6000)
        self.assertEqual(control.ensure_channel.call_args.kwargs["lifetime"], 6000)
        self.assertEqual(pipeline.attach.call_args.kwargs["lifetime"], 6000)
        self.assertEqual(len(rec._lifetime_entries), 1)

    def test_attach_forwards_zero(self):
        from hfdl_recorder.core.band_pipeline import BandPipeline
        bp = BandPipeline.__new__(BandPipeline)
        bp._band = SimpleNamespace(name="8.9", center_hz=8_900_000,
                                   samprate_hz=36_000)
        bp._note_channel_freq = lambda info: None
        multi = mock.Mock()
        multi.add_channel.return_value = SimpleNamespace(ssrc=1)
        bp.attach(multi, lifetime=0)
        self.assertEqual(multi.add_channel.call_args.kwargs["lifetime"], 0)


if __name__ == "__main__":
    unittest.main()
