"""Thin wrapper around ka9q-python ``RadiodControl.ensure_channel`` for HFDL.

Per CLIENT-CONTRACT.md §7, clients never pass ``destination=`` — radiod
+ ka9q-python deterministically derive the multicast group. We read the
resolved address back from ``ChannelInfo`` for inventory purposes.

The radiod HFDL fragment ships every band as ``mode=iq`` ``encoding=s16be``
with band-specific ``samprate``. We hard-code those here so the band
table in :mod:`hfdl_recorder.bands` stays purely descriptive.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from hfdl_recorder.bands import HfdlBand

logger = logging.getLogger(__name__)


HFDL_PRESET = "iq"


def iq_encoding_from_env(env=None) -> int:
    """The IQ encoding to ask radiod for: F16LE, or F32LE when
    HFDL_IQ_ENCODING=f32.

    F16 has been the default since v3.101.  On AC0G-B4 (2026-12-24) F16 cost
    no decodes against an F32 control station and cut the receive thread
    from 0.46 to 0.31 cores.  F16 halves the bytes per sample and so the RTP
    packets per second, which the receive thread pays for one by one (py-spy
    on AC0G-B4, 2026-12-24: the kernel receive call took 42 % of the thread).
    float16 keeps 11 significant bits relative to each sample's own size, so
    a weak band loses no precision to fixed scaling, as S16 would.

    April 2026 forced F32 because ka9q-python then parsed every IQ payload
    as float32 whatever its encoding.  ka9q-python now decodes S16 and F16
    IQ too (stream.py _decode_to_float32), and the on_samples callback still
    gets complex64, so dumphfdl's CF32 input does not change.  Different
    (freq, sample_rate, encoding) tuples give different SSRCs.
    """
    from ka9q.types import Encoding
    env = os.environ if env is None else env
    raw = str(env.get("HFDL_IQ_ENCODING", "")).strip().lower()
    if raw in ("", "f16"):
        return Encoding.F16LE
    if raw == "f32":
        return Encoding.F32LE
    logger.warning("HFDL_IQ_ENCODING=%r is not f16 or f32; using f16", raw)
    return Encoding.F16LE


HFDL_ENCODING = iq_encoding_from_env()

# A radiod built without float16 (ka9q-radio misc.h enables F16 only if the
# compiler has _Float16, which x86 gcc gained in version 12, so every Ubuntu
# 22.04 / gcc 11 build lacks it) cannot send F16, and never says so.
#
# From ka9q-radio be0a85dc (2026-12-28) it ignores the request.  The channel
# keeps the preset's encoding, S16 for "iq", and samples arrive, but with the
# weak-signal precision F16 was chosen to keep gone.  Only the encoding in the
# channel's status shows it: f16_refused().
#
# Before that it accepts the request and sends nothing for the channel and queues its output
# for ever: on KJ6MKI (2026-12-26) radiod grew 8.7 MB/s and the kernel OOM
# killer took it every ~17 minutes.  So when F16 was asked for and no band
# has had a single sample this long after start, hfdl-recorder falls back
# to F32 (core/daemon.py re-runs itself with HFDL_IQ_ENCODING=f32).  The
# abandoned F16 channels expire in radiod after their LIFETIME.
F16_NO_SAMPLES_FALLBACK_SEC = 90.0


def f16_fallback_due(encoding: int, started_mono: float, now_mono: float,
                     last_sample_monos, grace_sec: float = F16_NO_SAMPLES_FALLBACK_SEC) -> bool:
    """True when hfdl-recorder should give up on F16 and re-run with F32:
    F16 was asked for, at least one band is provisioned, ``grace_sec`` has
    passed since the bands started, and not one band has had a sample
    (a band's last-sample time is 0.0 until its first sample)."""
    from ka9q.types import Encoding
    if int(encoding) != int(Encoding.F16LE):
        return False
    monos = list(last_sample_monos)
    if not monos:
        return False
    if now_mono - started_mono < grace_sec:
        return False
    return not any(m > 0.0 for m in monos)


def f16_refused(encoding: int, granted_encodings) -> bool:
    """True when F16 was asked for and radiod's status reports another
    encoding for a band (None: that band's status has not said yet)."""
    from ka9q.types import Encoding
    if int(encoding) != int(Encoding.F16LE):
        return False
    return any(g is not None and int(g) != int(encoding) for g in granted_encodings)


# The "iq" preset's default channel filter is ±5 kHz — sized for narrowband
# audio, not an HFDL band.  Left there, radiod resamples a 10 kHz slice of
# spectrum up to the band samprate and ground stations outside ±5 kHz of
# center are lost.  The filter spans the band's Nyquist less a small guard
# for the channelizer transition.
FILTER_GUARD_HZ = 1500


def band_filter_edges(samprate_hz: int) -> tuple[float, float]:
    """Channel filter (low_edge, high_edge) in Hz for an HFDL band."""
    half = samprate_hz / 2 - FILTER_GUARD_HZ
    return -half, half


@dataclass(frozen=True)
class ResolvedChannel:
    band: HfdlBand
    multicast_address: str
    port: int


def ensure_band_channel(control, band: HfdlBand) -> ResolvedChannel:
    """Provision (or look up) a radiod channel for one HFDL band.

    ``control`` is a ka9q.RadiodControl instance. We pass through to
    ``ensure_channel`` and surface the resolved multicast destination
    so callers can subscribe via MultiStream.
    """
    info = control.ensure_channel(
        frequency_hz=float(band.center_hz),
        preset=HFDL_PRESET,
        sample_rate=band.samprate_hz,
        encoding=HFDL_ENCODING,
    )
    logger.info(
        "Provisioned %s: %d Hz @ %d S/s -> %s:%d",
        band.name, band.center_hz, band.samprate_hz,
        info.multicast_address, info.port,
    )
    return ResolvedChannel(
        band=band,
        multicast_address=info.multicast_address,
        port=info.port,
    )
