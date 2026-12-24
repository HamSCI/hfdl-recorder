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
