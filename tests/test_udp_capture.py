"""Verifies the Python ADR-018 UDP decoder (acquisition/udp_capture.py) against
hand-built byte frames matching the exact firmware encoder layout in
firmware/esp32-csi-node/main/csi_collector.c::csi_serialize_frame, so this test would
catch a byte-order/offset mistake even without real hardware on hand.
"""
from __future__ import annotations

import struct

from pytorch_advanced_mode.acquisition.udp_capture import (
    HEADER_SIZE,
    KNOWN_SIBLING_MAGICS,
    MAGIC,
    decode_frame,
)


def _build_adr018_frame(
    node_id: int,
    n_antennas: int,
    subcarrier_iq: list[tuple[int, int]],
    frequency_mhz: int = 2437,
    sequence: int = 42,
    rssi_dbm: int = -55,
    noise_floor_dbm: int = -92,
) -> bytes:
    """Builds raw bytes exactly as csi_collector.c's csi_serialize_frame would, so the
    decoder is tested against the real wire format, not against its own assumptions."""
    n_subcarriers = len(subcarrier_iq) // n_antennas
    header = struct.pack(
        "<IBBHIIbbxx",
        MAGIC,
        node_id,
        n_antennas,
        n_subcarriers,
        frequency_mhz,
        sequence,
        rssi_dbm,
        noise_floor_dbm,
    )
    assert len(header) == HEADER_SIZE
    iq_bytes = b"".join(struct.pack("<bb", i, q) for i, q in subcarrier_iq)
    return header + iq_bytes


def test_decode_frame_round_trips_header_fields():
    iq = [(10, -5), (20, -10), (-30, 15), (127, -128)]
    frame_bytes = _build_adr018_frame(node_id=2, n_antennas=1, subcarrier_iq=iq, sequence=999)

    decoded = decode_frame(frame_bytes, host_received_ns=123456789)
    assert decoded is not None
    assert decoded.node_id == 2
    assert decoded.n_antennas == 1
    assert decoded.n_subcarriers == 4
    assert decoded.frequency_mhz == 2437
    assert decoded.sequence == 999
    assert decoded.rssi_dbm == -55
    assert decoded.noise_floor_dbm == -92
    assert decoded.i == [10, 20, -30, 127]
    assert decoded.q == [-5, -10, 15, -128]


def test_decode_frame_rejects_bad_magic():
    bad = struct.pack("<IBBHIIbbxx", 0xDEADBEEF, 1, 1, 4, 2437, 1, -55, -92) + b"\x00" * 8
    assert decode_frame(bad, host_received_ns=0) is None


def test_decode_frame_skips_known_sibling_packets():
    for sibling_magic in KNOWN_SIBLING_MAGICS:
        packet = struct.pack("<I", sibling_magic) + b"\x00" * 28
        assert decode_frame(packet, host_received_ns=0) is None


def test_decode_frame_rejects_truncated_iq_payload():
    iq = [(1, 2), (3, 4), (5, 6)]
    full_frame = _build_adr018_frame(node_id=1, n_antennas=1, subcarrier_iq=iq)
    truncated = full_frame[: HEADER_SIZE + 2]  # header + only 1 of 3 IQ pairs
    assert decode_frame(truncated, host_received_ns=0) is None


def test_decode_frame_handles_multiple_antennas():
    # 2 antennas x 3 subcarriers, antenna-major layout.
    iq = [(1, 1), (2, 2), (3, 3), (10, 10), (20, 20), (30, 30)]
    frame_bytes = _build_adr018_frame(node_id=4, n_antennas=2, subcarrier_iq=iq)

    decoded = decode_frame(frame_bytes, host_received_ns=0)
    assert decoded is not None
    assert decoded.n_antennas == 2
    assert decoded.n_subcarriers == 3
    assert decoded.i == [1, 2, 3, 10, 20, 30]


def test_decode_frame_rejects_zero_antennas():
    header = struct.pack("<IBBHIIbbxx", MAGIC, 1, 0, 4, 2437, 1, -55, -92)
    assert decode_frame(header + b"\x00" * 8, host_received_ns=0) is None
