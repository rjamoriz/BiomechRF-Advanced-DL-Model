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
    SYNC_MAGIC,
    decode_frame,
    decode_sync_packet,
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


def test_decode_frame_reads_ppdu_type_and_sync_flag():
    header = struct.pack("<IBBHIIbbBB", MAGIC, 3, 1, 2, 2462, 7, -60, -92, 0, 0x11)
    decoded = decode_frame(header + struct.pack("<bbbb", 1, 2, 3, 4), host_received_ns=0)
    assert decoded is not None
    assert decoded.ppdu_type == 0
    assert decoded.flags == 0x11
    assert '"sync_valid": true' in decoded.to_json_line("s")


def test_decode_frame_old_firmware_reserved_bytes_mean_no_sync():
    iq = [(1, 2), (3, 4)]
    decoded = decode_frame(_build_adr018_frame(1, 1, iq), host_received_ns=0)
    assert decoded is not None
    assert decoded.flags == 0
    assert '"sync_valid": false' in decoded.to_json_line("s")


def test_decode_sync_packet_matches_firmware_layout():
    # Mirrors csi_collector.c: magic, node, version, flags, local_us, epoch_us, seq, reserved.
    packet = struct.pack("<IBBBxQQII", SYNC_MAGIC, 2, 1, 0x03, 111, 222, 333, 0)
    assert len(packet) == 32
    sync = decode_sync_packet(packet, host_received_ns=5)
    assert sync is not None
    assert (sync.node_id, sync.version) == (2, 1)
    assert sync.is_leader and sync.is_valid and not sync.has_offset
    assert (sync.local_us, sync.epoch_us, sync.sequence) == (111, 222, 333)
    # A sync packet is not a CSI frame, and a CSI frame is not a sync packet.
    assert decode_frame(packet, host_received_ns=0) is None
    assert decode_sync_packet(_build_adr018_frame(1, 1, [(1, 2)]) + b"\x00" * 32, 0) is None


def test_decode_sync_packet_rejects_short_data():
    assert decode_sync_packet(struct.pack("<I", SYNC_MAGIC), host_received_ns=0) is None
