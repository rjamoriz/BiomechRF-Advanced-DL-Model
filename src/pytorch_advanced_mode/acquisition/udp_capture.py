"""Real ESP32-S3 CSI capture: raw UDP -> decoded per-node `.csi.jsonl` files.

This is the ANSWER to "how do I capture the movement of the sensors": it listens on the
UDP port the firmware streams to (see SPECIFICATIONS.md §10 RF network spec) and decodes
the exact ADR-018 binary frame format the firmware emits, byte-for-byte verified against:
  - firmware/esp32-csi-node/main/csi_collector.c   (`csi_serialize_frame`, the encoder)
  - v2/crates/wifi-densepose-hardware/src/esp32_parser.rs (`Esp32CsiParser`, the reference
    Rust decoder — this Python decoder is a direct port of its byte layout)

ADR-018 frame layout (20-byte header + N*2 raw I/Q bytes):

    Offset  Size  Field
    0       4     Magic 0xC5110001 (little-endian) -- reject anything else
    4       1     Node ID
    5       1     Number of antennas
    6       2     Number of subcarriers (LE u16)
    8       4     Frequency MHz (LE u32)
    12      4     Sequence number (LE u32)
    16      1     RSSI dBm (signed i8)
    17      1     Noise floor dBm (signed i8)
    18      1     PPDU type (ADR-110: 0 = HT/11n, 0xFF = other; 0 on older firmware)
    19      1     Flags (ADR-110: bit0 = 40 MHz, bit2 = STBC, bit4 = cross-node sync valid)
    20      N*2   I/Q pairs: each pair is 2 signed bytes, I then Q, laid out
                  antenna-major: [ant0_sc0_I, ant0_sc0_Q, ant0_sc1_I, ant0_sc1_Q, ...]

This module deliberately does NOT depend on the (currently unwired) RuView sensing-server
recording endpoints (`/api/v1/recording/*`) -- capturing directly off the wire works
regardless of that server's state, and gives you one independent, inspectable ground-truth
file per node.

--------------------------------------------------------------------------------------
Usage
--------------------------------------------------------------------------------------
    python -m pytorch_advanced_mode.acquisition.udp_capture \\
        --port 5566 \\
        --session-id 2026-08-05_RUBEN_RUN_10KPH_001 \\
        --duration-s 300 \\
        --out-dir data/recordings

Writes one file per observed node: `<out_dir>/<session_id>/node_<id>.csi.jsonl`, each
line matching the canonical decoded-frame schema (SPECIFICATIONS.md §13.2, trimmed to the
fields this pipeline actually needs -- amplitude/phase are derived downstream in
`preprocessing/csi_preprocessing.py` from `i`/`q`, not precomputed here, so raw bytes stay
the single source of truth per §18.1).
"""
from __future__ import annotations

import argparse
import json
import socket
import struct
import time
from dataclasses import dataclass
from pathlib import Path

MAGIC = 0xC5110001
HEADER_SIZE = 20
FLAG_SYNC_VALID = 1 << 4

# ADR-110 cross-node sync packet (32 bytes, emitted every ~N CSI frames by firmware
# built with ESP-NOW sync; see csi_collector.c). It pairs a node-local timer with the
# mesh epoch, so it is the only cross-node time anchor besides host receive time.
#   0 u32 magic | 4 u8 node_id | 5 u8 version | 6 u8 flags | 7 reserved
#   8 u64 local_us | 16 u64 epoch_us | 24 u32 high-water CSI seq | 28 reserved
SYNC_MAGIC = 0xC511A110
SYNC_PACKET_SIZE = 32

# Sibling RuView wire packets multiplexed onto the same UDP port (see
# esp32_parser.rs::ruview_sibling_packet_name). Not corruption -- just a different
# decoder; we skip them rather than logging them as errors.
KNOWN_SIBLING_MAGICS = {
    0xC5110002: "adr039_edge_vitals",
    0xC5110003: "adr069_feature_vector",
    0xC5110004: "adr063_fused_vitals",
    0xC5110005: "adr039_compressed_csi",
    0xC5110006: "adr081_feature_state",
    0xC5110007: "adr095_temporal_classification",
}


@dataclass
class DecodedCsiFrame:
    node_id: int
    n_antennas: int
    n_subcarriers: int
    frequency_mhz: int
    sequence: int
    rssi_dbm: int
    noise_floor_dbm: int
    host_received_ns: int
    i: list[int]
    q: list[int]
    ppdu_type: int = 0
    flags: int = 0

    def to_json_line(self, session_id: str) -> str:
        return json.dumps(
            {
                "session_id": session_id,
                "host_received_ns": self.host_received_ns,
                "node_id": self.node_id,
                "sequence": self.sequence,
                "frequency_mhz": self.frequency_mhz,
                "rssi_dbm": self.rssi_dbm,
                "noise_floor_dbm": self.noise_floor_dbm,
                "antenna_count": self.n_antennas,
                "subcarrier_count": self.n_subcarriers,
                "ppdu_type": self.ppdu_type,
                "flags": self.flags,
                "sync_valid": bool(self.flags & FLAG_SYNC_VALID),
                "i": self.i,
                "q": self.q,
            }
        )


@dataclass
class DecodedSyncPacket:
    node_id: int
    version: int
    is_leader: bool
    is_valid: bool
    has_offset: bool
    local_us: int
    epoch_us: int
    sequence: int
    host_received_ns: int

    def to_json_line(self, session_id: str) -> str:
        return json.dumps(
            {
                "session_id": session_id,
                "host_received_ns": self.host_received_ns,
                "node_id": self.node_id,
                "version": self.version,
                "is_leader": self.is_leader,
                "is_valid": self.is_valid,
                "has_offset": self.has_offset,
                "local_us": self.local_us,
                "epoch_us": self.epoch_us,
                "sequence": self.sequence,
            }
        )


def decode_sync_packet(data: bytes, host_received_ns: int) -> DecodedSyncPacket | None:
    """Decode one ADR-110 sync packet. Returns None if `data` is not a well-formed one."""
    if len(data) < SYNC_PACKET_SIZE:
        return None
    magic, node_id, version, flags, local_us, epoch_us, sequence = struct.unpack_from(
        "<IBBBxQQI", data, 0
    )
    if magic != SYNC_MAGIC:
        return None
    return DecodedSyncPacket(
        node_id=node_id,
        version=version,
        is_leader=bool(flags & 0x01),
        is_valid=bool(flags & 0x02),
        has_offset=bool(flags & 0x04),
        local_us=local_us,
        epoch_us=epoch_us,
        sequence=sequence,
        host_received_ns=host_received_ns,
    )


def decode_frame(data: bytes, host_received_ns: int) -> DecodedCsiFrame | None:
    """Decode one ADR-018 frame. Returns None for sibling packets or malformed data
    (never raises on bad network input -- capture must survive a corrupt/partial packet).
    """
    if len(data) < 4:
        return None
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic in KNOWN_SIBLING_MAGICS:
        return None
    if magic != MAGIC or len(data) < HEADER_SIZE:
        return None

    node_id, n_antennas, n_subcarriers, freq_mhz, seq, rssi, noise, ppdu_type, flags = (
        struct.unpack_from("<BBHIIbbBB", data, 4)
    )
    if n_antennas == 0 or n_antennas > 4:
        return None

    iq_pair_count = n_antennas * n_subcarriers
    iq_byte_count = iq_pair_count * 2
    if len(data) < HEADER_SIZE + iq_byte_count:
        return None  # truncated frame -- drop rather than guess

    iq_bytes = data[HEADER_SIZE : HEADER_SIZE + iq_byte_count]
    # Signed bytes, I then Q, per subcarrier (per antenna, antenna-major).
    signed = struct.unpack(f"<{iq_byte_count}b", iq_bytes)
    i_values = list(signed[0::2])
    q_values = list(signed[1::2])

    return DecodedCsiFrame(
        node_id=node_id,
        n_antennas=n_antennas,
        n_subcarriers=n_subcarriers,
        frequency_mhz=freq_mhz,
        sequence=seq,
        rssi_dbm=rssi,
        noise_floor_dbm=noise,
        host_received_ns=host_received_ns,
        i=i_values,
        q=q_values,
        ppdu_type=ppdu_type,
        flags=flags,
    )


def capture_session(
    session_id: str,
    out_dir: Path,
    port: int,
    duration_s: float,
    bind_addr: str = "0.0.0.0",
    expected_nodes: tuple[int, ...] = (1, 2, 3, 4),
) -> dict[int, int]:
    """Blocking capture loop. Returns {node_id: frame_count} for observed nodes.

    Opens one UDP socket, demuxes incoming frames by `node_id` into separate files so
    downstream code (`training/dataset.py::RealCsiSessionDataset`) can align nodes by
    timestamp without re-parsing a single interleaved stream.
    """
    session_dir = out_dir / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    file_handles = {}
    frame_counts: dict[int, int] = {node_id: 0 for node_id in expected_nodes}

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((bind_addr, port))
    sock.settimeout(1.0)

    print(f"[udp_capture] listening on {bind_addr}:{port} for {duration_s:.0f}s "
          f"(session={session_id}, expecting nodes {list(expected_nodes)})")

    deadline = time.monotonic() + duration_s
    try:
        while time.monotonic() < deadline:
            try:
                data, _addr = sock.recvfrom(4096)
            except socket.timeout:
                continue
            host_received_ns = time.time_ns()
            sync = decode_sync_packet(data, host_received_ns)
            if sync is not None:
                key = ("sync", sync.node_id)
                if key not in file_handles:
                    path = session_dir / f"node_{sync.node_id}.sync.jsonl"
                    file_handles[key] = path.open("a", encoding="utf-8")
                file_handles[key].write(sync.to_json_line(session_id) + "\n")
                continue
            frame = decode_frame(data, host_received_ns)
            if frame is None:
                continue

            if frame.node_id not in file_handles:
                path = session_dir / f"node_{frame.node_id}.csi.jsonl"
                file_handles[frame.node_id] = path.open("a", encoding="utf-8")
                frame_counts.setdefault(frame.node_id, 0)

            file_handles[frame.node_id].write(frame.to_json_line(session_id) + "\n")
            frame_counts[frame.node_id] += 1
    finally:
        for handle in file_handles.values():
            handle.close()
        sock.close()

    for node_id, count in frame_counts.items():
        if count == 0:
            print(f"[udp_capture] WARNING: node {node_id} produced 0 frames -- check power/wifi/NVS provisioning")
        else:
            print(f"[udp_capture] node {node_id}: {count} frames -> "
                  f"{session_dir / f'node_{node_id}.csi.jsonl'}")

    return frame_counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture real ADR-018 CSI frames from ESP32 nodes over UDP.")
    parser.add_argument("--port", type=int, default=5566)
    parser.add_argument("--bind-addr", default="0.0.0.0")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--duration-s", type=float, default=300.0)
    parser.add_argument("--out-dir", type=Path, default=Path("data/recordings"))
    parser.add_argument("--expected-nodes", default="1,2,3,4")
    args = parser.parse_args()

    expected_nodes = tuple(int(n) for n in args.expected_nodes.split(","))
    counts = capture_session(
        session_id=args.session_id,
        out_dir=args.out_dir,
        port=args.port,
        duration_s=args.duration_s,
        bind_addr=args.bind_addr,
        expected_nodes=expected_nodes,
    )
    missing = [n for n, c in counts.items() if c == 0]
    if missing:
        raise SystemExit(f"No frames captured from node(s) {missing} -- verify provisioning/power before training.")


if __name__ == "__main__":
    main()
