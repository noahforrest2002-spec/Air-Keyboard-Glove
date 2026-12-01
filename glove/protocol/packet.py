"""Binary frame format sent by the glove MCU.

Layout (little-endian):

    magic       u16   0x4D47 ("GM")
    version     u8
    flags       u8    bit0 = compressed (reserved), bit1 = IMU block present
    hand_id     u8    0 = left, 1 = right
    seq         u16   wraps at 65536
    mcu_ts_us   u32   timestamp of the first EMG sample, MCU clock
    n_samples   u8    EMG samples in this frame
    n_channels  u8    EMG channels per sample
    emg         int24 [n_samples][n_channels]
    imu         (if flag) hand quat w,x,y,z as 4 x f32
    crc16       u16   CRC-16/CCITT-FALSE over every preceding byte
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = 0x4D47
VERSION = 1
FLAG_COMPRESSED = 0x01
FLAG_IMU = 0x02

_HEADER = struct.Struct("<HBBBHIBB")
_QUAT = struct.Struct("<4f")
_CRC = struct.Struct("<H")


class PacketError(ValueError):
    """Raised when a frame is malformed or fails its CRC."""


def crc16_ccitt(data: bytes, crc: int = 0xFFFF) -> int:
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


@dataclass
class Frame:
    hand_id: int
    seq: int
    mcu_ts_us: int
    emg: np.ndarray  # shape (n_samples, n_channels), int32 raw ADC counts
    hand_quat: tuple[float, float, float, float] | None = None


def _pack_int24(values: np.ndarray) -> bytes:
    v = values.astype("<i4").ravel()
    if v.size and (v.min() < -(1 << 23) or v.max() >= (1 << 23)):
        raise PacketError("EMG value out of int24 range")
    return v.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


def _unpack_int24(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(count, 3).astype(np.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    return np.where(v & 0x800000, v - (1 << 24), v).astype(np.int32)


def encode(frame: Frame) -> bytes:
    n_samples, n_channels = frame.emg.shape
    flags = FLAG_IMU if frame.hand_quat is not None else 0
    body = _HEADER.pack(
        MAGIC, VERSION, flags, frame.hand_id, frame.seq & 0xFFFF,
        frame.mcu_ts_us & 0xFFFFFFFF, n_samples, n_channels,
    ) + _pack_int24(frame.emg)
    if frame.hand_quat is not None:
        body += _QUAT.pack(*frame.hand_quat)
    return body + _CRC.pack(crc16_ccitt(body))


def decode(data: bytes) -> Frame:
    if len(data) < _HEADER.size + _CRC.size:
        raise PacketError("frame too short")
    body, (crc,) = data[:-2], _CRC.unpack(data[-2:])
    if crc16_ccitt(body) != crc:
        raise PacketError("CRC mismatch")
    magic, version, flags, hand_id, seq, ts, n_s, n_c = _HEADER.unpack_from(body)
    if magic != MAGIC:
        raise PacketError(f"bad magic 0x{magic:04X}")
    if version != VERSION:
        raise PacketError(f"unsupported version {version}")
    if flags & FLAG_COMPRESSED:
        raise PacketError("compressed frames not supported yet")
    off = _HEADER.size
    emg_len = n_s * n_c * 3
    expected = off + emg_len + (_QUAT.size if flags & FLAG_IMU else 0)
    if len(body) != expected:
        raise PacketError(f"length {len(body)} != expected {expected}")
    emg = _unpack_int24(body[off : off + emg_len], n_s * n_c).reshape(n_s, n_c)
    quat = _QUAT.unpack_from(body, off + emg_len) if flags & FLAG_IMU else None
    return Frame(hand_id, seq, ts, emg, quat)


class SeqTracker:
    """Counts dropped frames from gaps in the 16-bit sequence number."""

    def __init__(self) -> None:
        self.last: int | None = None
        self.dropped = 0

    def update(self, seq: int) -> int:
        """Record ``seq`` and return how many frames were missed just before it."""
        gap = 0 if self.last is None else (seq - self.last - 1) & 0xFFFF
        self.last = seq
        self.dropped += gap
        return gap
