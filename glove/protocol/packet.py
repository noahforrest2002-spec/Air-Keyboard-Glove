"""Binary frame format sent by the glove's ESP32-S3 (protocol v2).

See docs/protocol.md for the byte-level spec. In short (little-endian):

    magic       u16   0x4D47
    version     u8    2
    flags       u8    which optional blocks follow (see FLAG_*)
    hand_id     u8    0 = left, 1 = right
    seq         u16   wraps at 65536
    mcu_ts_us   u32   timestamp of the first EMG sample, MCU clock
    n_samples   u8    EMG samples in this frame
    n_channels  u8    EMG channels per sample
    emg         u16 [n_samples][n_channels]   raw 12-bit ADC counts (0..4095)
    [quat]      4 x f32         if FLAG_QUAT        BNO085 orientation w, x, y, z
    [bend]      5 x u16         if FLAG_BEND        string-reel pots, thumb..pinky
    [finger]    u8 n, n x 6 i16 if FLAG_FINGER_IMU  LSM6DS3 ax, ay, az, gx, gy, gz
    crc16       u16   CRC-16/CCITT-FALSE over every preceding byte
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

MAGIC = 0x4D47
MAGIC_BYTES = struct.pack("<H", MAGIC)
VERSION = 2
ADC_MAX = 4095

FLAG_COMPRESSED = 0x01  # reserved
FLAG_QUAT = 0x02
FLAG_BEND = 0x04
FLAG_FINGER_IMU = 0x08
_KNOWN_FLAGS = FLAG_COMPRESSED | FLAG_QUAT | FLAG_BEND | FLAG_FINGER_IMU

N_BEND = 5

_HEADER = struct.Struct("<HBBBHIBB")
_QUAT = struct.Struct("<4f")
_CRC = struct.Struct("<H")
HEADER_SIZE = _HEADER.size
MAX_FRAME_SIZE = HEADER_SIZE + 255 * 255 * 2 + _QUAT.size + N_BEND * 2 + 1 + 255 * 12 + _CRC.size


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
    emg: np.ndarray  # (n_samples, n_channels) uint16 raw ADC counts
    hand_quat: tuple[float, float, float, float] | None = None
    bend: np.ndarray | None = None  # (5,) uint16 raw pot readings
    finger_imu: np.ndarray | None = None  # (n_fingers, 6) int16


def encode(frame: Frame) -> bytes:
    emg = np.asarray(frame.emg)
    if emg.ndim != 2:
        raise PacketError("emg must be 2-D (samples, channels)")
    n_samples, n_channels = emg.shape
    if n_samples > 255 or n_channels > 255:
        raise PacketError("too many samples or channels for one frame")
    if emg.size and (emg.min() < 0 or emg.max() > ADC_MAX):
        raise PacketError("EMG value outside 12-bit ADC range")

    flags = 0
    tail = b""
    if frame.hand_quat is not None:
        flags |= FLAG_QUAT
        tail += _QUAT.pack(*frame.hand_quat)
    if frame.bend is not None:
        bend = np.asarray(frame.bend)
        if bend.shape != (N_BEND,) or bend.min() < 0 or bend.max() > 0xFFFF:
            raise PacketError("bend must be 5 values in u16 range")
        flags |= FLAG_BEND
        tail += bend.astype("<u2").tobytes()
    if frame.finger_imu is not None:
        imu = np.asarray(frame.finger_imu)
        if imu.ndim != 2 or imu.shape[1] != 6 or imu.shape[0] > 255:
            raise PacketError("finger_imu must have shape (n<=255, 6)")
        flags |= FLAG_FINGER_IMU
        tail += bytes([imu.shape[0]]) + imu.astype("<i2").tobytes()

    body = (
        _HEADER.pack(
            MAGIC, VERSION, flags, frame.hand_id, frame.seq & 0xFFFF,
            frame.mcu_ts_us & 0xFFFFFFFF, n_samples, n_channels,
        )
        + emg.astype("<u2").tobytes()
        + tail
    )
    return body + _CRC.pack(crc16_ccitt(body))


def frame_size(header: bytes, finger_count: int | None = None) -> int | None:
    """Total frame length implied by a header (and finger count, if that block is present).

    Returns None when ``finger_count`` is needed but not yet known.
    """
    _, _, flags, _, _, _, n_s, n_c = _HEADER.unpack_from(header)
    size = HEADER_SIZE + n_s * n_c * 2
    if flags & FLAG_QUAT:
        size += _QUAT.size
    if flags & FLAG_BEND:
        size += N_BEND * 2
    if flags & FLAG_FINGER_IMU:
        if finger_count is None:
            return None
        size += 1 + finger_count * 12
    return size + _CRC.size


def _finger_count_offset(header: bytes) -> int:
    _, _, flags, _, _, _, n_s, n_c = _HEADER.unpack_from(header)
    off = HEADER_SIZE + n_s * n_c * 2
    if flags & FLAG_QUAT:
        off += _QUAT.size
    if flags & FLAG_BEND:
        off += N_BEND * 2
    return off


def _check_header(header: bytes) -> None:
    magic, version, flags, *_ = _HEADER.unpack_from(header)
    if magic != MAGIC:
        raise PacketError(f"bad magic 0x{magic:04X}")
    if version != VERSION:
        raise PacketError(f"unsupported version {version}")
    if flags & ~_KNOWN_FLAGS:
        raise PacketError(f"unknown flags 0x{flags:02X}")
    if flags & FLAG_COMPRESSED:
        raise PacketError("compressed frames not supported yet")


def decode(data: bytes) -> Frame:
    if len(data) < HEADER_SIZE + _CRC.size:
        raise PacketError("frame too short")
    body, (crc,) = data[:-2], _CRC.unpack(data[-2:])
    if crc16_ccitt(body) != crc:
        raise PacketError("CRC mismatch")
    _check_header(body)
    _, _, flags, hand_id, seq, ts, n_s, n_c = _HEADER.unpack_from(body)

    fc = None
    if flags & FLAG_FINGER_IMU:
        fc_off = _finger_count_offset(body)
        if fc_off >= len(body):
            raise PacketError("frame truncated before finger IMU block")
        fc = body[fc_off]
    expected = frame_size(body, fc)
    if len(data) != expected:
        raise PacketError(f"length {len(data)} != expected {expected}")

    off = HEADER_SIZE
    emg_len = n_s * n_c * 2
    emg = np.frombuffer(body, "<u2", n_s * n_c, off).reshape(n_s, n_c).astype(np.uint16)
    off += emg_len
    quat = bend = finger = None
    if flags & FLAG_QUAT:
        quat = _QUAT.unpack_from(body, off)
        off += _QUAT.size
    if flags & FLAG_BEND:
        bend = np.frombuffer(body, "<u2", N_BEND, off).astype(np.uint16)
        off += N_BEND * 2
    if flags & FLAG_FINGER_IMU:
        off += 1
        finger = np.frombuffer(body, "<i2", fc * 6, off).reshape(fc, 6).astype(np.int16)
    return Frame(hand_id, seq, ts, emg, quat, bend, finger)


class FrameReader:
    """Incremental parser for a byte stream (USB serial).

    Feed it whatever bytes arrive; it yields complete, CRC-checked frames and
    resynchronises on the magic after garbage or corruption.
    """

    def __init__(self) -> None:
        self._buf = bytearray()
        self.crc_errors = 0
        self.bytes_skipped = 0

    def feed(self, data: bytes) -> list[Frame]:
        self._buf += data
        frames: list[Frame] = []
        while True:
            start = self._buf.find(MAGIC_BYTES)
            if start < 0:
                # keep a trailing byte in case it is the first half of the magic
                keep = 1 if self._buf[-1:] == MAGIC_BYTES[:1] else 0
                self.bytes_skipped += len(self._buf) - keep
                del self._buf[: len(self._buf) - keep]
                return frames
            if start:
                self.bytes_skipped += start
                del self._buf[:start]
            if len(self._buf) < HEADER_SIZE:
                return frames
            header = bytes(self._buf[:HEADER_SIZE])
            try:
                _check_header(header)
            except PacketError:
                self._skip_one()
                continue
            size = frame_size(header)
            if size is None:
                fc_off = _finger_count_offset(header)
                if len(self._buf) <= fc_off:
                    return frames
                size = frame_size(header, self._buf[fc_off])
            if len(self._buf) < size:
                return frames
            try:
                frames.append(decode(bytes(self._buf[:size])))
            except PacketError:
                self.crc_errors += 1
                self._skip_one()
                continue
            del self._buf[:size]

    def _skip_one(self) -> None:
        self.bytes_skipped += 1
        del self._buf[:1]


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
