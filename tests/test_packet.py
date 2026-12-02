import itertools

import numpy as np
import pytest

from glove.protocol.packet import (
    ADC_MAX,
    Frame,
    FrameReader,
    PacketError,
    SeqTracker,
    crc16_ccitt,
    decode,
    encode,
)

RNG = np.random.default_rng(0)


def make_frame(quat=False, bend=False, finger=False, seq=7, n_ch=8):
    return Frame(
        hand_id=1,
        seq=seq,
        mcu_ts_us=123456,
        emg=RNG.integers(0, ADC_MAX + 1, size=(10, n_ch)).astype(np.uint16),
        hand_quat=(1.0, 0.0, -0.5, 0.25) if quat else None,
        bend=RNG.integers(0, 4096, size=5).astype(np.uint16) if bend else None,
        finger_imu=RNG.integers(-32768, 32767, size=(4, 6)).astype(np.int16) if finger else None,
    )


def assert_same(a: Frame, b: Frame):
    assert (a.hand_id, a.seq, a.mcu_ts_us, a.hand_quat) == (b.hand_id, b.seq, b.mcu_ts_us, b.hand_quat)
    np.testing.assert_array_equal(a.emg, b.emg)
    for x, y in ((a.bend, b.bend), (a.finger_imu, b.finger_imu)):
        assert (x is None) == (y is None)
        if x is not None:
            np.testing.assert_array_equal(x, y)


def test_crc_reference_value():
    assert crc16_ccitt(b"123456789") == 0x29B1  # CRC-16/CCITT-FALSE check value


@pytest.mark.parametrize("quat,bend,finger", list(itertools.product([False, True], repeat=3)))
def test_round_trip_all_block_combinations(quat, bend, finger):
    f = make_frame(quat, bend, finger)
    assert_same(decode(encode(f)), f)


def test_four_channel_stage1_frame_fits_ble_mtu():
    assert len(encode(make_frame(n_ch=4))) <= 244
    assert len(encode(make_frame(n_ch=8))) <= 244


def test_corruption_detected():
    data = bytearray(encode(make_frame()))
    data[20] ^= 0xFF
    with pytest.raises(PacketError, match="CRC"):
        decode(bytes(data))


@pytest.mark.parametrize("value", [-1, ADC_MAX + 1])
def test_out_of_range_rejected(value):
    f = make_frame()
    f.emg = f.emg.astype(np.int32)
    f.emg[0, 0] = value
    with pytest.raises(PacketError):
        encode(f)


def test_seq_gaps_with_wraparound():
    t = SeqTracker()
    assert [t.update(s) for s in (65534, 65535, 2, 3)] == [0, 0, 2, 0]
    assert t.dropped == 2


def test_reader_resyncs_after_garbage_and_split_reads():
    frames = [make_frame(seq=i, quat=i % 2 == 0, finger=i % 3 == 0) for i in range(6)]
    stream = b"\x00\x47junk\x47" + b"".join(encode(f) for f in frames)
    reader = FrameReader()
    out = []
    for i in range(0, len(stream), 7):  # awkward chunk size
        out += reader.feed(stream[i : i + 7])
    assert [f.seq for f in out] == list(range(6))
    for a, b in zip(out, frames):
        assert_same(a, b)
    assert reader.crc_errors == 0


def test_reader_skips_corrupted_frame():
    good = [encode(make_frame(seq=i)) for i in range(3)]
    bad = bytearray(good[1])
    bad[30] ^= 0x55
    reader = FrameReader()
    out = reader.feed(good[0] + bytes(bad) + good[2])
    assert [f.seq for f in out] == [0, 2]
    assert reader.crc_errors >= 1
