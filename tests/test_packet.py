import numpy as np
import pytest

from glove.protocol.packet import Frame, PacketError, SeqTracker, crc16_ccitt, decode, encode


def test_crc_reference_value():
    # CRC-16/CCITT-FALSE check value
    assert crc16_ccitt(b"123456789") == 0x29B1


@pytest.mark.parametrize("quat", [None, (1.0, 0.0, 0.0, 0.0)])
def test_round_trip(quat):
    rng = np.random.default_rng(0)
    emg = rng.integers(-(1 << 23), 1 << 23, size=(10, 8), dtype=np.int32)
    frame = Frame(hand_id=1, seq=65535, mcu_ts_us=123456, emg=emg, hand_quat=quat)
    out = decode(encode(frame))
    assert (out.hand_id, out.seq, out.mcu_ts_us) == (1, 65535, 123456)
    np.testing.assert_array_equal(out.emg, emg)
    assert out.hand_quat == quat


def test_corruption_detected():
    data = bytearray(encode(Frame(0, 1, 0, np.zeros((2, 8), np.int32))))
    data[12] ^= 0xFF
    with pytest.raises(PacketError, match="CRC"):
        decode(bytes(data))


def test_out_of_range_rejected():
    with pytest.raises(PacketError):
        encode(Frame(0, 0, 0, np.full((1, 8), 1 << 23, np.int32)))


def test_seq_gaps_with_wraparound():
    t = SeqTracker()
    assert [t.update(s) for s in (65534, 65535, 2, 3)] == [0, 0, 2, 0]
    assert t.dropped == 2
