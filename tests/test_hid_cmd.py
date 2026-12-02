"""Host -> glove keyboard/mouse commands: C vs Python bytes, stream parsing, and the sink."""

import shutil
import subprocess
from pathlib import Path

import pytest

from glove.hid.glove_hid import GloveHidSink, usage_id
from glove.protocol import hid_cmd
from glove.protocol.hid_cmd import KEY, MOUSE, RELEASE, HidCommand, decode, encode

LIB = Path(__file__).resolve().parents[1] / "firmware" / "lib" / "frame"

HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include "hid_cmd.h"

static void hex(const uint8_t *b, size_t n) { for (size_t i = 0; i < n; i++) printf("%02x", b[i]); printf("\n"); }

int main(int argc, char **argv) {
    uint8_t out[32];
    hid_cmd_t k = {HID_CMD_KEY, 0x02, {0x04, 0x05, 0, 0, 0, 0}, 0, 0, 0, 0};
    hex(out, hid_cmd_encode(&k, out, sizeof out));
    hid_cmd_t m = {HID_CMD_MOUSE, 0, {0}, 0x01, -5, 127, -127};
    hex(out, hid_cmd_encode(&m, out, sizeof out));
    hid_cmd_t r = {HID_CMD_RELEASE, 0, {0}, 0, 0, 0, 0};
    hex(out, hid_cmd_encode(&r, out, sizeof out));
    /* parse a byte stream given as hex on argv[1]: garbage + commands */
    const char *s = argv[1];
    hid_cmd_parser_t p; hid_cmd_parser_init(&p);
    hid_cmd_t c;
    for (size_t i = 0; s[i] && s[i + 1]; i += 2) {
        char h[3] = {s[i], s[i + 1], 0};
        if (hid_cmd_parser_feed(&p, (uint8_t)strtol(h, NULL, 16), &c))
            printf("cmd %d mod %d k0 %d k1 %d btn %d dx %d dy %d wh %d\n", c.type, c.modifiers, c.keys[0],
                   c.keys[1], c.buttons, c.dx, c.dy, c.wheel);
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("hidcmd")
    (d / "h.c").write_text(HARNESS)
    exe = d / "h"
    subprocess.run([cc, "-std=c11", "-Wall", "-Werror", f"-I{LIB}", str(d / "h.c"), str(LIB / "hid_cmd.c"),
                    str(LIB / "frame.c"), "-o", str(exe)], check=True)
    return exe


def test_c_and_python_encode_identically(harness):
    stream = (b"\x00\x47junk" + encode(HidCommand(MOUSE, buttons=2, dx=10, dy=-20))
              + b"\x47\x48\x09" + encode(HidCommand(KEY, modifiers=0, keys=(0x2C,))))
    out = subprocess.run([str(harness), stream.hex()], check=True, capture_output=True, text=True).stdout
    lines = out.strip().splitlines()
    assert bytes.fromhex(lines[0]) == encode(HidCommand(KEY, modifiers=0x02, keys=(0x04, 0x05)))
    assert bytes.fromhex(lines[1]) == encode(HidCommand(MOUSE, buttons=1, dx=-5, dy=127, wheel=-127))
    assert bytes.fromhex(lines[2]) == encode(HidCommand(RELEASE))
    # the C stream parser skips garbage and a bad type, and finds both commands
    assert lines[3:] == ["cmd 2 mod 0 k0 0 k1 0 btn 2 dx 10 dy -20 wh 0",
                         "cmd 1 mod 0 k0 44 k1 0 btn 0 dx 0 dy 0 wh 0"]


def test_python_round_trip_and_rejects_corruption():
    for cmd in (HidCommand(KEY, modifiers=2, keys=(4, 5, 6)), HidCommand(MOUSE, buttons=3, dx=-127, dy=1),
                HidCommand(RELEASE)):
        back = decode(encode(cmd))
        assert back.type == cmd.type
    data = bytearray(encode(HidCommand(KEY, keys=(4,))))
    data[4] ^= 0xFF
    with pytest.raises(ValueError, match="CRC"):
        decode(bytes(data))
    with pytest.raises(ValueError):
        encode(HidCommand(MOUSE, dx=200))


def test_usage_ids():
    assert usage_id("a") == 0x04 and usage_id("z") == 0x1D
    assert usage_id("space") == 0x2C and usage_id("backspace") == 0x2A and usage_id("enter") == 0x28
    assert usage_id("1") == 0x1E and usage_id("0") == 0x27 and usage_id(".") == 0x37


def test_glove_sink_reports_and_keepalive():
    sent = []
    now = [0.0]
    sink = GloveHidSink(sent.append, clock=lambda: now[0])
    sink.tap("h")
    cmds = [decode(b) for b in sent]
    assert [c.type for c in cmds] == [KEY, KEY]
    assert cmds[0].keys[0] == 0x0B and not any(cmds[1].keys)  # down, then up
    sent.clear()
    sink.button("left", True)
    sink.move(300, -10)  # split into +-127 steps
    moves = [decode(b) for b in sent][1:]
    assert sum(m.dx for m in moves) == 300 and sum(m.dy for m in moves) == -10
    assert all(-127 <= m.dx <= 127 for m in moves) and all(m.buttons == 1 for m in moves)
    sent.clear()
    now[0] += 0.5  # held for a while: the sink refreshes it so the glove's watchdog doesn't fire
    sink.tick()
    assert decode(sent[-1]).buttons == 1
    sink.release_all()
    assert decode(sent[-1]).type == RELEASE and not sink.held_buttons


def test_run_with_glove_output_over_serial_loopback():
    """End to end: the pipeline types through GloveHidSink into a fake serial link."""
    pytest.importorskip("h5py")
    pytest.importorskip("sklearn")
    import tempfile

    from glove.calib.protocol import QuietPrompter, build_profile, default_steps, run_protocol
    from glove.record.session import SessionWriter
    from glove.run import Pipeline, script_for_text
    from glove.transport.sim import SimGlove

    with tempfile.TemporaryDirectory() as d:
        g = SimGlove(n_channels=8, sensors=("bend",), seed=5, tap_rate_hz=0)
        w = SessionWriter(Path(d) / "c.h5", fs=2000.0)
        run_protocol(g.frames(realtime=False), w, default_steps(reps=4), QuietPrompter(), glove=g)
        w.close()
        prof = build_profile(Path(d) / "c.h5", "t")
    sent = []
    sink = GloveHidSink(sent.append)
    pipe = Pipeline(prof, sink)
    g = SimGlove(n_channels=8, sensors=("bend",), seed=5, tap_rate_hz=0)
    acts = script_for_text("hi")
    g.script(acts)
    for f in g.frames(realtime=False, duration_s=acts[-1].t + 1.0):
        pipe.feed(f, g.now)
    downs = [c.keys[0] for c in map(decode, sent) if c.type == KEY and c.keys[0]]
    assert downs == [usage_id("h"), usage_id("i")]
    assert hid_cmd.decode(sent[0]).type in (KEY, RELEASE)
