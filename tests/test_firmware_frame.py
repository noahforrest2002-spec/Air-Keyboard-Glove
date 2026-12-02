"""Checks the firmware's C encoder produces byte-identical frames to the Python one."""

import itertools
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from glove.protocol.packet import Frame, decode, encode

FRAME_DIR = Path(__file__).resolve().parents[1] / "firmware" / "lib" / "frame"

HARNESS = r"""
#include <stdio.h>
#include <stdlib.h>
#include "frame.h"

int main(int argc, char **argv) {
    int n_ch = atoi(argv[1]), use_q = atoi(argv[2]), use_b = atoi(argv[3]), use_f = atoi(argv[4]);
    uint16_t emg[10 * 8];
    for (int i = 0; i < 10 * n_ch; i++) emg[i] = (uint16_t)((i * 409 + 13) % 4096);
    float quat[4] = {0.5f, -0.25f, 0.125f, 1.0f};
    uint16_t bend[5] = {100, 900, 2048, 3000, 4095};
    int16_t fing[4 * 6];
    for (int i = 0; i < 24; i++) fing[i] = (int16_t)(i * 1500 - 18000);
    frame_t f = {1, 65535, 4000000000u, 10, (uint8_t)n_ch, emg,
                 use_q ? quat : NULL, use_b ? bend : NULL, 4, use_f ? fing : NULL};
    uint8_t out[512];
    size_t n = frame_encode(&f, out, sizeof out);
    if (n != frame_size(&f)) return 2;
    for (size_t i = 0; i < n; i++) printf("%02x", out[i]);
    return 0;
}
"""


def python_frame(n_ch, q, b, f):
    emg = np.array([(i * 409 + 13) % 4096 for i in range(10 * n_ch)], np.uint16).reshape(10, n_ch)
    return Frame(
        hand_id=1,
        seq=65535,
        mcu_ts_us=4_000_000_000,
        emg=emg,
        hand_quat=(0.5, -0.25, 0.125, 1.0) if q else None,
        bend=np.array([100, 900, 2048, 3000, 4095], np.uint16) if b else None,
        finger_imu=np.array([i * 1500 - 18000 for i in range(24)], np.int16).reshape(4, 6) if f else None,
    )


@pytest.fixture(scope="module")
def harness(tmp_path_factory):
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("cframe")
    (d / "harness.c").write_text(HARNESS)
    exe = d / "harness"
    subprocess.run(
        [cc, "-std=c11", "-Wall", "-Werror", f"-I{FRAME_DIR}", str(d / "harness.c"),
         str(FRAME_DIR / "frame.c"), "-o", str(exe)],
        check=True,
    )
    return exe


@pytest.mark.parametrize("n_ch", [4, 8])
@pytest.mark.parametrize("q,b,f", list(itertools.product([0, 1], repeat=3)))
def test_c_encoder_matches_python(harness, n_ch, q, b, f):
    out = subprocess.run([str(harness), str(n_ch), str(q), str(b), str(f)],
                         check=True, capture_output=True, text=True).stdout
    c_bytes = bytes.fromhex(out)
    expected = python_frame(n_ch, q, b, f)
    assert c_bytes == encode(expected)
    decode(c_bytes)  # and it parses
