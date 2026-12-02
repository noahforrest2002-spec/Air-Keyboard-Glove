"""USB serial transport for stage 1 (ESP32-S3 native USB, through the ADuM3160 isolator)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Self

from glove.protocol.packet import Frame, FrameReader

ESPRESSIF_VID = 0x303A


def find_port() -> str:
    """Return the first serial port that looks like an ESP32-S3 native USB device."""
    from serial.tools import list_ports

    ports = list(list_ports.comports())
    for p in ports:
        if p.vid == ESPRESSIF_VID:
            return p.device
    names = ", ".join(p.device for p in ports) or "none"
    raise RuntimeError(f"no ESP32-S3 found (ports: {names}); pass --port explicitly")


class SerialGlove:
    def __init__(self, port: str = "auto", baud: int = 921600, timeout_s: float = 0.1) -> None:
        import serial  # pyserial, from the stage1 extra

        self.port = find_port() if port == "auto" else port
        # serial_for_url also accepts test URLs such as loop://
        self._ser = serial.serial_for_url(self.port, baudrate=baud, timeout=timeout_s)
        self.reader = FrameReader()

    def frames(self) -> Iterator[Frame]:
        while True:
            data = self._ser.read(max(1, self._ser.in_waiting))
            yield from self.reader.feed(data)

    def write(self, data: bytes) -> None:
        """Send bytes to the glove (keyboard/mouse commands, see glove/protocol/hid_cmd.py)."""
        self._ser.write(data)

    def close(self) -> None:
        self._ser.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
