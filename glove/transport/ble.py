"""Bluetooth LE transport (phase 2+): each GATT notification carries one protocol-v2 frame.

The firmware advertises as ``AirGlove-L`` / ``AirGlove-R`` with the service and
characteristic UUIDs below (see firmware/src/config.h). bleak runs on its own
asyncio thread; frames come out of a plain iterator.
"""

from __future__ import annotations

import asyncio
import contextlib
import queue
import threading
from collections.abc import Iterator

from glove.protocol.packet import Frame, PacketError, decode

SERVICE_UUID = "6e400001-a1e5-4c2e-9d3f-0a1c0de9f00d"
FRAME_CHAR_UUID = "6e400002-a1e5-4c2e-9d3f-0a1c0de9f00d"
HID_CMD_CHAR_UUID = "6e400003-a1e5-4c2e-9d3f-0a1c0de9f00d"  # keyboard/mouse commands to the glove
NAME_PREFIX = "AirGlove"


class BleGlove:
    def __init__(self, names: list[str] | None = None, timeout_s: float = 10.0, client_factory=None,
                 scanner=None) -> None:
        """``names``: device names to connect to (default: every ``AirGlove-*`` found)."""
        self.names = names
        self.timeout = timeout_s
        self.q: queue.Queue = queue.Queue(maxsize=10000)
        self.bad_frames = 0
        self._client_factory = client_factory
        self._scanner = scanner
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.connected: list[str] = []
        self.error: BaseException | None = None
        self._loop = None
        self._clients: list = []

    def on_notify(self, _sender, data: bytearray) -> None:
        try:
            self.q.put_nowait(decode(bytes(data)))
        except PacketError:
            self.bad_frames += 1
        except queue.Full:
            pass

    async def _discover(self):
        if self._scanner is None:
            from bleak import BleakScanner

            self._scanner = BleakScanner
        devices = await self._scanner.discover(timeout=self.timeout)
        found = [d for d in devices if (d.name or "").startswith(NAME_PREFIX)]
        if self.names:
            found = [d for d in found if d.name in self.names]
        if not found:
            raise RuntimeError(f"no {NAME_PREFIX}-* device found; is the glove on and advertising?")
        return found

    async def _run(self) -> None:
        if self._client_factory is None:
            from bleak import BleakClient

            self._client_factory = BleakClient
        clients = self._clients
        self._loop = asyncio.get_running_loop()
        try:
            for dev in await self._discover():
                c = self._client_factory(dev)
                await c.connect()
                await c.start_notify(FRAME_CHAR_UUID, self.on_notify)
                clients.append(c)
                self.connected.append(dev.name)
            while not self._stop.is_set():
                await asyncio.sleep(0.05)
        finally:
            for c in clients:
                with contextlib.suppress(Exception):  # best effort on shutdown
                    await c.stop_notify(FRAME_CHAR_UUID)
                    await c.disconnect()

    def start(self) -> BleGlove:
        def target():
            try:
                asyncio.run(self._run())
            except BaseException as e:  # noqa: BLE001 - surfaced to the reader
                self.error = e

        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()
        return self

    def frames(self) -> Iterator[Frame]:
        if self._thread is None:
            self.start()
        while True:
            if self.error is not None:
                raise RuntimeError(f"BLE: {self.error}") from self.error
            try:
                yield self.q.get(timeout=0.5)
            except queue.Empty:
                continue

    def write(self, data: bytes, timeout_s: float = 1.0) -> None:
        """Send a command to the glove: the right glove if two are connected, else the first."""
        if self._loop is None or not self._clients:
            raise RuntimeError("BLE: no glove connected yet")
        idx = self.connected.index("AirGlove-R") if "AirGlove-R" in self.connected else 0
        client = self._clients[idx]
        fut = asyncio.run_coroutine_threadsafe(
            client.write_gatt_char(HID_CMD_CHAR_UUID, bytes(data), response=False), self._loop)
        fut.result(timeout=timeout_s)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
