"""Virtual keyboard/mouse output sinks."""

from glove.hid.base import HidSink, NullSink


def make_sink(name: str) -> HidSink:
    if name == "null":
        return NullSink()
    if name == "uinput":
        from glove.hid.uinput_linux import UinputSink

        return UinputSink()
    if name == "pynput":
        from glove.hid.pynput_desktop import PynputSink

        return PynputSink()
    raise ValueError(f"unknown output {name!r}: choose null, uinput or pynput")


__all__ = ["HidSink", "NullSink", "make_sink"]
