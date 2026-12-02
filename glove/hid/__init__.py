"""Virtual keyboard/mouse output sinks."""

from glove.hid.base import HidSink, NullSink


def make_sink(name: str, glove_link=None) -> HidSink:
    """``glove_link``: a function that sends bytes to the glove (for ``name="glove"``)."""
    if name == "null":
        return NullSink()
    if name == "glove":
        if glove_link is None:
            raise ValueError("--hid glove needs a real glove connection (--port or --ble)")
        from glove.hid.glove_hid import GloveHidSink

        return GloveHidSink(glove_link)
    if name == "uinput":
        from glove.hid.uinput_linux import UinputSink

        return UinputSink()
    if name == "pynput":
        from glove.hid.pynput_desktop import PynputSink

        return PynputSink()
    raise ValueError(f"unknown output {name!r}: choose null, uinput, pynput or glove")


__all__ = ["HidSink", "NullSink", "make_sink"]
