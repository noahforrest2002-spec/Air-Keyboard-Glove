"""Where key and mouse events go."""

from __future__ import annotations

from dataclasses import dataclass, field


class HidSink:
    """Key names: single printable characters, or space/backspace/enter/tab/escape/shift."""

    def key(self, name: str, down: bool) -> None:
        raise NotImplementedError

    def button(self, name: str, down: bool) -> None:
        raise NotImplementedError

    def move(self, dx: int, dy: int) -> None:
        raise NotImplementedError

    def tap(self, name: str) -> None:
        self.key(name, True)
        self.key(name, False)

    def release_all(self) -> None:
        for name in list(self.held_keys):
            self.key(name, False)
        for name in list(self.held_buttons):
            self.button(name, False)

    @property
    def held_keys(self) -> set[str]:
        return self.__dict__.setdefault("_held_keys", set())

    @property
    def held_buttons(self) -> set[str]:
        return self.__dict__.setdefault("_held_buttons", set())

    def _track(self, kind: str, name: str, down: bool) -> None:
        s = self.held_keys if kind == "key" else self.held_buttons
        (s.add if down else s.discard)(name)


@dataclass
class NullSink(HidSink):
    """Records everything. ``text`` is what would have been typed."""

    events: list[tuple] = field(default_factory=list)

    def key(self, name: str, down: bool) -> None:
        self._track("key", name, down)
        self.events.append(("key", name, down))

    def button(self, name: str, down: bool) -> None:
        self._track("button", name, down)
        self.events.append(("button", name, down))

    def move(self, dx: int, dy: int) -> None:
        self.events.append(("move", dx, dy))

    @property
    def text(self) -> str:
        out: list[str] = []
        for kind, name, down in (e for e in self.events if e[0] == "key"):
            if not down:
                continue
            if name == "backspace":
                if out:
                    out.pop()
            elif name == "space":
                out.append(" ")
            elif name == "enter":
                out.append("\n")
            elif len(name) == 1:
                out.append(name)
        return "".join(out)

    @property
    def motion(self) -> tuple[int, int]:
        moves = [e for e in self.events if e[0] == "move"]
        return sum(e[1] for e in moves), sum(e[2] for e in moves)
