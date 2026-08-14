from __future__ import annotations

from datetime import datetime


class ConsoleStatusView:
    def show(self, state: str, detail: str | None = None) -> None:
        suffix = f"：{detail}" if detail else ""
        print(f"[{datetime.now():%H:%M:%S}] {state}{suffix}", flush=True)
