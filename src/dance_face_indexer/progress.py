"""One self-overwriting progress line for long loops."""

import time

LINE_WIDTH = 120


class Progress:
    """Prints `[done/total] pct  rate/s  ETA  note` on one line, rewritten in place."""

    def __init__(self, total: int):
        self.total = total
        self.started = time.monotonic()

    def update(self, done: int, note: str = "") -> None:
        elapsed = time.monotonic() - self.started
        rate = done / elapsed if elapsed > 0 else 0.0
        percent = done / self.total * 100 if self.total else 100.0
        eta = format_duration((self.total - done) / rate) if rate > 0 else "…"
        line = f"  [{done}/{self.total}] {percent:5.1f}%  {rate:.1f}/s  ETA {eta}  {note}"
        print(f"\r{line:<{LINE_WIDTH}}", end="", flush=True)

    def finish(self) -> float:
        """End the line; return the seconds since start."""
        print(flush=True)
        return time.monotonic() - self.started


def format_duration(seconds: float) -> str:
    return f"{int(seconds)}s" if seconds < 3600 else f"{seconds / 3600:.1f}h"
