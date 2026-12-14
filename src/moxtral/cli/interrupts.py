from __future__ import annotations

import signal
import threading
from collections.abc import Generator
from contextlib import contextmanager
from types import FrameType


class _Deferral:
    """A SIGINT handler that remembers the first Ctrl-C and raises at the second."""

    def __init__(self) -> None:
        self.pending = False
        self.immediate = False
        """Whether the first Ctrl-C raises at once, as inside `interruptible()`."""

    def __call__(self, signum: int, frame: FrameType | None) -> None:
        if self.pending or self.immediate:
            raise KeyboardInterrupt
        self.pending = True


@contextmanager
def deferred_interrupt() -> Generator[None]:
    """Hold back Ctrl-C until the block ends, then raise KeyboardInterrupt.

    A second Ctrl-C raises at once, so a blocked write cannot trap the user. Only the main
    thread receives signals, so elsewhere this does nothing, as it does inside another
    deferral.
    """
    if threading.current_thread() is not threading.main_thread() or isinstance(
        signal.getsignal(signal.SIGINT), _Deferral
    ):
        yield
        return
    deferral = _Deferral()
    previous = signal.signal(signal.SIGINT, deferral)
    try:
        yield
    finally:
        # None means a handler that Python did not install, which cannot be put back.
        signal.signal(signal.SIGINT, signal.SIG_DFL if previous is None else previous)
        if deferral.pending:
            raise KeyboardInterrupt


@contextmanager
def interruptible() -> Generator[None]:
    """Let the first Ctrl-C raise at once inside the active deferral.

    A Ctrl-C held back before the block stays held until the deferral ends. Outside a
    deferral this does nothing.
    """
    deferral = signal.getsignal(signal.SIGINT)
    if threading.current_thread() is not threading.main_thread() or not isinstance(
        deferral, _Deferral
    ):
        yield
        return
    deferral.immediate = True
    try:
        yield
    finally:
        deferral.immediate = False
