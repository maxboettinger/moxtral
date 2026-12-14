from __future__ import annotations

import signal
import threading

import pytest

from moxtral.cli.interrupts import deferred_interrupt, interruptible


def test_ctrl_c_waits_until_the_block_ends() -> None:
    steps: list[str] = []

    with pytest.raises(KeyboardInterrupt), deferred_interrupt():
        signal.raise_signal(signal.SIGINT)
        steps.append("after the first Ctrl-C")

    assert steps == ["after the first Ctrl-C"]


def test_a_second_ctrl_c_raises_at_once() -> None:
    steps: list[str] = []

    with pytest.raises(KeyboardInterrupt), deferred_interrupt():
        signal.raise_signal(signal.SIGINT)
        steps.append("after the first Ctrl-C")
        signal.raise_signal(signal.SIGINT)
        steps.append("after the second Ctrl-C")

    assert steps == ["after the first Ctrl-C"]


def test_ctrl_c_in_an_interruptible_part_raises_at_once() -> None:
    steps: list[str] = []

    with pytest.raises(KeyboardInterrupt), deferred_interrupt():
        with interruptible():
            signal.raise_signal(signal.SIGINT)
            steps.append("after Ctrl-C in the interruptible part")
        steps.append("after the interruptible part")

    assert steps == []


def test_ctrl_c_before_an_interruptible_part_still_waits_until_the_block_ends() -> None:
    steps: list[str] = []

    with pytest.raises(KeyboardInterrupt), deferred_interrupt():
        signal.raise_signal(signal.SIGINT)
        with interruptible():
            steps.append("in the interruptible part")
        steps.append("after the interruptible part")

    assert steps == ["in the interruptible part", "after the interruptible part"]


def test_ctrl_c_after_an_interruptible_part_waits_again() -> None:
    steps: list[str] = []

    with pytest.raises(KeyboardInterrupt), deferred_interrupt():
        with interruptible():
            pass
        signal.raise_signal(signal.SIGINT)
        steps.append("after Ctrl-C")

    assert steps == ["after Ctrl-C"]


def test_a_block_without_ctrl_c_ends_normally_and_restores_the_handler() -> None:
    previous = signal.getsignal(signal.SIGINT)

    with deferred_interrupt():
        assert signal.getsignal(signal.SIGINT) is not previous

    assert signal.getsignal(signal.SIGINT) is previous


def test_the_handler_is_restored_after_a_ctrl_c() -> None:
    previous = signal.getsignal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt), deferred_interrupt():
        signal.raise_signal(signal.SIGINT)

    assert signal.getsignal(signal.SIGINT) is previous


def test_a_nested_block_defers_to_the_outer_one() -> None:
    steps: list[str] = []

    with pytest.raises(KeyboardInterrupt), deferred_interrupt():
        with deferred_interrupt():
            signal.raise_signal(signal.SIGINT)
        steps.append("after the inner block")

    assert steps == ["after the inner block"]


def test_outside_the_main_thread_it_does_nothing() -> None:
    errors: list[BaseException] = []

    def run() -> None:
        try:
            with deferred_interrupt():
                pass
        except BaseException as error:
            errors.append(error)

    previous = signal.getsignal(signal.SIGINT)
    thread = threading.Thread(target=run)
    thread.start()
    thread.join()

    assert errors == []
    assert signal.getsignal(signal.SIGINT) is previous
