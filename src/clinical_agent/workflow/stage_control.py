from __future__ import annotations

import signal
import threading
from collections.abc import Callable
from types import FrameType


DEFAULT_STAGE_CONFIRM_TIMEOUT_SECONDS = 10.0


class _StageConfirmationTimeout(TimeoutError):
    pass


def confirm_next_stage(
    prompt: str,
    *,
    timeout_seconds: float = DEFAULT_STAGE_CONFIRM_TIMEOUT_SECONDS,
    input_fn: Callable[[str], str] | None = None,
    default_yes: bool = True,
) -> bool:
    """Confirm a stage transition using an explicit per-transition default."""

    choices = "Y/n" if default_yes else "y/N"
    default_label = "yes" if default_yes else "no"
    rendered = (
        f"{prompt} [{choices}, auto-{default_label} in {timeout_seconds:g}s]: "
        if timeout_seconds > 0
        else f"{prompt} [{choices}, auto-{default_label}]: "
    )
    while True:
        answer = _read_answer(
            rendered,
            timeout_seconds=timeout_seconds,
            input_fn=input_fn,
            default_answer="y" if default_yes else "n",
        )
        normalized = answer.strip().casefold()
        if normalized == "":
            return default_yes
        if normalized in {"y", "yes"}:
            return True
        if normalized in {"n", "no"}:
            return False
        print("Please enter y or n.", flush=True)


def _read_answer(
    prompt: str,
    *,
    timeout_seconds: float,
    input_fn: Callable[[str], str] | None,
    default_answer: str,
) -> str:
    if timeout_seconds <= 0:
        print(f"{prompt}{default_answer} (automatic)", flush=True)
        return default_answer

    reader = input_fn or input
    can_alarm = (
        input_fn is None
        and threading.current_thread() is threading.main_thread()
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
    )
    if not can_alarm:
        try:
            return reader(prompt)
        except EOFError:
            print(f"{default_answer} (EOF default)", flush=True)
            return default_answer

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def raise_timeout(_signum: int, _frame: FrameType | None) -> None:
        raise _StageConfirmationTimeout

    signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return reader(prompt)
    except _StageConfirmationTimeout:
        print(f"{default_answer} (timeout default)", flush=True)
        return default_answer
    except EOFError:
        print(f"{default_answer} (EOF default)", flush=True)
        return default_answer
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_timer[0] > 0:
            signal.setitimer(signal.ITIMER_REAL, *previous_timer)
