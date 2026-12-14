from __future__ import annotations

import asyncio
import functools
import sys
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ._log import logger
from ._signal import Signal, SignalR, SignalRW, SignalW
from ._status import AsyncStatus

__all__ = [
    "SignalOperation",
    "SignalOperationGroup",
    "SignalOperationTiming",
    "SignalProfiler",
]


class SignalOperation(Enum):
    """The kind of [](#Signal) operation recorded by a [](#SignalProfiler)."""

    GET_VALUE = "GET_VALUE"
    LOCATE = "LOCATE"
    READ = "READ"
    SET = "SET"


@dataclass(frozen=True)
class SignalOperationTiming:
    """How long a single [](#Signal) operation took.

    :param name: The name of the signal.
    :param source: The source of the signal, e.g. "ca://PV_PREFIX:SIGNAL".
    :param operation: Which operation was performed.
    :param value: The value that was set, or the value/reading that was returned.
        `None` if a get_value, read or locate failed.
    :param start: Wall clock time the operation started, as from `time.time()`.
    :param duration: How long the operation took in seconds.
    :param error: The exception raised by the operation, or `None` if it succeeded.
    """

    name: str
    source: str
    operation: SignalOperation
    value: Any
    start: float
    duration: float
    error: BaseException | None = None


@dataclass(frozen=True)
class SignalOperationGroup:
    """Signal operations that were started together, e.g. in one `asyncio.gather`.

    :param location: Where the operations were started, as "file:line in function".
    :param start: Wall clock time the first operation started.
    :param duration: Seconds from the first operation starting to the last finishing.
    :param timings: The individual operations, in the order they started.
    """

    location: str
    start: float
    duration: float
    timings: list[SignalOperationTiming]

    def format(self, since: float | None = None) -> str:
        """Describe the group and each of its operations on separate lines.

        :param since: If given, show the start as seconds after this time.
        """
        when = "" if since is None else f" at +{self.start - since:.6f}s"
        count = len(self.timings)
        started = (
            "1 signal operation started"
            if count == 1
            else (f"{count} signal operations started together")
        )
        header = (
            f"{started}{when} from {self.location}, "
            f"all done after {self.duration:.6f}s:"
        )
        rows = [
            (
                f"{t.duration:.6f}s",
                t.operation.value,
                t.name,
                repr(t.value) if t.error is None else f"FAILED: {t.error!r}",
            )
            for t in self.timings
        ]
        widths = [max(len(c) for c in col) for col in zip(*rows, strict=True)]
        return "\n".join(
            [header]
            + [
                "    "
                + "  ".join(
                    c.ljust(w) for c, w in zip(row, widths, strict=True)
                ).rstrip()
                for row in rows
            ]
        )


class SignalProfiler:
    """Record how long each signal set, read, get_value and locate takes.

    Profiling is off unless a `SignalProfiler` is active: entering the first one
    hooks the [](#Signal) methods, and exiting the last one restores them. While
    active, every operation on any signal is timed independently, so operations
    run concurrently (e.g. in `asyncio.gather`) stay concurrent and each gets its
    own duration.

    Operations started by the same task without it awaiting in between, e.g. all
    those passed to one `asyncio.gather`, form a [](#SignalOperationGroup). When
    every operation in a group has finished, it is logged at INFO level on the
    `ophyd_async` logger.

    ```python
    with SignalProfiler() as profiler:
        await asyncio.gather(panda.seq[1].prescale.set(1), panda.pcap.arm.set(True))
    print(profiler.summary())
    ```

    It can also wrap the plan that operates on the signals:

    ```python
    with SignalProfiler() as profiler:
        yield from bps.collect_while_completing(...)
    ```
    """

    def __init__(self) -> None:
        self.timings: list[SignalOperationTiming] = []
        self.groups: list[SignalOperationGroup] = []

    def __enter__(self) -> SignalProfiler:
        if not _active_profilers:
            _install_hooks()
        _active_profilers.append(self)
        return self

    def __exit__(self, *exc_info) -> None:
        if self in _active_profilers:
            _active_profilers.remove(self)
            if not _active_profilers:
                _remove_hooks()

    def summary(self) -> str:
        """Describe each group of operations, in the order they started."""
        groups = sorted(self.groups, key=lambda g: g.start)
        since = groups[0].start if groups else None
        return "\n".join(group.format(since) for group in groups)


_active_profilers: list[SignalProfiler] = []
# The group each task is adding operations to until it next yields to the loop
_open_groups: dict[asyncio.Task | None, _Group] = {}


class _Group:
    def __init__(self, location: str) -> None:
        self.location = location
        self.profilers = list(_active_profilers)
        self.timings: list[SignalOperationTiming] = []
        self.pending = 0
        self.open = True

    def finish_operation(self, timing: SignalOperationTiming) -> None:
        self.timings.append(timing)
        for profiler in self.profilers:
            profiler.timings.append(timing)
        self.pending -= 1
        self._finish_if_done()

    def close(self) -> None:
        self.open = False
        self._finish_if_done()

    def _finish_if_done(self) -> None:
        if self.open or self.pending or not self.timings:
            return
        start = min(t.start for t in self.timings)
        group = SignalOperationGroup(
            location=self.location,
            start=start,
            duration=max(t.start + t.duration for t in self.timings) - start,
            timings=sorted(self.timings, key=lambda t: t.start),
        )
        for profiler in self.profilers:
            profiler.groups.append(group)
        logger.info(group.format())


def _join_group(caller_depth: int) -> _Group:
    """Add an operation to the group the current task is building."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = task = None
    else:
        task = asyncio.current_task(loop)
    group = _open_groups.get(task) if loop else None
    if group is None:
        frame = sys._getframe(caller_depth + 1)  # noqa: SLF001
        code = frame.f_code
        group = _Group(f"{code.co_filename}:{frame.f_lineno} in {code.co_name}")
        if loop:
            _open_groups[task] = group
            # Runs once the task yields, so later operations start a new group
            loop.call_soon(lambda: _open_groups.pop(task).close())
        else:
            group.open = False
    group.pending += 1
    return group


class _Timer:
    def __init__(self, signal: Signal, operation: SignalOperation, group: _Group):
        self.signal = signal
        self.operation = operation
        self.group = group
        self.start = time.time()
        self.t0 = time.perf_counter()

    def restart(self) -> None:
        self.start = time.time()
        self.t0 = time.perf_counter()

    def finish(self, value: Any, error: BaseException | None) -> None:
        self.group.finish_operation(
            SignalOperationTiming(
                name=self.signal.name,
                source=self.signal.source,
                operation=self.operation,
                value=value,
                start=self.start,
                duration=time.perf_counter() - self.t0,
                error=error,
            )
        )


def _timed_get(func: Callable, operation: SignalOperation) -> Callable:
    # Not async, so the group is joined where the coroutine is made rather than
    # where it first runs, which for asyncio.gather is in a new task
    @functools.wraps(func)
    def wrapper(self: SignalR, *args, **kwargs) -> Coroutine:
        timer = _Timer(self, operation, _join_group(caller_depth=1))
        return _run_timed(timer, func(self, *args, **kwargs))

    return wrapper


async def _run_timed(timer: _Timer, coro: Coroutine) -> Any:
    timer.restart()
    try:
        result = await coro
    except BaseException as e:
        timer.finish(None, e)
        raise
    timer.finish(result, None)
    return result


def _timed_set(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(self: SignalW, *args, **kwargs) -> AsyncStatus:
        timer = _Timer(self, SignalOperation.SET, _join_group(caller_depth=1))
        status: AsyncStatus = func(self, *args, **kwargs)
        value = args[0] if args else kwargs.get("value")
        status.add_callback(lambda s: timer.finish(value, s.exception()))
        return status

    return wrapper


_HOOKS: dict[tuple[type, str], Callable[[Callable], Callable]] = {
    (SignalR, "get_value"): lambda f: _timed_get(f, SignalOperation.GET_VALUE),
    (SignalR, "read"): lambda f: _timed_get(f, SignalOperation.READ),
    (SignalRW, "locate"): lambda f: _timed_get(f, SignalOperation.LOCATE),
    (SignalW, "set"): _timed_set,
}
# The original Signal methods, saved while the hooks are installed
_originals: dict[tuple[type, str], Callable] = {}


def _install_hooks() -> None:
    for (cls, name), make_hook in _HOOKS.items():
        _originals[cls, name] = original = vars(cls)[name]
        setattr(cls, name, make_hook(original))


def _remove_hooks() -> None:
    for (cls, name), original in _originals.items():
        setattr(cls, name, original)
    _originals.clear()
