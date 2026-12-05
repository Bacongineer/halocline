"""Router: the one model this server process serves, and the request turns around it.

A server process serves one model (several models run as several processes behind the Halocline console, docs/console.md).
Every request takes a turn before it uses the model and leaves it when its reply ends: the turn is how shutdown fails the
requests still waiting, how /metrics counts what is running, and how /v1/answer_now finds a running request (`live`).
"""
from __future__ import annotations

import threading
import time

from serve.engine.errors import EngineDied
from serve.live import LiveRequests
from serve.service import REQUESTS_SHOWN

WAITING, GRANTED, FAILED, LEFT = "waiting", "granted", "failed", "left"


class Turn:
    """A request's place: granted until it leaves, or failed when the server is stopping."""
    __slots__ = ("svc", "state", "error", "holds", "at")

    def __init__(self, svc, holds: bool = True):
        self.svc, self.holds, self.state, self.error, self.at = svc, holds, WAITING, None, time.time()


class Router:
    def __init__(self, services: list):
        if len(services) != 1:
            raise ValueError(f"a server process serves one model, not {len(services)}: run one process per model "
                             "(the Halocline console runs several, docs/console.md)")
        self.front = services[0]                        # the served model; also holds the server-wide settings
        self.services = [self.front]
        self.cv = threading.Condition()
        self.running = 0                                # granted requests that have not left
        self.stopping = False
        self.live = LiveRequests()                      # the running requests, for answer now

    def service_for(self, name) -> object | None:
        """The served model when `name` is one of its names (a listed name or the model file's name), else None."""
        if isinstance(name, str) and name in self.front.served_names():
            return self.front
        return None

    def shown(self):
        """The service the status routes describe."""
        return self.front

    def models(self) -> list[dict]:
        """What /v1/models lists: the served model."""
        return [self.front.model_entry()]

    def swap_status(self) -> None:
        """Kept for the status routes' "swap" field: one model never swaps."""
        return None

    def metrics(self, svc, limit: int | None = REQUESTS_SHOWN) -> dict:
        """GET /metrics. `limit`: the finished requests to list; None lists every one kept."""
        return {**svc.metrics(limit), "models": self.models(), "swap": None}

    def join(self, svc) -> Turn:
        """Take a turn: granted at once, or failed when the server is stopping."""
        turn = Turn(svc)
        with self.cv:
            if self.stopping:
                turn.state, turn.error = FAILED, EngineDied("the server is stopping")
            else:
                turn.state = GRANTED
                self.running += 1
        return turn

    def wait(self, turn: Turn, timeout: float | None) -> bool:
        """Whether `turn` is granted; raises its error when it failed."""
        with self.cv:
            self.cv.wait_for(lambda: turn.state != WAITING, timeout)
            if turn.state == FAILED:
                raise turn.error
            return turn.state == GRANTED

    def leave(self, turn: Turn) -> None:
        """The request ended."""
        with self.cv:
            if turn.state == GRANTED and turn.holds:
                self.running -= 1
            turn.state = LEFT
            self.cv.notify_all()

    def stop(self) -> None:
        """Shutdown: no new turn is granted, then the model stops."""
        with self.cv:
            self.stopping = True
            self.cv.notify_all()
        self.front.stop()
        self.stop_telemetry()

    def vram(self, reserve_mib):
        """POST /v1/vram."""
        return self.front.vram(reserve_mib)

    def start_telemetry(self) -> None:
        """One hardware sampler over the model's cards."""
        current = getattr(self.front, "telemetry", None)
        if current is None or current.stopped():
            from serve.util.telemetry import Telemetry
            cards = list(dict.fromkeys(getattr(self.front, "gpu_indices", None) or [0]))
            self.front.telemetry = Telemetry(extra=lambda: self.front.telemetry_extra(), gpu_indices=cards)

    def stop_telemetry(self) -> None:
        sampler = getattr(self.front, "telemetry", None)
        if sampler is not None:
            sampler.stop()
