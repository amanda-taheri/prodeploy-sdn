from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Iterable

from prodeploy_sdn.domain import PathSnapshot


@dataclass(frozen=True)
class RouteDecision:
    path_id: str
    should_switch: bool
    reason: str
    utilization: float


class ReactiveController:
    def __init__(
        self,
        safe_utilization: float = 0.8,
        switch_margin: float = 0.08,
        cooldown_seconds: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.safe_utilization = safe_utilization
        self.switch_margin = switch_margin
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self.current_path: str | None = None
        self.last_switch_at = float("-inf")

    def choose(self, snapshots: Iterable[PathSnapshot]) -> RouteDecision:
        candidates = {snapshot.path_id: snapshot for snapshot in snapshots}
        if not candidates:
            raise ValueError("No path snapshots were provided")

        best = min(candidates.values(), key=lambda item: item.utilization)
        if self.current_path not in candidates:
            self._mark_switch(best.path_id)
            return RouteDecision(
                path_id=best.path_id,
                should_switch=True,
                reason="initial path selection",
                utilization=best.utilization,
            )

        current = candidates[self.current_path]
        difference = current.utilization - best.utilization
        if best.path_id == current.path_id:
            return RouteDecision(
                path_id=current.path_id,
                should_switch=False,
                reason="current path has the lowest utilization",
                utilization=current.utilization,
            )

        elapsed = self.clock() - self.last_switch_at
        # Cooldown and margin prevent a noisy counter from causing route flapping.
        if elapsed < self.cooldown_seconds:
            return RouteDecision(
                path_id=current.path_id,
                should_switch=False,
                reason="route cooldown is active",
                utilization=current.utilization,
            )

        overloaded = current.utilization >= self.safe_utilization
        meaningful_gain = difference >= self.switch_margin
        if overloaded or meaningful_gain:
            self._mark_switch(best.path_id)
            reason = "current path is overloaded" if overloaded else "utilization gap exceeded margin"
            return RouteDecision(
                path_id=best.path_id,
                should_switch=True,
                reason=reason,
                utilization=best.utilization,
            )

        return RouteDecision(
            path_id=current.path_id,
            should_switch=False,
            reason="utilization difference is below the switch margin",
            utilization=current.utilization,
        )

    def _mark_switch(self, path_id: str) -> None:
        self.current_path = path_id
        self.last_switch_at = self.clock()
