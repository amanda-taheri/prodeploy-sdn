from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

from prodeploy_sdn.controllers.predictive import PredictiveController
from prodeploy_sdn.domain import DeploymentIntent, DeploymentPlan, PathSnapshot, utc_now
from prodeploy_sdn.pipeline.learning import OnlineLearningCoordinator
from prodeploy_sdn.sdn.flow_manager import OnosFlowManager
from prodeploy_sdn.telemetry.collector import OnosTelemetryCollector


@dataclass
class ActiveDeployment:
    intent: DeploymentIntent
    plan: DeploymentPlan
    starts_at: datetime


class DeploymentBusyError(RuntimeError):
    pass


class DeploymentGateService:
    def __init__(
        self,
        collector: OnosTelemetryCollector,
        controller: PredictiveController,
        flow_manager: OnosFlowManager,
        learning: OnlineLearningCoordinator,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self.collector = collector
        self.controller = controller
        self.flow_manager = flow_manager
        self.learning = learning
        self.clock = clock
        self.latest_snapshots: list[PathSnapshot] = []
        self.active: ActiveDeployment | None = None
        self.lock = threading.RLock()

    def health(self) -> dict:
        with self.lock:
            return {
                "status": "ok",
                "model_ready": self.controller.model.is_ready,
                "current_path": self.flow_manager.current_path,
                "active_deployment": self.active.intent.deployment_id if self.active else None,
                "deployment_starts_at": self.active.starts_at.isoformat() if self.active else None,
            }

    def plan(self, intent: DeploymentIntent) -> DeploymentPlan:
        with self.lock:
            if self.active is not None:
                raise DeploymentBusyError(
                    f"Deployment {self.active.intent.deployment_id} is still active"
                )
            snapshots = self.latest_snapshots or self.collector.collect()
            plan = self.controller.plan(
                snapshots=snapshots,
                intent=intent,
                current_path=self.flow_manager.current_path,
            )
            if plan.should_switch_path:
                self.flow_manager.switch_path(plan.path_id)
            starts_at = self.clock() + timedelta(seconds=plan.start_delay_seconds)
            self.active = ActiveDeployment(intent=intent, plan=plan, starts_at=starts_at)
            return plan

    def complete(self, deployment_id: str) -> bool:
        with self.lock:
            if self.active is None or self.active.intent.deployment_id != deployment_id:
                return False
            self.active = None
            return True

    def telemetry_tick(self) -> int:
        snapshots = self.collector.collect()
        with self.lock:
            self.latest_snapshots = snapshots
            self.controller.update_history(snapshots)
            if self.active and snapshots[0].timestamp >= self.active.starts_at:
                intent = self.active.intent
                path_id = self.active.plan.path_id
            else:
                intent = DeploymentIntent.idle(snapshots[0].timestamp)
                path_id = None
            return self.learning.observe(snapshots, intent, path_id)
