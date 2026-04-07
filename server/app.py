from __future__ import annotations

import os
from typing import Optional

from fastapi import Body, FastAPI
from pydantic import BaseModel

from models import StepResult, SupportOpsAction, SupportOpsState, TaskName
from server.environment import SupportOpsEnvironment


class ResetRequest(BaseModel):
    task_name: Optional[TaskName] = None


DEFAULT_TASK: TaskName = os.getenv("SUPPORT_OPS_TASK", "easy_priority_routing")  # type: ignore[assignment]
ENV = SupportOpsEnvironment(task_name=DEFAULT_TASK)

app = FastAPI(title="Support Ops OpenEnv", version="1.0.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


@app.post("/reset", response_model=StepResult)
def reset(payload: Optional[ResetRequest] = Body(default=None)) -> StepResult:
    task_name = payload.task_name if payload else None
    observation = ENV.reset(task_name=task_name)
    return StepResult(observation=observation, reward=0.0, done=False, info={"task_name": observation.task_name})


@app.post("/step", response_model=StepResult)
def step(action: SupportOpsAction) -> StepResult:
    observation, reward, done, info = ENV.step(action)
    return StepResult(observation=observation, reward=reward, done=done, info=info)


@app.get("/state", response_model=SupportOpsState)
def state() -> SupportOpsState:
    return ENV.state()
