from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


TaskName = Literal[
    "easy_priority_routing",
    "medium_billing_refund",
    "hard_security_incident",
]


class SupportOpsAction(BaseModel):
    """Typed action model for the support triage environment."""

    action_type: Literal[
        "set_priority",
        "set_queue",
        "set_tags",
        "set_sla_hours",
        "set_escalate",
        "set_customer_sentiment",
        "draft_reply",
        "submit",
    ] = Field(description="Action verb for the current step.")
    value: Optional[str] = Field(default=None, description="Single value payload.")
    values: List[str] = Field(default_factory=list, description="List payload for tags.")


class SupportOpsObservation(BaseModel):
    """Typed observation model returned after reset/step."""

    task_name: TaskName
    difficulty: Literal["easy", "medium", "hard"]
    max_steps: int
    step_count: int
    ticket_id: str
    customer_tier: Literal["free", "pro", "enterprise"]
    subject: str
    ticket_text: str
    current_form: Dict[str, Any]
    required_fields: List[str]
    missing_fields: List[str]
    last_action_error: Optional[str] = None
    hints: List[str] = Field(default_factory=list)


class SupportOpsReward(BaseModel):
    """Typed reward with decomposed reward terms for debugging and training."""

    total: float = Field(ge=0.0, le=1.0)
    progress: float = Field(ge=0.0, le=1.0)
    penalty: float = Field(ge=0.0, le=1.0)
    completion: float = Field(ge=0.0, le=1.0)


class SupportOpsState(BaseModel):
    """Typed state model for /state endpoint."""

    episode_id: str
    task_name: TaskName
    step_count: int
    done: bool
    max_steps: int
    current_form: Dict[str, Any]
    cumulative_reward: float
    submission_score: float


class StepResult(BaseModel):
    observation: SupportOpsObservation
    reward: float = Field(ge=0.0, le=1.0)
    done: bool
    info: Dict[str, Any] = Field(default_factory=dict)
