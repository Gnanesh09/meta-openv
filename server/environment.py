from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from graders import grade_submission
from models import SupportOpsAction, SupportOpsObservation, SupportOpsState, TaskName
from tasks import TASKS, TaskSpec, normalize_tags, normalize_text


class SupportOpsEnvironment:
    """Customer support triage environment with deterministic task grading."""

    def __init__(self, task_name: TaskName = "easy_priority_routing") -> None:
        self._task_name: TaskName = task_name
        self._task: TaskSpec = TASKS[task_name]
        self._episode_id: str = ""
        self._done: bool = False
        self._step_count: int = 0
        self._cumulative_reward: float = 0.0
        self._submission_score: float = 0.0
        self._last_action_error: Optional[str] = None
        self._action_history: List[str] = []
        self._form: Dict[str, Any] = {}
        self.reset(task_name)

    def reset(self, task_name: Optional[TaskName] = None) -> SupportOpsObservation:
        if task_name is not None:
            self._task_name = task_name
            self._task = TASKS[self._task_name]

        self._episode_id = str(uuid.uuid4())
        self._done = False
        self._step_count = 0
        self._cumulative_reward = 0.0
        self._submission_score = 0.0
        self._last_action_error = None
        self._action_history = []

        self._form = {
            "priority": None,
            "queue": None,
            "tags": [],
            "sla_hours": None,
            "escalate": None,
            "customer_sentiment": None,
            "reply": "",
        }

        return self._build_observation()

    def step(self, action: SupportOpsAction) -> tuple[SupportOpsObservation, float, bool, Dict[str, Any]]:
        if self._done:
            observation = self._build_observation()
            return observation, 0.0, True, {"error": "episode already done"}

        self._step_count += 1
        progress_before, _ = grade_submission(self._task, self._form)

        error = self._apply_action(action)
        self._last_action_error = error

        progress_after, grader_breakdown = grade_submission(self._task, self._form)

        step_penalty = 0.01
        repeat_penalty = self._loop_penalty(action)
        invalid_penalty = 0.05 if error else 0.0

        progress_gain = max(0.0, progress_after - progress_before)
        reward = progress_gain + 0.02 - step_penalty - repeat_penalty - invalid_penalty

        done_due_to_steps = self._step_count >= self._task.max_steps
        submitted = action.action_type == "submit"

        if submitted or done_due_to_steps:
            self._done = True
            self._submission_score = progress_after
            completion_bonus = 0.3 * progress_after
            reward += completion_bonus
        else:
            self._done = False

        reward = min(max(reward, 0.0), 1.0)
        self._cumulative_reward = min(max(self._cumulative_reward + reward, 0.0), 1.0)

        obs = self._build_observation()
        info = {
            "task_name": self._task.name,
            "difficulty": self._task.difficulty,
            "grader_breakdown": grader_breakdown,
            "submission_score": self._submission_score,
            "last_action_error": self._last_action_error,
        }
        return obs, reward, self._done, info

    def state(self) -> SupportOpsState:
        return SupportOpsState(
            episode_id=self._episode_id,
            task_name=self._task.name,
            step_count=self._step_count,
            done=self._done,
            max_steps=self._task.max_steps,
            current_form=self._form,
            cumulative_reward=self._cumulative_reward,
            submission_score=self._submission_score,
        )

    def _loop_penalty(self, action: SupportOpsAction) -> float:
        action_signature = f"{action.action_type}|{action.value or ''}|{','.join(action.values)}"
        self._action_history.append(action_signature)
        if len(self._action_history) < 3:
            return 0.0
        if self._action_history[-1] == self._action_history[-2] == self._action_history[-3]:
            return 0.08
        return 0.0

    def _apply_action(self, action: SupportOpsAction) -> Optional[str]:
        val = normalize_text(action.value or "")

        if action.action_type == "set_priority":
            allowed = {"low", "medium", "high", "critical"}
            if val not in allowed:
                return f"invalid priority: {action.value}"
            self._form["priority"] = val
            return None

        if action.action_type == "set_queue":
            allowed = {"technical_support", "billing", "security_incident_response"}
            if val not in allowed:
                return f"invalid queue: {action.value}"
            self._form["queue"] = val
            return None

        if action.action_type == "set_sla_hours":
            if not val.isdigit() or int(val) <= 0:
                return f"invalid sla_hours: {action.value}"
            self._form["sla_hours"] = str(int(val))
            return None

        if action.action_type == "set_escalate":
            if val not in {"true", "false"}:
                return f"invalid escalate: {action.value}"
            self._form["escalate"] = val
            return None

        if action.action_type == "set_customer_sentiment":
            allowed = {"neutral", "frustrated", "upset", "alarmed"}
            if val not in allowed:
                return f"invalid customer_sentiment: {action.value}"
            self._form["customer_sentiment"] = val
            return None

        if action.action_type == "set_tags":
            tags = normalize_tags(action.values)
            if not tags:
                return "set_tags requires non-empty values"
            self._form["tags"] = tags
            return None

        if action.action_type == "draft_reply":
            raw = (action.value or "").strip()
            if len(raw) < 20:
                return "reply too short"
            self._form["reply"] = raw
            return None

        if action.action_type == "submit":
            return None

        return f"unsupported action_type: {action.action_type}"

    def _build_observation(self) -> SupportOpsObservation:
        missing = [key for key in self._task.required_fields if not self._field_is_filled(key)]

        return SupportOpsObservation(
            task_name=self._task.name,
            difficulty=self._task.difficulty,
            max_steps=self._task.max_steps,
            step_count=self._step_count,
            ticket_id=self._task.ticket_id,
            customer_tier=self._task.customer_tier,
            subject=self._task.subject,
            ticket_text=self._task.ticket_text,
            current_form=self._form,
            required_fields=self._task.required_fields,
            missing_fields=missing,
            last_action_error=self._last_action_error,
            hints=self._task.hints,
        )

    def _field_is_filled(self, key: str) -> bool:
        value = self._form.get(key)
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, list):
            return len(value) > 0
        return True
