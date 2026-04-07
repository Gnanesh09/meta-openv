from __future__ import annotations

from typing import Any, Dict, List, Tuple

from tasks import TaskSpec, normalize_tags, normalize_text


def _string_match(value: Any, expected: str) -> float:
    if value is None:
        return 0.0
    return 1.0 if normalize_text(str(value)) == normalize_text(expected) else 0.0


def _bool_match(value: Any, expected: str) -> float:
    if value is None:
        return 0.0
    parsed = normalize_text(str(value))
    exp = normalize_text(expected)
    return 1.0 if parsed == exp else 0.0


def _tags_match(value: Any, expected_tags: List[str]) -> float:
    if not isinstance(value, list):
        return 0.0
    pred = set(normalize_tags([str(v) for v in value]))
    exp = set(normalize_tags(expected_tags))
    if not exp:
        return 1.0
    return len(pred & exp) / len(exp)


def _reply_keyword_score(reply: str, keywords: List[str]) -> float:
    if not keywords:
        return 1.0
    text = normalize_text(reply)
    matched = sum(1 for kw in keywords if normalize_text(kw) in text)
    return matched / len(keywords)


def grade_submission(task: TaskSpec, form: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
    """Deterministic grader that returns score in [0, 1] and metric breakdown."""

    solution = task.solution
    reply_text = str(form.get("reply", ""))

    component_scores: Dict[str, float] = {
        "priority": _string_match(form.get("priority"), str(solution["priority"])),
        "queue": _string_match(form.get("queue"), str(solution["queue"])),
        "sla_hours": _string_match(form.get("sla_hours"), str(solution["sla_hours"])),
        "customer_sentiment": _string_match(
            form.get("customer_sentiment"), str(solution["customer_sentiment"])
        ),
        "escalate": _bool_match(form.get("escalate"), str(solution["escalate"])),
        "tags": _tags_match(form.get("tags"), [str(t) for t in solution.get("tags", [])]),
        "reply": _reply_keyword_score(reply_text, [str(k) for k in solution.get("reply_keywords", [])]),
    }

    if task.difficulty == "easy":
        weights = {
            "priority": 0.35,
            "queue": 0.30,
            "sla_hours": 0.20,
            "customer_sentiment": 0.15,
        }
    elif task.difficulty == "medium":
        weights = {
            "priority": 0.20,
            "queue": 0.20,
            "sla_hours": 0.15,
            "customer_sentiment": 0.10,
            "tags": 0.20,
            "escalate": 0.15,
        }
    else:
        weights = {
            "priority": 0.20,
            "queue": 0.20,
            "sla_hours": 0.10,
            "customer_sentiment": 0.10,
            "tags": 0.15,
            "escalate": 0.10,
            "reply": 0.15,
        }

    score = 0.0
    for key, weight in weights.items():
        score += component_scores.get(key, 0.0) * weight

    score = min(max(score, 0.0), 1.0)
    return score, component_scores
