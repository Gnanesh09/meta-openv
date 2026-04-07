from __future__ import annotations

from typing import Any, Dict

from graders import grade_submission
from tasks import TASKS


def grade_easy_priority_routing(form: Dict[str, Any]) -> float:
    score, _ = grade_submission(TASKS["easy_priority_routing"], form)
    return score


def grade_medium_billing_refund(form: Dict[str, Any]) -> float:
    score, _ = grade_submission(TASKS["medium_billing_refund"], form)
    return score


def grade_hard_security_incident(form: Dict[str, Any]) -> float:
    score, _ = grade_submission(TASKS["hard_security_incident"], form)
    return score
