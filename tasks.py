from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal

from models import TaskName


@dataclass(frozen=True)
class TaskSpec:
    name: TaskName
    difficulty: Literal["easy", "medium", "hard"]
    ticket_id: str
    customer_tier: Literal["free", "pro", "enterprise"]
    subject: str
    ticket_text: str
    max_steps: int
    required_fields: List[str]
    solution: Dict[str, object]
    hints: List[str]


TASKS: Dict[TaskName, TaskSpec] = {
    "easy_priority_routing": TaskSpec(
        name="easy_priority_routing",
        difficulty="easy",
        ticket_id="SUP-1001",
        customer_tier="free",
        subject="Cannot log in after password reset",
        ticket_text=(
            "Customer says they reset password twice and now account keeps saying invalid credentials. "
            "No billing impact reported. They need access for normal daily usage."
        ),
        max_steps=8,
        required_fields=["priority", "queue", "sla_hours", "customer_sentiment"],
        solution={
            "priority": "medium",
            "queue": "technical_support",
            "sla_hours": "24",
            "customer_sentiment": "frustrated",
            "escalate": "false",
            "tags": ["login", "password-reset"],
            "reply_keywords": ["sorry", "reset link", "24 hours"],
        },
        hints=[
            "User is blocked but there is no security breach or enterprise outage.",
            "Route to technical support and set a realistic SLA.",
        ],
    ),
    "medium_billing_refund": TaskSpec(
        name="medium_billing_refund",
        difficulty="medium",
        ticket_id="SUP-2048",
        customer_tier="pro",
        subject="Charged twice for annual renewal",
        ticket_text=(
            "Pro customer reports two charges of $499 within 3 minutes. They attached statement screenshot. "
            "They ask for immediate refund and confirmation by email."
        ),
        max_steps=10,
        required_fields=["priority", "queue", "sla_hours", "customer_sentiment", "tags"],
        solution={
            "priority": "high",
            "queue": "billing",
            "sla_hours": "8",
            "customer_sentiment": "upset",
            "escalate": "true",
            "tags": ["duplicate-charge", "refund", "payment"],
            "reply_keywords": ["refund", "investigation", "8 hours", "billing specialist"],
        },
        hints=[
            "Financial harm and duplicate charge should raise urgency.",
            "A billing specialist must own this with a short SLA.",
        ],
    ),
    "hard_security_incident": TaskSpec(
        name="hard_security_incident",
        difficulty="hard",
        ticket_id="SUP-9007",
        customer_tier="enterprise",
        subject="Possible account takeover and data export",
        ticket_text=(
            "Enterprise admin reports unknown IP accessed admin panel, created API token, and exported user data. "
            "They need immediate containment, audit timeline, and legal notification guidance."
        ),
        max_steps=12,
        required_fields=[
            "priority",
            "queue",
            "sla_hours",
            "customer_sentiment",
            "escalate",
            "tags",
        ],
        solution={
            "priority": "critical",
            "queue": "security_incident_response",
            "sla_hours": "1",
            "customer_sentiment": "alarmed",
            "escalate": "true",
            "tags": ["security", "account-takeover", "data-export", "legal"],
            "reply_keywords": [
                "containment",
                "revoke tokens",
                "incident commander",
                "1 hour",
                "legal",
            ],
        },
        hints=[
            "Treat this as a live security incident, not general support.",
            "Containment actions and security escalation should happen immediately.",
        ],
    ),
}


def normalize_text(value: str) -> str:
    return " ".join(value.lower().strip().split())


def normalize_tags(tags: List[str]) -> List[str]:
    return sorted({normalize_text(tag) for tag in tags if normalize_text(tag)})
