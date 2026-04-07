---
title: support-ops-openv
emoji: "🛠️"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Support Ops OpenEnv

A real-world OpenEnv benchmark for **customer support ticket triage and incident response**.

Agents must read a support ticket, populate a triage form, and submit a final decision. The environment evaluates:

- Priority assignment
- Queue routing
- SLA selection
- Escalation behavior
- Sentiment tagging
- Optional reply drafting (hard task)

This models a production support workflow used by SaaS support, billing, and security response teams.

## Why This Environment

Most agent benchmarks over-index on web navigation or coding. This environment targets a practical operations task where RL-style feedback is useful:

- Mistakes are costly (misrouting, delayed incidents, poor escalation)
- Partial progress is meaningful (correct fields should be rewarded before completion)
- There is a clear deterministic grader for reproducible evaluation

## OpenEnv API

Implements standard endpoints:

- `POST /reset`
- `POST /step`
- `GET /state`
- `GET /health`

Typed Pydantic models:

- `SupportOpsAction` ([models.py](/home/acer/meta-openv/v1/models.py))
- `SupportOpsObservation` ([models.py](/home/acer/meta-openv/v1/models.py))
- `SupportOpsReward` ([models.py](/home/acer/meta-openv/v1/models.py))
- `SupportOpsState` ([models.py](/home/acer/meta-openv/v1/models.py))

## Action Space

`SupportOpsAction`:

- `action_type`: one of
  - `set_priority`
  - `set_queue`
  - `set_tags`
  - `set_sla_hours`
  - `set_escalate`
  - `set_customer_sentiment`
  - `draft_reply`
  - `submit`
- `value`: optional string payload
- `values`: string list payload (used for tags)

## Observation Space

`SupportOpsObservation` includes:

- Ticket metadata (`ticket_id`, `customer_tier`, `subject`, `ticket_text`)
- Current editable form (`current_form`)
- Required fields and missing fields
- Step metadata (`step_count`, `max_steps`, `difficulty`, `task_name`)
- `last_action_error` and task hints

## Tasks and Graders

Three deterministic tasks with increasing difficulty:

1. `easy_priority_routing` (easy)
2. `medium_billing_refund` (medium)
3. `hard_security_incident` (hard)

Task specs: [tasks.py](/home/acer/meta-openv/v1/tasks.py)

Deterministic graders:

- Core grader: [graders.py](/home/acer/meta-openv/v1/graders.py)
- Task-specific wrappers: [task_graders.py](/home/acer/meta-openv/v1/task_graders.py)

Scores are always clamped to `[0.0, 1.0]`.

## Reward Shaping

Per-step reward combines:

- Positive signal for incremental grader improvement
- Small per-step cost to discourage dithering
- Repetition penalty for loop-like behavior
- Invalid-action penalty
- Completion bonus on `submit` or max-step termination

This produces dense trajectory feedback, not only sparse terminal rewards.

## Baseline Inference

Submission-required script: [inference.py](/home/acer/meta-openv/v1/inference.py)

Requirements satisfied:

- Uses **OpenAI Python client** (`from openai import OpenAI`)
- Reads required env vars:
  - `API_BASE_URL`
  - `MODEL_NAME`
  - `HF_TOKEN`
  - `LOCAL_IMAGE_NAME` (for `from_docker_image` flow)
- Emits strict structured logs:
  - `[START] ...`
  - `[STEP] ...`
  - `[END] ...`

### Reference grader sanity (deterministic oracle actions)

When the correct form actions are applied, submission scores are:

- easy: `1.000`
- medium: `1.000`
- hard: `1.000`

## Local Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

Run server:

```bash
.venv/bin/python -m uvicorn server.app:app --host 0.0.0.0 --port 8000
```

Quick endpoint checks:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/reset -H "Content-Type: application/json" -d '{"task_name":"easy_priority_routing"}'
```

## Inference Usage

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export HF_TOKEN="<your-token>"

# If using local running server
export ENV_BASE_URL="http://127.0.0.1:8000"

# OR if using docker image mode
export LOCAL_IMAGE_NAME="support-ops-openenv:latest"

.venv/bin/python inference.py
```

## Docker

Build:

```bash
docker build -t support-ops-openenv:latest .
```

Run:

```bash
docker run --rm -p 7860:7860 support-ops-openenv:latest
```

## Hugging Face Spaces Deployment

1. Create a Docker Space.
2. Push this repository.
3. Add Space variables as needed (`WORKERS`, etc.).
4. Ensure Space responds on `/reset`.
5. Tag with `openenv` in Space metadata.

## Validation Checklist

Before submission:

```bash
openenv validate
bash validate-submission.sh https://<your-space>.hf.space .
```

Use the provided hackathon validation script to confirm:

- HF Space `/reset` returns 200
- Docker build succeeds
- `openenv validate` succeeds
