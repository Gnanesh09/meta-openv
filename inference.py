from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI

from client import SupportOpsEnv
from models import SupportOpsAction


API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("OPENAI_API_KEY")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")
BENCHMARK = os.getenv("BENCHMARK", "support_ops_env")
MAX_STEPS_CAP = int(os.getenv("MAX_STEPS", "14"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "220"))

TASKS = [
    "easy_priority_routing",
    "medium_billing_refund",
    "hard_security_incident",
]

SYSTEM_PROMPT = """
You are operating a support ticket triage system.
Return ONLY strict JSON with keys: action_type, value, values.
Allowed action_type values:
set_priority, set_queue, set_tags, set_sla_hours, set_escalate, set_customer_sentiment, draft_reply, submit.
Rules:
- Use lowercase canonical values expected by the system.
- For set_tags, place tags in values list.
- For all other actions, use value string and leave values empty.
- Call submit when the required fields are complete.
- Never include markdown.
""".strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    compact_action = " ".join(action.splitlines()).strip()
    print(
        f"[STEP] step={step} action={compact_action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def build_user_prompt(obs: Dict[str, Any], history: List[str]) -> str:
    history_text = "\n".join(history[-5:]) if history else "None"
    return (
        f"Task: {obs['task_name']} ({obs['difficulty']})\n"
        f"Ticket: {obs['ticket_id']} | Tier: {obs['customer_tier']}\n"
        f"Subject: {obs['subject']}\n"
        f"Text: {obs['ticket_text']}\n"
        f"Required fields: {obs['required_fields']}\n"
        f"Missing fields: {obs['missing_fields']}\n"
        f"Current form: {obs['current_form']}\n"
        f"Hints: {obs['hints']}\n"
        f"Last action error: {obs.get('last_action_error')}\n"
        f"History:\n{history_text}\n"
        "Respond with one valid JSON action now."
    )


def get_model_action(client: OpenAI, obs: Dict[str, Any], history: List[str]) -> Dict[str, Any]:
    prompt = build_user_prompt(obs, history)
    fallback = {"action_type": "submit", "value": "", "values": []}

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        content = (completion.choices[0].message.content or "").strip()
        candidate = json.loads(content)

        action_type = str(candidate.get("action_type", "submit"))
        value = str(candidate.get("value", ""))
        values = candidate.get("values", [])
        if not isinstance(values, list):
            values = []

        return {"action_type": action_type, "value": value, "values": [str(v) for v in values]}
    except Exception:
        return fallback


async def run_task(client: OpenAI, env: SupportOpsEnv, task_name: str) -> float:
    rewards: List[float] = []
    history: List[str] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)
    try:
        result = await env.reset(task_name=task_name)

        max_steps = min(MAX_STEPS_CAP, result.observation.max_steps)

        for step in range(1, max_steps + 1):
            if result.done:
                break

            obs = result.observation.model_dump()
            action_payload = get_model_action(client, obs, history)
            action = SupportOpsAction(**action_payload)
            result = await env.step(action)

            reward = float(result.reward or 0.0)
            done = bool(result.done)
            error = result.info.get("last_action_error") if isinstance(result.info, dict) else None

            rewards.append(reward)
            steps_taken = step
            history.append(f"step={step} action={action.model_dump()} reward={reward:.2f} done={done}")

            log_step(
                step=step,
                action=json.dumps(action.model_dump(), separators=(",", ":")),
                reward=reward,
                done=done,
                error=error,
            )

            if done:
                break

        info = result.info if isinstance(result.info, dict) else {}
        score = float(info.get("submission_score", 0.0))
        score = min(max(score, 0.0), 1.0)
        success = score >= 0.75
        return score
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


async def main() -> None:
    if not API_KEY:
        raise RuntimeError("Missing HF_TOKEN or OPENAI_API_KEY")

    openai_client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    env: Optional[SupportOpsEnv] = None
    if LOCAL_IMAGE_NAME:
        env = await SupportOpsEnv.from_docker_image(LOCAL_IMAGE_NAME)
    else:
        base_url = os.getenv("ENV_BASE_URL", "http://127.0.0.1:8000")
        env = SupportOpsEnv(base_url=base_url)

    try:
        for task in TASKS:
            await run_task(openai_client, env, task)
    finally:
        await env.close()


if __name__ == "__main__":
    asyncio.run(main())
