from __future__ import annotations

import asyncio
import socket
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx

from models import StepResult, SupportOpsAction, SupportOpsState, TaskName


@dataclass
class _ContainerHandle:
    container_id: str
    port: int


class SupportOpsEnv:
    """Async client for the Support Ops OpenEnv environment."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", container: Optional[_ContainerHandle] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._container = container
        self._client = httpx.AsyncClient(timeout=30.0)

    async def __aenter__(self) -> "SupportOpsEnv":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        await self.close()

    @classmethod
    async def from_docker_image(cls, image_name: Optional[str]) -> "SupportOpsEnv":
        if not image_name:
            raise ValueError("image_name is required for from_docker_image()")

        port = _find_free_port()
        cmd = ["docker", "run", "-d", "-p", f"{port}:8000", image_name]
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        out, err = await process.communicate()
        if process.returncode != 0:
            raise RuntimeError(f"docker run failed: {err.decode().strip()}")

        container_id = out.decode().strip()
        env = cls(base_url=f"http://127.0.0.1:{port}", container=_ContainerHandle(container_id=container_id, port=port))

        for _ in range(40):
            try:
                response = await env._client.get(f"{env.base_url}/health")
                if response.status_code == 200:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.25)
        else:
            await env.close()
            raise RuntimeError("timed out waiting for dockerized environment health endpoint")

        return env

    async def reset(self, task_name: Optional[TaskName] = None) -> StepResult:
        payload: Dict[str, Any] = {"task_name": task_name} if task_name else {}
        response = await self._client.post(f"{self.base_url}/reset", json=payload)
        response.raise_for_status()
        return StepResult.model_validate(response.json())

    async def step(self, action: SupportOpsAction) -> StepResult:
        response = await self._client.post(f"{self.base_url}/step", json=action.model_dump())
        response.raise_for_status()
        return StepResult.model_validate(response.json())

    async def state(self) -> SupportOpsState:
        response = await self._client.get(f"{self.base_url}/state")
        response.raise_for_status()
        return SupportOpsState.model_validate(response.json())

    async def close(self) -> None:
        try:
            await self._client.aclose()
        finally:
            if self._container:
                subprocess.run(
                    ["docker", "rm", "-f", self._container.container_id],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self._container = None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        _, port = s.getsockname()
        return int(port)



# 