"""Task-worker identity: a tasked tool runs as the caller that submitted it.

A SEP-2663 task runs on the Docket worker, outside the HTTP request that
submitted it, so the request contextvar hull's middleware binds is not set
there. These tests serve the real app from ``build_http_app`` on a loopback
port (uvicorn, lifespan included, the in-process ``memory://`` Docket backend)
and drive tasks with ``fastmcp_tasks.call_tool_task``, the way a remote client
does.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastmcp import Client, FastMCP
from fastmcp_tasks import TasksExtension, ToolTask, call_tool_task
from fastmcp_tasks.context import get_task_context, get_task_scope
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette
from starlette.testclient import TestClient

from hull_core.auth.context import AuthContext, current_user
from hull_core.auth.tokens import hash_token
from hull_core.config.settings import HullSettings, ServerSettings
from hull_core.server import build_http_app
from hull_core.server.app import load_users_for
from hull_core.server.mcp_extensions import build_task_config

ALICE_TOKEN = "alice-token"
BOB_TOKEN = "bob-token"
SHARED_TOKEN = "shared-token"

USERS_TOML = f"""\
[users.alice]
token_hash = "{hash_token(ALICE_TOKEN)}"
enabled = true
namespace = "alice-ns"
allowed_roots = ["/data/alice"]

[users.alice.limits]
rpm = 600

[users.bob]
token_hash = "{hash_token(BOB_TOKEN)}"
enabled = true
namespace = "bob-ns"
"""


def _mcp() -> FastMCP:
    mcp = FastMCP("task-identity")
    mcp.add_extension(TasksExtension())

    @mcp.tool(task=build_task_config("optional"))
    async def whoami() -> dict[str, Any]:
        user = current_user()
        return {
            "uid": user.uid,
            "namespace": user.namespace,
            "mode": user.mode,
            "allowed_roots": list(user.allowed_roots),
            "rpm": user.rpm,
            "disabled": user.disabled,
            "attributes": user.attributes,
            "in_task": get_task_context() is not None,
            "task_scope": get_task_scope(),
        }

    return mcp


def _multi_settings(tmp_path: Path) -> HullSettings:
    users = tmp_path / "users.toml"
    users.write_text(USERS_TOML, encoding="utf-8")
    return HullSettings(config_dir=tmp_path, server=ServerSettings(auth="multi", users_file=users))


def _token_settings(tmp_path: Path) -> HullSettings:
    return HullSettings(config_dir=tmp_path, server=ServerSettings(auth="token", token_hash=hash_token(SHARED_TOKEN)))


def _no_auth_settings(tmp_path: Path) -> HullSettings:
    return HullSettings(config_dir=tmp_path, server=ServerSettings(auth="no-auth"))


def _app(settings: HullSettings) -> Starlette:
    return build_http_app(_mcp(), settings, users=load_users_for(settings))


@contextmanager
def _serve(app: Starlette) -> Generator[str, None, None]:
    """Serve ``app`` with uvicorn on a free loopback port; yield the MCP URL."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            raise RuntimeError("uvicorn did not start")
        time.sleep(0.02)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


async def _whoami_task(url: str, token: str | None) -> dict[str, Any]:
    async with Client(url, auth=token) as client:
        task = await call_tool_task(client, "whoami")
        result = await task.result()
    return result.data


def _expected(ctx: AuthContext, task_scope: str | None) -> dict[str, Any]:
    return {
        "uid": ctx.uid,
        "namespace": ctx.namespace,
        "mode": ctx.mode,
        "allowed_roots": list(ctx.allowed_roots),
        "rpm": ctx.rpm,
        "disabled": ctx.disabled,
        "attributes": ctx.attributes,
        "in_task": True,
        "task_scope": task_scope,
    }


ALICE = AuthContext(uid="alice", namespace="alice-ns", mode="multi", allowed_roots=("/data/alice",), rpm=600)
BOB = AuthContext(uid="bob", namespace="bob-ns", mode="multi")


# --- (a) the worker sees the submitting caller ---------------------------------------


async def test_task_runs_as_the_submitting_user_in_multi_mode(tmp_path: Path) -> None:
    with _serve(_app(_multi_settings(tmp_path))) as url:
        alice, bob = await asyncio.gather(_whoami_task(url, ALICE_TOKEN), _whoami_task(url, BOB_TOKEN))

    assert alice == _expected(ALICE, "hull|alice")
    assert bob == _expected(BOB, "hull|bob")


async def test_task_runs_as_the_shared_identity_in_token_mode(tmp_path: Path) -> None:
    with _serve(_app(_token_settings(tmp_path))) as url:
        shared = await _whoami_task(url, SHARED_TOKEN)

    assert shared == _expected(AuthContext(uid="shared", namespace="default", mode="token"), "hull|shared")


# --- (b) one user cannot reach another user's task -----------------------------------


async def test_user_cannot_get_or_cancel_another_users_task(tmp_path: Path) -> None:
    with _serve(_app(_multi_settings(tmp_path))) as url:
        async with Client(url, auth=ALICE_TOKEN) as alice, Client(url, auth=BOB_TOKEN) as bob:
            alice_task = await call_tool_task(alice, "whoami")
            as_bob = ToolTask(bob, "whoami", alice_task.create_result)

            with pytest.raises(MCPError, match="not found"):
                await as_bob.status()
            with pytest.raises(MCPError, match="not found"):
                await as_bob.cancel()

            result = await alice_task.result()

    assert result.data == _expected(ALICE, "hull|alice")


# --- (c) fail closed while an authenticated listener is serving ----------------------


@pytest.mark.parametrize("settings_for", [_token_settings, _multi_settings])
def test_unbound_identity_raises_while_serving_authenticated(
    tmp_path: Path, settings_for: Callable[[Path], HullSettings]
) -> None:
    from hull_core.auth.context import IdentityNotBoundError

    with TestClient(_app(settings_for(tmp_path))):
        with pytest.raises(IdentityNotBoundError):
            current_user()

    assert current_user() == AuthContext.local()


# --- (d) no-auth, in-process and stdio-style callers keep the local identity ----------


async def test_no_auth_task_keeps_the_local_identity(tmp_path: Path) -> None:
    with _serve(_app(_no_auth_settings(tmp_path))) as url:
        local = await _whoami_task(url, None)

    assert local == _expected(AuthContext.local(), None)


def test_no_auth_listener_does_not_require_an_identity(tmp_path: Path) -> None:
    with TestClient(_app(_no_auth_settings(tmp_path))):
        assert current_user() == AuthContext.local()


async def test_in_process_task_keeps_the_local_identity() -> None:
    # In-memory transport: no HTTP listener and no auth middleware, the same
    # path a stdio server or an in-process CLI call takes.
    async with Client(_mcp()) as client:
        task = await call_tool_task(client, "whoami")
        tasked = (await task.result()).data

    assert tasked == _expected(AuthContext.local(), None)
