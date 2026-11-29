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
import contextvars
import threading
import time
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastmcp import Client, FastMCP
from fastmcp.client.transports import StreamableHttpTransport
from fastmcp.exceptions import ToolError
from fastmcp_tasks import TasksExtension, ToolTask, call_tool_task
from fastmcp_tasks.context import get_task_context, get_task_scope
from mcp.shared.exceptions import MCPError
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.testclient import TestClient

from hull_core.auth.asgi import HullAuthMiddleware
from hull_core.auth.context import AuthContext, IdentityNotBoundError, current_user
from hull_core.auth.middleware import Authenticator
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


def _lookup() -> str:
    """The caller's uid, or ``refused`` where the lookup fails closed."""
    try:
        return current_user().uid
    except IdentityNotBoundError:
        return "refused"


def _mcp(lifespan: Callable[[FastMCP], Any] | None = None) -> FastMCP:
    mcp = FastMCP("task-identity", lifespan=lifespan)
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

    @mcp.tool
    async def caller() -> str:
        """A plain tool: it never runs as a task."""
        return current_user().uid

    @mcp.tool
    async def detached_caller() -> str:
        """Look the caller up on a plain thread that starts with an empty context."""
        seen: list[str] = []
        thread = threading.Thread(target=lambda: seen.append(contextvars.Context().run(_lookup)))
        thread.start()
        thread.join(timeout=30)
        return seen[0]

    @mcp.tool(task=build_task_config("optional"))
    async def stored_snapshot() -> dict[str, Any]:
        """Read this task's snapshot as the backend stores it, not as restored."""
        from fastmcp_tasks.context import TaskContextSnapshot, _snapshot_redis_key, snapshot_codec
        from fastmcp_tasks.dependencies import _current_docket

        task = get_task_context()
        assert task is not None
        docket = _current_docket.get()
        assert docket is not None
        async with docket.redis() as redis:
            raw = await redis.get(_snapshot_redis_key(docket, task.task_scope, task.task_id))
        assert raw is not None
        stored = snapshot_codec().decode(raw)
        stored = stored.decode() if isinstance(stored, bytes) else stored
        snapshot = TaskContextSnapshot.from_json(stored)
        return {"uid": current_user().uid, "stored": stored, "headers": snapshot.http_headers or {}}

    return mcp


def _multi_settings(tmp_path: Path) -> HullSettings:
    users = tmp_path / "users.toml"
    users.write_text(USERS_TOML, encoding="utf-8")
    return HullSettings(config_dir=tmp_path, server=ServerSettings(auth="multi", users_file=users))


def _token_settings(tmp_path: Path) -> HullSettings:
    return HullSettings(config_dir=tmp_path, server=ServerSettings(auth="token", token_hash=hash_token(SHARED_TOKEN)))


def _no_auth_settings(tmp_path: Path) -> HullSettings:
    return HullSettings(config_dir=tmp_path, server=ServerSettings(auth="no-auth"))


def _app(settings: HullSettings, mcp: FastMCP | None = None) -> Starlette:
    """The middleware runs inside the app: ``http_app(middleware=[...])``."""
    return build_http_app(mcp or _mcp(), settings, users=load_users_for(settings))


def _mounted_app(settings: HullSettings, mcp: FastMCP | None = None) -> Starlette:
    """The middleware wraps the app, which an outer app mounts.

    A Mount does not pass the lifespan on to the mounted app, so the outer app
    runs the inner app's lifespan itself and the lifespan never reaches the
    middleware.
    """
    inner = (mcp or _mcp()).http_app(path="/mcp", transport="streamable-http")
    app = HullAuthMiddleware(inner, Authenticator(settings, users=load_users_for(settings)))
    return Starlette(lifespan=inner.router.lifespan_context, routes=[Mount("/", app=app)])


COMPOSITIONS = pytest.mark.parametrize("build", [_app, _mounted_app], ids=["middleware", "mount"])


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


@COMPOSITIONS
async def test_task_runs_as_the_submitting_user_in_multi_mode(
    tmp_path: Path, build: Callable[[HullSettings], Starlette]
) -> None:
    with _serve(build(_multi_settings(tmp_path))) as url:
        alice, bob = await asyncio.gather(_whoami_task(url, ALICE_TOKEN), _whoami_task(url, BOB_TOKEN))

    assert alice == _expected(ALICE, "hull|alice")
    assert bob == _expected(BOB, "hull|bob")


async def test_task_runs_as_the_shared_identity_in_token_mode(tmp_path: Path) -> None:
    with _serve(_app(_token_settings(tmp_path))) as url:
        shared = await _whoami_task(url, SHARED_TOKEN)

    assert shared == _expected(AuthContext(uid="shared", namespace="default", mode="token"), "hull|shared")


@COMPOSITIONS
async def test_task_snapshot_never_stores_the_bearer(
    tmp_path: Path, build: Callable[[HullSettings], Starlette]
) -> None:
    credentials = {"Cookie": "session=cookie-secret", "Proxy-Authorization": "Basic proxy-secret"}
    with _serve(build(_multi_settings(tmp_path))) as url:
        transport = StreamableHttpTransport(url, headers={**credentials, "X-Trace": "trace-1"}, auth=ALICE_TOKEN)
        async with Client(transport) as client:
            task = await call_tool_task(client, "stored_snapshot")
            snapshot = (await task.result()).data
            # The same session keeps authenticating its plain requests.
            plain = (await client.call_tool("caller")).data

    assert snapshot["uid"] == "alice"
    assert {"authorization", "cookie", "proxy-authorization"}.isdisjoint(snapshot["headers"])
    for secret in (ALICE_TOKEN, "cookie-secret", "proxy-secret"):
        assert secret not in snapshot["stored"]
    # A header that carries no credential is still kept for the task.
    assert snapshot["headers"]["x-trace"] == "trace-1"
    assert "hull-identity:alice" in snapshot["stored"]
    assert plain == "alice"


async def test_task_fails_closed_once_its_identity_token_has_expired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hull_core.auth import context

    # Mint every identity token already expired, which is what a task that
    # waited longer than the token lifetime finds when its worker starts it.
    monkeypatch.setattr(context, "_IDENTITY_TOKEN_LIFETIME_SECONDS", -1)
    with _serve(_app(_multi_settings(tmp_path))) as url:
        async with Client(url, auth=ALICE_TOKEN) as client:
            task = await call_tool_task(client, "whoami")
            with pytest.raises(ToolError, match="caller identity was not restored"):
                await task.result()
            # A plain request is checked against the bearer it carries, not this token.
            plain = (await client.call_tool("caller")).data

    assert plain == "alice"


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


# --- (c) fail closed in an authenticated listener ------------------------------------


@COMPOSITIONS
@pytest.mark.parametrize("settings_for", [_token_settings, _multi_settings])
def test_unbound_identity_raises_while_serving_authenticated(
    tmp_path: Path, settings_for: Callable[[Path], HullSettings], build: Callable[[HullSettings], Starlette]
) -> None:
    with TestClient(build(settings_for(tmp_path))):
        with pytest.raises(IdentityNotBoundError):
            current_user()

    assert current_user() == AuthContext.local()


@COMPOSITIONS
@pytest.mark.parametrize(
    ("settings_for", "expected"), [(_token_settings, "refused"), (_no_auth_settings, "local")], ids=["token", "no-auth"]
)
def test_lifespan_code_runs_in_its_listeners_mode(
    tmp_path: Path, settings_for: Callable[[Path], HullSettings], expected: str, build: Callable[..., Starlette]
) -> None:
    seen: list[str] = []

    @asynccontextmanager
    async def lifespan(server: FastMCP) -> AsyncGenerator[dict[str, Any], None]:
        seen.append(_lookup())
        yield {}

    with TestClient(build(settings_for(tmp_path), _mcp(lifespan=lifespan))):
        pass

    assert seen == [expected]


@COMPOSITIONS
@pytest.mark.parametrize(
    ("settings_for", "token", "expected"),
    [(_token_settings, SHARED_TOKEN, "refused"), (_no_auth_settings, None, "local")],
    ids=["token", "no-auth"],
)
async def test_thread_a_tool_starts_runs_in_its_listeners_mode(
    tmp_path: Path,
    settings_for: Callable[[Path], HullSettings],
    token: str | None,
    expected: str,
    build: Callable[[HullSettings], Starlette],
) -> None:
    with _serve(build(settings_for(tmp_path))) as url:
        async with Client(url, auth=token) as client:
            seen = (await client.call_tool("detached_caller")).data

    assert seen == expected


@COMPOSITIONS
async def test_listeners_sharing_a_process_keep_their_own_mode(
    tmp_path: Path, build: Callable[[HullSettings], Starlette]
) -> None:
    (tmp_path / "open").mkdir()
    (tmp_path / "authenticated").mkdir()
    with _serve(build(_no_auth_settings(tmp_path / "open"))) as open_url:
        with _serve(build(_token_settings(tmp_path / "authenticated"))) as authenticated_url:
            local, shared = await asyncio.gather(
                _whoami_task(open_url, None), _whoami_task(authenticated_url, SHARED_TOKEN)
            )
            async with Client(open_url) as client:
                plain = (await client.call_tool("caller")).data
        after = await _whoami_task(open_url, None)

    assert local == _expected(AuthContext.local(), None)
    assert plain == "local"
    assert shared == _expected(AuthContext(uid="shared", namespace="default", mode="token"), "hull|shared")
    assert after == local


def test_context_no_listener_set_up_fails_closed_until_the_last_authenticated_listener_stops(
    tmp_path: Path,
) -> None:
    # A plain thread, an executor job or an in-process client starts in a
    # context no listener set up, which cannot be told apart from an
    # authenticated listener's. While any authenticated listener in the
    # process serves, such a caller binds its identity itself.
    from hull_core.auth.context import reset_current_user, set_current_user

    async def in_process_whoami() -> dict[str, Any]:
        async with Client(_mcp()) as client:
            return (await client.call_tool("whoami")).data

    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    with TestClient(_app(_token_settings(tmp_path / "first"))):
        with TestClient(_app(_multi_settings(tmp_path / "second"))):
            pass

        seen: list[str] = []
        thread = threading.Thread(target=lambda: seen.append(contextvars.Context().run(_lookup)))
        thread.start()
        thread.join(timeout=30)
        assert seen == ["refused"]

        with pytest.raises(ToolError, match="no caller identity is bound"):
            asyncio.run(in_process_whoami())

        token = set_current_user(AuthContext.local())
        try:
            bound = asyncio.run(in_process_whoami())
        finally:
            reset_current_user(token)
        assert (bound["uid"], bound["namespace"]) == ("local", "default")

    assert asyncio.run(in_process_whoami())["uid"] == "local"


# --- (d) no-auth, in-process and stdio-style callers keep the local identity ----------


async def test_no_auth_task_keeps_the_local_identity(tmp_path: Path) -> None:
    with _serve(_app(_no_auth_settings(tmp_path))) as url:
        local = await _whoami_task(url, None)

    assert local == _expected(AuthContext.local(), None)


@COMPOSITIONS
def test_no_auth_listener_does_not_require_an_identity(
    tmp_path: Path, build: Callable[[HullSettings], Starlette]
) -> None:
    with TestClient(build(_no_auth_settings(tmp_path))):
        assert current_user() == AuthContext.local()


async def test_in_process_task_keeps_the_local_identity() -> None:
    # In-memory transport: no HTTP listener and no auth middleware, the same
    # path a stdio server or an in-process CLI call takes.
    async with Client(_mcp()) as client:
        task = await call_tool_task(client, "whoami")
        tasked = (await task.result()).data

    assert tasked == _expected(AuthContext.local(), None)
