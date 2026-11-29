"""Identity outside the request: the access-token carrier, task scope check, fail-closed hold.

A task worker has no request, so hull's request contextvar is unset there.
The worker restores the submitting caller's access token into the MCP SDK's
auth context (``auth_context_var``); these tests set that var exactly the way
the restore step does and check what :func:`current_user` resolves.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextvars import Context, copy_context
from pathlib import Path
from typing import TypeVar

import fastmcp_tasks.context as task_context
import pytest
from fastmcp.server.auth import AccessToken
from mcp.server.auth.middleware.auth_context import auth_context_var
from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from hull_core.auth import IdentityNotBoundError, require_bound_identity
from hull_core.auth.asgi import HullAuthMiddleware
from hull_core.auth.context import (
    AuthContext,
    current_user,
    identity_access_token,
    reset_current_user,
    set_current_user,
)
from hull_core.auth.middleware import Authenticator
from hull_core.auth.tokens import hash_token
from hull_core.config.settings import HullSettings, ServerSettings

T = TypeVar("T")

ALICE = AuthContext(
    uid="alice",
    namespace="alice-ns",
    mode="multi",
    allowed_roots=("/data/alice",),
    rpm=60,
    attributes={"team": "core"},
)
BOB = AuthContext(uid="bob", namespace="bob-ns", mode="multi")


def _restored(ctx: AuthContext) -> AccessToken:
    """The token a worker restores: serialized at submission, parsed in the worker."""
    return AccessToken.model_validate_json(identity_access_token(ctx).model_dump_json())


def _in_worker(token: AccessToken | None, fn: Callable[[], T]) -> T:
    """Run ``fn`` in a fresh context holding ``token`` the way the task worker restores it."""

    def run() -> T:
        auth_context_var.set(AuthenticatedUser(token) if token is not None else None)
        return fn()

    return copy_context().run(run)


@pytest.fixture
def task_scope(monkeypatch: pytest.MonkeyPatch) -> Callable[[str | None], None]:
    """Pretend the code runs inside a task owned by the given scope."""

    def enter(scope: str | None) -> None:
        info = task_context.TaskContextInfo(task_id="task-1", task_scope=scope)
        monkeypatch.setattr(task_context, "get_task_context", lambda: info)

    return enter


# --- the access-token carrier ---------------------------------------------------------


def test_identity_token_is_not_a_credential(tmp_path: Path) -> None:
    users = tmp_path / "users.toml"
    users.write_text(
        f'[users.alice]\ntoken_hash = "{hash_token("alice-token")}"\nenabled = true\nnamespace = "alice-ns"\n',
        encoding="utf-8",
    )
    from hull_core.auth.users import load_users

    settings = HullSettings(config_dir=tmp_path, server=ServerSettings(auth="multi", users_file=users))
    token = identity_access_token(ALICE)

    assert token.client_id == "hull"
    assert token.subject == "alice"
    assert token.claims["sub"] == "alice"
    assert token.scopes == []
    outcome = Authenticator(settings, load_users(users)).authenticate(f"Bearer {token.token}")
    assert outcome.status == 401


def test_identity_token_expires_an_hour_after_it_is_minted() -> None:
    before = int(time.time())
    token = identity_access_token(ALICE)
    after = int(time.time())

    assert token.expires_at is not None
    assert before + 3600 <= token.expires_at <= after + 3600


def test_identity_survives_the_snapshot_round_trip() -> None:
    assert _in_worker(_restored(ALICE), current_user) == ALICE
    assert _in_worker(_restored(BOB), current_user) == BOB


def test_bound_contextvar_wins_over_a_restored_token() -> None:
    def bound_bob() -> AuthContext:
        handle = set_current_user(BOB)
        try:
            return current_user()
        finally:
            reset_current_user(handle)

    assert _in_worker(_restored(ALICE), bound_bob) == BOB


@pytest.mark.parametrize(
    "token",
    [
        AccessToken(token="opaque", client_id="other-client", scopes=[], subject="alice", claims={"sub": "alice"}),
        AccessToken(token="opaque", client_id="hull", scopes=[], subject="alice", claims={"sub": "alice"}),
        _restored(ALICE).model_copy(update={"subject": "bob", "claims": {**_restored(ALICE).claims, "sub": "bob"}}),
        _restored(ALICE).model_copy(update={"claims": {**_restored(ALICE).claims, "hull": "not-a-mapping"}}),
    ],
    ids=["foreign-client", "no-hull-claim", "subject-mismatch", "malformed-claim"],
)
def test_token_not_minted_by_hull_is_not_an_identity(token: AccessToken) -> None:
    assert _in_worker(token, current_user) == AuthContext.local()


# --- task scope cross-check -----------------------------------------------------------


def test_task_runs_as_the_identity_its_scope_names(task_scope: Callable[[str | None], None]) -> None:
    task_scope("hull|alice")
    assert _in_worker(_restored(ALICE), current_user) == ALICE


@pytest.mark.parametrize("token", [None, _restored(BOB)], ids=["missing", "stale-other-user"])
def test_hull_task_without_its_identity_fails_closed(
    task_scope: Callable[[str | None], None], token: AccessToken | None
) -> None:
    task_scope("hull|alice")
    with pytest.raises(IdentityNotBoundError):
        _in_worker(token, current_user)


def test_anonymous_task_never_inherits_a_stale_identity(task_scope: Callable[[str | None], None]) -> None:
    task_scope(None)
    assert _in_worker(_restored(ALICE), current_user) == AuthContext.local()


# --- fail-closed hold -----------------------------------------------------------------


def test_hold_is_reference_counted() -> None:
    with require_bound_identity():
        with require_bound_identity():
            pass
        with pytest.raises(IdentityNotBoundError):
            current_user()
    assert current_user() == AuthContext.local()


def test_unauthenticated_listener_keeps_the_local_identity_beside_an_authenticated_one() -> None:
    from hull_core.auth.context import listener_scope

    def in_listener(authenticated: bool) -> Callable[[], str]:
        def run() -> str:
            with listener_scope(authenticated=authenticated):
                try:
                    return current_user().uid
                except IdentityNotBoundError:
                    return "refused"

        return run

    with require_bound_identity():
        assert Context().run(in_listener(False)) == "local"
        assert Context().run(in_listener(True)) == "refused"
        with pytest.raises(IdentityNotBoundError):
            Context().run(current_user)
    assert Context().run(in_listener(False)) == "local"
    assert Context().run(current_user) == AuthContext.local()


def test_hold_still_resolves_a_bound_or_restored_identity() -> None:
    with require_bound_identity():
        handle = set_current_user(BOB)
        try:
            assert current_user() == BOB
        finally:
            reset_current_user(handle)
        assert _in_worker(_restored(ALICE), current_user) == ALICE


# --- the middleware publishes the identity as the request's authenticated user ----------


async def _scope_user(request: Request) -> JSONResponse:
    user = request.scope.get("user")
    if user is None:
        return JSONResponse({"user": None})
    return JSONResponse({"user": user.access_token.model_dump(mode="json")})


def _client(settings: HullSettings) -> TestClient:
    star = Starlette(routes=[Route("/user", _scope_user, methods=["GET"])])
    return TestClient(HullAuthMiddleware(star, Authenticator(settings)))


def test_middleware_publishes_identity_token_without_the_bearer(tmp_path: Path) -> None:
    settings = HullSettings(config_dir=tmp_path, server=ServerSettings(auth="token", token_hash=hash_token("s3cret")))
    resp = _client(settings).get("/user", headers={"Authorization": "Bearer s3cret"})

    assert resp.status_code == 200
    published = resp.json()["user"]
    assert published["client_id"] == "hull"
    assert published["subject"] == "shared"
    assert "s3cret" not in resp.text


def test_no_auth_request_publishes_no_authenticated_user(tmp_path: Path) -> None:
    settings = HullSettings(config_dir=tmp_path, server=ServerSettings(auth="no-auth"))
    resp = _client(settings).get("/user")

    assert resp.status_code == 200
    assert resp.json() == {"user": None}
