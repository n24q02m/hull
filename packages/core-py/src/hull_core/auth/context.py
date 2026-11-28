"""Caller identity for MCP tools, inside a request and in task workers.

The pure-ASGI auth middleware resolves the caller before the MCP endpoint
runs and stores the resulting :class:`AuthContext` in a contextvar. Tools read
it with :func:`current_user` and scope every storage access by its namespace.
A pure-ASGI middleware (not Starlette's BaseHTTPMiddleware) is used so the
contextvar propagates into the endpoint task without anyio task-group copies.

A background task (the SEP-2663 tasks extension) runs on a worker, outside the
request that submitted it, so that contextvar is unset there. The middleware
therefore also publishes the identity as the request's authenticated user: an
access token minted by :func:`identity_access_token` that carries every
:class:`AuthContext` field as a claim and a non-secret marker in place of the
bearer. The tasks extension snapshots that token at submission, derives the
task's owner scope (``hull|<uid>``) from it, and restores it in the worker,
where :func:`current_user` reads it back. Inside a task the restored identity
counts only when it is the one that owns the task.

Falling back to :meth:`AuthContext.local` is safe only where no caller can be
authenticated (no-auth, stdio, an in-process call). While an authenticated
listener is serving, it holds :func:`require_bound_identity`, and a lookup that
finds no identity raises :class:`IdentityNotBoundError` instead of handing out
the shared ``default`` namespace.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastmcp.server.auth import AccessToken
    from fastmcp_tasks.context import TaskContextInfo

_CURRENT: ContextVar["AuthContext | None"] = ContextVar("hull_current_user", default=None)

# Identity tokens minted for the request's authenticated user. The tasks
# extension scopes a task as ``<client_id>|<sub>``, so every hull task is owned
# by ``hull|<uid>``.
_TOKEN_CLIENT_ID = "hull"
_TOKEN_MARKER = "hull-identity:"
_IDENTITY_CLAIM = "hull"
_TASK_SCOPE_PREFIX = f"{_TOKEN_CLIENT_ID}|"

_hold_lock = threading.Lock()
_hold_depth = 0


class IdentityNotBoundError(RuntimeError):
    """No caller identity is bound where serving requires one."""


@dataclass(frozen=True)
class AuthContext:
    """Resolved caller identity attached to one HTTP request."""

    uid: str
    namespace: str
    mode: str
    allowed_roots: tuple[str, ...] = ()
    rpm: int | None = None
    disabled: bool = False
    attributes: dict = field(default_factory=dict)

    @staticmethod
    def local() -> "AuthContext":
        """Identity used in no-auth mode (and for in-process tool calls)."""
        return AuthContext(uid="local", namespace="default", mode="no-auth")


def set_current_user(ctx: AuthContext) -> Token:
    return _CURRENT.set(ctx)


def reset_current_user(token: Token) -> None:
    _CURRENT.reset(token)


@contextmanager
def require_bound_identity() -> Generator[None, None, None]:
    """Make :func:`current_user` raise, not fall back, while the block runs.

    Held by an authenticated (``token`` / ``multi``) listener for as long as it
    serves; nested and concurrent holds are counted. A host that composes its
    own app so hull's middleware never sees the lifespan enters this itself.
    """
    global _hold_depth
    with _hold_lock:
        _hold_depth += 1
    try:
        yield
    finally:
        with _hold_lock:
            _hold_depth -= 1


def identity_access_token(ctx: AuthContext) -> AccessToken:
    """The access token that carries ``ctx`` to work running outside the request.

    The ``token`` field is a marker naming the user, never the bearer: the
    token is stored with every task snapshot, and the marker authenticates
    nothing.
    """
    from fastmcp.server.auth import AccessToken

    return AccessToken(
        token=f"{_TOKEN_MARKER}{ctx.uid}",
        client_id=_TOKEN_CLIENT_ID,
        scopes=[],
        subject=ctx.uid,
        claims={
            "sub": ctx.uid,
            _IDENTITY_CLAIM: {
                "uid": ctx.uid,
                "namespace": ctx.namespace,
                "mode": ctx.mode,
                "allowed_roots": list(ctx.allowed_roots),
                "rpm": ctx.rpm,
                "disabled": ctx.disabled,
                "attributes": dict(ctx.attributes),
            },
        },
    )


def _identity_from_access_token() -> AuthContext | None:
    """The identity in the ambient access token, if hull minted that token."""
    from fastmcp.server.dependencies import get_access_token

    token = get_access_token()
    if token is None or token.client_id != _TOKEN_CLIENT_ID:
        return None
    claims = token.claims or {}
    claim = claims.get(_IDENTITY_CLAIM)
    if not isinstance(claim, dict):
        return None
    uid = claim["uid"]
    if token.token != f"{_TOKEN_MARKER}{uid}" or token.subject != uid or claims.get("sub") != uid:
        return None
    return AuthContext(
        uid=uid,
        namespace=claim["namespace"],
        mode=claim["mode"],
        allowed_roots=tuple(claim["allowed_roots"]),
        rpm=claim["rpm"],
        disabled=claim["disabled"],
        attributes=dict(claim["attributes"]),
    )


def _current_task() -> TaskContextInfo | None:
    """The running task's context, or None outside a task.

    Read only when the tasks extension is already loaded: a worker cannot run
    without it, and importing it here would switch on its client side.
    """
    tasks = sys.modules.get("fastmcp_tasks.context")
    return tasks.get_task_context() if tasks is not None else None


def current_user() -> AuthContext:
    """The caller's identity.

    Resolution: the identity bound for this request, else the identity
    restored from the access token (inside a task, only the one that owns the
    task), else the local identity. Raises :class:`IdentityNotBoundError`
    instead of falling back inside a task a hull identity owns, and while an
    authenticated listener holds :func:`require_bound_identity`.
    """
    ctx = _CURRENT.get()
    if ctx is not None:
        return ctx

    restored = _identity_from_access_token()
    task = _current_task()
    if task is None:
        if restored is not None:
            return restored
    else:
        # A worker may reuse one asyncio context for several tasks, so a token
        # left by an earlier task must not stand in for this task's owner.
        if restored is not None and task.task_scope == f"{_TASK_SCOPE_PREFIX}{restored.uid}":
            return restored
        if task.task_scope is not None and task.task_scope.startswith(_TASK_SCOPE_PREFIX):
            raise IdentityNotBoundError(
                f"task {task.task_id} belongs to {task.task_scope!r} but its caller identity was not restored"
            )

    if _hold_depth:
        raise IdentityNotBoundError(
            "no caller identity is bound and an authenticated listener is serving; "
            "the local identity is not a safe fallback here"
        )
    return AuthContext.local()
