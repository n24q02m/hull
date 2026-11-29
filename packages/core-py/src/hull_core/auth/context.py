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
counts only when it is the one that owns the task. The token expires an hour
after the request that minted it, and the worker installs a snapshot's token
only before it expires, so a task that starts or resumes later than that runs
as nobody and :func:`current_user` raises.

Falling back to :meth:`AuthContext.local` is safe only where no caller can be
authenticated (no-auth, stdio, an in-process call). Each listener marks the
contexts it runs, its requests and its lifespan along with every task the
lifespan starts, as authenticated or not. In an authenticated listener's
context a lookup that finds no identity raises :class:`IdentityNotBoundError`
instead of handing out the shared ``default`` namespace; an unauthenticated
listener's context keeps the local identity, whatever else the process serves.
A context no listener set up (a plain thread, which starts with an empty
context, or an executor job) cannot be told apart from another listener's, so it
fails closed while any authenticated listener in the process is serving.
"""

from __future__ import annotations

import sys
import threading
import time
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

# The longest a task still runs as its caller after the submitting request.
# The clock starts at submission: a task that starts, or resumes after asking
# the client for input, any later fails closed. One hour is how long the tasks
# extension keeps a parked task's input state (``INPUT_TTL_SECONDS``). The
# extension keeps the snapshot that carries this token for Docket's
# ``execution_ttl`` plus 15 minutes (30 minutes by default), and each
# ``tasks/get`` extends it. A task that starts or resumes after its snapshot
# has expired has no caller bound and fails closed the same way, so for a task
# nobody polls the limit is that shorter one.
_IDENTITY_TOKEN_LIFETIME_SECONDS = 3600

# Whether the running context belongs to a listener that authenticates its
# callers (True) or to one that does not (False). None: no listener set it up.
_LISTENER_AUTHENTICATED: ContextVar[bool | None] = ContextVar("hull_listener_authenticated", default=None)

# Authenticated listener scopes open anywhere in the process, consulted only
# from a context no listener set up.
_serving_lock = threading.Lock()
_authenticated_serving = 0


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
def listener_scope(*, authenticated: bool) -> Generator[None, None, None]:
    """Run the block as part of a listener that does or does not authenticate.

    Marks the current context, and so every task it starts, as the listener's.
    While an authenticated scope is open anywhere in the process, a context no
    listener set up also fails closed; scopes are counted, so nested and
    concurrent ones are fine.
    """
    global _authenticated_serving
    marker = _LISTENER_AUTHENTICATED.set(authenticated)
    if authenticated:
        with _serving_lock:
            _authenticated_serving += 1
    try:
        yield
    finally:
        if authenticated:
            with _serving_lock:
                _authenticated_serving -= 1
        _LISTENER_AUTHENTICATED.reset(marker)


@contextmanager
def require_bound_identity() -> Generator[None, None, None]:
    """Make :func:`current_user` raise, not fall back, while the block runs.

    The scope an authenticated (``token`` / ``multi``) listener holds for its
    lifespan and for every request. A host that composes its own app so hull's
    middleware never sees the lifespan enters this around that lifespan itself.
    """
    with listener_scope(authenticated=True):
        yield


def identity_access_token(ctx: AuthContext) -> AccessToken:
    """The access token that carries ``ctx`` to work running outside the request.

    The ``token`` field is a marker naming the user, never the bearer: the
    token is stored with every task snapshot, and the marker authenticates
    nothing. It expires :data:`_IDENTITY_TOKEN_LIFETIME_SECONDS` after it is
    minted; the task worker installs a snapshot's token only before then.
    """
    from fastmcp.server.auth import AccessToken

    return AccessToken(
        token=f"{_TOKEN_MARKER}{ctx.uid}",
        client_id=_TOKEN_CLIENT_ID,
        scopes=[],
        expires_at=int(time.time()) + _IDENTITY_TOKEN_LIFETIME_SECONDS,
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
    instead of falling back inside a task a hull identity owns, in a context an
    authenticated listener runs, and in a context no listener set up while an
    authenticated listener in the process is serving.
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

    authenticated = _LISTENER_AUTHENTICATED.get()
    if authenticated is None:
        authenticated = _authenticated_serving > 0
    if authenticated:
        raise IdentityNotBoundError(
            "no caller identity is bound and an authenticated listener is serving; "
            "the local identity is not a safe fallback here"
        )
    return AuthContext.local()
