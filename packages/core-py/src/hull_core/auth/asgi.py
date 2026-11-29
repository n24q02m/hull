"""Pure-ASGI middleware that authenticates the request and binds the identity.

Runs before the MCP endpoint (passed through FastMCP's ``http_app`` middleware
list) and publishes :class:`AuthContext` via the module contextvar so tools
can scope storage access per user. Rejections are JSON:
``401`` (missing/invalid token), ``403`` (disabled user), ``429`` (over limit).

A request that passes is forwarded without its credential headers
(``Authorization``, ``Proxy-Authorization``, ``Cookie``): the bearer is checked
here and read nowhere else, so none of them reaches the MCP layer, which stores
every request header with each task the request submits.

In ``token`` and ``multi`` mode the identity is also published as the
request's authenticated user (``scope["user"]``), as an access token from
:func:`~hull_core.auth.context.identity_access_token`. That is the identity the
MCP layer sees: the tasks extension scopes and snapshots a background task by
it, and the transport binds each session to it.

Everything the middleware forwards, each request and the app's lifespan, runs
in :func:`~hull_core.auth.context.listener_scope` for the listener's mode, and
so does every task that lifespan starts (the task worker among them). In an
authenticated listener's scope, code that finds no identity bound fails instead
of falling back to the local one; an unauthenticated listener's scope keeps the
local identity even when an authenticated listener shares the process. The
lifespan is covered whichever way the middleware is composed: listed in
``http_app(middleware=[...])``, where the lifespan passes through it, or wrapped
around a Starlette app that an outer app mounts. A ``Mount`` does not pass the
lifespan on, and the outer app runs the inner app's ``router.lifespan_context``
itself, so the middleware wraps that lifespan when it is constructed. The outer
app must read it after that.

``public_paths`` is an exact-match allow-list of request paths that skip
authentication (e.g. an unauthenticated ``/health`` probe). Those requests run
with no identity bound, so a public route must never touch per-user state.

Checking a bearer token runs scrypt, which blocks its thread for about half a
second and allocates 32 MiB. The check runs on a small dedicated thread pool so
the event loop keeps serving other requests in the meantime, the way the
TypeScript core awaits its async scrypt on the libuv pool.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

from hull_core.auth.context import identity_access_token, listener_scope, set_current_user, reset_current_user
from hull_core.auth.middleware import Authenticator

_STATUS_TEXT = {
    401: "unauthorized",
    403: "forbidden",
    429: "rate limit exceeded",
    500: "server misconfiguration",
}

# Four workers, matching the default libuv pool the TypeScript core verifies on;
# this also caps the scrypt memory held at once to 4 x 32 MiB.
_VERIFY_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hull-auth")

# Request headers that carry a credential: the credential headers among those
# FastMCP's ``get_http_headers`` leaves out by default. The task snapshot asks
# for every header, so any other header (``x-api-key``, for example) still
# reaches it.
_CREDENTIAL_HEADERS = frozenset({b"authorization", b"proxy-authorization", b"cookie"})


def _scope_lifespan(app: Any, *, authenticated: bool) -> None:
    """Run ``app``'s lifespan in the listener's scope, whichever app runs it.

    Applies to a Starlette app (anything with ``router.lifespan_context``).
    When the lifespan scope also passes through the middleware, the scope is
    entered twice; scopes are counted, so that is harmless.
    """
    router = getattr(app, "router", None)
    lifespan = getattr(router, "lifespan_context", None)
    if router is None or lifespan is None:
        return

    @asynccontextmanager
    async def scoped(owner: Any) -> AsyncGenerator[Any, None]:
        with listener_scope(authenticated=authenticated):
            async with lifespan(owner) as state:
                yield state

    router.lifespan_context = scoped


class HullAuthMiddleware:
    """ASGI middleware: authenticate → bind contextvar → forward, or reject."""

    def __init__(self, app, authenticator: Authenticator, public_paths: Iterable[str] = ()) -> None:
        self.app = app
        self.authenticator = authenticator
        self.public_paths = frozenset(public_paths)
        self._authenticated = authenticator.mode != "no-auth"
        _scope_lifespan(app, authenticated=self._authenticated)

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        with listener_scope(authenticated=self._authenticated):
            await self._forward(scope, receive, send)

    async def _forward(self, scope, receive, send) -> None:  # noqa: ANN001
        if scope["type"] != "http" or scope.get("path") in self.public_paths:
            await self.app(scope, receive, send)
            return

        authz = None
        for name, value in scope.get("headers", []):
            if name == b"authorization":
                authz = value.decode("latin-1")
                break

        outcome = await asyncio.get_running_loop().run_in_executor(_VERIFY_POOL, self.authenticator.authenticate, authz)
        if not outcome.ok:
            await self._reject(send, outcome.status or 500, outcome.detail)
            return

        context = outcome.context
        if context is None:
            # ok=True always carries a context; fail closed rather than bind a
            # null identity into the contextvar for the rest of the request.
            await self._reject(send, 500, "authenticator returned no context")
            return

        # The bearer is meant for this check alone, and nothing past it reads
        # a credential header. Forwarding one would let the MCP layer keep it:
        # a task snapshot stores every request header for as long as the task
        # lives.
        scope = {
            **scope,
            "headers": [(name, value) for name, value in scope.get("headers", []) if name not in _CREDENTIAL_HEADERS],
        }

        if context.mode != "no-auth":
            from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
            from starlette.authentication import AuthCredentials

            scope["user"] = AuthenticatedUser(identity_access_token(context))
            scope["auth"] = AuthCredentials([])

        token = set_current_user(context)
        try:
            await self.app(scope, receive, send)
        finally:
            reset_current_user(token)

    async def _reject(self, send, status: int, detail: str) -> None:  # noqa: ANN001
        body = json.dumps({"error": _STATUS_TEXT.get(status, "error"), "detail": detail}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        if status == 401:
            headers.append((b"www-authenticate", b"Bearer"))
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": headers,
            }
        )
        await send({"type": "http.response.body", "body": body})
