"""Pure-ASGI middleware that authenticates the request and binds the identity.

Runs before the MCP endpoint (passed through FastMCP's ``http_app`` middleware
list) and publishes :class:`AuthContext` via the module contextvar so tools
can scope storage access per user. Rejections are JSON:
``401`` (missing/invalid token), ``403`` (disabled user), ``429`` (over limit).

In ``token`` and ``multi`` mode the identity is also published as the
request's authenticated user (``scope["user"]``), as an access token from
:func:`~hull_core.auth.context.identity_access_token`. That is the identity the
MCP layer sees: the tasks extension scopes and snapshots a background task by
it, and the transport binds each session to it. The same middleware holds
:func:`~hull_core.auth.context.require_bound_identity` for its app's lifespan,
so for as long as an authenticated listener serves, code that finds no identity
bound fails instead of falling back to the local one.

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
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from hull_core.auth.context import identity_access_token, require_bound_identity, set_current_user, reset_current_user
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


class HullAuthMiddleware:
    """ASGI middleware: authenticate → bind contextvar → forward, or reject."""

    def __init__(self, app, authenticator: Authenticator, public_paths: Iterable[str] = ()) -> None:
        self.app = app
        self.authenticator = authenticator
        self.public_paths = frozenset(public_paths)

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        if scope["type"] == "lifespan" and self.authenticator.mode != "no-auth":
            with require_bound_identity():
                await self.app(scope, receive, send)
            return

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
