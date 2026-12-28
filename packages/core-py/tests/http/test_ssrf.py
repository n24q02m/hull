"""Tests for hull_core.http SSRF guard."""

import socket

import httpcore
import httpx
import pytest

from hull_core.http import (
    SSRFBlockedError,
    get_ssrf_safe_sync_client,
    validate_url_and_get_ip,
    vet_api_base,
)
from hull_core.http.ssrf import (
    AsyncSSRFSafeBackend,
    SyncSSRFSafeBackend,
    SyncSSRFSafeTransport,
)


def _fake_getaddrinfo(ip: str):
    def fake(host, port, *args, **kwargs):
        family = socket.AF_INET6 if ":" in ip else socket.AF_INET
        return [(family, socket.SOCK_STREAM, 6, "", (ip, port or 443))]

    return fake


# --- validate_url_and_get_ip: scheme + hostname ---


def test_rejects_non_http_scheme():
    with pytest.raises(SSRFBlockedError, match="scheme"):
        validate_url_and_get_ip("ftp://example.com/x")


def test_rejects_missing_hostname():
    with pytest.raises(SSRFBlockedError, match="hostname"):
        validate_url_and_get_ip("http://")


# --- IP policy (DNS mocked, no network) ---


@pytest.mark.parametrize(
    "ip",
    [
        "10.0.0.1",  # RFC1918
        "192.168.1.1",  # RFC1918
        "100.64.0.1",  # CGNAT
        "169.254.169.254",  # link-local (cloud metadata)
        "0.0.0.0",
        "224.0.0.1",  # multicast
        "::ffff:10.0.0.1",  # IPv4-mapped IPv6
        "2002:0a00:0001::",  # 6to4 -> 10.0.0.1
        "2002:7f00:0001::",  # 6to4 -> 127.0.0.1
        "2001:0000:0a00:0001::",  # Teredo server -> 10.0.0.1
        "2001:0000:4136:e378:8000:63bf:f5ff:fffe",  # Teredo client -> ~10.0.0.1
        "2001:0000:4136:e378:8000:63bf:80ff:fffe",  # Teredo client -> ~127.0.0.1
        "64:ff9b::127.0.0.1",  # NAT64 well-known -> 127.0.0.1
        "64:ff9b::169.254.169.254",  # NAT64 well-known -> metadata
        "64:ff9b:1::10.0.0.1",  # NAT64 local-use -> 10.0.0.1
        "::ffff:0:127.0.0.1",  # SIIT IPv4-translated -> 127.0.0.1
        "::ffff:0:10.0.0.1",  # SIIT IPv4-translated -> 10.0.0.1
        "::127.0.0.1",  # deprecated IPv4-compatible -> 127.0.0.1
        "::10.0.0.1",  # deprecated IPv4-compatible -> 10.0.0.1
    ],
)
def test_blocks_private_ips_by_default(monkeypatch, ip):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(ip))
    with pytest.raises(SSRFBlockedError):
        validate_url_and_get_ip("https://evil.example.com/")


def test_allows_public_ipv6(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("2606:4700:4700::1111"))
    assert validate_url_and_get_ip("https://example.com/") == "2606:4700:4700::1111"


def test_blocks_loopback_by_default(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("127.0.0.1"))
    with pytest.raises(SSRFBlockedError):
        validate_url_and_get_ip("https://evil.example.com/")


def test_allow_loopback_flag(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("127.0.0.1"))
    ip = validate_url_and_get_ip("http://localhost:11434", allow_loopback=True)
    assert ip == "127.0.0.1"


def test_allow_private_flag(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("10.1.2.3"))
    ip = validate_url_and_get_ip("http://gateway.lan:4000", allow_private=True)
    assert ip == "10.1.2.3"


def test_allows_public_ip(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("93.184.216.34"))
    assert validate_url_and_get_ip("https://example.com/") == "93.184.216.34"


@pytest.mark.parametrize("ip", ["0.0.0.0", "::", "::ffff:0.0.0.0"])
def test_blocks_unspecified_even_with_allow_private(monkeypatch, ip):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo(ip))
    with pytest.raises(SSRFBlockedError, match="[Uu]nspecified"):
        validate_url_and_get_ip("https://evil.example.com/", allow_private=True, allow_loopback=True)


# --- AsyncSSRFSafeBackend ---


async def test_connect_unix_socket_rejected():
    backend = AsyncSSRFSafeBackend()
    with pytest.raises(SSRFBlockedError):
        await backend.connect_unix_socket("/tmp/x.sock")


# --- SyncSSRFSafeBackend (sync sibling: resolve+vet ONCE, dial the IP literal) ---


def test_sync_connect_unix_socket_rejected():
    backend = SyncSSRFSafeBackend()
    with pytest.raises(SSRFBlockedError):
        backend.connect_unix_socket("/tmp/x.sock")


def test_sync_backend_dials_vetted_ip(monkeypatch):
    """The dialled target must be the resolved IP literal, never the hostname.

    This is the anti-TOCTOU guarantee: the default httpcore.SyncBackend would
    re-resolve at dial time (a DNS-rebinding hole); this backend resolves+vets
    once and passes that IP straight through to the inner backend.
    """
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("93.184.216.34"))
    dialled: dict = {}

    def fake_connect(self, host, port, **kwargs):
        dialled["host"] = host
        dialled["port"] = port
        return object()  # opaque stream; the test never reads it

    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", fake_connect)
    backend = SyncSSRFSafeBackend()
    backend.connect_tcp("example.com", 443)
    assert dialled["host"] == "93.184.216.34"
    assert dialled["port"] == 443


def test_sync_backend_blocks_private_ip(monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("10.0.0.1"))
    backend = SyncSSRFSafeBackend()
    with pytest.raises(SSRFBlockedError):
        backend.connect_tcp("evil.example.com", 443)


# --- SyncSSRFSafeTransport ---


def test_sync_transport_rejects_unsupported_scheme():
    transport = SyncSSRFSafeTransport()
    request = httpx.Request("GET", "ftp://example.com/x")
    with pytest.raises(SSRFBlockedError, match="Unsupported scheme"):
        transport.handle_request(request)


def test_sync_transport_preserves_host_and_sni(monkeypatch):
    """Transport pins the IP at the backend but keeps Host + SNI = hostname."""
    captured: dict = {}

    def fake_super_handle(self, request):
        captured["host_header"] = request.headers.get("Host")
        captured["sni"] = request.extensions.get("sni_hostname")
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_super_handle)
    transport = SyncSSRFSafeTransport()
    resp = transport.handle_request(httpx.Request("GET", "https://example.com/v1beta1/x"))
    assert resp.status_code == 200
    assert captured["host_header"] == "example.com"
    assert captured["sni"] == "example.com"


def test_get_ssrf_safe_sync_client_uses_sync_transport():
    client = get_ssrf_safe_sync_client()
    assert isinstance(client, httpx.Client)
    assert isinstance(client._transport, SyncSSRFSafeTransport)


# --- vet_api_base policy theo mode (spec D4) ---


def test_vet_api_base_single_user_allows_loopback(monkeypatch):
    monkeypatch.delenv("PUBLIC_URL", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("127.0.0.1"))
    assert vet_api_base("http://localhost:11434") == "http://localhost:11434"


def test_vet_api_base_single_user_blocks_private_without_escape(monkeypatch):
    monkeypatch.delenv("PUBLIC_URL", raising=False)
    monkeypatch.delenv("LLM_API_BASE_ALLOW_PRIVATE", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("10.1.2.3"))
    with pytest.raises(SSRFBlockedError):
        vet_api_base("http://gateway.lan:4000")


def test_vet_api_base_single_user_private_escape(monkeypatch):
    monkeypatch.delenv("PUBLIC_URL", raising=False)
    monkeypatch.setenv("LLM_API_BASE_ALLOW_PRIVATE", "1")
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("10.1.2.3"))
    assert vet_api_base("http://gateway.lan:4000") == "http://gateway.lan:4000"


def test_vet_api_base_multi_user_blocks_loopback_and_ignores_escape(monkeypatch):
    monkeypatch.setenv("PUBLIC_URL", "https://wet.example.com")
    monkeypatch.setenv("LLM_API_BASE_ALLOW_PRIVATE", "1")
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo("127.0.0.1"))
    with pytest.raises(SSRFBlockedError):
        vet_api_base("http://localhost:11434")


# --- get_ssrf_safe_sync_client: additive client options + redirect re-vetting ---


def test_get_ssrf_safe_sync_client_defaults_match_plain_httpx_client():
    """No caller-visible change: without the new options the client is stock httpx."""
    client = get_ssrf_safe_sync_client()
    plain = httpx.Client()
    assert client.timeout == plain.timeout
    assert client.follow_redirects is False


def test_get_ssrf_safe_sync_client_accepts_timeout_and_follow_redirects():
    client = get_ssrf_safe_sync_client(timeout=7.5, follow_redirects=True)
    assert client.timeout == httpx.Timeout(7.5)
    assert client.follow_redirects is True
    assert isinstance(client._transport, SyncSSRFSafeTransport)


class _CannedStream(httpcore.NetworkStream):
    """Network stream that answers any request with one canned HTTP/1.1 response."""

    def __init__(self, response: bytes) -> None:
        self._pending = response

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        data, self._pending = self._pending, b""
        return data

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        return None

    def close(self) -> None:
        return None

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        return self

    def get_extra_info(self, info: str):
        return None


def test_sync_client_revets_every_redirect_hop(monkeypatch):
    """A 302 from a public host to a private one must be refused at the dial.

    No network: DNS is faked (public.example.com -> public IP, internal.example.com
    -> RFC1918) and the inner backend is replaced by a stream serving a redirect.
    The first hop dials the vetted public IP; the second hop never dials at all.
    """
    resolved = {"public.example.com": "93.184.216.34", "internal.example.com": "10.0.0.5"}

    def fake_getaddrinfo(host, port, *args, **kwargs):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (resolved[host], port or 80))]

    dialled: list[str] = []
    redirect = b"HTTP/1.1 302 Found\r\nLocation: http://internal.example.com/secret\r\nContent-Length: 0\r\n\r\n"

    def fake_connect(self, host, port, **kwargs):
        dialled.append(host)
        return _CannedStream(redirect)

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", fake_connect)

    with get_ssrf_safe_sync_client(follow_redirects=True) as client:
        with pytest.raises(SSRFBlockedError, match="internal/private"):
            client.get("http://public.example.com/start")
    assert dialled == ["93.184.216.34"]
