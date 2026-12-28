import socket

import pytest

import hull_web.http.client
from hull_web.http.client import _check_ip_safe, _dns_cache, is_safe_url


def test_ssrf_bypass():
    _dns_cache.clear()

    original_getaddrinfo = hull_web.http.client._original_getaddrinfo

    def mock_getaddrinfo(host, port, *args, **kwargs):
        if host == "vuln.com":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", port))]
        return original_getaddrinfo(host, port, *args, **kwargs)

    try:
        hull_web.http.client._original_getaddrinfo = mock_getaddrinfo  # ty: ignore[invalid-assignment]  # monkeypatching the module's saved resolver

        assert is_safe_url("http://vuln.com", allow_private=True) is True
        assert is_safe_url("http://vuln.com", allow_private=False) is False
    finally:
        hull_web.http.client._original_getaddrinfo = original_getaddrinfo


@pytest.mark.parametrize(
    "ip",
    [
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "2002:0a00:0001::",
        "2002:7f00:0001::",
        "2001:0000:0a00:0001::",
        "2001:0000:4136:e378:8000:63bf:f5ff:fffe",
        "2001:0000:4136:e378:8000:63bf:80ff:fffe",
        "64:ff9b::127.0.0.1",
        "64:ff9b::169.254.169.254",
        "64:ff9b:1::10.0.0.1",
        "::ffff:0:127.0.0.1",
        "::127.0.0.1",
        "::10.0.0.1",
    ],
)
def test_blocks_ipv6_embedded_ipv4(ip):
    _check_ip_safe.cache_clear()
    assert _check_ip_safe(ip, "evil.example.com") is False


def test_allows_public_ipv6():
    _check_ip_safe.cache_clear()
    assert _check_ip_safe("2606:4700:4700::1111", "example.com") is True
