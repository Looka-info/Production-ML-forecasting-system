"""CORS must not combine wildcard origins with credentials."""

from fastapi.testclient import TestClient

from demandcast.api.main import create_app


def test_cors_allows_pages_origin():
    client = TestClient(create_app(), raise_server_exceptions=False)
    r = client.options(
        "/health",
        headers={
            "Origin": "https://looka-info.github.io",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.headers.get("access-control-allow-origin") == "https://looka-info.github.io"
    assert r.headers.get("access-control-allow-credentials") != "true"


def test_cors_rejects_unknown_origin():
    client = TestClient(create_app(), raise_server_exceptions=False)
    r = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.headers.get("access-control-allow-origin") != "https://evil.example"
