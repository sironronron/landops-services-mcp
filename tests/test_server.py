import asyncio
import logging

from app.main import (
    MAX_BODY_BYTES,
    McpBoundary,
    SensitiveQueryFilter,
    SunshineTokenVerifier,
    _operation,
    _request_auth,
    mcp,
)


def test_server_exposes_only_frozen_read_tools() -> None:
    tools = asyncio.run(mcp.list_tools())
    assert {tool.name for tool in tools} == {
        "get_valuation",
        "get_score",
        "get_forecast",
        "get_zoning",
        "get_records",
        "get_market_rank",
    }
    assert all(
        not any(word in tool.name for word in ("create", "update", "delete", "write"))
        for tool in tools
    )


def test_verifier_accepts_only_api_preflight_context() -> None:
    verifier = SunshineTokenVerifier()
    assert asyncio.run(verifier.verify_token("sun_live_fake_secret")) is None
    context = {
        "raw_key": "sun_live_fake_secret",
        "client_id": "key_1",
        "org_id": "org_1",
        "scopes": ["mcp:read", "records:read"],
    }
    marker = _request_auth.set(context)
    try:
        assert asyncio.run(verifier.verify_token("wrong")) is None
        accepted = asyncio.run(verifier.verify_token(context["raw_key"]))
        assert accepted is not None
        assert accepted.client_id == "key_1"
        assert accepted.subject == "org_1"
        assert accepted.scopes == ["mcp:read", "records:read"]
    finally:
        _request_auth.reset(marker)


def test_operation_names_are_stable_and_do_not_include_arguments() -> None:
    body = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"get_records","arguments":{"property_id":"secret-property"}}}'
    assert _operation(body, "POST") == "tools/call:get_records"
    assert _operation(b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}', "POST") == "tools/list"
    assert _operation(b"not-json", "GET") == "GET"


def test_query_credentials_are_percent_decoded_and_redacted_from_access_logs() -> None:
    marker = "qa-secret-marker-should-redact"
    for name in ("key", "k%65y", "api%5Fkey", "access%5Ftoken"):
        record = logging.LogRecord(
            "uvicorn.access",
            logging.INFO,
            __file__,
            1,
            '%s - "%s %s HTTP/%s" %d',
            ("client", "GET", f"/mcp?{name}={marker}&area=QC", "1.1", 401),
            None,
        )
        assert SensitiveQueryFilter().filter(record)
        assert marker not in record.getMessage()
        assert "%5BREDACTED%5D" in record.getMessage()


def _run_boundary(monkeypatch, *, body: bytes, query: bytes = b""):
    meters = []

    async def preflight(*_, **__):
        return (
            {
                "raw_key": "sun_live_test",
                "client_id": "key_1",
                "org_id": "org_1",
                "scopes": ["mcp:read"],
            },
            {"limit": 10, "remaining": 9, "reset_at": 2_000_000_000, "retry_after": 1},
        )

    async def meter(_, payload):
        meters.append(payload)

    async def wrapped(*_):
        raise AssertionError("rejected requests must not reach the MCP protocol handler")

    monkeypatch.setattr("app.main._preflight_transport", preflight)
    monkeypatch.setattr("app.main._post_meter", meter)
    messages = []
    received = False

    async def receive():
        nonlocal received
        assert not received
        received = True
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "path": "/mcp",
        "method": "POST",
        "query_string": query,
        "headers": [
            (b"authorization", b"Bearer sun_live_test"),
            (b"x-request-id", b"boundary-test"),
        ],
    }
    asyncio.run(McpBoundary(wrapped)(scope, receive, send))
    return messages, meters


def test_authenticated_oversized_request_is_rate_decorated_and_metered(monkeypatch) -> None:
    messages, meters = _run_boundary(monkeypatch, body=b"x" * (MAX_BODY_BYTES + 1))
    start = next(item for item in messages if item["type"] == "http.response.start")
    assert start["status"] == 413
    assert (b"x-ratelimit-limit", b"10") in start["headers"]
    assert len(meters) == 1
    assert meters[0]["operation"] == "request_too_large"
    assert meters[0]["status_code"] == 413


def test_authenticated_query_credential_rejection_is_metered(monkeypatch) -> None:
    messages, meters = _run_boundary(
        monkeypatch,
        body=b'{"jsonrpc":"2.0","id":1,"method":"tools/list"}',
        query=b"k%65y=must-not-be-used",
    )
    start = next(item for item in messages if item["type"] == "http.response.start")
    response_body = b"".join(
        item.get("body", b"") for item in messages if item["type"] == "http.response.body"
    )
    assert start["status"] == 400
    assert b"query_api_key_forbidden" in response_body
    assert len(meters) == 1 and meters[0]["status_code"] == 400
