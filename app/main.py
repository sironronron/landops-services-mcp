"""Read-only MCP server with API-owned authentication and accounting."""

from contextvars import ContextVar
import hmac
import json
import logging
import os
import time
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from uuid import uuid4

import httpx
from mcp.server import MCPServer
from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from pydantic import AnyHttpUrl
from starlette.requests import Request
from starlette.responses import JSONResponse


API_URL = os.getenv("API_URL", "http://mcp_bridge:8010").rstrip("/")
INTERNAL_SECRET = os.getenv(
    "MCP_INTERNAL_SECRET", "sunshine-local-mcp-internal-secret-change-me"
)
PUBLIC_URL = os.getenv("MCP_PUBLIC_URL", "http://localhost:8003").rstrip("/")
REQUEST_ID_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-"
)
MAX_BODY_BYTES = 4 * 1024 * 1024
QUERY_KEY_NAMES = frozenset({"api_key", "access_token", "key"})
_request_auth: ContextVar[dict[str, Any] | None] = ContextVar(
    "sunshine_mcp_request_auth", default=None
)


class SensitiveQueryFilter(logging.Filter):
    """Redact query credentials before Uvicorn formats its access record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple) and len(record.args) >= 3:
            arguments = list(record.args)
            target = urlsplit(str(arguments[2]))
            if target.query:
                query = urlencode(
                    [
                        (name, "[REDACTED]" if name.lower() in QUERY_KEY_NAMES else value)
                        for name, value in parse_qsl(target.query, keep_blank_values=True)
                    ],
                    doseq=True,
                )
                arguments[2] = urlunsplit(
                    (target.scheme, target.netloc, target.path, query, target.fragment)
                )
            record.args = tuple(arguments)
        return True


access_logger = logging.getLogger("uvicorn.access")
if not any(isinstance(item, SensitiveQueryFilter) for item in access_logger.filters):
    access_logger.addFilter(SensitiveQueryFilter())


class SunshineTokenVerifier:
    """Trust only the preflight result created within this request context."""

    async def verify_token(self, token: str) -> AccessToken | None:
        auth = _request_auth.get()
        if auth is None or not hmac.compare_digest(token, auth["raw_key"]):
            return None
        return AccessToken(
            token=token,
            client_id=auth["client_id"],
            subject=auth["org_id"],
            scopes=auth["scopes"],
            resource=f"{PUBLIC_URL}/mcp",
            claims={"org_id": auth["org_id"], "api_key_id": auth["client_id"]},
        )


mcp = MCPServer(
    name="sunshine-philippines-property-intelligence",
    title="Sunshine Philippines Property Intelligence",
    description="Read-only sourced valuation, scoring, forecast, zoning, records, and market tools.",
    version="4.0.1",
    token_verifier=SunshineTokenVerifier(),
    auth=AuthSettings(
        issuer_url=AnyHttpUrl(PUBLIC_URL),
        resource_server_url=AnyHttpUrl(f"{PUBLIC_URL}/mcp"),
        service_documentation_url=AnyHttpUrl(f"{PUBLIC_URL}/health"),
        required_scopes=["mcp:read"],
    ),
)


@mcp.custom_route("/health", methods=["GET"], include_in_schema=False)
async def health(_: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "mcp"})


async def _call_bridge(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    auth = _request_auth.get()
    if auth is None:
        raise RuntimeError("invalid_api_key: Authenticated MCP request required")
    try:
        async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
            response = await client.post(
                f"{API_URL}/internal/mcp/tools/{tool_name}",
                headers={
                    "Authorization": f"Bearer {auth['raw_key']}",
                    "X-Sunshine-Internal-Secret": INTERNAL_SECRET,
                },
                json=arguments,
            )
    except httpx.HTTPError as exc:
        raise RuntimeError("api_unavailable: Sunshine API is temporarily unavailable") from exc
    if response.is_success:
        return response.json()
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    error = payload.get("error", payload.get("detail", {}))
    code = error.get("code", "request_failed") if isinstance(error, dict) else "request_failed"
    message = error.get("message", "Request failed") if isinstance(error, dict) else "Request failed"
    raise RuntimeError(f"{code}: {message}")


@mcp.tool(description="Return a sourced ML property valuation with confidence and model provenance.")
async def get_valuation(property_id: str) -> dict[str, Any]:
    return await _call_bridge("get_valuation", {"property_id": property_id})


@mcp.tool(description="Return the sourced investment score and ML lens drivers.")
async def get_score(
    property_id: str, weights: dict[str, float] | None = None
) -> dict[str, Any]:
    return await _call_bridge(
        "get_score", {"property_id": property_id, "weights": weights}
    )


@mcp.tool(description="Return the sourced ML forecast with prediction bands and backtest accuracy.")
async def get_forecast(
    property_id: str,
    horizon: Literal["6m", "12m", "18m", "24m"] = "12m",
) -> dict[str, Any]:
    return await _call_bridge(
        "get_forecast", {"property_id": property_id, "horizon": horizon}
    )


@mcp.tool(description="Return authoritative Philippine zoning data and numeric provenance.")
async def get_zoning(property_id: str) -> dict[str, Any]:
    return await _call_bridge("get_zoning", {"property_id": property_id})


@mcp.tool(description="Return sourced title, tax, zonal-value, and sale records.")
async def get_records(property_id: str) -> dict[str, Any]:
    return await _call_bridge("get_records", {"property_id": property_id})


@mcp.tool(description="Rank Philippine properties by sourced score, forecast, or upside.")
async def get_market_rank(
    area: str,
    metric: Literal["score", "forecast", "upside"],
) -> dict[str, Any]:
    return await _call_bridge("get_market_rank", {"area": area, "metric": metric})


def _bearer(headers: dict[bytes, bytes]) -> str | None:
    value = headers.get(b"authorization", b"").decode("latin-1")
    parts = value.split()
    return parts[1] if len(parts) == 2 and parts[0].lower() == "bearer" else None


def _request_id(headers: dict[bytes, bytes]) -> str:
    value = headers.get(b"x-request-id")
    if value is None:
        return str(uuid4())
    return value.decode("latin-1")


def _valid_request_id(value: str) -> bool:
    return 1 <= len(value) <= 64 and value[0].isalnum() and all(
        char in REQUEST_ID_CHARS for char in value
    )


def _operation(body: bytes, method: str) -> str:
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        return method
    if isinstance(payload, list):
        return "batch"
    if not isinstance(payload, dict):
        return method
    rpc_method = str(payload.get("method", method))[:128]
    if rpc_method == "tools/call":
        params = payload.get("params", {})
        if isinstance(params, dict) and isinstance(params.get("name"), str):
            return f"tools/call:{params['name']}"[:255]
    return rpc_method


def _rate_headers(request_id: str, rate: dict[str, Any] | None) -> list[tuple[bytes, bytes]]:
    output = [(b"x-request-id", request_id.encode("ascii", "ignore"))]
    if rate is None:
        return output
    output.extend(
        [
            (b"x-ratelimit-limit", str(rate["limit"]).encode()),
            (b"x-ratelimit-remaining", str(rate["remaining"]).encode()),
            (b"x-ratelimit-reset", str(rate["reset_at"]).encode()),
        ]
    )
    if rate.get("retry_after"):
        output.append((b"retry-after", str(rate["retry_after"]).encode()))
    return output


async def _json_response(
    send, status: int, payload: dict[str, Any], headers: list[tuple[bytes, bytes]]
) -> None:
    body = json.dumps(payload, separators=(",", ":")).encode()
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                *headers,
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _post_meter(raw_key: str, payload: dict[str, Any]) -> None:
    async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
        response = await client.post(
            f"{API_URL}/internal/mcp/meter",
            headers={
                "Authorization": f"Bearer {raw_key}",
                "X-Sunshine-Internal-Secret": INTERNAL_SECRET,
            },
            json=payload,
        )
    response.raise_for_status()


async def _preflight_transport(
    send,
    *,
    raw_key: str,
    request_id: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    try:
        async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
            response = await client.post(
                f"{API_URL}/internal/mcp/preflight",
                headers={
                    "Authorization": f"Bearer {raw_key}",
                    "X-Sunshine-Internal-Secret": INTERNAL_SECRET,
                },
                json=payload,
            )
    except httpx.HTTPError:
        await _json_response(
            send,
            503,
            {"error": {"code": "api_unavailable", "message": "Sunshine API is temporarily unavailable"}},
            [(b"x-request-id", request_id.encode("ascii", "ignore"))],
        )
        return None
    if not response.is_success:
        try:
            error_payload = response.json()
        except ValueError:
            error_payload = {"error": {"code": "request_failed", "message": "Request failed"}}
        error = error_payload.get("error", error_payload.get("detail", {}))
        rate = error.get("rate_limit") if isinstance(error, dict) else None
        response_request_id = (
            error.get("request_id", request_id) if isinstance(error, dict) else request_id
        )
        if isinstance(error, dict):
            error = {
                key: value
                for key, value in error.items()
                if key not in {"rate_limit", "request_id"}
            }
        else:
            error = {"code": "request_failed", "message": "Request failed"}
        await _json_response(
            send,
            response.status_code,
            {"error": error},
            _rate_headers(response_request_id, rate),
        )
        return None
    auth = response.json()
    rate = auth.pop("rate_limit")
    auth["raw_key"] = raw_key
    return auth, rate


class McpBoundary:
    """Authenticate/rate-check before and meter after every MCP transport call."""

    def __init__(self, wrapped):
        self.wrapped = wrapped

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or scope.get("path") != "/mcp":
            await self.wrapped(scope, receive, send)
            return

        started = time.perf_counter()
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        raw_key = _bearer(headers)
        supplied_request_id = _request_id(headers)
        invalid_request_id = not _valid_request_id(supplied_request_id)
        request_id = str(uuid4()) if invalid_request_id else supplied_request_id
        query_names = {
            name.lower()
            for name, _ in parse_qsl(
                scope.get("query_string", b"").decode("latin-1"), keep_blank_values=True
            )
        }
        if raw_key is None:
            await _json_response(
                send,
                401,
                {"error": {"code": "invalid_api_key", "message": "A valid Bearer API key is required"}},
                [(b"x-request-id", request_id.encode("ascii", "ignore"))],
            )
            return
        body_parts: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body_parts.append(message.get("body", b""))
            if sum(map(len, body_parts)) > MAX_BODY_BYTES:
                preflight_body = {
                    "request_id": request_id,
                    "operation": "request_too_large",
                    "method": scope.get("method", "POST"),
                }
                authorized = await _preflight_transport(
                    send,
                    raw_key=raw_key,
                    request_id=request_id,
                    payload=preflight_body,
                )
                if authorized is None:
                    return
                _, rate = authorized
                error_payload = {
                    "error": {
                        "code": "request_too_large",
                        "message": "Request body too large",
                    }
                }
                response_bytes = len(
                    json.dumps(error_payload, separators=(",", ":")).encode()
                )
                try:
                    await _post_meter(
                        raw_key,
                        {
                            **preflight_body,
                            "status_code": 413,
                            "latency_ms": max(
                                round((time.perf_counter() - started) * 1000), 0
                            ),
                            "response_bytes": response_bytes,
                        },
                    )
                except httpx.HTTPError:
                    await _json_response(
                        send,
                        503,
                        {"error": {"code": "metering_unavailable", "message": "Usage metering is temporarily unavailable"}},
                        _rate_headers(request_id, rate),
                    )
                    return
                await _json_response(
                    send,
                    413,
                    error_payload,
                    _rate_headers(request_id, rate),
                )
                return
            if not message.get("more_body", False):
                break
        body = b"".join(body_parts)
        operation = _operation(body, scope.get("method", "POST"))
        preflight_body = {
            "request_id": request_id,
            "operation": operation,
            "method": scope.get("method", "POST"),
        }
        authorized = await _preflight_transport(
            send, raw_key=raw_key, request_id=request_id, payload=preflight_body
        )
        if authorized is None:
            return
        auth, rate = authorized
        if invalid_request_id or query_names & QUERY_KEY_NAMES:
            error_code = (
                "invalid_request_id"
                if invalid_request_id
                else "query_api_key_forbidden"
            )
            error_message = (
                "X-Request-Id must be 1-64 safe ASCII characters"
                if invalid_request_id
                else "API keys are accepted only in the Authorization header"
            )
            try:
                await _post_meter(
                    raw_key,
                    {
                        **preflight_body,
                        "status_code": 400,
                        "latency_ms": max(
                            round((time.perf_counter() - started) * 1000), 0
                        ),
                        "response_bytes": 0,
                    },
                )
            except httpx.HTTPError:
                await _json_response(
                    send,
                    503,
                    {"error": {"code": "metering_unavailable", "message": "Usage metering is temporarily unavailable"}},
                    _rate_headers(request_id, rate),
                )
                return
            await _json_response(
                send,
                400,
                {"error": {"code": error_code, "message": error_message}},
                _rate_headers(request_id, rate),
            )
            return
        token = _request_auth.set(auth)
        messages: list[dict[str, Any]] = []
        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        async def buffer_send(message):
            messages.append(message)

        try:
            try:
                await self.wrapped(scope, replay_receive, buffer_send)
            except Exception:
                messages = []
                await _json_response(
                    buffer_send,
                    500,
                    {"error": {"code": "internal_error", "message": "Internal server error"}},
                    [],
                )
            status = next(
                (item["status"] for item in messages if item["type"] == "http.response.start"),
                500,
            )
            response_bytes = sum(
                len(item.get("body", b""))
                for item in messages
                if item["type"] == "http.response.body"
            )
            meter_body = {
                **preflight_body,
                "status_code": status,
                "latency_ms": max(round((time.perf_counter() - started) * 1000), 0),
                "response_bytes": response_bytes,
            }
            try:
                await _post_meter(raw_key, meter_body)
            except httpx.HTTPError:
                await _json_response(
                    send,
                    503,
                    {"error": {"code": "metering_unavailable", "message": "Usage metering is temporarily unavailable"}},
                    _rate_headers(request_id, rate),
                )
                return
            extra = _rate_headers(request_id, rate)
            for message in messages:
                if message["type"] == "http.response.start":
                    message = {
                        **message,
                        "headers": [*message.get("headers", []), *extra],
                    }
                await send(message)
        finally:
            _request_auth.reset(token)


app = McpBoundary(
    mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        max_request_body_size=MAX_BODY_BYTES,
        host="0.0.0.0",
    )
)
