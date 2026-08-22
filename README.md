# Sunshine MCP

Read-only Streamable HTTP MCP server at `POST /mcp`. Supply a Sunshine API key
as `Authorization: Bearer …`; the key must have `mcp:read` and the tool's
resource scope. Every transport request is rate-limited and metered under the
`mcp` usage surface.

Tools: `get_valuation`, `get_score`, `get_forecast`, `get_zoning`,
`get_records`, and `get_market_rank`. Responses are the complete sourced
objects returned by the corresponding Sunshine public REST reads.
