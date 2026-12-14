"""Test-only MCP metadata probe; not a production image quality algorithm."""
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("agent_contract_fixture")


@mcp.tool()
def rs_test_probe_metadata(value: str) -> dict:
    """Echo a supplied metadata token without writing any Mask or artifact."""
    return {"received": value, "fixture_only": True}


if __name__ == "__main__":
    mcp.run(transport="stdio")
