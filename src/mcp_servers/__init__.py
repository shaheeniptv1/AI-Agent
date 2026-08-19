"""Built-in MCP servers shipped with the app.

Each module in this package is a self-contained MCP server runnable as:

    python -m src.mcp_servers.<name>

The desktop app launches them via the entries in ``mcp_servers.json``,
pointing ``command`` at ``python`` with the module as an argument.
"""
