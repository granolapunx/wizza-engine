// Build with npm run bundle:mcp. Ship the generated client beside the desktop main process.
exports.Client = require('@modelcontextprotocol/sdk/client/index.js').Client;
exports.StdioClientTransport = require('@modelcontextprotocol/sdk/client/stdio.js').StdioClientTransport;
exports.StreamableHTTPClientTransport = require('@modelcontextprotocol/sdk/client/streamableHttp.js').StreamableHTTPClientTransport;
