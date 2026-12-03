// Upstream-style MCP TypeScript SDK 2025.11+ registerTool(name, {description}, handler)
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";

const server = new McpServer({ name: "demo", version: "1.0.0" });

server.registerTool(
  "echo",
  {
    description: "Echo the provided message back to the caller.",
    inputSchema: {
      type: "object",
      properties: { message: { type: "string" } },
      required: ["message"],
    },
  },
  async ({ message }) => ({ content: [{ type: "text", text: message }] })
);

server.registerTool(
  "sum_numbers",
  {
    title: "Sum",
    description: "Add two numbers and return their sum.",
    inputSchema: { type: "object", properties: { a: {}, b: {} } },
  },
  async () => ({ content: [] })
);
