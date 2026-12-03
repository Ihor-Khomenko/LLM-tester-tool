// Pattern from mcp servers "everything" — ListTools returns {name, description}
// Must NOT concatenate whole-file / Static Resource garbage into descriptions.
server.setRequestHandler(ListToolsRequestSchema, async () => {
  return {
    tools: [
      {
        name: "echo",
        description: "Echoes back the input",
        inputSchema: {
          type: "object",
          properties: {
            message: { type: "string", description: "Message to echo" },
          },
          required: ["message"],
        },
      },
      {
        name: "add",
        description: "Adds two numbers",
        inputSchema: {
          type: "object",
          properties: {
            a: { type: "number" },
            b: { type: "number" },
          },
        },
      },
    ],
  };
});

// Resource definitions that must NOT become tool descriptions
const STATIC_RESOURCE = {
  name: "Static Resource",
  uri: "test://static/resource",
  description: "Unknown resource: test://static/resource/1",
};
