# Tool Configuration

Which tools are enabled by default, what each costs in context, and how to turn them on or off.

## Default Configuration

To optimize context window usage, only essential tools are enabled by default.

**Enabled by default:** `chat`, `thinkdeep`, `planner`, `consensus`, `codereview`, `precommit`, `debug`, `apilookup`, `challenge`

**Disabled by default:** `analyze`, `refactor`, `testgen`, `secaudit`, `docgen`, `tracer`

## Measured Cost

Tool descriptions are the eager channel: a client that defers schema loading (Claude Code, for one) pays tool names plus descriptions at every session start and fetches each tool's `inputSchema` per call. Character counts from `just tool-surface` and `just tool-surface-preset`, measured with no provider credentials configured (a configured provider appends its model roster to every `model` parameter, which raises the full count):

| Preset | Tools | Eager (names + descriptions) | Full (adds every `inputSchema`) |
|---|---|---|---|
| All tools (`DISABLED_TOOLS=`) | 18 | 3,373 | 42,376 |
| Shipped default (`.env.example`) | 12 | 2,126 | 22,263 |

## Enabling Additional Tools

Remove a tool from the `DISABLED_TOOLS` list to enable it.

**Option 1: Edit your `.env` file**
```bash
# Default (from .env.example)
DISABLED_TOOLS=analyze,refactor,testgen,secaudit,docgen,tracer

# Enable analyze: remove it from the list
DISABLED_TOOLS=refactor,testgen,secaudit,docgen,tracer

# Enable all tools
DISABLED_TOOLS=
```

**Option 2: Configure in MCP settings**
```json
{
  "mcpServers": {
    "pal": {
      "env": {
        "DISABLED_TOOLS": "refactor,testgen,secaudit,docgen,tracer",
        "DEFAULT_MODEL": "pro",
        "DEFAULT_THINKING_MODE_THINKDEEP": "high",
        "GEMINI_API_KEY": "your-gemini-key",
        "OPENAI_API_KEY": "your-openai-key",
        "OPENROUTER_API_KEY": "your-openrouter-key",
        "LOG_LEVEL": "INFO",
        "CONVERSATION_TIMEOUT_HOURS": "6",
        "MAX_CONVERSATION_TURNS": "50"
      }
    }
  }
}
```

**Option 3: Enable all tools**
```json
{
  "mcpServers": {
    "pal": {
      "env": {
        "DISABLED_TOOLS": ""
      }
    }
  }
}
```

**Note:** Essential tools (`version`, `listmodels`) cannot be disabled. Restart your CLI session after changing tool configuration for changes to take effect. Each enabled tool adds to context window usage, so only enable what you need.
