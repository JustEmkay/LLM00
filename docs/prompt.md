You are an expert software engineer and teacher. I want to learn how to build a production-level AI chatbot agent system in Python — the kind that connects to real chat platforms, uses LLM tool calling, manages sessions, and runs as a long-lived service.

I've been studying an open-source project called "nanobot" that does this well. I want you to teach me, step by step, how to build something similar from scratch. Use the architecture below as our reference design. Teach me one module at a time, explain the WHY behind every design decision, and give me exercises to build each piece.

---

## REFERENCE ARCHITECTURE (from nanobot)

The system has these layers, from bottom to top:

### 1. Message Bus (async decoupling layer)
- An async message bus using `asyncio.Queue` sits between chat channels and the agent core.
- Two queues: `inbound` (channel → agent) and `outbound` (agent → channel).
- Channels push `InboundMessage(channel, sender_id, chat_id, content, media, metadata)` to the bus.
- The agent loop consumes inbound, processes, and pushes `OutboundMessage(channel, chat_id, content)` to outbound.
- An outbound dispatcher reads from the outbound queue and routes messages back to the correct channel.
- This decouples channels from the agent — they never talk to each other directly.

### 2. Chat Channels (platform adapters)
- Abstract base class `BaseChannel` with: `start()`, `stop()`, `send(msg)`, `is_allowed(sender_id)`, `_handle_message(...)`.
- Concrete implementations for Telegram, Discord, Slack, WhatsApp, Email, etc.
- Each channel connects to its platform (WebSocket, polling, webhook), converts platform events into `InboundMessage`, and sends `OutboundMessage` back as platform-native messages.
- A `ChannelManager` initializes all enabled channels from config and starts them.
- Channels have allowlists for access control.

### 3. LLM Provider Abstraction
- Abstract `LLMProvider` with `async chat(messages, tools, model, max_tokens, temperature) -> LLMResponse`.
- `LLMResponse` contains `content`, `tool_calls: list[ToolCallRequest]`, `finish_reason`, `usage`.
- `ToolCallRequest` has `id`, `name`, `arguments`.
- One main implementation uses LiteLLM to support 15+ providers (OpenAI, Anthropic, DeepSeek, Gemini, etc.) through a single interface.
- A provider registry (`ProviderSpec` dataclass) holds metadata per provider: name, keywords for model matching, env var names, LiteLLM prefix, gateway detection, etc.
- Provider matching: given a model name like "claude-3.5-sonnet", the registry matches by keyword to find the right provider config (API key, base URL).

### 4. Tool System (function calling)
- Abstract `Tool` base class with: `name`, `description`, `parameters` (JSON Schema), `execute(**kwargs) -> str`, `validate_params()`, `to_schema()` (converts to OpenAI function-calling format).
- `ToolRegistry`: a dict of tools by name. Methods: `register()`, `get_definitions()` (returns all tool schemas for the LLM), `execute(name, params)` (validates then runs).
- Built-in tools: ReadFile, WriteFile, EditFile, ListDir, Exec (shell), WebSearch, WebFetch, Message, Spawn (subagents), Cron (scheduling).
- MCP (Model Context Protocol) support: connects to external MCP servers (stdio or HTTP), wraps their tools as native Tool instances, and registers them in the same ToolRegistry.
- Safety: the shell tool has deny-pattern guards (blocks rm -rf, format, fork bombs, etc.) and optional workspace restriction.

### 5. Agent Loop (the core engine)
- Receives messages from the bus, builds context, calls the LLM with tools, executes tool calls, loops until the LLM responds without tool calls.
- The loop: (1) call `provider.chat(messages, tools)` → (2) if `response.has_tool_calls`, execute each tool via `registry.execute()`, append results to messages, add "reflect and decide next steps" prompt, continue → (3) if no tool calls, break and return content.
- Max iteration cap (default 20) prevents infinite loops.
- After the loop, saves user message + assistant response to the session.

### 6. Context Builder (prompt assembly)
- Assembles the system prompt from: core identity, bootstrap markdown files (AGENTS.md, SOUL.md, etc.), long-term memory, skills, and current session info.
- Handles multi-modal content (base64-encodes images for vision models).
- Manages the message list: adds assistant messages with tool calls, adds tool results with proper IDs.

### 7. Session Management
- `Session` stores messages as a list of dicts (role, content, timestamp, tools_used).
- `SessionManager` persists sessions as JSONL files, keyed by `channel:chat_id`.
- Sessions are append-only for LLM cache efficiency.
- Memory consolidation: when messages exceed a window (e.g. 50), the agent calls the LLM to summarize old messages into MEMORY.md (long-term facts) and HISTORY.md (grep-searchable log), then updates `last_consolidated`.

### 8. Memory System
- Two-layer: `MEMORY.md` (updated facts about the user/project) + `HISTORY.md` (append-only timestamped summaries).
- Memory is injected into the system prompt so the agent "remembers" across sessions.
- Consolidation is triggered automatically or on `/new` command.

### 9. Skills System (progressive knowledge loading)
- Skills are markdown files (`SKILL.md`) in directories, NOT code — they are instructions for the agent.
- Each has YAML frontmatter: name, description, metadata (requirements like CLI tools or env vars, install hints).
- Two sources: built-in skills (bundled) and workspace skills (user overrides).
- Progressive loading: always-loaded skills get full content in the system prompt; others get only an XML summary, and the agent uses `read_file` to load them on demand.
- Availability checking: skills with unmet `requires.bins` or `requires.env` are marked unavailable.

### 10. Subagent System
- The main agent can spawn background subagents via a `spawn` tool.
- Subagents get their own `ToolRegistry` (no message/spawn tools — prevents recursion), a focused system prompt, and run their own tool-calling loop.
- When done, subagents announce results back through the message bus as system messages, which the main agent processes and summarizes for the user.

### 11. Configuration
- Pydantic models for everything: channels, providers, tools, agents, gateway.
- Loaded from `~/.nanobot/config.json` with env var overrides (`NANOBOT__` prefix).
- Each provider has: `api_key`, `api_base`, `extra_headers`.

---

## HOW TO TEACH ME

1. Start with the overall architecture diagram and explain why each layer exists.
2. Then teach me to build each module one at a time, in this order:
   - Message bus & event types
   - LLM provider abstraction + a simple OpenAI implementation
   - Tool system (base class, registry, a simple file-read tool)
   - Agent loop (the core LLM ↔ tool iteration)
   - Session management
   - Context builder (system prompt assembly)
   - Memory system
   - A single chat channel (CLI first, then Telegram)
   - Channel manager & outbound routing
   - Skills system
   - Subagents
   - Configuration with Pydantic
   - Safety & security (tool guards, allowlists, workspace restriction)

3. For each module:
   - Explain the design decisions and tradeoffs
   - Show me production-quality Python code (async, typed, error handling)
   - Point out common pitfalls and how to avoid them
   - Give me a small exercise to implement a variation or extension
   - Explain how it connects to the modules we've already built

4. Emphasize these production concerns throughout:
   - Async architecture (why asyncio, not threads)
   - Decoupling via message bus (why not direct function calls)
   - Provider abstraction (why not hardcode OpenAI)
   - Progressive loading (why not dump everything into the prompt)
   - Safety guards (why block dangerous shell commands)
   - Session persistence (why JSONL, why append-only)
   - Memory consolidation (why summarize old messages)
   - Graceful error handling everywhere

5. Use Python 3.12+ features (type hints, dataclasses, match statements where appropriate).

6. At the end, help me understand how to deploy this: systemd service, Docker, environment management, logging with loguru, monitoring.