<div align="center">

# Agent from Scratch · Build a Production-Grade LLM Agent by Hand

**No LangChain, no LangGraph, no AutoGen. Pure Python, evolved one step at a time — from a toy tool-calling demo into an Agent Runtime with human approval, checkpoint/resume, long-term memory, streaming observability, and circuit breakers.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/framework-none%20(no%20LangChain)-ff6b6b)](#why-its-worth-a-look)
[![Dependencies](https://img.shields.io/badge/deps-openai%20%2B%20python--dotenv-2ea44f)](pyproject.toml)
[![Code](https://img.shields.io/badge/code-~11k%20lines%20%C2%B7%2015%20stages-8a63d2)](#the-15-stage-evolution)
[![Status](https://img.shields.io/badge/status-actively%20evolving-success)](#roadmap)

**English | [简体中文](README_ZH.md)**

</div>

---

> **The pitch in one line**: Most "build your own agent" tutorials stop at `while True: tool_call()`.
> This repo does something else — it takes the 10 hard problems you actually hit in production (context blow-up, wrong tool selection, the model calling dangerous APIs, tasks dying halfway, amnesia across sessions, infinite loops burning money, zero visibility when things break…) and **implements each one from scratch, in its own runnable, diff-able stage**.

---

## Table of Contents

- [What is this project?](#what-is-this-project)
- [Why it's worth a look](#why-its-worth-a-look)
- [Capability overview](#capability-overview)
- [The 15-stage evolution](#the-15-stage-evolution)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Terminal demo (Agent11)](#terminal-demo-agent11)
- [Project structure](#project-structure)
- [Design notes](#design-notes)
- [Roadmap](#roadmap)
- [Who is this for & how to contribute](#who-is-this-for--how-to-contribute)
- [License](#license)

---

## What is this project?

A **progressive, hand-written LLM agent project for learning and reuse**. It has exactly 15 stages: from the very first `client.chat.completions.create` in `agent-1.py` to a 11-module, ~2,000-line `AgentHarness` in `agent11/`. **Every stage is the smallest possible increment over the previous one**:

- Want to understand the agent loop? Read `agent2.py` (190 lines).
- Context compression — where to split, how to summarize? `agent4.py`.
- Approval flows and a policy engine? `agent5.py` → `agent6.py`.
- Too many tools, need dynamic routing? `agent7.py`.
- Planning / reflection / output critique? `agent8.py` and `agent8_1.py`.
- Checkpoint/resume, long-term memory, streaming events, guardrails, tracing? `agent9.py` → `agent10.py` → `agent11/`.

No abstract frameworks, no magic decorators, no hundreds of transitive dependencies — **every piece of logic lives in Python you can read in one sitting**. Use it to:

1. **Learn agent engineering systematically**: read the stages in order, or `git diff` between them to watch a real runtime grow.
2. **Prepare for interviews / tech talks**: each stage maps to a common question ("How do you stop an agent from looping forever?", "What do you do when context gets too long?", "How do you stop the model picking the wrong tool?").
3. **Bootstrap your own project**: treat `agent11/` as a lightweight runtime skeleton — swap the business tools in `tools/builtin.py` and you're off.

---

## Why it's worth a look

| Typical demo | This project |
| --- | --- |
| A `while` loop that calls tools, then stops | 15 stages covering the full agent runtime lifecycle |
| Built on a framework; debugging means reading framework source | Zero framework; every line is yours to explain |
| Only the happy path | Built for failure: self-healing tool errors, arg validation, circuit breakers, rejected tools never run |
| Concatenate context until the window explodes | Auto-summarize past a threshold, anchored on `user` messages |
| Dangerous operations execute immediately | 3-level permissions + global rule chain + per-tool validators + async human approval |
| State lives only in memory | SQLite / Redis checkpoints; pause and resume across processes |
| Black box when things go wrong | Structured traces persisted + streaming event bus rendering every step |
| Untested | Strict-schema unit tests, runnable with `unittest` |

> **Design rule**: each stage introduces exactly one new concept, stays readable as a single file (until `agent11` splits it into modules), and **every stage runs on its own**.

---

## Capability overview

| Capability | First appears in | Notes |
| --- | --- | --- |
| 🔁 Agent Loop | `agent2.py` | Multi-step reasoning, parallel tool calls, `max_steps` guard, exception fallbacks |
| 💬 Multi-turn context | `agent3.py` | `Agent` class keeps full `history`, supports `clear`, rolls back failed turns |
| 🗜️ Context compression | `agent4.py` | Past threshold: split at a `user` anchor, keep last N messages + LLM summary |
| 🛡️ Human-in-the-loop | `agent5.py` | High-risk writes (booking flights / hotels) require explicit approval |
| ⚖️ Policy engine | `agent6.py` | `AUTO / CONFIRM / DENY` + `NORMAL / YOLO` modes + rule chain + validators |
| 🎯 Dynamic tool routing | `agent7.py` | Multi-domain tool pool; TF + Chinese bigram cosine similarity mounts only top-k tools |
| 🧠 Planning & reflection | `agent8.py` | `TaskPlanner` decomposition, `ToolReflector` self-healing retries, `PreOutputCritic` review |
| 📋 On-demand plan + strict schema | `agent8_1.py` | `update_plan` tool, strict JSON Schema, hard argument validation (with unit tests) |
| 💾 Checkpoint / resume | `agent9.py` | `AgentState` serialization, SQLite / Redis persistence, pause & resume |
| 📚 Long-term memory (RAG) | `agent9.py` | Vector memory store (falls back to local sparse vectors) + automatic memory extraction |
| 🌊 Async streaming event bus | `agent10.py` | `AgentEvent` stream: tokens, tools, plan, critic, guardrails, approvals |
| ⚡ Concurrent tools + timeouts | `agent10.py` | Read-only tools run via `asyncio.gather`; per-tool timeout protection |
| 🚧 Circuit breakers | `agent10.py` | Token budget, turn timeout, tool timeout, repeated-call loop detection, max steps |
| 📊 Trace observability | `agent10.py` | `trace_id`, duration, steps, tokens, tool count, guardrail status — all persisted |
| 📦 Modular packaging | `agent11/` | 1,700-line file split into 11 modules: harness / policy / tools / memory / checkpoint / cognition … |

---

## The 15-stage evolution

| Stage | File | Lines | What's new | Key idea |
| :--: | --- | --: | --- | --- |
| 0 | `agent-1.py` | 121 | First call to an OpenAI-compatible API | What raw function calling looks like |
| 1 | `agent0.py` / `agent1.py` | 143 | One tool call → feed result back → call again | A "manual agent" before there's a loop |
| 2 | `agent2.py` | 193 | **Full Agent Loop** | Parallel tool calls, unknown tools, exception handling, `max_steps` |
| 3 | `agent3.py` | 238 | **Multi-turn `Agent` class** | Persistent `history`, rollback on failure |
| 4 | `agent4.py` | 373 | **Automatic context compression** | `user` message as the golden split anchor; summary + recent messages |
| 5 | `agent5.py` | 447 | **Human-in-the-loop approval** | Intercept before booking; rejection reason goes back to the model |
| 6 | `agent6.py` | 576 | **Policy engine** | Decorator-based tool registration, `PolicyEngine`, YOLO mode, security guard rules |
| 7 | `agent7.py` | 729 | **Dynamic tool retrieval routing** | 4-domain tool pool; TF + bigram cosine scoring instead of sending every tool |
| 8 | `agent8.py` | 1070 | **Plan / reflect / critic** | Self-healing retries, pre-output review with rejection & rewrite |
| 8.5 | `agent8_1.py` | 857 | **On-demand planning + strict schema** | `update_plan`, `additionalProperties: false`, arg validation, 5 unit tests |
| 9 | `agent9.py` | 1587 | **Checkpoints + pause/resume + vector memory** | SQLite/Redis stores, async approval suspension, RAG recall |
| 10 | `agent10.py` | 1769 | **Async streaming harness** | Event bus, concurrent tools, budget/timeout/loop breakers, traces |
| 11 | `agent11/` | ~1950 | **Modular package** | 11 modules with clear roles; `AgentHarness` becomes a reusable runtime |
| 12 | `agent12/` | 🚧 WIP | **Evals / MCP client / sandbox** | Directory skeleton in place — contributions welcome (see [Roadmap](#roadmap)) |

> Reading tip: **don't skip `agent2 → agent3 → agent4`**. Those three steps are the watershed from "it runs" to "it converses" to "it survives long conversations".

---

## Architecture

How `agent11/` modules fit together (the final shape of the runtime):

```mermaid
flowchart TB
    U["👤 User input"] --> H["AgentHarness<br/>async main loop · streaming event bus"]

    H -->|"yield AgentEvent"| E["Event stream<br/>token_delta · tool_start · tool_end<br/>plan_created · critic_result<br/>guardrail_triggered · paused · completed"]

    H --> R["ToolRetriever<br/>TF + Chinese bigram cosine routing"]
    R --> T["TOOL_REGISTRY<br/>flight / hotel / weather / FX"]

    H --> P["PolicyEngine<br/>AUTO / CONFIRM / DENY"]
    P -->|"CONFIRM"| PA["⏸ Pause<br/>await human approval"]
    PA -->|"resume(approved)"| H
    P -->|"DENY"| X["Reject & feed reason back"]

    H --> C["Cognitive components<br/>TaskPlanner · ToolReflector · PreOutputCritic"]
    H --> M["Long-term memory<br/>VectorMemoryStore · MemoryExtractor"]
    H --> CK["Persistence<br/>SQLite / Redis CheckpointStore + Trace"]
    H --> G["Guardrails<br/>token budget · turn/tool timeout · loop detection"]
```

---

## Quick start

### Requirements

- Python **3.11+** (developed on 3.13)
- Any **OpenAI-compatible API**: OpenAI, DeepSeek, Qwen, Moonshot, local vLLM / Ollama, etc.
- [uv](https://docs.astral.sh/uv/) recommended for environment management

### Install

```bash
git clone https://github.com/shengjk/agent-from-scratch.git
cd agent-scratch

uv sync                      # installs only openai + python-dotenv

cp .env.example .env         # fill in your config
```

`.env` variables:

| Variable | Required | Description |
| --- | :--: | --- |
| `OPENAI_API_KEY` | ✅ | Your API key |
| `BASE_URL` | ✅ | Gateway URL, e.g. `https://api.openai.com/v1`, `https://api.deepseek.com/v1` |
| `MODEL_NAME` | ✅ | Chat model, e.g. `gpt-4o-mini`, `deepseek-chat`, `qwen-plus` (the default in code is a placeholder from the author's gateway — change it to your model) |
| `EMBEDDING_MODEL` | ⬜ | Embedding model for `agent9+` long-term memory; **leave empty to fall back to local sparse vectors, no network needed** |

### Run

**Final form (recommended first run)** — the modular `agent11`:

```bash
uv run python -m agent_scratch.agent11.main
```

**Any single-file stage** (each runs standalone, so you can feel the capability delta):

```bash
uv run python src/agent_scratch/agent2.py     # minimal agent loop
uv run python src/agent_scratch/agent4.py     # + context compression
uv run python src/agent_scratch/agent6.py     # + policy engine
uv run python src/agent_scratch/agent7.py     # + dynamic tool routing
uv run python src/agent_scratch/agent8.py     # + plan / reflect / critic
uv run python src/agent_scratch/agent9.py     # + checkpoints / resume / memory
uv run python src/agent_scratch/agent10.py    # + async streaming harness (equivalent to agent11)
```

> Not using uv? `python -m venv .venv && source .venv/bin/activate && pip install -e .`, then `python -m agent_scratch.agent11.main`.

### Tests

```bash
uv run python -m unittest discover -s tests -v
```

`tests/test_agent8_1.py` covers: strict JSON Schema validation, invalid arguments rejected, optional `null` falling back to defaults, per-turn plan reset, and rejected tools never executing.

---

## Terminal demo (Agent11)

Available commands after launch: chat normally, `thread <id>` to switch threads, `threads` to list them, `traces` for recent traces, `memories` for long-term memory, `mode` to toggle `NORMAL / YOLO`, `clear` to wipe the current thread, `exit` to quit.

A real flow involving a high-risk operation (illustrative output; exact wording depends on the model):

```text
🚀 Agent11 (modular harness: streaming bus + concurrent tools + breakers + persistence + RAG)
📌 Thread: thread_demo_1 | User: user_zhangsan

[thread_demo_1] User > Find the flight price from Beijing to Guangzhou on Dec 26, then book it for Zhang San

🧠 [Vector memory RAG] Recalled 1 cross-session memory
📝 [Plan-and-Solve] Task decomposition:
   [1] Look up the Beijing → Guangzhou flight number
   [2] Look up its ticket price
   [3] Book the flight for Zhang San
🎯 [Dynamic tool routing] 6 candidates | selected: ['get_flight_number', 'get_ticket_price', 'book_flight_ticket']
🔧 [Tool call] get_flight_number -> {"date": "2026-12-26", "departure": "北京", "destination": "广州"}
📦 [Tool result] get_flight_number -> {"flight_number": "CZ8321", "departure": "北京", "destination": "广州", "date": "2026-12-26"}
🔧 [Tool call] get_ticket_price -> {"date": "2026-12-26", "flight_number": "CZ8321"}
📦 [Tool result] get_ticket_price -> {"flight_number": "CZ8321", "date": "2026-12-26", "ticket_price": "1250元"}

🛡️ [Async approval] Tool【book_flight_ticket】 args: {"date": "2026-12-26", "flight_number": "CZ8321", "passenger_name": "张三"}
👉 Approve (y / n / exit to suspend): y

🔧 [Tool call (resumed)] book_flight_ticket -> {"date": "2026-12-26", "flight_number": "CZ8321", "passenger_name": "张三"}
📦 [Tool result] book_flight_ticket -> {"status": "success", "order_id": "FL-ORD-20261223-9988", "message": "Booked CZ8321 on 2026-12-26 for 张三; payment captured."}
🧐 [Critic] Checking completeness and truthfulness...
   [✅ Passed] Reply covers flight, price, and order result

Agent > Booked CZ8321 (Beijing → Guangzhou, Dec 26, ¥1250) for Zhang San. Order ID: FL-ORD-20261223-9988.

📊 [Trace] id=3f9c… | duration=8420ms | steps=4 | tokens=5231 | tools=3
💾 [Long-term memory] Extracted and stored 1 vector memory
```

> Choosing `exit` at an approval prompt prints "snapshot saved" — restart the process and the state is still there. That's checkpoint/resume in action.

---

## Project structure

```text
agent-scratch/
├── README.md                  # English README (this file)
├── README_ZH.md               # 简体中文说明
├── pyproject.toml             # only 2 runtime deps: openai + python-dotenv
├── .env.example               # env template
├── tests/
│   └── test_agent8_1.py       # strict schema / arg validation / plan / rejection tests
├── data/                      # local SQLite checkpoints & vector memory (gitignored)
└── src/agent_scratch/
    ├── agent-1.py             # stage 0: first call
    ├── agent0.py / agent1.py  # stage 1: single tool call
    ├── agent2.py              # stage 2: agent loop
    ├── agent3.py              # stage 3: multi-turn context
    ├── agent4.py              # stage 4: context compression
    ├── agent5.py              # stage 5: human approval
    ├── agent6.py              # stage 6: policy engine
    ├── agent7.py              # stage 7: dynamic tool routing
    ├── agent8.py              # stage 8: plan / reflect / critic
    ├── agent8_1.py            # stage 8.5: on-demand plan + strict schema
    ├── agent9.py              # stage 9: checkpoints + resume + vector memory
    ├── agent10.py             # stage 10: async streaming harness
    ├── sample_router_agent.py # alternative: front-door Router Agent selecting toolsets
    ├── agent11/               # stage 11: modular package (recommended)
    │   ├── main.py            #   CLI entry + event stream renderer
    │   ├── harness.py         #   AgentHarness core engine
    │   ├── policy.py          #   permission policy engine
    │   ├── tools/
    │   │   ├── registry.py    #   TOOL_REGISTRY + ToolRetriever
    │   │   └── builtin.py     #   built-in tools (flight / hotel / weather / FX)
    │   ├── memory.py          #   vector memory + memory extraction
    │   ├── checkpoint.py      #   SQLite / Redis checkpoints + traces
    │   ├── cognition.py       #   TaskPlanner / ToolReflector / PreOutputCritic
    │   ├── models.py          #   AgentState / AgentEvent / TraceRecord / permission enums
    │   ├── config.py          #   env vars & AsyncOpenAI client
    │   └── utils.py           #   token estimation / robust JSON extraction
    └── agent12/               # stage 12: 🚧 WIP (evals / mcp_client / sandbox pending)
```

---

## Design notes

A few things you only appreciate after building them yourself:

**1. Why anchor context compression on `user` messages?**
You can't split just anywhere — cutting between an `assistant(tool_calls)` message and its `tool` response produces an illegal message sequence. `agent4.py` walks back to the nearest `user` message as the split point, summarizes everything earlier into a single "prior conversation & established facts" summary, and keeps the most recent N messages verbatim.

**2. Too many tools, and the model picks wrong — retrieve, don't dump.**
`agent7.py`'s `ToolRetriever` builds a TF index over each tool description (Chinese unigrams + sliding bigrams included), scores the query with cosine normalization, and mounts only the top-k tool schemas. `sample_router_agent.py` shows a second approach: a cheap small model acts as a front-door Router that selects which toolsets to mount.

**3. Safety isn't an `if` — it's three layers.**
`PolicyEngine` runs the global rule chain first (`rm -rf`, `drop database`, `sudo`, etc. → DENY), then the tool's own `validator` (e.g. passenger name containing "test" → DENY), then falls back to the tool's declared permission: `AUTO` runs directly, `CONFIRM` suspends for async human approval, `DENY` blocks. **A rejected tool never executes, and the rejection reason is fed back to the model so it can pivot** — covered by a unit test.

**4. Tool failures should self-heal, not bubble up to the user.**
`ToolReflector` takes the failed args, the error message, and the original user intent, then asks the model to fix the arguments and retry (bounded by `max_tool_retries`); only if retries still fail does it report honestly. `PreOutputCritic` reviews the final answer for completeness and truthfulness, rejecting with feedback to rewrite (bounded by `max_critic_retries`).

**5. State machine + snapshots = suspend anytime, resume across processes.**
`AgentState` serializes history, plan, `pending_approval`, `pending_tool_calls`, step, tokens, etc. into SQLite (Redis implementation included). On an approval pause the state hits disk; `resume_stream(thread_id, approved=...)` restores it and continues the **pending tool calls** without re-running completed steps.

**6. Guardrails must actually hit the brakes.**
`agent10/11` ships five: per-turn token budget, turn wall-clock timeout, per-tool timeout, repeated tool-call signature detection (same call 3 times in a row ⇒ loop), and max steps. Any trigger emits `guardrail_triggered`, marks the trace `GUARDRAIL_STOPPED`, and asks the model to wrap up with what it already has instead of crashing.

**7. Memory should grow on its own.**
After each turn, `MemoryExtractor` distills durable facts/preferences from the user query and assistant reply and writes them to the vector store. Next turn (even in a different thread) recalls the top-3 semantically and injects them into context. With no embedding model configured, it degrades to local sparse vectors (TF) — zero cost, works offline.

**8. Strict schema is not decoration.**
`agent8_1.py` builds a `strict: true` schema for every tool: `additionalProperties: false`, every property in `required`, optional args typed as `["type", "null"]` — plus recursive argument validation before execution. Hallucinated extra fields get rejected instead of silently passed into your function.

---

## Roadmap

- [x] Stages 0–11: from a single API call to a modular `AgentHarness`
- [ ] **Finish `agent12/`** (directories exist, implementation pending):
  - [ ] `evals/`: task-level eval sets and regression metrics (tool-selection accuracy, task success rate, guardrail trigger rate, avg steps / tokens)
  - [ ] `mcp_client/`: MCP protocol support — dynamically register external MCP Server tools into `TOOL_REGISTRY`
  - [ ] `sandbox/`: tool execution sandbox (subprocess / resource limits / timeout isolation)
- [ ] More built-in tools and real API adapters (replacing the in-memory mock data)
- [ ] Lightweight Web UI / SSE dashboard for the event stream
- [ ] Design notes per stage ("why it's built this way") and more docs

> Want to claim any of these? Open an issue to discuss, or just send a PR.

---

## Who is this for & how to contribute

**This is for you if:**
- You can call the OpenAI SDK but want to understand what parts a *real* agent actually needs;
- You're preparing for agent-related interviews and need to explain every design trade-off;
- You're tired of framework black boxes and want a line-by-line readable, hackable runtime reference.

**Ways to contribute:**
- ⭐ **Star** this repo so more people learning agents from scratch can find it;
- 🐛 Found a bug or a design flaw? Open an issue (include stage number and repro input);
- 🔧 Claim an item from the [roadmap](#roadmap), or add stage `agent13` with a clear problem statement;
- 📝 Write up your reading notes — PRs to add links in the README are welcome.

**If this project saved you hours of digging through framework source, a Star is the best way to say thanks ⭐**

---

## License

[MIT](LICENSE) © shengjk1

---

<div align="center">
<sub>Built step by step, one agent at a time.</sub>
</div>
