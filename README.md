# Multi-Agent Handoff Pattern

A reference implementation of a **human-in-the-loop, multi-agent handoff** workflow built with
[LangGraph](https://github.com/langchain-ai/langgraph), Anthropic Claude, and an asynchronous
PostgreSQL checkpointer. It demonstrates how a customer-support conversation can be routed between
specialized agents, gated by a human supervisor, and run concurrently for many users with durable,
resumable state.

---

## What it does

A customer message enters a **Billing Agent**. If the request turns out to be technical
(API errors, webhooks, hardware), the Billing Agent calls a structured handoff tool. Rather than
transferring blindly, the graph **interrupts and waits for a human supervisor** to approve or reject
the cross-agent handoff. On approval, control passes to a **Technical Support Agent**; on rejection,
control returns to the Billing Agent with the supervisor's feedback.

All conversation state is persisted to PostgreSQL, so each interrupted thread can be resumed later,
and multiple user sessions run concurrently on the asyncio event loop.

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> BA[Billing Agent<br/>billing_agent_node]

    BA -->|no tool call| END1([Turn ends / awaits user])
    BA -->|calls transfer_to_technical_support| HRG{Human Review Gate<br/>interrupt}

    HRG -.->|interrupt surfaced to client| PAUSE[[Graph pauses<br/>state checkpointed]]
    PAUSE -.->|Command resume| HRG

    HRG -->|action = approve| TA[Tech Agent<br/>tech_agent_node]
    HRG -->|action = reject| BA

    TA --> END2([Turn ends])

    subgraph Persistence
        CP[(AsyncPostgresSaver<br/>PostgreSQL)]
    end

    BA -. checkpoint .-> CP
    HRG -. checkpoint .-> CP
    TA  -. checkpoint .-> CP
```

### Concurrency model

```
                          asyncio event loop (Python 3.11+)
                                       │
            ┌──────────────────────────┼──────────────────────────┐
            ▼                                                      ▼
   handle_user_request("session_user_A")            handle_user_request("session_user_B")
            │  app.astream(...)                                    │  app.astream(...)
            ▼                                                      ▼
   ┌─────────────────┐                                   ┌─────────────────┐
   │ billing → ...   │                                   │ billing → gate  │
   │ (resolved)      │                                   │ (interrupted)   │
   └────────┬────────┘                                   └────────┬────────┘
            │                                                     │
            └───────────────► AsyncConnectionPool (max_size=10) ◄─┘
                                       │
                                       ▼
                              PostgreSQL checkpoints
                          (isolated per thread_id)
```

Each user is an independent **thread** keyed by `thread_id` in the run config. State never leaks
between sessions, and a paused (interrupted) thread is fully durable in Postgres until resumed.

---

## Components

| File | Responsibility |
|------|----------------|
| `asynch_graph.py` | Defines the agent state, the handoff tool, the three nodes, and assembles the `StateGraph`. |
| `main.py` | Opens the async Postgres pool, provisions the checkpointer, compiles the graph, and fires concurrent user sessions. |
| `requirements.txt` | Pinned dependencies (frozen from the working environment). |
| `.env` | Model names and `ANTHROPIC_API_KEY`. |

### Graph state

```python
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    active_agent: str
    pending_transfer_payload: Optional[dict]
```

### Nodes

- **`billing_agent_node`** — Claude bound to the `transfer_to_technical_support` tool. Decides whether
  to answer directly or hand off.
- **`human_review_gate`** *(async)* — Calls `interrupt()` to surface the proposed handoff payload to a
  human and pause the graph. Routes to `tech_agent` on approval, back to `billing_agent` on rejection.
- **`tech_agent_node`** — Claude acting as a technical support engineer once a handoff is approved.

### Handoff tool

`transfer_to_technical_support` is a structured tool (`TechnicalTransferPayload`) that captures the
`issue_category`, `urgency`, and `technical_summary`, then returns a `Command(goto="human_review_gate")`
so the LLM's decision drives graph navigation.

---

## Requirements

> [!IMPORTANT]
> **Python 3.11 or newer is required.** LangGraph's `interrupt()` / `get_config()` rely on
> `contextvars` propagating across `asyncio` tasks, which is only available in Python ≥ 3.11. On
> Python 3.9/3.10 the human-review gate raises `RuntimeError: Called get_config outside of a
> runnable context` under `astream()`. This is a documented LangGraph limitation, not a bug in this
> project.

- Python ≥ 3.11
- A running PostgreSQL instance (default DSN points at `localhost:5432`)
- An Anthropic API key

---

## Setup

```bash
# 1. Create the virtual environment on Python 3.11+
python3.11 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cat > .env <<'EOF'
ANTHROPIC_API_KEY=sk-ant-...
REASONING_MODEL_NAME=claude-opus-4-8
SIMPLE_LOOKUP_MODEL_NAME=claude-haiku-4-5-20251001
EOF

# 4. Make sure Postgres is reachable (adjust DB_URI in main.py if needed)
#    postgresql://username:password@localhost:5432/agent_database
```

The checkpointer provisions its own tables on first run via `await checkpointer.setup()`.

---

## Running

```bash
python main.py
```

Expected output (abbreviated):

```
[session_user_A] Starting async stream...
[session_user_B] Starting async stream...
[session_user_B] State Event: ['billing_agent']
[session_user_B] State Event: ['__interrupt__']     ← technical request paused at human-review gate
[session_user_A] State Event: ['billing_agent']     ← pure billing request, resolved, no handoff
```

`session_user_B` (a webhook 500 error) is classified as technical and pauses at the review gate.
`session_user_A` (a credit-card change) is handled by billing directly.

---

## Resuming an interrupted handoff

When the graph hits `interrupt()`, it emits an `__interrupt__` event and persists state. To approve or
reject, resume the **same `thread_id`** with a `Command`:

```python
from langgraph.types import Command

config = {"configurable": {"thread_id": "session_user_B"}}

# Approve the handoff
async for event in app.astream(Command(resume={"action": "approve"}), config=config,
                               stream_mode="updates"):
    print(event)

# ...or reject with feedback
# Command(resume={"action": "reject", "feedback": "Needs more detail before transfer."})
```

The gate reads `human_decision.get("action")` and routes accordingly.

---

## Future recommendations

**Human-in-the-loop UX**
- Replace the programmatic `Command(resume=...)` with a real supervisor surface (web dashboard, Slack
  approval, or a CLI prompt) that renders the `metadata_to_review` payload and collects the decision.
- Add a timeout / escalation path so handoffs don't sit pending indefinitely.

**Agent capabilities**
- Give `tech_agent` and `billing_agent` real tools (order lookup, ticket creation, knowledge-base
  search) instead of pure LLM responses.
- Support **return handoffs** (tech → billing) and multi-hop routing, with loop guards to prevent
  ping-ponging.
- Use the currently-unused `SIMPLE_LOOKUP_MODEL_NAME` for cheap classification/routing and reserve the
  reasoning model for the agents that need it.

**Robustness & operations**
- Wrap LLM and DB calls with retries, timeouts, and circuit breakers; surface failures as graph state
  rather than uncaught exceptions.
- Add structured logging / tracing (e.g. LangSmith or OpenTelemetry) keyed by `thread_id`.
- Move the `DB_URI` and pool sizing into environment variables / settings; never commit credentials.
- Add health checks and graceful shutdown for the `AsyncConnectionPool`.

**State & data**
- Define a retention / archival policy for checkpoints and add a cleanup job for stale threads.
- Add schema versioning for `AgentState` so payload changes don't break replay of old checkpoints.

**Testing & quality**
- Unit-test each node with mocked LLM responses; integration-test the interrupt/resume cycle against a
  disposable Postgres (e.g. testcontainers).
- Add an evaluation harness that checks routing accuracy (billing vs. technical) on a labeled set.

**Packaging**
- Add a `pyproject.toml` and pin a clean, minimal dependency set (the current `requirements.txt` was
  frozen from a mixed environment and includes packages the app doesn't import).
- Provide a `docker-compose.yml` bundling the app with Postgres for one-command local startup.

---

## Tech stack

- **Orchestration:** LangGraph `0.6.x` (`StateGraph`, `Command`, `interrupt`)
- **LLM:** Anthropic Claude via `langchain-anthropic`
- **Persistence:** `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`) over `psycopg` 3 + async pool
- **Runtime:** Python 3.11+, `asyncio`
