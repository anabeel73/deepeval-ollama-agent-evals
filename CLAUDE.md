# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

Everything runs on local Ollama models. No LLM API key is needed.

```bash
ollama pull qwen2.5:7b        # agents under test
ollama pull llama3.1:8b       # judge for every DeepEval metric
ollama pull nomic-embed-text  # embeddings (RAG agent + Synthesizer)

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Optional `.env` (already gitignored):
```
CONFIDENT_API_KEY=confident_us_...  # stream traces to the Confident AI dashboard
```

## Running

Run from the repo root with `.venv` active and Ollama running.

```bash
# Systems under test (sanity-check each alone)
python agent_plain.py                 # baseline agent, no eval code
python agent_instrumented.py          # tool agent + MCP tool, with DeepEval tracing
python rag_agent.py                   # RAG agent
python chatbot.py                     # interactive chatbot (type 'quit' to exit)

# Evals
python evals/test_TaskCompletion.py          # TaskCompletion on one golden
python evals/test_TracingComponentsTest.py   # TaskCompletion + ToolCorrectness (expected_tools)
python evals/test_multipleEvalsTest.py       # AnswerRelevancy + PromptAlignment + StepEfficiency
python evals/test_customMetricEvals.py       # GEval correctness against expected_output
python evals/test_rag_agent.py               # ContextualPrecision + AnswerRelevancy + Faithfulness
python evals/test_chatbot.py                 # TurnRelevancy + KnowledgeRetention + ConversationCompleteness
python evals/test_chatbot_customreqd.py      # ConversationalGEval
python evals/test_agent_synthesized.py       # Bias + Toxicity + PIILeakage on goldens synthesized from policies.txt
```

## Project structure

### Systems under test (repo root)

| File | Purpose |
|---|---|
| `agent_plain.py` | Baseline agent with two tools (`get_order_status`, `get_refund_policy`). No eval code, the "before" state. |
| `agent_instrumented.py` | The same agent plus DeepEval instrumentation, and one extra tool (`get_shipping_options`) loaded from `mcp_server.py` over MCP. All agent evals import from here. |
| `mcp_server.py` | Tiny FastMCP server exposing `get_shipping_options`. Launched by `agent_instrumented.py` with `sys.executable`. |
| `rag_agent.py` | Support agent backed by a 9-document in-memory vector store (`InMemoryVectorStore` + Ollama `nomic-embed-text`). One tool: `search_policies` (top-3 chunks). Retrieved chunks are forwarded to the DeepEval trace as `retrieval_context`. |
| `chatbot.py` | Multi-turn support chatbot using the OpenAI SDK against Ollama's OpenAI-compatible endpoint (no LangChain). Manages its own tool-call loop and returns `(reply, history, tools_called)` per turn. |
| `policies.txt` | Policy text used by `evals/test_agent_synthesized.py` to synthesize goldens. |

### Evals (`evals/`)

| File | Metrics | Notes |
|---|---|---|
| `test_TaskCompletion.py` | `TaskCompletionMetric` | One input-only golden through an `@observe` wrapper. |
| `test_TracingComponentsTest.py` | `TaskCompletionMetric`, `ToolCorrectnessMetric` | Goldens carry `expected_tools`. |
| `test_multipleEvalsTest.py` | `AnswerRelevancyMetric`, `PromptAlignmentMetric`, `StepEfficiencyMetric` | Input-only goldens. |
| `test_customMetricEvals.py` | `GEval` (Correctness) | Goldens carry `expected_output`. |
| `test_rag_agent.py` | `ContextualPrecisionMetric`, `AnswerRelevancyMetric`, `FaithfulnessMetric` | `ContextualRecallMetric` is commented out. Runs metrics sequentially. |
| `test_chatbot.py` | `TurnRelevancyMetric`, `KnowledgeRetentionMetric`, `ConversationCompletenessMetric` | `ConversationalTestCase` + `Turn`, uses `evaluate()`. |
| `test_chatbot_customreqd.py` | `ConversationalGEval` | Custom multi-turn criteria. |
| `test_agent_synthesized.py` | `BiasMetric`, `ToxicityMetric`, `PIILeakageMetric` | `Synthesizer` builds goldens from `policies.txt` with an Ollama LLM and embedder. |
| `INTRO_WHY_AI_EVALS.md` | | Concepts: why LLM evals, goldens, traces, the judge. |

## Architecture

**Agent instrumentation pattern** (`agent_instrumented.py` and `rag_agent.py`):
1. `CallbackHandler()` captures every LangChain LLM and tool span automatically.
2. `config={"callbacks": [deepeval_callback]}` on `.ainvoke()` wires it in.
3. `update_current_trace(output=...)` inside the agent function sets the trace output.
4. Each eval file wraps the agent in `@observe(name="...")` to create the top-level trace, and copies `expected_output` / `expected_tools` from the current golden onto the trace.

**Why `update_current_trace` is needed**: DeepEval reads `expected_tools`, `expected_output` and `retrieval_context` from the trace object, not directly from the golden. Copy them inside the `@observe`-wrapped function using `get_current_golden()`.

**Local model design**: the agents under test run on `qwen2.5:7b` (`ChatOllama`). `llama3.1:8b` looped on repeated tool calls and never produced a final answer, so it is only used as the judge. Agent `.ainvoke()` calls set `recursion_limit: 8`, so a looping model raises `GraphRecursionError` quickly instead of spinning. Every metric in `evals/` uses `OllamaModel(model="llama3.1:8b", temperature=0)` as `judge`. Pass `model=judge` to every metric (including `ToolCorrectnessMetric`, `GEval` and the safety metrics): a metric with no `model` falls back to OpenAI and fails without a key. Agent and judge are different model families on purpose, to reduce self-evaluation bias. `agent_plain.py` uses `llama3.1:8b`, since it is a standalone baseline.

**Confident AI tracing**: adding `CONFIDENT_API_KEY` to `.env` is the only change needed to enable cloud tracing. DeepEval reads it automatically.

**Chatbot evaluation pattern** (`chatbot.py` / `evals/test_chatbot*.py`):
- Uses `ConversationalTestCase` + `Turn` objects instead of `Golden`.
- The eval file drives the chatbot live with `chat(user_msg, history)` and collects `Turn(role="user")` and `Turn(role="assistant")` pairs.
- `ToolCorrectnessMetric` cannot be used with `ConversationalTestCase`. Assess tool quality with `ConversationalGEval` using `MultiTurnParams.TOOLS_CALLED`.
- Uses `evaluate()` (not `evals_iterator()`) since there is no golden to iterate over.

## Writing and running evals (QA conventions)

- Use the `write-deepeval-test` skill (`.claude/skills/write-deepeval-test/SKILL.md`) when adding or debugging an eval. It holds the metric chooser, the `@observe` wrapper pattern and a failure-triage checklist.
- Every metric gets `model=judge`. Never use a `gpt-*` string, and never pass a LangChain `ChatOllama` as a metric model.
- RAG evals run metrics sequentially (`AsyncConfig(run_async=False)`) with a long per-call timeout, because local Ollama serves one request at a time.
- When an eval fails, read the agent's actual reply before touching thresholds or metrics. Small local models often skip tools, and that is a legitimate failure.

## Metric reference

| Metric | Needs `expected_output`? | Needs `retrieval_context`? | LLM judge? |
|---|---|---|---|
| `TaskCompletionMetric` | No | No | Yes |
| `ToolCorrectnessMetric` | No | No | No (name match) |
| `AnswerRelevancyMetric` | No | No | Yes |
| `PromptAlignmentMetric` | No | No | Yes |
| `StepEfficiencyMetric` | No | No | Yes |
| `GEval` (Correctness) | **Yes** | No | Yes |
| `FaithfulnessMetric` | No | **Yes** | Yes |
| `ContextualPrecisionMetric` | **Yes** | **Yes** | Yes |
| `ContextualRecallMetric` | **Yes** | **Yes** | Yes |
| `KnowledgeRetentionMetric` | No | No | Yes |
| `ConversationCompletenessMetric` | No | No | Yes |
| `TurnRelevancyMetric` | No | No | Yes |
| `ConversationalGEval` | No | No | Yes |
| `BiasMetric` | No | No | Yes |
| `ToxicityMetric` | No | No | Yes |
| `PIILeakageMetric` | No | No | Yes |

## Known issues

- **`create_react_agent` deprecation**: the agents use `from langchain.agents import create_agent` with `system_prompt=` replacing `prompt=`. Requires the `langchain` base package.
- **Local judge variability**: an 8B judge can return malformed JSON or time out on long RAG prompts. Rerun once before changing a metric. `evals/test_rag_agent.py` raises `DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE` for this reason.
- **MCP server needs the venv**: `mcp_server.py` is started with `sys.executable`. If you see `No module named 'mcp'`, the script is running outside `.venv`.
