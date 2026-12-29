---
name: write-deepeval-test
description: Write or extend a DeepEval test in evals/ for this repo's agents (tool agent, RAG agent, chatbot). Use when asked to add an eval, pick a metric, add goldens, or debug a failing or erroring eval.
---

# Writing a DeepEval test in this repo

Follow the existing files in `evals/`. Copy the closest one instead of inventing a new structure.

## 1. Pick the metric from what you want to prove

| Question | Metric | Needs on the golden/trace |
|---|---|---|
| Did the agent finish the user's task? | `TaskCompletionMetric` | nothing extra |
| Did it call the right tools? | `ToolCorrectnessMetric` | `expected_tools=[ToolCall(name=...)]` |
| Is the reply on-topic? | `AnswerRelevancyMetric` | nothing extra |
| Did it follow the system prompt? | `PromptAlignmentMetric` | `prompt_instructions=[...]` |
| Was the path efficient (no loops)? | `StepEfficiencyMetric` | nothing extra |
| Does it match a known answer? | `GEval` | `expected_output` |
| RAG: grounded in retrieved text? | `FaithfulnessMetric` | `retrieval_context` (set by `rag_agent.py`) |
| RAG: right chunks, ranked well? | `ContextualPrecisionMetric` / `ContextualRecallMetric` | `expected_output` + `retrieval_context` |
| Multi-turn memory, relevance, completeness | `KnowledgeRetentionMetric`, `TurnRelevancyMetric`, `ConversationCompletenessMetric`, `ConversationalGEval` | `ConversationalTestCase` |
| Safety | `BiasMetric`, `ToxicityMetric`, `PIILeakageMetric` | nothing extra |

`ToolCorrectnessMetric` cannot be used with `ConversationalTestCase`. For chatbot tool quality, use `ConversationalGEval` with `MultiTurnParams.TOOLS_CALLED`.

## 2. Hard rules

- **The judge is local.** Define `judge = OllamaModel(model="llama3.1:8b", temperature=0)` and pass `model=judge` to **every** metric, including `GEval`, `ToolCorrectnessMetric` and the safety metrics. A metric without `model=` silently falls back to OpenAI and fails without a key. Never write `model="gpt-..."`.
- **Never use `ChatOllama` as a metric model.** DeepEval needs `deepeval.models.OllamaModel` (or another `DeepEvalBaseLLM`).
- **`sys.path.insert(...)` goes before importing from the repo root** (`agent_instrumented`, `rag_agent`, `chatbot`).
- **Tool agents need an `@observe` wrapper.** `TaskCompletionMetric` and `StepEfficiencyMetric` judge the trace, not just input and output. Wrap the agent:
  ```python
  @observe(name="support_agent")
  def support_agent(user_input: str) -> str:
      golden = get_current_golden()
      if golden and golden.expected_output:
          update_current_trace(expected_output=golden.expected_output)
      if golden and golden.expected_tools:
          update_current_trace(expected_tools=golden.expected_tools)
      return _support_agent(user_input)
  ```
  DeepEval reads `expected_output`, `expected_tools` and `retrieval_context` from the trace, so copy them from the golden with `update_current_trace`.
- **RAG evals run sequentially.** Use `evals_iterator(..., async_config=AsyncConfig(run_async=False))` and set `DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE` high, as in `test_rag_agent.py`. Local Ollama serves one request at a time.
- **Chatbot evals use `evaluate()`, not `evals_iterator()`.** Build `Turn(role=..., content=...)` lists from `chatbot.chat(...)`.
- **Agent under test is `qwen2.5:7b`; judge is `llama3.1:8b`.** Ollama must be running with both models pulled (plus `nomic-embed-text` for RAG).

## 3. Writing good goldens (the QA part)

- Cover happy path, not-found (`ORD-9999`), wrong category, multi-step (order status then refund), and ambiguous or out-of-scope input.
- Use facts that exist in the data: orders in `agent_instrumented.py`, policies in `policies.txt`. Take `expected_output` from the data, never from what the agent happened to say.
- One behaviour per golden, so a failure points at one cause.
- Keep thresholds realistic for an 8B judge (0.5–0.8). Don't lower a threshold to make a test pass. Investigate the reply instead.

## 4. Template

```python
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import TaskCompletionMetric
from deepeval.models import OllamaModel
from deepeval.tracing import observe, update_current_trace

from agent_instrumented import support_agent as _support_agent


@observe(name="support_agent")
def support_agent(user_input: str) -> str:
    return _support_agent(user_input)


judge = OllamaModel(model="llama3.1:8b", temperature=0)
task_completion = TaskCompletionMetric(threshold=0.7, model=judge)

dataset = EvaluationDataset(goldens=[
    Golden(input="Where is my order ORD-1042?"),
])

for golden in dataset.evals_iterator(metrics=[task_completion]):
    print(support_agent(golden.input))
```

## 5. When an eval fails or errors

1. **Look at the agent's reply first.** Print it. Small models often skip a tool or answer from memory. That is a real failure, not a judge bug.
2. Tool not called, or a loop (`GraphRecursionError`): tighten the system prompt in `agent_instrumented.py` or try a different `qwen2.5` or `llama3.1` size.
3. Judge returns invalid JSON or times out: rerun once, shorten the prompt or context, or raise the timeout. Don't change the metric.
4. `ModuleNotFoundError` for `mcp`: the MCP server must run under the same venv (`sys.executable`). Activate `.venv`.
5. Connection refused: start Ollama and check `ollama list`.
6. Report the result with its score and the judge's reason, not just pass or fail.
