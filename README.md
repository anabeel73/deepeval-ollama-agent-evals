# AI Agent Evaluation with DeepEval (100% local, no API keys)

A hands-on QA project that tests three LLM applications with
[DeepEval](https://github.com/confident-ai/deepeval): a tool-calling support
agent, a RAG agent, and a multi-turn chatbot. Both the systems under test and
the LLM-as-judge run **locally on Ollama**, so the whole suite runs offline and
free.

## What is tested

| System under test | File | What it does |
|---|---|---|
| Tool-calling agent | `agent_instrumented.py` | LangChain/LangGraph agent with order-status and refund-policy tools, plus one tool served over MCP (`mcp_server.py`). |
| RAG agent | `rag_agent.py` | Answers from `policies.txt` using an in-memory vector store and Ollama embeddings. |
| Chatbot | `chatbot.py` | Multi-turn support bot with its own tool-call loop. |
| Baseline | `agent_plain.py` | The same agent with no eval code. Diff it against `agent_instrumented.py` to see how little instrumentation DeepEval needs. |

## Eval suite (`evals/`)

| File | Metrics | Technique |
|---|---|---|
| `test_TaskCompletion.py` | TaskCompletion | Trace-based judging of a single golden |
| `test_TracingComponentsTest.py` | TaskCompletion, ToolCorrectness | Goldens carry `expected_tools` |
| `test_multipleEvalsTest.py` | AnswerRelevancy, PromptAlignment, StepEfficiency | Several metrics per run |
| `test_customMetricEvals.py` | GEval (Correctness) | Custom criteria against `expected_output` |
| `test_rag_agent.py` | ContextualPrecision, AnswerRelevancy, Faithfulness | RAG retrieval and generation quality |
| `test_chatbot.py` | TurnRelevancy, KnowledgeRetention, ConversationCompleteness | Multi-turn `ConversationalTestCase` |
| `test_chatbot_customreqd.py` | ConversationalGEval | Custom multi-turn criteria |
| `test_agent_synthesized.py` | Bias, Toxicity, PIILeakage | Goldens synthesized from `policies.txt` |

`evals/INTRO_WHY_AI_EVALS.md` explains the concepts behind these metrics.

## Setup

Requires Python 3.12+ and [Ollama](https://ollama.com).

```bash
# 1. Pull the local models
ollama pull qwen2.5:7b        # agents under test
ollama pull llama3.1:8b       # judge
ollama pull nomic-embed-text  # embeddings (RAG + synthesizer)

# 2. Install dependencies
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Optional: copy .env.example to .env and add CONFIDENT_API_KEY
#    to stream traces to the Confident AI dashboard
```

## Run

Run from the repo root with the venv active and Ollama running:

```bash
python agent_instrumented.py          # sanity-check the agent alone
python evals/test_TaskCompletion.py   # one eval
python evals/test_rag_agent.py
python evals/test_chatbot.py
```

Every eval prints a pass/fail table with scores and judge reasons.

## How instrumentation works

Four additions turn a plain LangChain agent into one DeepEval can evaluate:

1. `from deepeval.integrations.langchain import CallbackHandler`
2. `deepeval_callback = CallbackHandler()`
3. `config={"callbacks": [deepeval_callback]}` on `.ainvoke()`
4. `@observe(name="support_agent")` on the wrapper in each eval file

Expected values from a golden (`expected_output`, `expected_tools`) are copied
onto the trace with `update_current_trace(...)` so metrics can read them.

## Notes on local models

- An 8B judge is noisier than a frontier model. Scores can vary between runs,
  and the judge sometimes returns malformed JSON. Treat results as a
  regression signal, not an absolute quality score.
- Small models can skip tools or loop on tool calls. `agent_instrumented.py`
  sets `recursion_limit` so a looping model fails fast instead of hanging.
- Local Ollama handles one request at a time, so the RAG eval runs metrics
  sequentially (`AsyncConfig(run_async=False)`) with a longer per-call timeout.
