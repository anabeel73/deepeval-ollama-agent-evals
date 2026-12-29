#Contextual Precision -< Groundtruth (Expected output)
#50%
# 5 docs  - LLM(

#Recall - 10 docs-> Top 2 documents = 30% noise
import os
import sys

# A local 8B judge can take well over DeepEval's default 88.5s per call on long RAG prompts.
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")

sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )
from deepeval.contextvars import get_current_golden
from deepeval.dataset import Golden, EvaluationDataset
from deepeval.evaluate.configs import AsyncConfig
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric, AnswerRelevancyMetric, \
    FaithfulnessMetric
from deepeval.models import OllamaModel
from deepeval.tracing import observe, update_current_trace

from rag_agent import rag_support_agent as _rag_support_agent

@observe(name="rag_support_agent" )
def rag_support_agent(user_input: str) -> str:
    golden = get_current_golden()
    if golden:
        if golden.expected_output:
            update_current_trace( expected_output=golden.expected_output )
    return _rag_support_agent(user_input)


dataset = EvaluationDataset(goldens = [

    Golden(
        input = "What is the return policy for electronics?",
        expected_output = (
            "Electronics can be returned within 15 days of delivery if unopened "
            "and in original packaging. Refunds take 5–7 business days."
                 ),),

    Golden(
        input="How long does express shipping take and what does it cost?",
        expected_output=(
            "Express shipping takes 1–2 business days and costs $15. "
            "Orders placed before 2 PM are dispatched the same day."
        ),
    ),])

judge = OllamaModel(model="llama3.1:8b", temperature=0)

precisionMetric = ContextualPrecisionMetric(
    threshold=0.7,
    model=judge

)
# recallMetric = ContextualRecallMetric(
#     threshold=0.7,
#     model=judge,
#     include_reason=True
# )

relevancyMetric = AnswerRelevancyMetric(
    threshold=0.7,
    model=judge,
    include_reason=True
)


faithfulMetric = FaithfulnessMetric(
    threshold=0.7,
    model=judge,
    include_reason=True
)



# Local Ollama serves one request at a time, so score the metrics sequentially.
for golden in dataset.evals_iterator(
    metrics=[precisionMetric, relevancyMetric, faithfulMetric],
    async_config=AsyncConfig(run_async=False),
):
    rag_support_agent(golden.input)



