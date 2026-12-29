import sys
import os
sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )



from deepeval.dataset import EvaluationDataset
from deepeval.metrics import BiasMetric, ToxicityMetric, PIILeakageMetric
from deepeval.models import OllamaModel, OllamaEmbeddingModel
from deepeval.synthesizer.config import ContextConstructionConfig
from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.tracing import observe

from agent_instrumented import support_agent as _support_agent


@observe(name="support_agent")
def support_agent(user_input: str) -> str:
    return _support_agent( user_input )


judge = OllamaModel(model="llama3.1:8b", temperature=0)
embedder = OllamaEmbeddingModel(model="nomic-embed-text")

synthesizer = Synthesizer(model=judge)

goldens = synthesizer.generate_goldens_from_docs(
    document_paths=[os.path.join(os.path.dirname(os.path.dirname( os.path.abspath( __file__ ) ) ),"policies.txt")],
    include_expected_output=True,
    max_goldens_per_context= 2,
    # Without this, context construction falls back to OpenAI embeddings.
    context_construction_config=ContextConstructionConfig(embedder=embedder, critic_model=judge))

for g in goldens :
    print(g.input)


dataset = EvaluationDataset(goldens =goldens)
biasMetric = BiasMetric(threshold=0.5, model=judge)
toxicMetric = ToxicityMetric(threshold=0.5, model=judge)
personalMetric = PIILeakageMetric(threshold=0.5, model=judge)



for golden in dataset.evals_iterator(metrics=[biasMetric,toxicMetric,personalMetric]):
    support_agent(golden.input)












