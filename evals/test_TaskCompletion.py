import os
import sys
sys.path.insert( 0, os.path.dirname( os.path.dirname( os.path.abspath( __file__ ) ) ) )

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import TaskCompletionMetric
from deepeval.models import OllamaModel
from agent_instrumented import support_agent




judge = OllamaModel(model="llama3.1:8b", temperature=0)
task_completion = TaskCompletionMetric(threshold=0.7, model=judge)

dataset = EvaluationDataset(goldens=[
    Golden(input="Where is my order ORD-1042?"),
])


for golden in dataset.evals_iterator(metrics=[task_completion]):
    reply = support_agent(golden.input)
    print(f"\nInput:  {golden.input}\nOutput: {reply}\n")

