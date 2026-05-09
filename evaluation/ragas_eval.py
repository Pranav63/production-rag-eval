import os
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# RAGAS requires datasets in a specific format
# We wrap it cleanly so the rest of the app doesn't care about RAGAS internals

def compute_ragas_metrics(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str = None,
) -> dict:
    """
    Compute RAGAS metrics for a single query.

    Metrics:
    - faithfulness: are claims in answer supported by context?
    - answer_relevancy: does answer address the question?
    - context_precision: are retrieved chunks relevant?
    - context_recall: does context cover the ground truth? (needs ground_truth)
    """
    try:
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset

        data = {
            "question": [question],
            "answer": [answer],
            "contexts": [contexts],
        }

        if ground_truth:
            data["ground_truth"] = [ground_truth]
            metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        else:
            # context_recall requires ground truth — skip it
            metrics = [faithfulness, answer_relevancy, context_precision]

        dataset = Dataset.from_dict(data)
        result = evaluate(dataset, metrics=metrics)

        scores = {
            "faithfulness": round(float(result["faithfulness"]), 4),
            "answer_relevancy": round(float(result["answer_relevancy"]), 4),
            "context_precision": round(float(result["context_precision"]), 4),
            "context_recall": round(float(result.get("context_recall", 0.0)), 4),
        }

        logger.info(f"RAGAS scores: {scores}")
        return scores

    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }