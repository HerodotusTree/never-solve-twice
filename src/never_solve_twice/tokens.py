"""Token estimation: deterministic, local, and labeled.

At this stage there is no provider usage payload to read -- the solver is
deterministic, not a model. Token counts in the run records therefore come
from this estimator over each run's actual prompt and response texts, and
every record labels them "estimated" with the estimator id. When an LLM
solver is wired behind the solver interface, provider counts replace these
numbers and the label changes with them.

Estimator: one token per four characters of text, rounded up -- the
standard rough heuristic for English/code text, applied uniformly to both
sides of the A/B so the comparison is internally consistent.
"""

from __future__ import annotations

ESTIMATOR_ID = "char4-v1"
TOKEN_LABEL = "estimated"


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return (len(text) + 3) // 4


def estimate_exchange(prompt_texts, response_texts) -> dict:
    return {
        "input_tokens": sum(estimate_tokens(t) for t in prompt_texts),
        "output_tokens": sum(estimate_tokens(t) for t in response_texts),
        "token_label": TOKEN_LABEL,
        "estimator": ESTIMATOR_ID,
    }
