"""RAGAS-methodology metrics for the knowledge agent (Module 7 Class 11), implemented natively.

Why not the `ragas` package? Its latest release (0.4.3) imports a module removed from
langchain-community 0.4.x and would upgrade openai / huggingface_hub underneath CrewAI and fastembed,
breaking this environment. These implementations follow the same definitions:

- faithfulness      share of the answer's statements supported by the retrieved context (LLM judge)
- answer_relevancy  cosine similarity between question and answer embeddings
- context_recall    the retrieved context contains the reference answer's key facts
"""

from __future__ import annotations

import re

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage

JUDGE = """ROLE: faithfulness_judge
For each numbered STATEMENT, decide if it is directly supported by the CONTEXT.
Greetings, apologies and offers of further help count as supported. Reply with one line per statement:
"<number>: SUPPORTED" or "<number>: UNSUPPORTED". Nothing else."""


def statements(answer: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", answer).strip())
    return [p for p in parts if len(p.split()) >= 3]


def faithfulness(answer: str, contexts: list[str], judge) -> float | None:
    """Score the share of answer statements explicitly supported by retrieved context."""
    items = statements(answer)
    if not items:
        return None

    numbered = "\n".join(f"{i}. {statement}" for i, statement in enumerate(items, start=1))
    context = "\n\n".join(contexts) if contexts else "(no retrieved context)"
    response = judge.invoke(
        [
            SystemMessage(JUDGE),
            HumanMessage(f"CONTEXT:\n{context}\n\nSTATEMENTS:\n{numbered}"),
        ]
    )
    content = getattr(response, "content", response)
    if isinstance(content, str):
        judgment_text = content
    elif isinstance(content, list):
        judgment_text = "\n".join(
            block["text"] if isinstance(block, dict) and isinstance(block.get("text"), str) else str(block) for block in content
        )
    else:
        judgment_text = str(content)

    judgments: dict[int, set[str]] = {}
    for line in judgment_text.splitlines():
        match = re.match(r"^\s*(\d+)\s*:\s*(SUPPORTED|UNSUPPORTED)\b", line, re.I)
        if match:
            number = int(match.group(1))
            if 1 <= number <= len(items):
                judgments.setdefault(number, set()).add(match.group(2).upper())

    supported = sum(judgments.get(number) == {"SUPPORTED"} for number in range(1, len(items) + 1))
    return round(supported / len(items), 3)


def answer_relevancy(question: str, answer: str, embedder) -> float:
    q, a = np.asarray(embedder.embed_query(question)), np.asarray(embedder.embed_query(answer))
    denom = float(np.linalg.norm(q) * np.linalg.norm(a))
    return round(float(q @ a) / denom, 3) if denom else 0.0


def context_recall(contexts: list[str], reference_groups: list[list[str]]) -> float | None:
    if not reference_groups:
        return None
    text = " ".join(contexts).lower()
    found = sum(1 for group in reference_groups if any(k.lower() in text for k in group))
    return round(found / len(reference_groups), 3)
