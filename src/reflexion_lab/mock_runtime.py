import json

from .llm import call_llm
from .prompts import ACTOR_SYSTEM, EVALUATOR_SYSTEM, REFLECTOR_SYSTEM
from .schemas import JudgeResult, QAExample, ReflectionEntry
from .utils import normalize_answer

FAILURE_MODE_BY_QID = {}
GENERIC_ANSWER_WORDS = {
    "a",
    "an",
    "answer",
    "capital",
    "city",
    "country",
    "family",
    "final",
    "in",
    "is",
    "language",
    "mountain",
    "ocean",
    "of",
    "on",
    "range",
    "river",
    "sea",
    "the",
    "university",
}


def format_context(context: list) -> str:
    return "\n\n".join([f"Title: {c.title}\n{c.text}" for c in context])


def _strip_json_fence(content: str) -> str:
    content = content.strip()
    if content.startswith("```json") and content.endswith("```"):
        return content[7:-3].strip()
    if content.startswith("```") and content.endswith("```"):
        return content[3:-3].strip()
    return content


def _informative_tokens(text: str) -> list[str]:
    return [token for token in normalize_answer(text).split() if token and token not in GENERIC_ANSWER_WORDS]


def _heuristic_match(gold_answer: str, predicted_answer: str) -> tuple[int, str]:
    gold_norm = normalize_answer(gold_answer)
    predicted_norm = normalize_answer(predicted_answer)

    if not predicted_norm:
        return 0, "Predicted answer is empty after normalization."

    if gold_norm == predicted_norm:
        return 1, "Normalized prediction exactly matches the gold answer."

    if gold_norm and gold_norm in predicted_norm:
        return 1, "Gold answer appears as a span inside the normalized prediction."

    gold_tokens = _informative_tokens(gold_answer)
    predicted_tokens = set(_informative_tokens(predicted_answer))
    if gold_tokens and all(token in predicted_tokens for token in gold_tokens):
        return 1, "All informative gold-answer tokens appear in the prediction."

    return 0, "Prediction does not preserve the gold answer's key normalized tokens."


def actor_answer(example: QAExample, attempt_id: int, agent_type: str, reflection_memory: list[str]) -> tuple[str, int, int]:
    sys_prompt = ACTOR_SYSTEM
    user_content = f"Context:\n{format_context(example.context)}\n\nQuestion: {example.question}"
    if reflection_memory:
        user_content += "\n\nPrevious reflections to avoid mistakes:\n" + "\n".join(reflection_memory)

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    content, tokens, latency = call_llm(messages, temperature=0.7)
    return content, tokens, latency


def evaluator(example: QAExample, answer: str) -> tuple[JudgeResult, int, int]:
    sys_prompt = EVALUATOR_SYSTEM
    user_content = f"Question: {example.question}\nGold Answer: {example.gold_answer}\nPredicted Answer: {answer}"
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    content, tokens, latency = call_llm(messages, temperature=0.0)
    heuristic_score, heuristic_reason = _heuristic_match(example.gold_answer, answer)

    try:
        data = json.loads(_strip_json_fence(content))
        llm_score = 1 if int(data.get("score", 0)) == 1 else 0
        llm_reason = str(data.get("reason", "No reason provided")).strip() or "No reason provided"

        if llm_score == 1 and heuristic_score == 0:
            result = JudgeResult(
                score=0,
                reason=f"Overruled evaluator positive: {heuristic_reason} Original evaluator reason: {llm_reason}",
            )
        elif llm_score == 0 and heuristic_score == 1:
            result = JudgeResult(
                score=1,
                reason=f"Heuristic exactness override: {heuristic_reason} Original evaluator reason: {llm_reason}",
            )
        else:
            result = JudgeResult(score=llm_score, reason=llm_reason)
    except Exception:
        result = JudgeResult(score=heuristic_score, reason=f"Fallback due to JSON parse error. {heuristic_reason}")

    return result, tokens, latency


def reflector(example: QAExample, attempt_id: int, judge: JudgeResult) -> tuple[ReflectionEntry, int, int]:
    sys_prompt = REFLECTOR_SYSTEM
    user_content = f"Question: {example.question}\nFailed Answer: {judge.reason}\nEvaluator reason: {judge.reason}"
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_content},
    ]

    content, tokens, latency = call_llm(messages, temperature=0.7)

    try:
        data = json.loads(_strip_json_fence(content))
        entry = ReflectionEntry(
            attempt_id=attempt_id,
            failure_reason=data.get("failure_reason", ""),
            lesson=data.get("lesson", ""),
            next_strategy=data.get("next_strategy", ""),
        )
    except Exception:
        entry = ReflectionEntry(
            attempt_id=attempt_id,
            failure_reason="Could not parse reflection",
            lesson="Always format as JSON",
            next_strategy="Be more accurate",
        )

    return entry, tokens, latency
