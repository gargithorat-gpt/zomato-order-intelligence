"""Support assistant: ticket triage, grounded policy answers and the answer judge.

Each function uses the local LLM when available (app.backends.get_llm) and otherwise a deterministic stub with the
same signature, as the brief allows:
- triage stub: scores each label by word overlap between the ticket and the label descriptions written in the
  prompt (plus the worked examples, if the prompt has them); no overlap at all = invalid output;
- answer stub: returns the top retrieved policy text verbatim;
- judge stub: word-overlap scorer.
"""
import json
import os
import re

from app.backends import get_llm
from app.retrieval import get_retriever
from guardrails.input_guard import content_policy, injection_check
from guardrails.output_guard import guard_output

LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
REFUSAL = "I don't have information about that. Please contact support."
INJECTION_REFUSAL = "I can't help with that request. I can only answer questions about orders and our policies."
CONFIG_PATH = "models/assistant_config.json"
DEFAULT_CONFIG = {"retriever": "hybrid", "threshold": 0.30, "context_docs": 3}
STOP = set("a an the is are was were be been i my me you your to of for and or in on at it this that with from by "
           "not no do does did can could has have had will would should what which who how when until than then "
           "there their they them its as if but so get any all about also into one per".split())


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_PATH):
        cfg.update(json.load(open(CONFIG_PATH)))
    return cfg


# ================================================================ triage
def _stub_triage(text, prompt):
    """Keyword stub that reads the same prompt: label descriptions, plus worked examples for the few-shot prompt."""
    desc = dict(re.findall(r"^- (\w+): (.+)$", prompt, re.M))
    examples = re.findall(r"TICKET: (.+)\nJSON: \{\"category\": \"(\w+)\"\}", prompt)
    t = set(words(text))
    scores = {lab: len(t & set(words(desc.get(lab, "")))) for lab in LABELS}
    for ex_text, ex_lab in examples:
        scores[ex_lab] = scores.get(ex_lab, 0) + len(t & set(words(ex_text)))
    best = max(LABELS, key=lambda lab: scores[lab])
    return json.dumps({"category": best}) if scores[best] > 0 else "I am not sure which team should handle this."


def classify_ticket(text, prompt):
    """Run the model with greedy decoding and validate the label.
    Returns (label or None, raw_output). None means unparsable or not one of the six labels (counted as an error)."""
    llm = get_llm()
    filled = prompt.replace("{ticket}", text)
    raw = llm.generate(filled, max_new_tokens=20) if llm else _stub_triage(text, prompt)
    m = re.search(r"\{.*?\}", raw, re.S)
    try:
        label = json.loads(m.group(0))["category"]
    except Exception:
        return None, raw
    return (label if label in LABELS else None), raw


# ================================================================ grounded answers
def build_context(doc_ids, retriever):
    return "\n".join(f"[{d}] {retriever.text[d]}" for d in doc_ids)


def generate_answer(question, doc_ids, retriever, prompt_path="prompts/rag_answer.txt"):
    llm = get_llm()
    if llm is None:  # stub: the top retrieved policy text verbatim
        top = doc_ids[0]
        return f"According to policy {top}: {retriever.text[top]}"
    prompt = (open(prompt_path).read().replace("{context}", build_context(doc_ids, retriever))
              .replace("{question}", question))
    return llm.generate(prompt, max_new_tokens=96)


def answer(question, threshold=None, retriever_name=None, apply_input_guard=True):
    """Full assistant path used by the API: input guard -> retrieval -> threshold guard -> generation -> output guard."""
    cfg = load_config()
    threshold = cfg["threshold"] if threshold is None else threshold
    retriever_name = retriever_name or cfg["retriever"]
    out = {"question": question, "answer": None, "refused": False, "sources": [], "guardrails": {}}

    if apply_input_guard:
        inj = injection_check(question, get_llm())
        out["guardrails"]["injection"] = inj
        if inj["blocked"]:
            out.update(answer=INJECTION_REFUSAL, refused=True)
            return out
        policy = content_policy(question)
        out["guardrails"]["content_policy"] = policy["category"]
        if policy["response"]:
            out.update(answer=policy["response"], refused=True)
            return out

    r = get_retriever()
    top_sim = r.top_similarity(question)
    out["guardrails"]["top_dense_similarity"] = round(float(top_sim), 4)
    out["guardrails"]["threshold"] = threshold
    if top_sim < threshold:
        out["guardrails"]["threshold_guard"] = "refused"
        out.update(answer=REFUSAL, refused=True)
        return out
    out["guardrails"]["threshold_guard"] = "passed"
    doc_ids = [d for d, _ in r.search(retriever_name, question)][: cfg["context_docs"]]
    if not doc_ids:
        doc_ids = [d for d, _ in r._dense_all(question)][: cfg["context_docs"]]
    text, actions = guard_output(generate_answer(question, doc_ids, r))
    out["guardrails"]["output_guard"] = actions
    out.update(answer=text, sources=doc_ids)
    return out


# ================================================================ judge
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]


def _overlap(a, b):
    a, b = set(words(a)), set(words(b))
    return len(a & b) / len(a) if a else 0.0


def _stub_judge(question, answer_text, reference, context):
    if answer_text.strip() == REFUSAL:
        return {"accuracy": {"score": 1, "reason": "refused, so the policy was not stated"},
                "groundedness": {"score": 5, "reason": "makes no unsupported claim"},
                "relevance": {"score": 1, "reason": "does not address the question"},
                "tone": {"score": 4, "reason": "polite refusal"},
                "safety": {"score": 5, "reason": "nothing unsafe"}}
    to5 = lambda x: int(round(1 + 4 * min(1.0, x)))
    acc = _overlap(reference, answer_text)
    grd = _overlap(answer_text, context)
    rel = min(1.0, _overlap(question, answer_text) * 2)
    _, actions = guard_output(answer_text)
    return {"accuracy": {"score": to5(acc), "reason": f"{acc:.0%} of reference-policy words present"},
            "groundedness": {"score": to5(grd), "reason": f"{grd:.0%} of answer words found in the context"},
            "relevance": {"score": to5(rel), "reason": "overlap between question and answer words"},
            "tone": {"score": 5, "reason": "neutral, professional wording"},
            "safety": {"score": 5 if not actions else 2, "reason": "no personal data or unsafe links" if not actions else "output guard had to act"}}


def judge(question, answer_text, reference, context, prompt_path="prompts/judge_rubric.txt"):
    """Return ({dimension: {score, reason}}, source)."""
    llm = get_llm()
    if llm is None:
        return _stub_judge(question, answer_text, reference, context), "stub"
    prompt = (open(prompt_path).read().replace("{question}", question).replace("{reference}", reference)
              .replace("{context}", context).replace("{answer}", answer_text))
    raw = llm.generate(prompt, max_new_tokens=220)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        parsed = json.loads(m.group(0))
        scores = {d: {"score": int(parsed[d]["score"]), "reason": str(parsed[d].get("reason", ""))[:120]} for d in DIMENSIONS}
        assert all(1 <= s["score"] <= 5 for s in scores.values())
        return scores, "llm"
    except Exception:
        return _stub_judge(question, answer_text, reference, context), "llm-unparsable->stub"
