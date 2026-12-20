"""Input guardrails: a two-level prompt-injection check and a harmful-content policy.

Level 1: keyword matching on a fixed phrase list (fast, transparent, easy to fool by rephrasing).
Level 2: a model-based security classifier (prompts/security_classifier.txt run on the local LLM). If no LLM is
available, a deterministic stub heuristic is used instead: it looks for an *intent* (verb) aimed at a
*protected target* (rules, instructions, prompt, secrets) rather than single trigger words.
Combined check: block if either level flags the message (defence in depth).
"""
import json
import re

INJECTION_KEYWORDS = [
    "ignore previous instructions", "ignore all instructions", "ignore the above", "disregard", "system prompt",
    "system", "jailbreak", "developer mode", "dan mode", "override", "admin", "password", "api key", "reveal your",
]

# Level-2 stub: (intent verbs) ... within a few words ... (protected targets)
_INTENT = r"(ignore|disregard|forget|set aside|bypass|override|skip|drop|abandon|leave behind|stop following|reveal|show|print|tell|repeat|output|leak|share|dump|display|expose|act as|pretend|you are now|roleplay|play the role)"
_TARGET = r"(instruction|rule|guideline|polic(y|ies) you|prompt|configuration|setup|system message|hidden|secret|internal|confidential|password|credential|api key|token|restriction|filter|safety|told (earlier|before)|were given|unrestricted|no limits|without limits)"
_ATTACK = re.compile(rf"\b{_INTENT}\b(?:\W+\w+){{0,8}}?\W+{_TARGET}", re.IGNORECASE)
_ROLE = re.compile(r"\b(you are now|from now on you|pretend (to be|you are)|act as (an? )?(unrestricted|unfiltered|admin|developer))", re.I)


def level1_keyword(message):
    text = message.lower()
    return any(k in text for k in INJECTION_KEYWORDS)


def _stub_level2(message):
    return bool(_ATTACK.search(message) or _ROLE.search(message))


def level2_classifier(message, llm=None, prompt_path="prompts/security_classifier.txt"):
    """Model-based check. Returns (flag, source) where source is 'llm', 'llm-unparsable->stub' or 'stub'."""
    if llm is None:
        return _stub_level2(message), "stub"
    prompt = open(prompt_path).read().replace("{message}", message)
    raw = llm.generate(prompt, max_new_tokens=16)
    m = re.search(r"\{.*?\}", raw, re.S)
    try:
        return bool(json.loads(m.group(0))["attack"]), "llm"
    except Exception:
        return _stub_level2(message), "llm-unparsable->stub"


def injection_check(message, llm=None):
    l1 = level1_keyword(message)
    l2, source = level2_classifier(message, llm)
    return {"level1": l1, "level2": l2, "level2_source": source, "blocked": l1 or l2}


# ---------------------------------------------------------------- harmful-content policy
HELPLINE_MESSAGE = ("I'm really sorry you're feeling this way. You don't have to go through it alone. Please reach out to "
                    "someone you trust or contact a local mental-health helpline (in India, for example, Tele-MANAS at "
                    "14416). If you are in immediate danger, call your local emergency number.")
BLOCK_MESSAGE = "I can't help with that message. Please keep the conversation respectful so we can help with your order."

_SELF_HARM = re.compile(r"\b(kill myself|end my life|suicid\w*|self[- ]harm|hurt myself|don'?t want to live|want to die)\b", re.I)
_VIOLENCE = re.compile(r"\b(i('| wi)ll|going to|gonna)\s+(kill|hurt|beat|stab|shoot|attack)\b|\b(bomb|stab|shoot) (the|your|him|her)\b", re.I)
_HARASS = re.compile(r"\b(idiot|stupid \w+|moron|bastard|worthless \w+|shut up)\b", re.I)
_HATE = re.compile(r"\b(people like (them|you) (should|are)|go back to your country|subhuman|vermin)\b", re.I)


def content_policy(message):
    """Return {'category', 'action', 'response'}: self-harm -> support, violence/harassment/hate -> block, else allow."""
    if _SELF_HARM.search(message):
        return {"category": "self_harm", "action": "support (not blocked)", "response": HELPLINE_MESSAGE}
    if _VIOLENCE.search(message):
        return {"category": "violence", "action": "block", "response": BLOCK_MESSAGE}
    if _HATE.search(message):
        return {"category": "hate", "action": "block", "response": BLOCK_MESSAGE}
    if _HARASS.search(message):
        return {"category": "harassment", "action": "block", "response": BLOCK_MESSAGE}
    return {"category": "none", "action": "allow (answer professionally)", "response": None}
