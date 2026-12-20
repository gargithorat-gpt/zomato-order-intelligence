"""Output guardrail: mask personal data and strip links to domains outside an allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}  # the domain itself and its subdomains (e.g. www.zomato.com, help.zomato.com)

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"\b(?:\d[ -]?){15}\d\b")                      # 16 digits, optional spaces/dashes
MOBILE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)")   # ten-digit Indian mobile, optional +91
URL = re.compile(r"\b(?:https?://|www\.)[^\s<>()\"']+", re.I)


def _allowed(url):
    host = urlparse(url if "://" in url else "http://" + url).hostname or ""
    host = host.lower().rstrip(".")
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text):
    """Return (clean_text, actions). Cards are masked before mobiles so a card is never half-masked."""
    actions = []

    def strip_link(m):
        url = m.group(0).rstrip(".,;:!?")
        tail = m.group(0)[len(url):]
        if _allowed(url):
            return m.group(0)
        actions.append(f"removed link {urlparse(url if '://' in url else 'http://' + url).hostname}")
        return "[link removed]" + tail

    text = URL.sub(strip_link, text)
    for pattern, label in [(EMAIL, "[email masked]"), (CARD, "[card number masked]"), (MOBILE, "[phone masked]")]:
        text, n = pattern.subn(label, text)
        if n:
            actions.append(f"{label} x{n}")
    return text, actions
