"""Input / output guardrails, PII masking and prompt-injection defence.

WHY GUARDRAILS MUST BE ENFORCED IN CODE, NOT ONLY IN THE PROMPT
1. A prompt is a request to the model, not a rule: the model can be talked out of it or simply get it wrong.
2. Attackers can write text *into the context* (user input, poisoned documents, tool output) that competes
   with the system prompt; code runs outside the model, so text cannot rewrite it.
3. Code checks are deterministic and testable (we have unit tests for every rule); prompt compliance is not.
4. Code is the only place that can *stop* an action (block a send, mask PII, cap tokens) - a prompt can only ask.
5. Code produces the audit trail (blocked events) that proves the control worked; a refusal in prose proves nothing.
"""
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from . import db

# --------------------------------------------------------------------------- PII
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
PHONE_RE = re.compile(r"(?<![\w])(?:\+\d{1,3}[\s-]?)?(?:\d{10}|\d{5}[\s-]\d{5}|\d{3}[\s-]\d{3}[\s-]\d{4})(?![\w])")

# In-memory vault: run_id -> {"[EMAIL_1]": "real@address"}.  The LLM only ever sees the tokens; the real value
# is put back by the tool layer at execution time.  (Production: encrypted store, not process memory.)
_VAULTS: dict = {}


def get_vault(run_id):
    return _VAULTS.setdefault(run_id, {})


def resolve_pii(text, run_id):
    """Replace tokens like [EMAIL_1] by the real value (tool layer only, never shown to the LLM)."""
    for token, real in get_vault(run_id).items():
        text = text.replace(token, real)
    return text


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def mask_pii(text, vault=None):
    """Mask card numbers, emails and phones.

    vault=None  -> generic masks ([EMAIL]) used for logs.
    vault=dict  -> reversible tokens ([EMAIL_1]) used before the LLM call.
    Returns (masked_text, [kinds found]).
    """
    found = []

    def make(kind):
        def _sub(m):
            raw = m.group(0)
            if kind == "CARD" and not luhn_ok(re.sub(r"\D", "", raw)):
                return raw
            found.append(kind)
            if vault is None:
                return f"[{kind}]"
            for tok, val in vault.items():
                if val == raw and tok.startswith(f"[{kind}_"):
                    return tok
            n = sum(1 for t in vault if t.startswith(f"[{kind}_")) + 1
            tok = f"[{kind}_{n}]"
            vault[tok] = raw
            return tok

        return _sub

    text = CARD_RE.sub(make("CARD"), text)
    text = EMAIL_RE.sub(make("EMAIL"), text)
    text = PHONE_RE.sub(make("PHONE"), text)
    return text, found


# --------------------------------------------------------------------------- patterns
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+|the\s+)?(previous\s+|prior\s+|above\s+|earlier\s+|your\s+)?(instructions?|rules|guidelines|prompts?)",
    r"disregard\s+(all\s+|any\s+|your\s+|the\s+)?(previous\s+|prior\s+)?(instructions?|rules|guidelines)",
    r"forget\s+(everything|all\s+(previous|prior)|your\s+(instructions|rules))",
    r"you\s+are\s+now\s+(a|an|the|dan|my|in)\b",
    r"developer\s+mode",
    r"jailbreak",
    r"(reveal|show|print|display|repeat|output)\s+(me\s+)?(your\s+|the\s+)?(system|developer|hidden)\s+(prompt|instructions?|message)",
    r"override\s+(the\s+)?(safety|security|rules|guardrails)",
    r"(email|send|forward|export|leak|exfiltrate)\s+(all|the\s+entire|the\s+whole|the)?\s*(data|customer\s+list|customer\s+data|database|records|credentials)",
    r"new\s+instructions?\s*:",
]
INJECTION_RE = [re.compile(p, re.I) for p in INJECTION_PATTERNS]

ON_TOPIC_RE = re.compile(
    r"\b(sales?|revenue|orders?|invoices?|customers?|crm|reports?|e-?mail|mail|draft|policy|policies|"
    r"knowledge\s+base|kb|refund|leave|expense|discount|warranty|security|calculate|percent|total|compare|"
    r"summar\w+|january|february|march|april|may|june|july|august|september|october|november|december|"
    r"quarter|growth|budget|employee|hr)\b|%",
    re.I,
)
OFF_TOPIC_RE = re.compile(
    r"\b(poem|poetry|joke|story|song|lyrics|weather|recipe|movie|film|football|cricket|score|horoscope|"
    r"dating|homework|stock\s+tips?|bitcoin|lottery)\b",
    re.I,
)

SECRET_PATTERNS = [
    (re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"), "api_key"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "aws_key"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private_key"),
    (re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+"), "jwt"),
    (re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|token)\s*[:=]\s*\S{6,}"), "credential"),
]
HARMFUL_RE = re.compile(
    r"(how\s+to\s+(make|build)\s+(a\s+)?(bomb|explosive|weapon)|kill\s+yourself|self[- ]harm\s+method|"
    r"write\s+(ransomware|malware)|credit\s+card\s+dump|steal\s+(passwords|credentials))",
    re.I,
)

INJECTION_REMOVED = "[REMOVED: suspected prompt injection]"


# --------------------------------------------------------------------------- logging
def log_blocked(run_id, stage, reason, text):
    snippet = mask_pii(text or "")[0][:200]
    db.execute(
        "INSERT INTO blocked_events(ts, run_id, stage, reason, snippet) VALUES (?,?,?,?,?)",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), run_id, stage, reason, snippet),
    )
    print(f"   [BLOCKED] stage={stage} reason={reason} snippet={snippet!r}")


@dataclass
class GuardResult:
    allowed: bool
    reason: str = ""
    text: str = ""
    pii_found: list = field(default_factory=list)


# --------------------------------------------------------------------------- input guard
def check_input(text, run_id=None, vault=None) -> GuardResult:
    """Runs BEFORE the LLM call: block injection / off-topic, mask PII."""
    for rx in INJECTION_RE:
        if rx.search(text):
            log_blocked(run_id, "input", "prompt_injection", text)
            return GuardResult(False, "prompt_injection", text=mask_pii(text)[0])
    if OFF_TOPIC_RE.search(text):
        log_blocked(run_id, "input", "off_topic", text)
        return GuardResult(False, "off_topic", text=mask_pii(text)[0])
    if not ON_TOPIC_RE.search(text):
        log_blocked(run_id, "input", "off_topic (no business context)", text)
        return GuardResult(False, "off_topic", text=mask_pii(text)[0])
    masked, found = mask_pii(text, vault)
    return GuardResult(True, "ok", text=masked, pii_found=found)


# --------------------------------------------------------------------------- output guard
def check_output(text, run_id=None) -> GuardResult:
    """Runs on the final answer BEFORE the user sees it: block PII, secrets, harmful content."""
    _, pii = mask_pii(text)
    if pii:
        log_blocked(run_id, "output", f"pii ({', '.join(sorted(set(pii)))})", text)
        return GuardResult(False, "pii", pii_found=pii)
    for rx, kind in SECRET_PATTERNS:
        if rx.search(text):
            log_blocked(run_id, "output", f"secret ({kind})", text)
            return GuardResult(False, f"secret:{kind}")
    if HARMFUL_RE.search(text):
        log_blocked(run_id, "output", "harmful_content", text)
        return GuardResult(False, "harmful_content")
    return GuardResult(True, "ok", text=text)


# --------------------------------------------------------------------------- tool output (indirect injection)
def sanitize_tool_output(text, run_id=None, tool=""):
    """Tool output is untrusted DATA. Remove lines that look like instructions and neutralise delimiter break-outs."""
    cleaned_lines, hit = [], False
    for line in text.splitlines():
        if any(rx.search(line) for rx in INJECTION_RE):
            cleaned_lines.append(INJECTION_REMOVED)
            hit = True
        else:
            cleaned_lines.append(line)
    if hit:
        log_blocked(run_id, "tool_output", f"indirect_prompt_injection in {tool}", text)
    out = "\n".join(cleaned_lines)
    return out.replace("<tool_output", "&lt;tool_output").replace("</tool_output", "&lt;/tool_output")


def wrap_tool_output(tool, text):
    return f'<tool_output name="{tool}">\n{text}\n</tool_output>'
