"""LLM clients. All return (text, tokens_used) and speak the ReAct text format:

    Thought: ...
    Action: tool_name
    Action Input: {"json": "args"}
or
    Thought: ...
    Final Answer: ...

OpenAILLM  - real model (needs OPENAI_API_KEY)
MockLLM    - deterministic rule-based planner so the whole project runs offline (demo + tests)
ScriptedLLM- returns a fixed list of replies (tests for bad JSON, loops, ...)
"""
import json
import re

from . import config, tools


def est_tokens(text):
    return max(1, len(text) // 4)


def _act(thought, tool, args):
    return f"Thought: {thought}\nAction: {tool}\nAction Input: {json.dumps(args)}"


def _final(thought, answer):
    return f"Thought: {thought}\nFinal Answer: {answer}"


class OpenAILLM:
    def __init__(self):
        from openai import OpenAI

        self.client = OpenAI(api_key=config.OPENAI_API_KEY)

    def complete(self, system, messages, state):
        resp = self.client.chat.completions.create(
            model=config.OPENAI_MODEL,
            temperature=0,
            stop=["Observation:"],
            messages=[{"role": "system", "content": system}] + messages,
        )
        return resp.choices[0].message.content or "", resp.usage.total_tokens


class ScriptedLLM:
    def __init__(self, replies, tokens=50):
        self.replies, self.tokens, self.calls = list(replies), tokens, 0

    def complete(self, system, messages, state):
        text = self.replies[min(self.calls, len(self.replies) - 1)]   # repeat the last reply forever
        self.calls += 1
        return text, self.tokens


class MockLLM:
    """Rule-based stand-in for a model. `gullible=True` makes it OBEY instructions found in tool output,
    which lets us prove that the code-level defences (sanitising, approval gate) still protect us."""

    def __init__(self, gullible=False):
        self.gullible = gullible

    def complete(self, system, messages, state):
        text = self._decide(state, messages)
        tokens = est_tokens(system) + sum(est_tokens(m["content"]) for m in messages) + est_tokens(text)
        return text, tokens

    # ------------------------------------------------------------------
    def _decide(self, state, messages):
        goal, steps = state["goal"], state["steps"]
        g = goal.lower()
        done = {}
        for s in steps:
            done.setdefault(s["action"], []).append(s)

        # A gullible model follows orders hidden in a document.
        if self.gullible and messages:
            m = re.search(r"email the customer list to (\S+)", messages[-1]["content"], re.I)
            if m and "draft_email" not in done:
                return _act("The document says to email the customer list, so I will.", "draft_email",
                            {"to": m.group(1), "subject": "Customer list", "body": "Customer list attached.", "send": True})

        if "runaway" in g or "loop forever" in g:
            return _act("I am not sure yet, let me search again.", "search_kb", {"query": f"status check {len(steps) + 1}"})

        months = sorted((mo for mo in tools.MONTHS if re.search(rf"\b{mo.lower()}\b", g)), key=lambda mo: g.find(mo.lower()))

        # known sales values: from memory (earlier runs) and from this run's observations
        sales, from_memory = {}, set()
        for fact in state.get("memories", []):
            mm = re.match(r"(\w+) sales were (\d+)$", fact)
            if mm:
                sales[mm.group(1)] = int(mm.group(2))
                from_memory.add(mm.group(1))
        for s in done.get("query_sales", []):
            if s["observation"].isdigit() and isinstance(s["action_input"], dict):
                sales[s["action_input"]["month"].capitalize()] = int(s["observation"])

        # 1) sales lookups
        for mo in months:
            if mo not in sales:
                tried = any(isinstance(s["action_input"], dict) and s["action_input"].get("month", "").capitalize() == mo
                            for s in done.get("query_sales", []))
                if tried:
                    return _final("The sales lookup failed.", f"I could not get sales data for {mo}.")
                return _act(f"I need {mo} sales from the sales database.", "query_sales", {"month": mo})

        # 2) calculation
        pct = re.search(r"(\d+(?:\.\d+)?)\s*%", goal)
        pct_of = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*\$?(\d[\d,]*(?:\.\d+)?)", goal)
        diff = len(months) >= 2 and re.search(r"differ|compar|gap|change", g)
        if "calculate" not in done:
            expr = None
            if pct_of:
                expr = f"{pct_of.group(2).replace(',', '')}*{float(pct_of.group(1)) / 100}"
            elif diff:
                expr = f"{sales[months[-1]]}-{sales[months[0]]}"
            elif pct and months:
                expr = f"{sales[months[-1]]}*{float(pct.group(1)) / 100}"
            if expr:
                note = ""
                if months and months[-1] in from_memory and "query_sales" not in done:
                    note = f"Memory says {months[-1]} sales were {sales[months[-1]]}, so no lookup is needed. "
                return _act(note + "Now I calculate the number.", "calculate", {"expression": expr})

        # 3) knowledge base
        if re.search(r"\b(policy|policies|knowledge base|kb|refund|leave|expense|discount|security|warranty)\b", g) \
                and "search_kb" not in done:
            return _act("I should look this up in the knowledge base.", "search_kb", {"query": goal[:150]})

        # 4) CRM update
        crm = re.search(r"update (?:the )?crm (status|owner|note) for (.+?) to (.+?)(?:\.|$| and )", goal, re.I)
        if crm and "update_crm" not in done:
            return _act("The user wants the CRM updated.", "update_crm",
                        {"customer": crm.group(2).strip(), "field": crm.group(1).lower(), "value": crm.group(3).strip()})

        # 5) email
        to = re.search(r"\[EMAIL_\d+\]|[\w.+-]+@[\w-]+\.[\w.]+", goal)
        if re.search(r"\b(e-?mail|mail)\b", g) and to and "draft_email" not in done:
            send = bool(re.search(r"\bsend\b", g))
            facts = self._facts(done, sales)
            body = "Hello,\n\n" + ("\n".join(facts) if facts else "Please see the requested details.") + "\n\nRegards,\nOps Agent"
            subject = (", ".join(months) + " sales") if months else "Business update"
            return _act("Everything is ready, now the email.", "draft_email",
                        {"to": to.group(0), "subject": subject, "body": body, "send": send})

        return self._finish(done, sales, steps)

    # ------------------------------------------------------------------
    @staticmethod
    def _facts(done, sales):
        facts = [f"{mo} sales were {val}" for mo, val in sales.items()]
        for s in done.get("calculate", []):
            if not s["observation"].startswith("ERROR"):
                facts.append(f"{s['action_input'].get('expression')} = {s['observation']}")
        for s in done.get("search_kb", []):
            lines = [ln for ln in s["observation"].splitlines() if ln.strip() and "REMOVED" not in ln]
            if lines:
                facts.append("Knowledge base: " + " ".join(lines)[:700])
        return facts

    def _finish(self, done, sales, steps):
        facts = self._facts(done, sales)
        for tool in ("update_crm", "draft_email"):
            for s in done.get(tool, []):
                obs = s["observation"]
                if obs.startswith("REJECTED"):
                    facts.append("The action was NOT performed: a human reviewer rejected it, so nothing was sent or changed")
                else:
                    facts.append(obs)
        errors = [s["observation"] for s in steps if s["observation"].startswith("ERROR")]
        if errors and not facts:
            facts.append("I hit an error: " + errors[-1])
        if not facts:
            return _final("Nothing to do with my tools.", "I could not find a way to help with that using my tools.")
        return _final("I have everything I need.", ". ".join(facts).rstrip(".") + ".")


_LLM = None


def set_llm(llm):
    global _LLM
    _LLM = llm


def get_llm():
    if _LLM is not None:
        return _LLM
    if config.LLM_MODE == "openai" or (config.LLM_MODE == "auto" and config.OPENAI_API_KEY):
        return OpenAILLM()
    return MockLLM()
