"""Lead-qualifier chat agent (optional demo layer on top of the trained models).

Design rule: the LLM never decides hot / warm / cold.
  * The LLM only (1) writes the reply in the seller's voice and (2) pulls the few model
    input fields a chat can reveal out of the conversation.
  * The trained Keras model (``src.predict.LeadScorer``) scores the lead; ``tier_of`` turns the
    probability into a tier (high -> Hot, nurture -> Warm, low -> Cold).
  * Budget / timeline / need are collected as *signals* for the human to read; they are not
    model inputs and are not used for scoring.

Providers: ``mock`` (offline, rule based, no key), ``gemini`` and ``groq`` (free tiers; keys from
the GEMINI_API_KEY / GROQ_API_KEY environment variables). Nothing here needs a key to import or test.

Public API
----------
BusinessProfile   -- what you sell, tone, qualifying questions
get_provider      -- build a provider by name
LeadAgent         -- one chat turn: reply + extracted fields + signals
LeadInbox         -- JSON-backed store of leads, with a human-takeover flag
handle_message    -- full turn: agent -> model score -> tier -> saved lead
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Protocol

from src import data
from src.predict import tier_of

INBOX_PATH = data.ROOT / "data" / "lead_inbox.json"  # git-ignored: contains lead messages (privacy)

# Model input fields a chat can plausibly reveal. Engagement numbers (visits, time on site)
# are website telemetry and are never asked for in chat; they stay missing.
COLLECTABLE_FIELDS = (
    "Lead Source",
    "What is your current occupation",
    "What matters most to you in choosing a course",
    "Specialization",
    "Country",
    "City",
)
SIGNAL_KEYS = ("need", "budget", "timeline")
# profile.questions line up with these, in order: need, budget, timeline, then occupation (a model field)
QUESTION_KEYS = ("need", "budget", "timeline", "What is your current occupation")
TIER_TO_BUCKET = {"high": "Hot", "nurture": "Warm", "low": "Cold"}
REQUEST_TIMEOUT_S = 30
RETRIES = 3  # extra attempts on 429/503 (free tiers are often busy)


# --------------------------------------------------------------------------- business profile
@dataclass
class BusinessProfile:
    """What the seller offers and how the agent should sound."""

    offer: str = "an online data-science and AI course for beginners and career switchers"
    tone: str = "friendly, short and professional"
    questions: tuple = (
        "What are you hoping to achieve with the course?",
        "What is your budget range?",
        "When would you like to start?",
        "Are you studying, working or between jobs right now?",
    )


# --------------------------------------------------------------------------- providers
class Provider(Protocol):
    name: str

    def complete(self, system: str, history: list[dict]) -> str:
        """Return the model's raw text (a JSON object) for the conversation so far."""


def _post_json(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as err:
            if err.code in (429, 503) and attempt < RETRIES:  # rate limit / temporary overload: back off, retry
                time.sleep(2 ** attempt)
                continue
            # surface the API's own message (bad key, quota, model name)
            raise RuntimeError(f"LLM API error {err.code}: {err.read().decode(errors='replace')[:300]}") from err


class GeminiProvider:
    """Google Gemini REST API (free tier via AI Studio key)."""

    name = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    def complete(self, system: str, history: list[dict]) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                         for m in history],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
        }
        out = _post_json(url, {"x-goog-api-key": self.api_key}, body)
        return out["candidates"][0]["content"]["parts"][0]["text"]


class GroqProvider:
    """Groq's OpenAI-compatible chat endpoint (free tier, open models)."""

    name = "groq"

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.model = model or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    def complete(self, system: str, history: list[dict]) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + [
                {"role": "user" if m["role"] == "user" else "assistant", "content": m["content"]} for m in history],
            "response_format": {"type": "json_object"},
            "temperature": 0.3,
        }
        out = _post_json("https://api.groq.com/openai/v1/chat/completions",
                         {"Authorization": f"Bearer {self.api_key}"}, body)
        return out["choices"][0]["message"]["content"]


class MockProvider:
    """Offline rule-based stand-in so the whole flow runs (and is testable) without a key."""

    name = "mock"
    _OCCUPATION = (("student", "Student"), ("unemployed", "Unemployed"), ("job hunting", "Unemployed"),
                   ("looking for a job", "Unemployed"), ("professional", "Working Professional"),
                   ("working", "Working Professional"), ("employed", "Working Professional"))
    _MATTERS = (("career", "Better Career Prospects"),)
    _SOURCE = (("google", "Google"), ("referr", "Reference"), ("friend", "Reference"),
               ("linkedin", "Social Media"), ("facebook", "Social Media"))
    _TIMELINE = re.compile(r"\b(asap|immediately|this week|next week|next month|this month|"
                           r"in \d+ (?:days?|weeks?|months?)|within \d+ (?:days?|weeks?|months?))\b", re.I)
    _BUDGET = re.compile(r"(?:budget|rs\.?|pkr|usd|\$)\s*(?:is|of|around|about)?\s*[\d,.]+\s*[kK]?", re.I)

    def complete(self, system: str, history: list[dict]) -> str:
        text = " ".join(m["content"] for m in history if m["role"] == "user")
        low = text.lower()
        fields = {c: None for c in COLLECTABLE_FIELDS}
        for table, col in ((self._OCCUPATION, "What is your current occupation"),
                           (self._MATTERS, "What matters most to you in choosing a course"),
                           (self._SOURCE, "Lead Source")):
            fields[col] = next((val for key, val in table if key in low), None)
        tl, bd = self._TIMELINE.search(text), self._BUDGET.search(text)
        signals = {"need": text.strip()[:160] or None, "budget": bd.group(0) if bd else None,
                   "timeline": tl.group(0) if tl else None}
        asked = sum(m["role"] == "assistant" for m in history)
        questions = re.findall(r"QUESTION: (.+)", system)  # the prompt already lists only unanswered ones

        def answered(q: str) -> bool:  # mock knows which signal a question is about from its wording
            ql = q.lower()
            if "budget" in ql:
                return bool(signals["budget"])
            if "start" in ql or "when" in ql:
                return bool(signals["timeline"])
            if "studying" in ql or "working" in ql:
                return bool(fields["What is your current occupation"])
            return bool(signals["need"])

        missing = [q for q in questions if not answered(q)]
        reply = ("Thanks, that is everything I need. A team member will follow up with you shortly."
                 if not missing or asked >= 4 else f"Thanks for reaching out! {missing[0]}")
        return json.dumps({"reply": reply, "fields": fields, "signals": signals})


def get_provider(name: str = "mock", **kwargs) -> Provider:
    providers = {"mock": MockProvider, "gemini": GeminiProvider, "groq": GroqProvider}
    if name not in providers:
        raise ValueError(f"provider must be one of {sorted(providers)}, got {name!r}")
    return providers[name](**kwargs)


# --------------------------------------------------------------------------- agent
def unanswered_questions(profile: BusinessProfile, known: Mapping | None) -> list[str]:
    """Qualifying questions whose answer (signal or field) is not captured yet; code decides, not the LLM."""
    known = known or {}
    return [q for q, key in zip(profile.questions, QUESTION_KEYS) if not known.get(key)]


def build_system_prompt(profile: BusinessProfile, options: Mapping[str, list[str]],
                        known: Mapping | None = None) -> str:
    """Instructions for the LLM: sell-side voice, still-open qualifying questions, strict JSON output."""
    allowed = "\n".join(f"- {c}: {', '.join(options[c])}" for c in COLLECTABLE_FIELDS if c in options)
    qs = "\n".join(f"QUESTION: {q}" for q in unanswered_questions(profile, known)) or "(none left)"
    return (
        f"You reply to inquiries on behalf of a business that sells {profile.offer}. Tone: {profile.tone}.\n"
        "Ask ONE qualifying question per message, never more, and never invent prices or promises.\n"
        "Before asking, check the lead's latest message: SKIP any question it already answers, even indirectly "
        "(e.g. 'I want a career in AI' answers what they hope to achieve). "
        "Ask only the first still-unanswered one. If none is left, qualifying is done: respond directly to what "
        "the lead just said or asked, in one or two sentences. Say a team member will follow up only ONCE "
        "(if you already said it earlier in the conversation, do not repeat it). You cannot book meetings, "
        "quote prices or promise anything yourself: for a meeting or price request, say you have passed it "
        "to the team, who will confirm the time or details.\n"
        f"Qualifying questions, in order of priority:\n{qs}\n\n"
        "Extract from the lead's messages ONLY what they actually said. Use null when unknown.\n"
        f"Allowed values for the 'fields' object (use exactly one of these strings, or null):\n{allowed}\n"
        "'signals' holds short free-text for need, budget and timeline (or null).\n"
        'Reply with a single JSON object: {"reply": str, "fields": {name: value|null}, '
        '"signals": {"need": str|null, "budget": str|null, "timeline": str|null}}'
    )


def clean_fields(raw: Mapping | None, options: Mapping[str, list[str]]) -> dict:
    """Keep only collectable fields whose value matches a category the model was trained on."""
    out = {}
    for col, value in (raw or {}).items():
        if col not in COLLECTABLE_FIELDS or col not in options or not isinstance(value, str):
            continue
        if value.strip().lower() == "unknown":  # LLM's "not said"; scoring it as a category skews the result
            continue
        match = next((o for o in options[col] if o.lower() == value.strip().lower()), None)
        if match:
            out[col] = match
    return out


@dataclass
class AgentTurn:
    reply: str
    fields: dict = field(default_factory=dict)
    signals: dict = field(default_factory=dict)


class LeadAgent:
    """One conversational turn: LLM reply + validated field extraction."""

    def __init__(self, provider: Provider, profile: BusinessProfile, options: Mapping[str, list[str]]):
        self.provider, self.profile, self.options = provider, profile, options

    def respond(self, history: list[dict], known: Mapping | None = None) -> AgentTurn:
        """``known`` = fields/signals already captured for this lead, so the reply never re-asks them."""
        system = build_system_prompt(self.profile, self.options, known)
        raw = self.provider.complete(system, history)
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.S)  # tolerate prose around the JSON
            parsed = json.loads(match.group(0)) if match else {}
        signals = {k: (v if isinstance(v, str) and v.strip() else None)
                   for k, v in (parsed.get("signals") or {}).items() if k in SIGNAL_KEYS}
        reply = parsed.get("reply") if isinstance(parsed.get("reply"), str) else "Thanks for your message!"
        return AgentTurn(reply=reply, fields=clean_fields(parsed.get("fields"), self.options), signals=signals)


# --------------------------------------------------------------------------- inbox
class LeadInbox:
    """Tiny JSON store of leads. ``human_replied`` makes the agent step back for that lead."""

    def __init__(self, path: Path = INBOX_PATH):
        self.path = Path(path)
        self.leads: dict[str, dict] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.leads, indent=2))

    def new_lead(self, name: str = "") -> str:
        lead_id = uuid.uuid4().hex[:8]
        self.leads[lead_id] = {"id": lead_id, "name": name or f"Lead {lead_id}",
                               "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "messages": [], "fields": {}, "signals": {}, "score": None,
                               "bucket": None, "human_replied": False}
        self.save()
        return lead_id

    def mark_human_replied(self, lead_id: str, value: bool = True) -> None:
        self.leads[lead_id]["human_replied"] = value
        self.save()

    def by_bucket(self) -> dict[str, list[dict]]:
        groups = {"Hot": [], "Warm": [], "Cold": [], "Unscored": []}
        for lead in self.leads.values():
            groups[lead["bucket"] or "Unscored"].append(lead)
        for rows in groups.values():  # most likely buyers first
            rows.sort(key=lambda r: -(r["score"] or {}).get("probability", 0))
        return groups


def handle_message(inbox: LeadInbox, lead_id: str, text: str, agent: LeadAgent, scorer) -> str | None:
    """Store the lead's message, then (unless a human took over) reply, extract, score and tier.

    Returns the agent's reply, or None when the agent is stepping back.
    """
    lead = inbox.leads[lead_id]
    lead["messages"].append({"role": "user", "content": text})
    if lead["human_replied"]:
        inbox.save()
        return None
    turn = agent.respond(lead["messages"], {**lead["fields"], **lead["signals"]})
    lead["messages"].append({"role": "assistant", "content": turn.reply})
    lead["fields"].update(turn.fields)  # newer answers win; unknowns are never overwritten with nulls
    lead["signals"].update({k: v for k, v in turn.signals.items() if v})
    scored = scorer.score(lead["fields"], with_context=True).iloc[0]
    probability = float(scored["probability"])
    lead["score"] = {"probability": probability, "completeness": float(scored["completeness"]),
                     "threshold": float(scored["threshold"]), "model": str(scored["model"])}
    lead["bucket"] = TIER_TO_BUCKET[tier_of(probability, scorer.threshold)]
    inbox.save()
    return turn.reply
