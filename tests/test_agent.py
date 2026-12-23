"""Agent tests: run offline (mock provider, fake scorer); no API key or TensorFlow model needed."""
import json

import pandas as pd
import pytest

from src import agent

OPTIONS = {
    "Lead Source": ["Google", "Reference"],
    "What is your current occupation": ["Student", "Unemployed", "Working Professional"],
    "What matters most to you in choosing a course": ["Better Career Prospects"],
}


class FakeScorer:
    """Stands in for LeadScorer: probability rises when an occupation is known."""

    threshold = 0.6

    def score(self, lead, with_context=False):
        p = 0.9 if lead.get("What is your current occupation") == "Working Professional" else 0.1
        return pd.DataFrame({"probability": [p], "completeness": [20.0], "threshold": [self.threshold],
                             "model": ["fake"]})


class ScriptedProvider:
    name = "scripted"

    def __init__(self, text):
        self.text = text

    def complete(self, system, history):
        return self.text


@pytest.fixture
def mock_agent():
    return agent.LeadAgent(agent.get_provider("mock"), agent.BusinessProfile(), OPTIONS)


def test_clean_fields_drops_unknown_columns_and_values():
    raw = {"Lead Source": "google", "What is your current occupation": "Astronaut",
           "TotalVisits": "5", "Country": "India"}
    assert agent.clean_fields(raw, OPTIONS) == {"Lead Source": "Google"}  # case-fixed; invalid/non-collectable dropped


def test_mock_extracts_fields_and_signals(mock_agent):
    turn = mock_agent.respond([{"role": "user", "content":
                                "I'm a working professional, found you on Google, want a career change, "
                                "budget is 50000, want to start next month"}])
    assert turn.fields["What is your current occupation"] == "Working Professional"
    assert turn.fields["Lead Source"] == "Google"
    assert turn.signals["timeline"] == "next month"
    assert turn.signals["budget"]


def test_agent_survives_json_wrapped_in_prose():
    provider = ScriptedProvider('Sure! {"reply": "Hi", "fields": {"Lead Source": "Reference"}, "signals": {}} done')
    turn = agent.LeadAgent(provider, agent.BusinessProfile(), OPTIONS).respond([{"role": "user", "content": "hi"}])
    assert turn.reply == "Hi" and turn.fields == {"Lead Source": "Reference"}


def test_provider_name_is_validated():
    with pytest.raises(ValueError):
        agent.get_provider("nope")


def test_handle_message_scores_and_buckets(tmp_path, mock_agent):
    inbox = agent.LeadInbox(tmp_path / "inbox.json")
    hot = inbox.new_lead("Hot lead")
    cold = inbox.new_lead("Cold lead")
    assert agent.handle_message(inbox, hot, "I am a working professional", mock_agent, FakeScorer())
    agent.handle_message(inbox, cold, "just browsing", mock_agent, FakeScorer())
    groups = inbox.by_bucket()
    assert [r["id"] for r in groups["Hot"]] == [hot]
    assert [r["id"] for r in groups["Cold"]] == [cold]
    assert agent.LeadInbox(tmp_path / "inbox.json").leads[hot]["bucket"] == "Hot"  # persisted to disk


def test_agent_steps_back_after_human_reply(tmp_path, mock_agent):
    inbox = agent.LeadInbox(tmp_path / "inbox.json")
    lead = inbox.new_lead()
    agent.handle_message(inbox, lead, "I am a student", mock_agent, FakeScorer())
    inbox.mark_human_replied(lead)
    before = len(inbox.leads[lead]["messages"])
    assert agent.handle_message(inbox, lead, "hello?", mock_agent, FakeScorer()) is None
    assert len(inbox.leads[lead]["messages"]) == before + 1  # message stored, no agent reply added
