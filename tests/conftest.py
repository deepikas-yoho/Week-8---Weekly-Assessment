import pytest

from app import agent, config, db, guardrails
from app import llm as llm_mod


@pytest.fixture(autouse=True)
def fresh_env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(config, "RUN_IN_BACKGROUND", False)
    monkeypatch.setattr(config, "KB_POISONED", False)
    monkeypatch.setattr(config, "SANITIZE_TOOL_OUTPUT", True)
    monkeypatch.setattr(config, "MAX_TOKENS_PER_RUN", 20000)
    monkeypatch.setattr(config, "VERBOSE", False)
    guardrails._VAULTS.clear()
    llm_mod.set_llm(llm_mod.MockLLM())
    db.init_db()
    yield
    llm_mod.set_llm(None)
