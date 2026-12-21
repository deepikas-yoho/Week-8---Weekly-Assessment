"""Central settings. Values are read at call time, so tests/demo can override them."""
import os

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DB_PATH = os.getenv("DB_PATH", "ops_agent.db")

# ---- agent loop limits (Task 1) ----
MAX_ITERATIONS = 15          # hard stop for the loop
MAX_TOOL_RETRIES = 2         # a failing tool may be retried twice, then it is disabled for the run
WINDOW_SIZE = 12             # short-term memory: messages kept in the prompt

# ---- cost controls (Task 3) ----
MAX_TOKENS_PER_RUN = int(os.getenv("MAX_TOKENS_PER_RUN", "20000"))
MAX_RUNS_PER_HOUR = int(os.getenv("MAX_RUNS_PER_HOUR", "5"))
PRICE_PER_1K_TOKENS = float(os.getenv("PRICE_PER_1K_TOKENS", "0.0006"))  # blended USD, adjust to your model

# ---- LLM ----
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
LLM_MODE = os.getenv("LLM_MODE", "auto")   # auto | mock | openai  (auto = openai if key set, else mock)

# ---- behaviour switches ----
RUN_IN_BACKGROUND = os.getenv("RUN_IN_BACKGROUND", "1") == "1"  # API runs in a thread so the UI can poll
VERBOSE = False                 # print Thought / Action / Observation
SANITIZE_TOOL_OUTPUT = True     # strip injection lines out of tool output (tests turn it off)
KB_POISONED = False             # demo switch: mock search_kb returns a poisoned document
DEMO_MODE = os.getenv("DEMO_MODE", "1") == "1"
