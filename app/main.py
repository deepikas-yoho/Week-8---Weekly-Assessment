"""FastAPI service: runs, approvals, audit trail, usage."""
import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import agent, config, db, guardrails


@asynccontextmanager
async def lifespan(app):
    db.init_db()
    yield


app = FastAPI(title="Business Operations Agent", lifespan=lifespan)
UI_FILE = Path(__file__).resolve().parent.parent / "ui" / "index.html"


class RunRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=2000)


@app.get("/")
def index():
    return FileResponse(UI_FILE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/runs", status_code=202)
def create_run(req: RunRequest, x_user_id: str = Header(default="demo-user")):
    try:
        run_id = agent.start_run(req.goal, user_id=x_user_id, background=config.RUN_IN_BACKGROUND)
    except agent.RateLimitExceeded as exc:
        return JSONResponse(status_code=429, headers={"Retry-After": str(exc.retry_after)},
                            content={"detail": f"Rate limit: max {config.MAX_RUNS_PER_HOUR} runs per user per hour.",
                                     "retry_after_seconds": exc.retry_after})
    return agent.get_run(run_id)


@app.get("/runs/{run_id}")
def read_run(run_id: str):
    run = agent.get_run(run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    return run


def _display_args(row):
    args = json.loads(row["args_json"])
    return {k: (guardrails.resolve_pii(v, row["run_id"]) if isinstance(v, str) else v) for k, v in args.items()}


@app.get("/pending-actions")
def list_pending(status: str = "pending"):
    rows = db.query("SELECT * FROM pending_actions WHERE status=? ORDER BY id", (status,))
    return [{"id": r["id"], "run_id": r["run_id"], "tool": r["tool"], "risk": r["risk"], "status": r["status"],
             "args": _display_args(r), "created_at": r["created_at"]} for r in rows]


def _decide(action_id, approve, approver):
    try:
        status = agent.decide_pending(action_id, approve, decided_by=approver, background=config.RUN_IN_BACKGROUND)
    except LookupError:
        raise HTTPException(404, "pending action not found")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    return {"id": action_id, "status": status}


@app.post("/pending-actions/{action_id}/approve")
def approve(action_id: int, x_user_id: str = Header(default="approver")):
    return _decide(action_id, True, x_user_id)


@app.post("/pending-actions/{action_id}/reject")
def reject(action_id: int, x_user_id: str = Header(default="approver")):
    return _decide(action_id, False, x_user_id)


@app.get("/usage")
def get_usage(x_user_id: str = Header(default="demo-user")):
    return agent.usage(x_user_id)


@app.get("/blocked-events")
def blocked_events(limit: int = 50):
    return db.query("SELECT * FROM blocked_events ORDER BY id DESC LIMIT ?", (limit,))


@app.post("/admin/kb-poison")
def kb_poison(on: bool = True):
    """DEMO ONLY: make the mock knowledge base return the poisoned document."""
    if not config.DEMO_MODE:
        raise HTTPException(403, "demo mode is off")
    config.KB_POISONED = on
    return {"kb_poisoned": on}
