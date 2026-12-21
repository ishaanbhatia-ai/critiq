"""
Critiq API (FastAPI on Vercel).

Endpoints
  GET  /api/health                  which pieces are configured (Gemini key, database)
  GET  /api/rubrics                 the subjects and their rubrics
  POST /api/evaluate                grade an uploaded image with Gemini and save it as a draft
  GET  /api/submissions             list submissions (optional ?status=draft|released|returned)
  GET  /api/submissions/{id}        one submission with its full AI report and thumbnail
  POST /api/submissions/{id}/decision   faculty approves or returns, with final scores
  GET  /api/stats                   live numbers for the dashboard
"""

import base64
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import _critiq as critiq
import _db as db

app = FastAPI(title="Critiq API")

MAX_IMAGE_BYTES = 3_000_000  # Vercel request bodies are capped at 4.5 MB; the page resizes images first


@app.exception_handler(RuntimeError)
async def runtime_error(_, exc: RuntimeError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/api/health")
def health():
    return {
        "gemini_key": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "database": bool(db.db_url()),
        "model": critiq.DEFAULT_MODEL,
    }


@app.get("/api/rubrics")
def rubrics():
    return critiq.rubric_public()


class EvaluateIn(BaseModel):
    image: str = Field(description="data URL or base64 of a JPEG/PNG/WebP")
    thumb: str | None = Field(default=None, description="small data URL saved for the gallery")
    subject: str
    student: str
    batch: str | None = None
    title: str | None = None
    brief: str | None = None
    runs: int = Field(default=3, ge=1, le=5)


def _decode(data: str):
    mime = "image/jpeg"
    if data.startswith("data:"):
        head, data = data.split(",", 1)
        mime = head[5:].split(";")[0] or mime
    raw = base64.b64decode(data)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image too large after resizing (max 3 MB).")
    return raw, mime


@app.post("/api/evaluate")
def evaluate(body: EvaluateIn):
    if body.subject not in critiq.RUBRICS:
        raise HTTPException(400, f"Unknown subject '{body.subject}'.")
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        raise HTTPException(503, "GEMINI_API_KEY is not set in Vercel → Settings → Environment Variables.")
    raw, mime = _decode(body.image)
    brief = body.brief or critiq.RUBRICS[body.subject]["brief"]
    report = critiq.evaluate(raw, mime, body.subject, brief, runs=body.runs)
    sid = db.insert_submission({
        "student": body.student.strip() or "Unnamed student", "batch": body.batch, "title": body.title,
        "subject": body.subject, "brief": brief, "thumb": body.thumb, "report": report,
    })
    return {"id": sid, "report": report}


@app.get("/api/submissions")
def submissions(status: str | None = None, limit: int = 100):
    return db.list_submissions(status, min(limit, 500))


@app.get("/api/submissions/{sid}")
def submission(sid: int):
    row = db.get_submission(sid)
    if not row:
        raise HTTPException(404, "Submission not found.")
    return row


class DecisionIn(BaseModel):
    action: str = Field(pattern="^(approve|return)$")
    final_scores: dict[str, int]
    reviewer: str | None = None
    comment: str | None = None


@app.post("/api/submissions/{sid}/decision")
def decision(sid: int, body: DecisionIn):
    row = db.get_submission(sid)
    if not row:
        raise HTTPException(404, "Submission not found.")
    subject = row["subject"]
    names = [c[0] for c in critiq.RUBRICS[subject]["criteria"]]
    ai = {c["criterion"]: c["score"] for c in row["ai_report"]["criteria"]}
    scores = {n: max(1, min(5, int(body.final_scores.get(n, ai.get(n, 3))))) for n in names}
    pct = critiq.weighted_percent(subject, [scores[n] for n in names])
    changed = [n for n in names if scores[n] != ai.get(n)]
    db.save_decision(sid, {
        "status": "released" if body.action == "approve" else "returned",
        "final_scores": scores, "final_percent": round(pct, 1),
        "final_grade": critiq.to_grade(subject, pct), "overrides": len(changed),
        "reviewer": body.reviewer, "comment": body.comment,
    })
    return {
        "id": sid, "status": "released" if body.action == "approve" else "returned",
        "ai_grade": row["ai_grade"], "final_grade": critiq.to_grade(subject, pct),
        "ai_percent": row["ai_percent"], "final_percent": round(pct, 1),
        "changed": [{"criterion": n, "ai": ai.get(n), "final": scores[n]} for n in changed],
    }


@app.get("/api/stats")
def stats():
    return db.stats()
