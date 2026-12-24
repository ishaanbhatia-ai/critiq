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
import hmac
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import _critiq as critiq
import _db as db

app = FastAPI(title="Critiq API")

MAX_IMAGE_BYTES = 3_000_000  # Vercel request bodies are capped at 4.5 MB; the page resizes images first
MAX_THUMB_CHARS = 250_000
PER_IP_HOUR = int(os.environ.get("CRITIQ_PER_IP_HOUR", "5"))      # public demo: protect the Gemini quota
DAILY_CAP = int(os.environ.get("CRITIQ_DAILY_CAP", "40"))
DEFAULT_RUNS = int(os.environ.get("CRITIQ_RUNS", "3"))
MAGIC = {b"\xff\xd8\xff": "image/jpeg", b"\x89PNG\r\n\x1a\n": "image/png"}


def log(**kw):
    print(json.dumps(kw), flush=True)  # one JSON line per event in Vercel's runtime logs


def client_ip(request: Request) -> str:
    return (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()


@app.exception_handler(RuntimeError)
async def runtime_error(_, exc: RuntimeError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    return resp


@app.get("/api/health")
def health():
    return {
        "gemini_key": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "database": bool(db.db_url()),
        "model": critiq.DEFAULT_MODEL,
        "limits": {"per_ip_hour": PER_IP_HOUR, "daily": DAILY_CAP, "runs": DEFAULT_RUNS},
        "faculty_key_required": bool(os.environ.get("CRITIQ_FACULTY_KEY")),
    }


@app.get("/api/rubrics")
def rubrics():
    return critiq.rubric_public()


class EvaluateIn(BaseModel):
    image: str = Field(description="data URL or base64 of a JPEG/PNG/WebP")
    thumb: str | None = Field(default=None, description="small data URL saved for the gallery")
    subject: str = Field(max_length=40)
    student: str = Field(max_length=80)
    batch: str | None = Field(default=None, max_length=80)
    title: str | None = Field(default=None, max_length=120)
    brief: str | None = Field(default=None, max_length=1500)
    runs: int | None = Field(default=None, ge=1, le=5)


def _decode(data: str):
    mime = "image/jpeg"
    if data.startswith("data:"):
        head, data = data.split(",", 1)
        mime = head[5:].split(";")[0] or mime
    try:
        raw = base64.b64decode(data, validate=True)
    except ValueError:
        raise HTTPException(400, "That image couldn't be read.") from None
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image too large after resizing (max 3 MB).")
    real = next((m for sig, m in MAGIC.items() if raw.startswith(sig)), None)
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        real = "image/webp"
    if not real:
        raise HTTPException(415, "Upload a JPEG, PNG or WebP image.")
    return raw, real  # trust the bytes, not the label


@app.post("/api/evaluate")
def evaluate(body: EvaluateIn, request: Request):
    if body.subject not in critiq.RUBRICS:
        raise HTTPException(400, f"Unknown subject '{body.subject}'.")
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        raise HTTPException(503, "GEMINI_API_KEY is not set in Vercel → Settings → Environment Variables.")
    if body.thumb and (len(body.thumb) > MAX_THUMB_CHARS or not body.thumb.startswith("data:image/")):
        raise HTTPException(400, "Thumbnail must be a small data:image URL.")
    raw, mime = _decode(body.image)
    ip = client_ip(request)
    u = db.usage(ip)
    if u["day"] >= DAILY_CAP:
        raise HTTPException(429, "The demo has hit today's grading limit. Try again tomorrow.")
    if u["ip_hour"] >= PER_IP_HOUR:
        raise HTTPException(429, f"You've graded {PER_IP_HOUR} pieces this hour. Try again in a little while.")
    db.record_usage(ip)
    brief = body.brief or critiq.RUBRICS[body.subject]["brief"]
    started = time.time()
    report = critiq.evaluate(raw, mime, body.subject, brief, runs=body.runs or DEFAULT_RUNS)
    log(event="evaluate", subject=body.subject, runs=report["runs"], percent=report["percent"],
        flagged=len(report["needs_faculty"]), ms=int((time.time() - started) * 1000))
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
    reviewer: str | None = Field(default=None, max_length=80)
    comment: str | None = Field(default=None, max_length=2000)


@app.post("/api/submissions/{sid}/decision")
def decision(sid: int, body: DecisionIn, x_faculty_key: str | None = Header(default=None)):
    key = os.environ.get("CRITIQ_FACULTY_KEY")  # optional: lock approvals for a real class; the public demo leaves it open
    if key and not hmac.compare_digest(x_faculty_key or "", key):
        raise HTTPException(401, "Faculty key required to approve or return work.")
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
