# Critiq — AI evaluator for creative work

Faculty upload a student's artwork, Gemini scores it against the subject rubric three
times, and faculty approve or override before anything reaches the student.
The dashboard shows live AI-vs-faculty agreement from real decisions.

## How it fits together

```
index.html (faculty page)
   │  resizes the image in the browser, POST /api/evaluate
   ▼
api/index.py  (FastAPI, a Vercel serverless function)
   ├── api/_critiq.py  rubrics + prompt + 3 parallel Gemini calls → median, spread, confidence
   └── api/_db.py      Postgres: saves drafts, decisions, computes /api/stats
```

1. **Grade** – `POST /api/evaluate` sends image + rubric to Gemini with a Pydantic
   response schema, three times in parallel. Median score per criterion; any criterion
   with confidence < 0.75 or run spread > 0.5 is flagged for faculty.
2. **Review** – faculty can change any score, then approve (released) or return.
3. **Measure** – `GET /api/stats` compares AI scores with final faculty scores:
   exact agreement, within ±1, override rate.

## Deploy (Vercel)

1. Import this GitHub repo in Vercel (framework preset: Other).
2. Storage → create a **Neon Postgres** database and connect it (sets `DATABASE_URL`).
3. Settings → Environment Variables → add `GEMINI_API_KEY`. Optional: `CRITIQ_MODEL`.
4. Redeploy. Open the site; the sidebar dot turns green when both are set.

## Run locally

```bash
pip install -r requirements.txt uvicorn
export GEMINI_API_KEY=...   DATABASE_URL=postgresql://...
uvicorn api.index:app --reload   # API on :8000 (serve index.html separately)
```

Sample images in `samples/` are free-licence Unsplash photos.

## Production safeguards
- **Rate limits** protect the Gemini quota on the public demo: `CRITIQ_PER_IP_HOUR` (default 5) gradings per visitor per hour, `CRITIQ_DAILY_CAP` (default 40) per day overall. `CRITIQ_RUNS` sets self-consistency runs (default 3).
- **Upload checks**: JPEG/PNG/WebP verified by file signature (not the label), 3 MB cap, small data-URL thumbnails only, length limits on every text field.
- **Optional faculty key**: set `CRITIQ_FACULTY_KEY` to require an `x-faculty-key` header for approve/return (for a real class); unset keeps the demo open.
- **Logs**: one JSON line per grading (subject, runs, percent, flagged criteria, latency) in Vercel's runtime logs.
- **Tests + CI**: pytest against Postgres with a scripted Gemini fake (median, routing, grade scales, decisions, limits, uploads); GitHub Actions on every push.
