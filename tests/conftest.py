import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))
os.environ.setdefault("DATABASE_URL", "postgresql://postgres@/postgres?host=/tmp/pg&port=5433")
os.environ["GEMINI_API_KEY"] = "test-key"
os.environ["CRITIQ_PER_IP_HOUR"] = "3"
os.environ["CRITIQ_DAILY_CAP"] = "5"
os.environ.pop("CRITIQ_FACULTY_KEY", None)

import _critiq as critiq  # noqa: E402

# A tiny real PNG (1x1) so the magic-byte check passes.
PNG = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000"
                    "1f15c4890000000d49444154789c6360000002000100e221bc330000000049454e44ae426082")


class FakeModels:
    """Each call returns the next scripted Evaluation: lets tests control the 3 'runs'."""
    def __init__(self, script):
        self.script, self.i = script, 0

    def generate_content(self, model, contents, config):
        ev = self.script[self.i % len(self.script)]
        self.i += 1

        class R:
            parsed = ev
            text = ev.model_dump_json()
        return R()


def make_eval(scores, confs=None, subject="concept"):
    names = [c[0] for c in critiq.RUBRICS[subject]["criteria"]]
    confs = confs or [0.9] * len(names)
    return critiq.Evaluation(first_impression="Bold shapes.", improvements=["Push value contrast.", "Simplify the tail."], encouragement="Great start.",
                             criteria=[critiq.CriterionScore(criterion=n, score=s, evidence=f"{n} evidence", confidence=c) for n, s, c in zip(names, scores, confs, strict=True)])


@pytest.fixture
def gemini(monkeypatch):
    holder = {}

    def install(script):
        fm = FakeModels(script)

        class C:
            models = fm
        import google.genai as g
        monkeypatch.setattr(g, "Client", lambda *a, **k: C())
        holder["m"] = fm
        return fm
    install([make_eval([4, 4, 4, 4, 4])])
    return install


@pytest.fixture
def client():
    from fastapi.testclient import TestClient

    import _db as db
    from index import app
    with db.connect() as c:
        c.execute("TRUNCATE submissions, usage_events")
    with TestClient(app) as tc:
        yield tc
