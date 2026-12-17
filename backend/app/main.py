"""IsharaAI FYP backend — FastAPI + SQLAlchemy + SQLite.

Honesty: the real trained model is the static PSL alphabet image
classifier (POST /api/recognize/image, real dataset via the ML agent).
Dynamic landmark-sequence recognition (POST /api/recognize) is
pipeline-ready only — deterministic demo predictions, clearly flagged.
Sign descriptions are placeholders; no accuracy is claimed beyond the
alphabet model's own metadata JSON.
"""
import math
import random
import re
import uuid
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .auth import create_token, decode_token, hash_password, verify_password
from .catalog import build_catalog
from .database import BACKEND_DIR, get_db, init_db
from .models import (
    Contribution,
    EmergencyPhrase,
    Phrase,
    QuizAnswer,
    QuizSession,
    Sign,
    User,
    utcnow,
)
from .image_recognizer import (
    ALPHABET_NOTE,
    InvalidImageError,
    ModelUnavailableError,
    alphabet_recognizer,
)
from .recognizer import FRAME_DIM, MODEL_NOTE, recognizer

app = FastAPI(title="IsharaAI API", version="1.0.0",
              description="Pakistan Sign Language learning platform (FYP demo).")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Seed at import (idempotent) so the app works under uvicorn, TestClient
# without a lifespan context, and ephemeral-DB hosts alike.
init_db()

_bearer = HTTPBearer(auto_error=False)
_CATALOG_BY_SLUG = {s["slug"]: s for s in build_catalog()}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# --------------------------------------------------------------------------
# Schemas
# --------------------------------------------------------------------------
class RegisterIn(BaseModel):
    name: str
    email: str
    password: str


class LoginIn(BaseModel):
    email: str
    password: str


class RecognizeIn(BaseModel):
    frames: list[list[float]]


class PhraseIn(BaseModel):
    title: str
    sign_slugs: list[str]


class QuizStartIn(BaseModel):
    category: str
    mode: str = "sign-to-meaning"
    count: int = 5


class QuizAnswerIn(BaseModel):
    question_index: int
    chosen_slug: str


class ContributeIn(BaseModel):
    sign_slug: str
    frames: list[list[float]]
    consent: bool = False


class ReviewIn(BaseModel):
    decision: str


class SignIn(BaseModel):
    slug: str
    english: str
    urdu: str
    roman_urdu: str
    category: str
    description: str = ""
    is_dynamic: bool = True


class SignUpdateIn(BaseModel):
    english: str | None = None
    urdu: str | None = None
    roman_urdu: str | None = None
    category: str | None = None
    description: str | None = None
    is_dynamic: bool | None = None


# --------------------------------------------------------------------------
# Helpers / dependencies
# --------------------------------------------------------------------------
def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Authentication required")
    payload = decode_token(credentials.credentials)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    user = db.get(User, int(payload.get("sub", 0)))
    if user is None:
        raise HTTPException(status_code=401, detail="User not found")
    return user


def get_current_admin(user: User = Depends(get_current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


def validate_frames(frames: list[list[float]]) -> None:
    if not frames:
        raise HTTPException(status_code=422, detail="frames must be a non-empty list")
    for i, frame in enumerate(frames):
        if len(frame) != FRAME_DIM:
            raise HTTPException(
                status_code=422,
                detail=f"frame {i} must have exactly {FRAME_DIM} floats, got {len(frame)}",
            )
        if any(not math.isfinite(v) for v in frame):
            raise HTTPException(status_code=422, detail=f"frame {i} contains non-finite values")


def sign_lookup(db: Session, slug: str) -> dict:
    sign = db.scalar(select(Sign).where(Sign.slug == slug))
    if sign is not None:
        return sign.to_dict()
    if slug in _CATALOG_BY_SLUG:
        return dict(_CATALOG_BY_SLUG[slug])
    return {"slug": slug, "english": slug, "urdu": slug, "roman_urdu": slug,
            "category": "unknown", "description": "", "is_dynamic": True}


# --------------------------------------------------------------------------
# Health / model
# --------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "isharaai",
        # Core (real) model status; both statuses also given explicitly.
        "model_status": alphabet_recognizer.model_status,
        "alphabet_model_status": alphabet_recognizer.model_status,
        "dynamic_model_status": recognizer.model_status,
    }


@app.get("/api/model/status")
def model_status():
    alphabet_config = alphabet_recognizer.config or {}
    return {
        "model_status": alphabet_recognizer.model_status,
        "alphabet": {
            "model_status": alphabet_recognizer.model_status,
            "classes": len(alphabet_recognizer.labels),
            "labels": alphabet_recognizer.labels,
            "detail": alphabet_recognizer.detail,
            "endpoint": "/api/recognize/image",
            "note": ALPHABET_NOTE,
            # Dataset provenance / metrics exactly as documented by the ML
            # agent in alphabet_model.json (empty until artifact present).
            "provenance": alphabet_config.get("provenance", {}),
        },
        "dynamic": {
            "model_status": recognizer.model_status,
            "classes": 50,
            "labels": recognizer.labels,
            "detail": recognizer.detail,
            "endpoint": "/api/recognize",
            "note": MODEL_NOTE,
        },
        "alphabet_classes": len(alphabet_recognizer.labels),
        "dynamic_classes": 50,
        "classes": len(alphabet_recognizer.labels),
        "note": ALPHABET_NOTE + " " + MODEL_NOTE,
    }


# --------------------------------------------------------------------------
# Auth
# --------------------------------------------------------------------------
@app.post("/api/auth/register", status_code=201)
def register(payload: RegisterIn, db: Session = Depends(get_db)):
    name = payload.name.strip()
    email = payload.email.strip().lower()
    if not name:
        raise HTTPException(status_code=400, detail="Name is required")
    if not _EMAIL_RE.match(email):
        raise HTTPException(status_code=400, detail="Invalid email address")
    if len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters")
    if db.scalar(select(User).where(User.email == email)) is not None:
        raise HTTPException(status_code=409, detail="Email already registered")
    user = User(name=name, email=email,
                password_hash=hash_password(payload.password), is_admin=False)
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"token": create_token(user), "user": user.to_dict()}


@app.post("/api/auth/login")
def login(payload: LoginIn, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return {"token": create_token(user), "user": user.to_dict()}


@app.get("/api/auth/me")
def me(user: User = Depends(get_current_user)):
    return {"user": user.to_dict()}


# --------------------------------------------------------------------------
# Sign catalog
# --------------------------------------------------------------------------
@app.get("/api/signs")
def list_signs(category: str | None = None, q: str | None = None,
               db: Session = Depends(get_db)):
    stmt = select(Sign).order_by(Sign.id)
    if category:
        stmt = stmt.where(Sign.category == category)
    signs = db.scalars(stmt).all()
    if q:
        needle = q.strip().lower()
        signs = [
            s for s in signs
            if needle in s.slug.lower() or needle in s.english.lower()
            or needle in s.urdu.lower() or needle in s.roman_urdu.lower()
        ]
    return [s.to_dict() for s in signs]


@app.get("/api/signs/{slug}")
def get_sign(slug: str, db: Session = Depends(get_db)):
    sign = db.scalar(select(Sign).where(Sign.slug == slug))
    if sign is None:
        raise HTTPException(status_code=404, detail="Sign not found")
    return sign.to_dict()


@app.get("/api/categories")
def categories(db: Session = Depends(get_db)):
    rows = db.execute(
        select(Sign.category, func.count(Sign.id)).group_by(Sign.category)
    ).all()
    counts = {category: count for category, count in rows}
    # Stable, curriculum-friendly order; unknown admin-added categories last.
    order = ["greetings", "family", "food", "daily", "feelings",
             "emergency", "actions", "alphabet"]
    ordered = [c for c in order if c in counts] + sorted(set(counts) - set(order))
    return [{"category": c, "count": counts[c]} for c in ordered]


# --------------------------------------------------------------------------
# Recognition (auth required)
# --------------------------------------------------------------------------
@app.post("/api/recognize")
def recognize(payload: RecognizeIn, db: Session = Depends(get_db),
              user: User = Depends(get_current_user)):
    validate_frames(payload.frames)
    labels, probs = recognizer.predict(payload.frames)
    ranked = sorted(zip(labels, probs), key=lambda pair: pair[1], reverse=True)
    top3 = []
    for slug, prob in ranked[:3]:
        info = sign_lookup(db, slug)
        top3.append({
            "slug": slug,
            "english": info["english"],
            "urdu": info["urdu"],
            "confidence": round(float(prob), 6),
        })
    best = top3[0]
    status = recognizer.model_status
    return {
        "predicted_sign": best["slug"],
        "english": best["english"],
        "urdu": best["urdu"],
        "confidence": best["confidence"],
        "top3": top3,
        "model_status": status,
        # Clearly flagged: pipeline-ready demo, not real dynamic recognition.
        "is_demo_prediction": status != "real-dynamic-model",
        "note": MODEL_NOTE,
    }


MAX_IMAGE_BYTES = 10 * 1024 * 1024


@app.post("/api/recognize/image")
async def recognize_image(file: UploadFile = File(...),
                          user: User = Depends(get_current_user)):
    """Static PSL alphabet recognition from an uploaded image (real model).

    Returns 503 with model_status=fallback-demo when the alphabet artifact
    is absent — no prediction is faked. Invalid image bytes -> 400.
    """
    data = await file.read()
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image file too large (max 10 MB)")
    try:
        return alphabet_recognizer.predict(data)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ModelUnavailableError as exc:
        return JSONResponse(
            status_code=503,
            content={
                "detail": str(exc),
                "model_status": "fallback-demo",
                "is_demo_prediction": True,
                "note": ALPHABET_NOTE,
            },
        )


# --------------------------------------------------------------------------
# Phrases
# --------------------------------------------------------------------------
@app.post("/api/phrases", status_code=201)
def create_phrase(payload: PhraseIn, db: Session = Depends(get_db),
                  user: User = Depends(get_current_user)):
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title is required")
    if not payload.sign_slugs:
        raise HTTPException(status_code=400, detail="sign_slugs must be non-empty")
    signs = []
    for slug in payload.sign_slugs:
        sign = db.scalar(select(Sign).where(Sign.slug == slug))
        if sign is None:
            raise HTTPException(status_code=400, detail=f"Unknown sign slug: {slug}")
        signs.append(sign)
    phrase = Phrase(
        user_id=user.id,
        title=title,
        sign_slugs=list(payload.sign_slugs),
        english_text=" ".join(s.english for s in signs),
        urdu_text=" ".join(s.urdu for s in signs),
        roman_urdu_text=" ".join(s.roman_urdu for s in signs),
    )
    db.add(phrase)
    db.commit()
    db.refresh(phrase)
    return phrase.to_dict()


@app.get("/api/phrases")
def list_phrases(db: Session = Depends(get_db),
                 user: User = Depends(get_current_user)):
    phrases = db.scalars(
        select(Phrase).where(Phrase.user_id == user.id).order_by(Phrase.id.desc())
    ).all()
    return [p.to_dict() for p in phrases]


@app.delete("/api/phrases/{phrase_id}")
def delete_phrase(phrase_id: int, db: Session = Depends(get_db),
                  user: User = Depends(get_current_user)):
    phrase = db.get(Phrase, phrase_id)
    if phrase is None or phrase.user_id != user.id:
        raise HTTPException(status_code=404, detail="Phrase not found")
    db.delete(phrase)
    db.commit()
    return {"deleted": True, "id": phrase_id}


# --------------------------------------------------------------------------
# Learning: lessons, quiz, progress
# --------------------------------------------------------------------------
def _progress_by_category(db: Session, user_id: int) -> dict:
    answers = db.scalars(
        select(QuizAnswer).where(QuizAnswer.user_id == user_id)
    ).all()
    grouped: dict[str, dict] = defaultdict(lambda: {"attempts": 0, "correct": 0})
    for answer in answers:
        grouped[answer.category]["attempts"] += 1
        if answer.correct:
            grouped[answer.category]["correct"] += 1
    for stats in grouped.values():
        stats["accuracy"] = (
            round(stats["correct"] / stats["attempts"], 4) if stats["attempts"] else 0.0
        )
    return dict(grouped)


@app.get("/api/learn/lessons")
def lessons(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    progress = _progress_by_category(db, user.id)
    return [
        {
            "category": entry["category"],
            "sign_count": entry["count"],
            "count": entry["count"],
            "attempts": progress.get(entry["category"], {}).get("attempts", 0),
            "correct": progress.get(entry["category"], {}).get("correct", 0),
            "accuracy": progress.get(entry["category"], {}).get("accuracy", 0.0),
        }
        for entry in categories(db)
    ]


@app.post("/api/learn/quiz/start", status_code=201)
def quiz_start(payload: QuizStartIn, db: Session = Depends(get_db),
               user: User = Depends(get_current_user)):
    if payload.mode.replace("_", "-") not in ("sign-to-meaning", "meaning-to-sign"):
        raise HTTPException(
            status_code=400,
            detail="mode must be 'sign-to-meaning' or 'meaning-to-sign'",
        )
    if payload.count < 1:
        raise HTTPException(status_code=400, detail="count must be at least 1")
    all_signs = db.scalars(select(Sign).order_by(Sign.id)).all()
    if payload.category in ("all", "mixed"):
        pool = all_signs
    else:
        pool = [s for s in all_signs if s.category == payload.category]
    if len(pool) < 4:
        raise HTTPException(
            status_code=400,
            detail=f"Category '{payload.category}' has too few signs for a quiz",
        )
    rng = random.Random()
    chosen = rng.sample(pool, min(payload.count, len(pool)))
    questions = []
    for sign in chosen:
        distractors = [s for s in pool if s.slug != sign.slug]
        if len(distractors) < 3:
            distractors = [s for s in all_signs if s.slug != sign.slug]
        options = [sign.slug] + [s.slug for s in rng.sample(distractors, 3)]
        rng.shuffle(options)
        if payload.mode.replace("_", "-") == "sign-to-meaning":
            prompt = f"What does the sign '{sign.english}' mean?"
        else:
            prompt = f"Which sign means '{sign.english}' ({sign.roman_urdu})?"
        questions.append({
            "sign_slug": sign.slug,
            "prompt": prompt,
            "prompt_urdu": sign.urdu,
            "options": options,
            "correct_slug": sign.slug,  # server-side only, stripped below
            "category": sign.category,
        })
    session = QuizSession(
        id=uuid.uuid4().hex,
        user_id=user.id,
        category=payload.category,
        mode=payload.mode.replace("_", "-"),
        questions=questions,
        answered=[],
        score=0,
        total=len(questions),
        finished=False,
    )
    db.add(session)
    db.commit()
    by_slug = {s.slug: s for s in all_signs}
    public_questions = []
    for index, question in enumerate(questions):
        public_questions.append({
            "question_id": f"{session.id}:{index}",
            "question_index": index,
            "sign_slug": question["sign_slug"],
            "prompt": question["prompt"],
            "prompt_urdu": question["prompt_urdu"],
            "options": question["options"],
            "option_details": [
                {
                    "slug": slug,
                    "english": by_slug[slug].english,
                    "urdu": by_slug[slug].urdu,
                    "roman_urdu": by_slug[slug].roman_urdu,
                }
                for slug in question["options"]
            ],
            # correct_slug / answer index intentionally NOT exposed.
        })
    return {
        "session_id": session.id,
        "id": session.id,
        "category": session.category,
        "mode": session.mode,
        "total": session.total,
        "questions": public_questions,
    }


def _owned_session(db: Session, session_id: str, user: User) -> QuizSession:
    session = db.get(QuizSession, session_id)
    if session is None or session.user_id != user.id:
        raise HTTPException(status_code=404, detail="Quiz session not found")
    return session


@app.post("/api/learn/quiz/{session_id}/answer")
def quiz_answer(session_id: str, payload: QuizAnswerIn,
                db: Session = Depends(get_db),
                user: User = Depends(get_current_user)):
    session = _owned_session(db, session_id, user)
    if session.finished:
        raise HTTPException(status_code=400, detail="Quiz session already finished")
    questions = list(session.questions or [])
    if not 0 <= payload.question_index < len(questions):
        raise HTTPException(status_code=400, detail="question_index out of range")
    answered = list(session.answered or [])
    if payload.question_index in answered:
        raise HTTPException(status_code=400, detail="Question already answered")
    question = questions[payload.question_index]
    if payload.chosen_slug not in question["options"]:
        raise HTTPException(status_code=400, detail="chosen_slug is not one of the options")
    correct = payload.chosen_slug == question["correct_slug"]
    if correct:
        session.score += 1
    answered.append(payload.question_index)
    session.answered = answered
    db.add(QuizAnswer(
        user_id=user.id,
        session_id=session.id,
        sign_slug=question["correct_slug"],
        chosen_slug=payload.chosen_slug,
        category=question["category"],
        correct=correct,
    ))
    db.commit()
    return {
        "correct": correct,
        "correct_slug": question["correct_slug"],
        "score_so_far": session.score,
        "answered": len(answered),
        "total": session.total,
    }


@app.post("/api/learn/quiz/{session_id}/finish")
def quiz_finish(session_id: str, db: Session = Depends(get_db),
                user: User = Depends(get_current_user)):
    session = _owned_session(db, session_id, user)
    session.finished = True
    db.commit()
    return {
        "session_id": session.id,
        "score": session.score,
        "total": session.total,
        "accuracy": round(session.score / session.total, 4) if session.total else 0.0,
    }


@app.get("/api/learn/progress")
def learn_progress(db: Session = Depends(get_db),
                   user: User = Depends(get_current_user)):
    answers = db.scalars(
        select(QuizAnswer).where(QuizAnswer.user_id == user.id)
    ).all()
    attempts = len(answers)
    correct = sum(1 for a in answers if a.correct)
    days = sorted({a.created_at.date() for a in answers if a.created_at})
    streak = 0
    if days:
        # Consecutive-day streak ending at the most recent attempt day.
        streak = 1
        cursor = days[-1]
        for day in reversed(days[:-1]):
            if day == cursor - timedelta(days=1):
                streak += 1
                cursor = day
            else:
                break
    return {
        "attempts": attempts,
        "correct": correct,
        "accuracy": round(correct / attempts, 4) if attempts else 0.0,
        "streak_days": streak,
        "by_category": _progress_by_category(db, user.id),
    }


# --------------------------------------------------------------------------
# Emergency phrases
# --------------------------------------------------------------------------
@app.get("/api/emergency")
def emergency(db: Session = Depends(get_db)):
    phrases = db.scalars(select(EmergencyPhrase).order_by(EmergencyPhrase.id)).all()
    return [p.to_dict() for p in phrases]


# --------------------------------------------------------------------------
# Contributions
# --------------------------------------------------------------------------
@app.post("/api/contribute", status_code=201)
def contribute(payload: ContributeIn, db: Session = Depends(get_db),
               user: User = Depends(get_current_user)):
    if payload.consent is not True:
        raise HTTPException(
            status_code=400,
            detail="consent must be true to contribute landmark data",
        )
    if db.scalar(select(Sign).where(Sign.slug == payload.sign_slug)) is None:
        raise HTTPException(status_code=400, detail=f"Unknown sign slug: {payload.sign_slug}")
    validate_frames(payload.frames)
    contribution = Contribution(
        user_id=user.id,
        sign_slug=payload.sign_slug,
        frames=payload.frames,
        frame_count=len(payload.frames),
        consent=True,
        status="pending",
    )
    db.add(contribution)
    db.commit()
    db.refresh(contribution)
    return contribution.to_dict()


@app.get("/api/contribute/mine")
def my_contributions(db: Session = Depends(get_db),
                     user: User = Depends(get_current_user)):
    rows = db.scalars(
        select(Contribution)
        .where(Contribution.user_id == user.id)
        .order_by(Contribution.id.desc())
    ).all()
    return [c.to_dict() for c in rows]


# --------------------------------------------------------------------------
# Admin
# --------------------------------------------------------------------------
@app.get("/api/admin/stats")
def admin_stats(db: Session = Depends(get_db),
                admin: User = Depends(get_current_admin)):
    def count(model, *where):
        stmt = select(func.count(model.id))
        for clause in where:
            stmt = stmt.where(clause)
        return db.scalar(stmt) or 0

    by_status = Counter(
        db.scalars(select(Contribution.status)).all()
    )
    return {
        "users": count(User),
        "total_users": count(User),
        "signs": count(Sign),
        "total_signs": count(Sign),
        "dynamic_signs": count(Sign, Sign.is_dynamic.is_(True)),
        "phrases": count(Phrase),
        "contributions": count(Contribution),
        "contributions_pending": by_status.get("pending", 0),
        "contributions_by_status": dict(by_status),
        "quiz_sessions": db.scalar(select(func.count(QuizSession.id))) or 0,
        "quiz_attempts": count(QuizAnswer),
        "model_status": alphabet_recognizer.model_status,
        "alphabet_model_status": alphabet_recognizer.model_status,
        "dynamic_model_status": recognizer.model_status,
    }


@app.get("/api/admin/contributions")
def admin_contributions(status: str | None = None, db: Session = Depends(get_db),
                        admin: User = Depends(get_current_admin)):
    stmt = select(Contribution).order_by(Contribution.id.desc())
    if status:
        stmt = stmt.where(Contribution.status == status)
    rows = db.scalars(stmt).all()
    emails = {u.id: u.email for u in db.scalars(select(User)).all()}
    return [c.to_dict(user_email=emails.get(c.user_id)) for c in rows]


@app.post("/api/admin/contributions/{contribution_id}/review")
def admin_review(contribution_id: int, payload: ReviewIn,
                 db: Session = Depends(get_db),
                 admin: User = Depends(get_current_admin)):
    if payload.decision not in ("approved", "rejected"):
        raise HTTPException(status_code=400,
                            detail="decision must be 'approved' or 'rejected'")
    contribution = db.get(Contribution, contribution_id)
    if contribution is None:
        raise HTTPException(status_code=404, detail="Contribution not found")
    contribution.status = payload.decision
    contribution.reviewed_at = utcnow()
    db.commit()
    db.refresh(contribution)
    return contribution.to_dict()


@app.post("/api/admin/signs", status_code=201)
def admin_create_sign(payload: SignIn, db: Session = Depends(get_db),
                      admin: User = Depends(get_current_admin)):
    slug = payload.slug.strip().lower()
    if not slug:
        raise HTTPException(status_code=400, detail="slug is required")
    if db.scalar(select(Sign).where(Sign.slug == slug)) is not None:
        raise HTTPException(status_code=409, detail="Sign slug already exists")
    sign = Sign(slug=slug, english=payload.english, urdu=payload.urdu,
                roman_urdu=payload.roman_urdu, category=payload.category,
                description=payload.description, is_dynamic=payload.is_dynamic)
    db.add(sign)
    db.commit()
    db.refresh(sign)
    return sign.to_dict()


@app.put("/api/admin/signs/{slug}")
def admin_update_sign(slug: str, payload: SignUpdateIn,
                      db: Session = Depends(get_db),
                      admin: User = Depends(get_current_admin)):
    sign = db.scalar(select(Sign).where(Sign.slug == slug))
    if sign is None:
        raise HTTPException(status_code=404, detail="Sign not found")
    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(sign, field, value)
    db.commit()
    db.refresh(sign)
    return sign.to_dict()


@app.delete("/api/admin/signs/{slug}")
def admin_delete_sign(slug: str, db: Session = Depends(get_db),
                      admin: User = Depends(get_current_admin)):
    sign = db.scalar(select(Sign).where(Sign.slug == slug))
    if sign is None:
        raise HTTPException(status_code=404, detail="Sign not found")
    db.delete(sign)
    db.commit()
    return {"deleted": True, "slug": slug}


# --------------------------------------------------------------------------
# Unknown API routes -> JSON 404; static frontend (SPA) if built
# --------------------------------------------------------------------------
@app.api_route("/api/{path:path}",
               methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
def api_not_found(path: str):
    return JSONResponse(status_code=404, content={"detail": "Not found"})


def _frontend_dist() -> Path | None:
    for candidate in (BACKEND_DIR.parent / "frontend" / "dist",
                      BACKEND_DIR / "frontend" / "dist",
                      Path.cwd() / "frontend" / "dist"):
        if (candidate / "index.html").is_file():
            return candidate
    return None


@app.get("/{path:path}")
def spa_fallback(path: str, request: Request):
    if path.startswith("api/"):
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    dist = _frontend_dist()
    if dist is None:
        if path in ("", "/"):
            return {"service": "isharaai", "status": "ok",
                    "docs": "/docs", "health": "/health",
                    "model_status": alphabet_recognizer.model_status,
                    "dynamic_model_status": recognizer.model_status}
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    if path:
        target = (dist / path).resolve()
        if target.is_file() and dist.resolve() in target.parents:
            return FileResponse(target)
    return FileResponse(dist / "index.html")
