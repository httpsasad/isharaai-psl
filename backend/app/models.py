from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    is_admin: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "is_admin": bool(self.is_admin),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class Sign(Base):
    __tablename__ = "signs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    slug: Mapped[str] = mapped_column(String(120), unique=True, index=True, nullable=False)
    english: Mapped[str] = mapped_column(String(200), nullable=False)
    urdu: Mapped[str] = mapped_column(String(200), nullable=False)
    roman_urdu: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    is_dynamic: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "slug": self.slug,
            "english": self.english,
            "urdu": self.urdu,
            "roman_urdu": self.roman_urdu,
            "category": self.category,
            "description": self.description,
            "is_dynamic": bool(self.is_dynamic),
        }


class Phrase(Base):
    __tablename__ = "phrases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    sign_slugs: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    english_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    urdu_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    roman_urdu_text: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "title": self.title,
            "sign_slugs": list(self.sign_slugs or []),
            "english_text": self.english_text,
            "urdu_text": self.urdu_text,
            "roman_urdu_text": self.roman_urdu_text,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class QuizSession(Base):
    __tablename__ = "quiz_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False)
    mode: Mapped[str] = mapped_column(String(40), nullable=False)
    # Server-side only: each question carries correct_slug; it is never
    # returned to the client in the start response.
    questions: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    answered: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    score: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    finished: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)


class QuizAnswer(Base):
    __tablename__ = "quiz_answers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    session_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    sign_slug: Mapped[str] = mapped_column(String(120), nullable=False)
    chosen_slug: Mapped[str] = mapped_column(String(120), nullable=False)
    category: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    correct: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)


class Contribution(Base):
    __tablename__ = "contributions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True, nullable=False)
    sign_slug: Mapped[str] = mapped_column(String(120), index=True, nullable=False)
    frames: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    frame_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    consent: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, nullable=False)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)

    def to_dict(self, include_frames: bool = False, user_email: str | None = None) -> dict:
        data = {
            "id": self.id,
            "user_id": self.user_id,
            "sign_slug": self.sign_slug,
            "frame_count": self.frame_count,
            "consent": bool(self.consent),
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "reviewed_at": self.reviewed_at.isoformat() if self.reviewed_at else None,
        }
        if user_email is not None:
            data["user_email"] = user_email
        if include_frames:
            data["frames"] = self.frames
        return data


class EmergencyPhrase(Base):
    __tablename__ = "emergency_phrases"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    english: Mapped[str] = mapped_column(String(300), nullable=False)
    urdu: Mapped[str] = mapped_column(String(300), nullable=False)
    roman_urdu: Mapped[str] = mapped_column(String(300), nullable=False)
    sign_slugs: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "english": self.english,
            "urdu": self.urdu,
            "roman_urdu": self.roman_urdu,
            "sign_slugs": list(self.sign_slugs or []),
        }
