"""SQLAlchemy + SQLite setup. Seeds on startup; ephemeral-DB friendly
(re-seeding is idempotent, so a wiped SQLite file just repopulates)."""
import os
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from .auth import hash_password
from .catalog import EMERGENCY_PHRASES, build_catalog
from .models import Base, EmergencyPhrase, Sign, User

BACKEND_DIR = Path(__file__).resolve().parent.parent

DATABASE_URL = os.environ.get(
    "DATABASE_URL", f"sqlite:///{BACKEND_DIR / 'isharaai.db'}"
)

_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=_connect_args, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

# Demo accounts (documented in README; demo only, not for production).
DEMO_USER = ("Demo User", "demo@isharaai.pk", "Demo123!", False)
ADMIN_USER = ("Admin", "admin@isharaai.pk", "Admin123!", True)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        # Signs: seed only when empty so admin edits/deletes survive restarts
        # of a persistent DB, while a fresh ephemeral DB repopulates fully.
        if db.scalar(select(Sign.id).limit(1)) is None:
            db.add_all(Sign(**entry) for entry in build_catalog())
        if db.scalar(select(EmergencyPhrase.id).limit(1)) is None:
            db.add_all(EmergencyPhrase(**entry) for entry in EMERGENCY_PHRASES)
        for name, email, password, is_admin in (DEMO_USER, ADMIN_USER):
            exists = db.scalar(select(User).where(User.email == email))
            if exists is None:
                db.add(
                    User(
                        name=name,
                        email=email,
                        password_hash=hash_password(password),
                        is_admin=is_admin,
                    )
                )
        db.commit()
    finally:
        db.close()
