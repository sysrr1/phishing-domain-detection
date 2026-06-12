"""
Database module — SQLite via SQLAlchemy.

Stores prediction results so GET /api/stats can aggregate them.
"""

import os
from datetime import datetime, timezone

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    create_engine,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DB_PATH = os.path.join(PROJECT_ROOT, "data", "predictions.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    """Stores every prediction made through the API."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    domain = Column(String(512), nullable=False, index=True)
    label = Column(String(64), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    features_json = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db():
    """Create all tables if they don't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    Base.metadata.create_all(bind=engine)


def get_db():
    """FastAPI dependency — yields a DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def save_prediction(db: Session, domain: str, label: str, confidence: float, features_json: str):
    """Insert a prediction record."""
    pred = Prediction(
        domain=domain,
        label=label,
        confidence=confidence,
        features_json=features_json,
    )
    db.add(pred)
    db.commit()
    db.refresh(pred)
    return pred


def get_stats(db: Session) -> dict:
    """Return aggregate statistics."""
    total = db.query(func.count(Prediction.id)).scalar() or 0
    label_counts = (
        db.query(Prediction.label, func.count(Prediction.id))
        .group_by(Prediction.label)
        .all()
    )
    label_distribution = {label: count for label, count in label_counts}

    # Top risky TLDs (domains predicted as phishing)
    phishing_domains = (
        db.query(Prediction.domain)
        .filter(Prediction.label == "phishing")
        .all()
    )
    tld_counter: dict = {}
    for (dom,) in phishing_domains:
        parts = dom.rsplit(".", 1)
        tld = parts[-1] if len(parts) > 1 else "unknown"
        tld_counter[tld] = tld_counter.get(tld, 0) + 1
    top_risky_tlds = sorted(tld_counter.items(), key=lambda x: x[1], reverse=True)[:10]

    return {
        "total_domains_analysed": total,
        "label_distribution": label_distribution,
        "top_risky_tlds": [{"tld": tld, "count": c} for tld, c in top_risky_tlds],
    }
