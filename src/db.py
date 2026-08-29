from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float, Text, ForeignKey
from sqlalchemy.orm import declarative_base, relationship, sessionmaker
from datetime import datetime
import json, os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DB_PATH = os.environ.get("APP_DB_PATH", str(BASE_DIR / "db" / "app.sqlite"))

Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(f"sqlite:///{DB_PATH}", echo=False, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
Base = declarative_base()

class Video(Base):
    __tablename__ = "videos"
    id = Column(Integer, primary_key=True)
    orig_name = Column(String, nullable=False)
    stored_path = Column(String, nullable=False)
    width = Column(Integer)
    height = Column(Integer)
    fps = Column(Float)
    duration_sec = Column(Float)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    zones = relationship("Zone", cascade="all, delete-orphan")
    analyses = relationship("Analysis", cascade="all, delete-orphan")

class Zone(Base):
    __tablename__ = "zones"
    id = Column(Integer, primary_key=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    table_id = Column(String, nullable=False)
    polygon_json = Column(Text, nullable=False)

class Analysis(Base):
    __tablename__ = "analyses"
    id = Column(Integer, primary_key=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    status = Column(String, default="done")
    message = Column(Text, default="")
    events_csv = Column(String)
    summary_csv = Column(String)
    video_out = Column(String)
