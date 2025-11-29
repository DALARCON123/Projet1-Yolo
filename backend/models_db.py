# backend/models_db.py
"""
Définition des modèles de base de données pour le projet YOLO.
"""

from datetime import datetime
from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime,
    Float,
    ForeignKey,
)
from sqlalchemy.orm import relationship

from .database import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    email = Column(String(200), unique=True, index=True, nullable=False)
    role = Column(String(50), default="user")

    runs = relationship("Run", back_populates="user")


class Video(Base):
    __tablename__ = "videos"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(255), nullable=False)
    path = Column(String(500), nullable=False)
    fps = Column(Float, nullable=True)
    date_added = Column(DateTime, default=datetime.utcnow)

    runs = relationship("Run", back_populates="video")


class Run(Base):
    """
    Une exécution d'analyse.
    """
    __tablename__ = "runs"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    video_id = Column(Integer, ForeignKey("videos.id"))

    date_started = Column(DateTime, default=datetime.utcnow)
    model_name = Column(String(100), nullable=False)
    conf_threshold = Column(Float, default=0.5)

    annotated_video_path = Column(String(500), nullable=True)
    csv_path = Column(String(500), nullable=True)

    user = relationship("User", back_populates="runs")
    video = relationship("Video", back_populates="runs")
    detections = relationship("DetectionEvent", back_populates="run")
    summaries = relationship("CountSummary", back_populates="run")


class DetectionEvent(Base):
    """
    Chaque détection d'objet (frame, classe, coordonnées, track_id, etc.).
    """
    __tablename__ = "detection_events"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("runs.id"), index=True)

    frame_index = Column(Integer, index=True)
    class_name = Column(String(50), index=True)
    track_id = Column(Integer, nullable=True)

    x1 = Column(Float)
    y1 = Column(Float)
    x2 = Column(Float)
    y2 = Column(Float)

    direction = Column(String(10), nullable=True)  # "up", "down" ou None

    run = relationship("Run", back_populates="detections")


class CountSummary(Base):
    """
    Statistiques finales par classe (et éventuellement par direction).
    """
    __tablename__ = "count_summaries"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(Integer, ForeignKey("runs.id"), index=True)

    class_name = Column(String(50), index=True)
    direction = Column(String(10), nullable=True)  # "up", "down" ou "total"
    count = Column(Integer, default=0)

    run = relationship("Run", back_populates="summaries")
