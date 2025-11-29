# backend/crud.py
"""
Fonctions utilitaires pour interagir avec la base de données.
"""

from sqlalchemy.orm import Session

from . import models_db


# ---------- Users ----------

def get_or_create_user(db: Session, name: str, email: str, role: str = "user"):
    user = db.query(models_db.User).filter_by(email=email).first()
    if user:
        return user
    user = models_db.User(name=name, email=email, role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


# ---------- Videos ----------

def create_video(db: Session, title: str, path: str, fps: float | None):
    video = models_db.Video(title=title, path=path, fps=fps)
    db.add(video)
    db.commit()
    db.refresh(video)
    return video


# ---------- Runs ----------

def create_run(
    db: Session,
    user_id: int,
    video_id: int,
    model_name: str,
    conf_threshold: float,
    annotated_video_path: str | None = None,
    csv_path: str | None = None,
):
    run = models_db.Run(
        user_id=user_id,
        video_id=video_id,
        model_name=model_name,
        conf_threshold=conf_threshold,
        annotated_video_path=annotated_video_path,
        csv_path=csv_path,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def update_run_paths(
    db: Session,
    run_id: int,
    annotated_video_path: str,
    csv_path: str,
):
    run = db.query(models_db.Run).get(run_id)
    if run:
        run.annotated_video_path = annotated_video_path
        run.csv_path = csv_path
        db.commit()
        db.refresh(run)
    return run


# ---------- Detection events ----------

def add_detection_event(
    db: Session,
    run_id: int,
    frame_index: int,
    class_name: str,
    track_id: int | None,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    direction: str | None,
):
    det = models_db.DetectionEvent(
        run_id=run_id,
        frame_index=frame_index,
        class_name=class_name,
        track_id=track_id,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        direction=direction,
    )
    db.add(det)


# ---------- Count summaries ----------

def add_count_summary(
    db: Session,
    run_id: int,
    class_name: str,
    direction: str,
    count: int,
):
    summary = models_db.CountSummary(
        run_id=run_id,
        class_name=class_name,
        direction=direction,
        count=count,
    )
    db.add(summary)
