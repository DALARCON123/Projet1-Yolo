# backend/main_backend.py
"""
Point d'entrée backend : prépare la BD, charge YOLO et
offre run_full_analysis pour le frontend Streamlit.
"""

from pathlib import Path
from typing import Dict, Any

from sqlalchemy.orm import Session

from .database import SessionLocal, init_db
from .yolo_inference import load_model, process_video_with_yolo
from . import crud

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
VIDEOS_DIR = DATA_DIR / "videos"
OUTPUTS_DIR = DATA_DIR / "outputs" / "yolo_runs"

WEIGHTS_PATH = BASE_DIR / "yolov8n.pt"

_model = None


def get_model():
    global _model
    if _model is None:
        _model = load_model(WEIGHTS_PATH)
    return _model


def run_full_analysis(
    video_filename: str,
    user_name: str,
    user_email: str,
    conf_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Fonction principale appelée par le frontend.
    """
    init_db()
    db: Session = SessionLocal()

    try:
        video_path = VIDEOS_DIR / video_filename
        if not video_path.exists():
            raise FileNotFoundError(f"Vidéo non trouvée: {video_path}")

        user = crud.get_or_create_user(db, name=user_name, email=user_email)
        video = crud.create_video(db, title=video_filename, path=str(video_path), fps=None)

        model = get_model()
        model_name = WEIGHTS_PATH.name

        # On crée d'abord le run sans chemins
        run = crud.create_run(
            db=db,
            user_id=user.id,
            video_id=video.id,
            model_name=model_name,
            conf_threshold=conf_threshold,
        )

        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

        result = process_video_with_yolo(
            db=db,
            run_id=run.id,
            video_path=video_path,
            output_dir=OUTPUTS_DIR,
            model=model,
            conf_threshold=conf_threshold,
        )

        crud.update_run_paths(
            db=db,
            run_id=run.id,
            annotated_video_path=str(result["annotated_video_path"]),
            csv_path=str(result["csv_path"]),
        )

        return {
            "user": {"id": user.id, "name": user.name, "email": user.email},
            "video": {"id": video.id, "title": video.title, "path": video.path},
            "run": {
                "id": run.id,
                "model_name": model_name,
                "conf_threshold": conf_threshold,
            },
            "counts": result["counts"],
            "annotated_video_path": str(result["annotated_video_path"]),
            "csv_path": str(result["csv_path"]),
            "fps": result["fps"],
            "frame_width": result["frame_width"],
            "frame_height": result["frame_height"],
            "line_y": result["line_y"],
        }
    finally:
        db.close()
