# frontend/utils_front.py
"""
Fonctions utilitaires pour le frontend Streamlit.
Gestion des fichiers vidéo et mise en forme des résultats.
"""

from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

# Dossiers à partir de la racine du projet
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
VIDEOS_DIR = DATA_DIR / "videos"
OUTPUTS_DIR = DATA_DIR / "outputs" / "yolo_runs"


def ensure_folders():
    """Crée les dossiers data/, data/videos et data/outputs/yolo_runs si besoin."""
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def save_uploaded_video(uploaded_file) -> str:
    """
    Sauvegarde un fichier uploadé par l'utilisateur dans data/videos.
    Retourne le nom du fichier (pas le path complet).
    """
    ensure_folders()

    filename = uploaded_file.name
    target_path = VIDEOS_DIR / filename

    with open(target_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return filename


def list_video_files() -> List[str]:
    """Retourne la liste des fichiers .mp4 présents dans data/videos."""
    ensure_folders()
    video_files = sorted(p.name for p in VIDEOS_DIR.glob("*.mp4"))
    return video_files


def counts_to_dataframe(counts: Dict[str, Dict[str, int]]) -> pd.DataFrame:
    """
    Transforme le dict des compteurs en DataFrame pratique pour affichage.
    counts = { "car": {"up": 0, "down": 0, "total": 0}, ...}
    """
    rows = []
    for class_name, d in counts.items():
        rows.append(
            {
                "classe": class_name,
                "up": d.get("up", 0),
                "down": d.get("down", 0),
                "total": d.get("total", 0),
            }
        )
    df = pd.DataFrame(rows)
    return df


def pretty_counts_text(counts: Dict[str, Dict[str, int]]) -> str:
    """
    Retourne un petit résumé texte.
    """
    lines = []
    for cname, d in counts.items():
        line = (
            f"{cname.capitalize()} : total={d['total']} "
            f"(↑{d['up']} / ↓{d['down']})"
        )
        lines.append(line)
    return "\n".join(lines)
