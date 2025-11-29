# frontend/app_front.py
"""
Application Streamlit pour le Projet 1 - YOLO.
Permet de :
 - choisir / uploader une vidéo
 - lancer l'analyse YOLO + comptage
 - visualiser les résultats (vidéo annotée, stats, CSV)
"""

from pathlib import Path
import sys
import streamlit as st

# -------------------------------------------------------------------
# Fix IMPORT : ajout dynamique de la racine du projet au PYTHONPATH
# -------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from backend.main_backend import run_full_analysis
from frontend.utils_front import (
    ensure_folders,
    save_uploaded_video,
    list_video_files,
    counts_to_dataframe,
    pretty_counts_text,
)

# -------------------------------------------------------------------
# Configuration de la page
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Projet 1 - YOLO Traffic Analytics",
    page_icon="🚗",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = DATA_DIR / "outputs" / "yolo_runs"

ensure_folders()

# -------------------------------------------------------------------
# Session state pour garder le dernier résultat
# -------------------------------------------------------------------
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None

# -------------------------------------------------------------------
# Header
# -------------------------------------------------------------------
st.title("🚗 Projet 1 – Détection & Comptage d’objets avec YOLOv8")
st.markdown(
    """
Interface pour analyser une vidéo de trafic avec YOLOv8, suivre les objets
et compter les **personnes**, **vélos**, **voitures** et **camions** qui
traversent une ligne virtuelle (comme sur la capture d’écran du prof).
"""
)

st.info(
    "💡 Conseil : utilise une courte vidéo (10–20 s) pour tester plus vite. "
    "Tu peux aussi utiliser les vidéos déjà présentes dans `data/videos/`."
)

# -------------------------------------------------------------------
# Barre latérale : paramètres utilisateur + vidéo
# -------------------------------------------------------------------
st.sidebar.header("🎯 Paramètres de l'analyse")

user_name = st.sidebar.text_input("Nom de l'utilisateur", value="Diana")
user_email = st.sidebar.text_input("Courriel", value="diana@example.com")

conf_threshold = st.sidebar.slider(
    "Seuil de confiance YOLO", min_value=0.1, max_value=0.9, value=0.5, step=0.05
)

st.sidebar.markdown("---")
st.sidebar.subheader("🎬 Choix de la vidéo")

uploaded_file = st.sidebar.file_uploader(
    "Uploader une vidéo (.mp4)",
    type=["mp4"],
    help="Elle sera enregistrée dans `data/videos/`.",
)

if uploaded_file is not None:
    uploaded_filename = save_uploaded_video(uploaded_file)
    st.sidebar.success(f"Fichier enregistré : {uploaded_filename}")

video_files = list_video_files()
selected_video = None

if video_files:
    selected_video = st.sidebar.selectbox(
        "Ou sélectionner une vidéo existante :", video_files
    )
else:
    st.sidebar.warning(
        "Aucune vidéo trouvée dans `data/videos/`. "
        "Upload une vidéo pour commencer."
    )

analyze_button = st.sidebar.button("🚀 Lancer l'analyse")

# -------------------------------------------------------------------
# Corps de la page
# -------------------------------------------------------------------
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Aperçu de la vidéo")

    # SI ya résultat anterior, mostramos SIEMPRE el video anotado
    if st.session_state["last_result"] is not None:
        st.video(st.session_state["last_result"]["annotated_video_path"])
    elif selected_video:
        # Si aún no se ha analizado, preview del video original
        st.video(str(DATA_DIR / "videos" / selected_video))
    else:
        st.write("➡️ Choisis ou upload une vidéo dans la barre latérale.")

with col_right:
    st.subheader("Informations utilisateur")
    st.write(f"**Nom :** {user_name or '—'}")
    st.write(f"**Courriel :** {user_email or '—'}")
    st.write(f"**Seuil de confiance :** {conf_threshold:.2f}")

# -------------------------------------------------------------------
# Lancer l'analyse
# -------------------------------------------------------------------
st.markdown("---")

if analyze_button:
    if not selected_video:
        st.error("⚠️ Aucune vidéo sélectionnée. Upload ou choisis un fichier.")
    elif not user_name or not user_email:
        st.error("⚠️ Merci de saisir ton nom et ton courriel.")
    else:
        with st.spinner("Analyse de la vidéo en cours... (YOLOv8 + tracking)"):
            result = run_full_analysis(
                video_filename=selected_video,
                user_name=user_name,
                user_email=user_email,
                conf_threshold=conf_threshold,
            )
        # Guardamos el resultado en session_state para usarlo en toda la página
        st.session_state["last_result"] = result
        st.success("✅ Analyse terminée ! Résultats ci-dessous.")

# -------------------------------------------------------------------
# Affichage des résultats
# -------------------------------------------------------------------
result = st.session_state["last_result"]

if result is not None:
    counts = result["counts"]
    df_counts = counts_to_dataframe(counts)

    st.header("📊 Résultats de comptage")

    # Cartes métriques
    c1, c2, c3, c4 = st.columns(4)
    for col, cname in zip([c1, c2, c3, c4], ["person", "bicycle", "car", "truck"]):
        with col:
            total = counts[cname]["total"]
            up = counts[cname]["up"]
            down = counts[cname]["down"]
            st.metric(
                label=cname.capitalize(),
                value=f"{total}",
                delta=f"↑{up} / ↓{down}",
            )

    st.subheader("Tableau de synthèse")
    st.dataframe(df_counts, use_container_width=True)

    st.subheader("Graphique – Total par classe")
    st.bar_chart(df_counts.set_index("classe")["total"])

    st.subheader("Graphique – Up vs Down")
    df_up_down = df_counts.set_index("classe")[["up", "down"]]
    st.bar_chart(df_up_down)

    st.subheader("Résumé texte")
    st.code(pretty_counts_text(counts), language="markdown")

    # -------------------------------------------------------------------
    # Vidéo annotée (cajitas verdes + línea)
    # -------------------------------------------------------------------
    st.markdown("---")
    st.header("🎥 Vidéo annotée")
    st.video(result["annotated_video_path"])

    # -------------------------------------------------------------------
    # Fichiers générés
    # -------------------------------------------------------------------
    st.subheader("📁 Fichiers générés")
    st.write(f"- Vidéo annotée : `{result['annotated_video_path']}`")
    st.write(f"- CSV des détections : `{result['csv_path']}`")

    csv_path = Path(result["csv_path"])
    if csv_path.exists():
        import pandas as pd

        df_csv = pd.read_csv(csv_path)
        st.write("Aperçu du CSV (200 premières lignes) :")
        st.dataframe(df_csv.head(200), use_container_width=True)

    with st.expander("🔍 Détails techniques (debug)"):
        st.json(result)

else:
    st.info(
        "➡️ Configure les paramètres dans la barre latérale puis clique sur "
        "« Lancer l'analyse » pour voir les résultats."
    )

# -------------------------------------------------------------------
# Sección: Videos Analizados Anteriormente
# -------------------------------------------------------------------
st.markdown("---")
st.header("📼 Videos Analizados Anteriormente")

# Buscar todos los videos procesados
processed_videos = sorted(OUTPUTS_DIR.glob("video_processed_run_*.mp4"), reverse=True)

if processed_videos:
    st.write(f"**{len(processed_videos)} análisis encontrados:**")
    
    # Mostrar en una cuadrícula de 2 columnas
    for idx in range(0, len(processed_videos), 2):
        cols = st.columns(2)
        
        for col_idx, col in enumerate(cols):
            video_idx = idx + col_idx
            if video_idx < len(processed_videos):
                video_path = processed_videos[video_idx]
                run_id = video_path.stem.replace("video_processed_run_", "")
                
                with col:
                    st.subheader(f"Run #{run_id}")
                    st.video(str(video_path))
                    
                    # Buscar CSV correspondiente
                    csv_path = OUTPUTS_DIR / f"detections_run_{run_id}.csv"
                    if csv_path.exists():
                        with st.expander(f"📊 Ver datos CSV - Run #{run_id}"):
                            import pandas as pd
                            df = pd.read_csv(csv_path)
                            st.dataframe(df.head(100), use_container_width=True)
                            st.caption(f"Mostrando primeras 100 filas de {len(df)} totales")
else:
    st.info("No hay videos analizados todavía. Realiza tu primer análisis arriba.")
