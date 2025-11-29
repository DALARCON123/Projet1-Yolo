# backend/yolo_inference.py
"""
Inference YOLOv8 avec tracking.
Nous dessinons MANUELLEMENT les boîtes vertes et le texte
(classe + confiance + ID), en AGRANDISSANT la boîte
pour qu'elle couvre mieux tous les objets.
"""

from pathlib import Path
from typing import Dict, Any

import cv2
import pandas as pd
from ultralytics import YOLO
from sqlalchemy.orm import Session

from . import crud

# 0: person, 1: bicycle, 2: car, 7: truck
TARGET_CLASS_IDS = {0, 1, 2, 7}


def load_model(weights_path: Path) -> YOLO:
    return YOLO(str(weights_path))


def process_video_with_yolo(
    db: Session,
    run_id: int,
    video_path: Path,
    output_dir: Path,
    model: YOLO,
    conf_threshold: float = 0.5,
) -> Dict[str, Any]:

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo : {video_path}")

    #  
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Usar H.264 (más compatible con navegadores)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    annotated_video_path = output_dir / f"video_processed_run_{run_id}.mp4"
    writer = cv2.VideoWriter(str(annotated_video_path), fourcc, fps, (width, height))

    if not writer.isOpened():
        raise RuntimeError(f"Impossible de créer la vidéo {annotated_video_path}")

    # Ligne virtuelle pour tracking
    line_y = height // 2
    line_p1 = (0, line_y)
    line_p2 = (width, line_y)

    def blank_counts():
        return {"up": 0, "down": 0, "total": 0}

    counts = {
        "person": blank_counts(),
        "bicycle": blank_counts(),
        "car": blank_counts(),
        "truck": blank_counts(),
    }

    previous_centers_y = {}
    already_counted = {}
    detections_rows = []

    results = model.track(
        source=str(video_path),
        stream=True,
        conf=conf_threshold,
        tracker="bytetrack.yaml",
        verbose=False,
        save=False,   # ✔ DIBUJAMOS TODO MANUALMENTE
    )

    frame_index = 0

    for result in results:
        frame = result.orig_img.copy()

        if result.boxes is None:
            cv2.line(frame, line_p1, line_p2, (0, 0, 255), 2)
            writer.write(frame)
            frame_index += 1
            continue

        for box in result.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in TARGET_CLASS_IDS:
                continue

            class_name = model.names[cls_id]
            conf = float(box.conf[0])

            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = map(float, xyxy)

            # -----------------------------
            # ✔ AGRANDAR CAJA AUTOMÁTICAMENTE
            # -----------------------------
            w = x2 - x1
            h = y2 - y1
            margin_x = 0.20 * w   # 20% más ancho
            margin_y = 0.20 * h   # 20% más alto

            x1e = max(0, int(x1 - margin_x))
            y1e = max(0, int(y1 - margin_y))
            x2e = min(width - 1, int(x2 + margin_x))
            y2e = min(height - 1, int(y2 + margin_y))

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            track_id = int(box.id[0]) if box.id is not None else None

            # -----------------------------
            # COMPTE UP / DOWN
            # -----------------------------
            direction = None
            if track_id is not None:
                prev_y = previous_centers_y.get(track_id)
                if prev_y is not None:
                    if prev_y < line_y <= cy:
                        direction = "down"
                    elif prev_y > line_y >= cy:
                        direction = "up"

                    if direction and already_counted.get(track_id) is None:
                        counts[class_name][direction] += 1
                        counts[class_name]["total"] += 1
                        already_counted[track_id] = direction

                previous_centers_y[track_id] = cy

            # -----------------------------
            # GUARDA BD y CSV
            # -----------------------------
            detections_rows.append({
                "run_id": run_id,
                "frame_index": frame_index,
                "class_name": class_name,
                "track_id": track_id,
                "x1": x1e,
                "y1": y1e,
                "x2": x2e,
                "y2": y2e,
                "direction": direction,
                "confidence": conf,
            })

            crud.add_detection_event(
                db=db,
                run_id=run_id,
                frame_index=frame_index,
                class_name=class_name,
                track_id=track_id,
                x1=x1e,
                y1=y1e,
                x2=x2e,
                y2=y2e,
                direction=direction,
            )

            # -----------------------------
            # ✔ DIBUJAR TRIANGULO VERDE (como en la foto del profesor)
            # -----------------------------
            import numpy as np
            
            # Calculamos los 3 puntos del triángulo que envuelve el objeto
            cx_int = int(cx)
            cy_int = int(cy)
            
            # Triángulo apuntando hacia arriba
            top_point = (cx_int, y1e)
            bottom_left = (x1e, y2e)
            bottom_right = (x2e, y2e)
            
            triangle_pts = np.array([top_point, bottom_left, bottom_right], np.int32)
            triangle_pts = triangle_pts.reshape((-1, 1, 2))
            
            # Dibujar triángulo verde (grosor 3)
            cv2.polylines(frame, [triangle_pts], isClosed=True, color=(0, 255, 0), thickness=3)

            # Etiqueta encima del triángulo
            label = f"{class_name} {conf:.2f} ID:{track_id}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)

            y_text = max(10, y1e - 10)
            cv2.rectangle(
                frame,
                (x1e, y_text - th - 5),
                (x1e + tw + 6, y_text + 2),
                (0, 255, 0),
                -1,
            )

            cv2.putText(
                frame,
                label,
                (x1e + 3, y_text - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )

        # Línea de conteo ROJA más visible (grosor 4)
        cv2.line(frame, line_p1, line_p2, (0, 0, 255), 4)
        
        # Texto sobre la línea
        cv2.putText(
            frame,
            "COUNTING LINE",
            (width // 2 - 100, line_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        # Panel con fondo semi-transparente
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (350, 160), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.5, frame, 0.5, 0)

        # Contador en la esquina superior izquierda
        y_offset = 35
        for cname, cdict in counts.items():
            txt = f"{cname}: {cdict['total']} (UP:{cdict['up']} DOWN:{cdict['down']})"
            cv2.putText(
                frame, txt, (15, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            y_offset += 30

        writer.write(frame)
        frame_index += 1

    writer.release()
    cap.release()

    # CSV
    csv_path = output_dir / f"detections_run_{run_id}.csv"
    pd.DataFrame(detections_rows).to_csv(csv_path, index=False)

    # BD summary
    for cname, cdict in counts.items():
        for direction in ("up", "down", "total"):
            crud.add_count_summary(
                db=db,
                run_id=run_id,
                class_name=cname,
                direction=direction,
                count=cdict.get(direction, 0),
            )

    db.commit()

    return {
        "annotated_video_path": annotated_video_path,
        "csv_path": csv_path,
        "counts": counts,
        "line_y": line_y,
        "fps": fps,
        "frame_width": width,
        "frame_height": height,
    }
