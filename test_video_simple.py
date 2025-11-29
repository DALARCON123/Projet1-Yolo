"""
Script simple para probar la detección YOLO con triángulos verdes y línea roja.
Usa el modelo YOLO directamente sin base de datos.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path

# Configuración
VIDEO_PATH = Path("data/videos/uploaded_video.mp4")  # Cambia esto a tu video
OUTPUT_PATH = Path("data/outputs/test_resultado.mp4")
MODEL_PATH = Path("yolov8n.pt")

# Clases objetivo: 0=person, 1=bicycle, 2=car, 7=truck
TARGET_CLASSES = {0, 1, 2, 7}

def main():
    print("🚀 Iniciando detección YOLO...")
    
    # Cargar modelo
    model = YOLO(str(MODEL_PATH))
    print(f"✅ Modelo cargado: {MODEL_PATH}")
    
    # Abrir video
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"❌ Error: No se puede abrir {VIDEO_PATH}")
        return
    
    # Propiedades del video
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"📹 Video: {width}x{height} @ {fps:.2f} FPS ({total_frames} frames)")
    
    # Crear video de salida con H.264
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, fps, (width, height))
    
    if not writer.isOpened():
        print("❌ Error: No se puede crear el video de salida")
        cap.release()
        return
    
    # Línea de conteo (en el medio)
    line_y = height // 2
    
    # Contadores
    counts = {"person": 0, "bicycle": 0, "car": 0, "truck": 0}
    previous_y = {}
    counted = {}
    
    print("🎬 Procesando video...")
    
    # Procesar con tracking
    results = model.track(
        source=str(VIDEO_PATH),
        stream=True,
        conf=0.5,
        tracker="bytetrack.yaml",
        verbose=False
    )
    
    frame_idx = 0
    
    for result in results:
        frame = result.orig_img.copy()
        
        # Procesar detecciones
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                
                # Solo clases objetivo
                if cls_id not in TARGET_CLASSES:
                    continue
                
                # Información de la detección
                class_name = model.names[cls_id]
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, xyxy)
                
                # Centro del objeto
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                
                # ID del objeto (tracking)
                track_id = int(box.id[0]) if box.id is not None else None
                
                # Contar cruces de línea
                if track_id is not None:
                    prev_y = previous_y.get(track_id)
                    if prev_y is not None and counted.get(track_id) is None:
                        # Cruzó la línea hacia abajo
                        if prev_y < line_y <= cy:
                            counts[class_name] += 1
                            counted[track_id] = True
                        # Cruzó la línea hacia arriba
                        elif prev_y > line_y >= cy:
                            counts[class_name] += 1
                            counted[track_id] = True
                    
                    previous_y[track_id] = cy
                
                # DIBUJAR TRIÁNGULO VERDE
                top = (cx, y1)
                bottom_left = (x1, y2)
                bottom_right = (x2, y2)
                triangle = np.array([top, bottom_left, bottom_right], np.int32)
                
                cv2.polylines(frame, [triangle], isClosed=True, color=(0, 255, 0), thickness=3)
                
                # Etiqueta
                label = f"{class_name} {conf:.2f}"
                if track_id is not None:
                    label += f" ID:{track_id}"
                
                cv2.putText(
                    frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )
        
        # DIBUJAR LÍNEA ROJA DE CONTEO
        cv2.line(frame, (0, line_y), (width, line_y), (0, 0, 255), 4)
        cv2.putText(
            frame, "COUNTING LINE", (width // 2 - 100, line_y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
        )
        
        # PANEL DE CONTADORES
        panel_h = 140
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (300, panel_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
        
        y_pos = 30
        for class_name, count in counts.items():
            text = f"{class_name}: {count}"
            cv2.putText(
                frame, text, (10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            y_pos += 30
        
        # Guardar frame
        writer.write(frame)
        frame_idx += 1
        
        # Progreso
        if frame_idx % 30 == 0:
            progress = (frame_idx / total_frames) * 100
            print(f"  Progreso: {progress:.1f}% ({frame_idx}/{total_frames})")
    
    # Liberar recursos
    writer.release()
    cap.release()
    
    print(f"\n✅ ¡Listo! Video guardado en: {OUTPUT_PATH}")
    print(f"\n📊 RESULTADOS:")
    for class_name, count in counts.items():
        print(f"  {class_name}: {count}")
    print(f"\n💡 Abre el video con VLC o cualquier reproductor para verlo.")

if __name__ == "__main__":
    main()
