"""
weapon_module.py
------------------
Deteccion de armas (pistola, cuchillo, rifle, etc.) usando YOLOv8
(ultralytics). YOLO se eligio porque, a diferencia de Haar Cascade
(pensado para objetos rigidos y muy uniformes como un rostro de frente),
maneja mucho mejor la enorme variedad de formas, angulos y oclusiones
parciales que presentan las armas en escenas reales.

IMPORTANTE (para el paper): este modulo NO entrena el modelo, solo lo
consume. El modelo (`best.pt`) debe entrenarse aparte con un dataset de
armas anotado en formato YOLO. Alternativas de dataset publicas para
citar en el paper:
  - "Weapon Detection Dataset" (Roboflow Universe, varias versiones)
  - "Guns Object Detection" (Kaggle)
  - "Sohas_weapon-Detection" (Kaggle)
Se recomienda re-entrenar (fine-tuning) un modelo YOLOv8n/s pre-entrenado
en COCO sobre ese dataset, en vez de entrenar desde cero, por el tamano
limitado de esos datasets.
"""

import os
import cv2
from ultralytics import YOLO

_DEFAULT_WEIGHTS = os.path.join(
    os.path.dirname(__file__), "..", "models", "weapon_yolov8.pt"
)

# Nombres de clase esperados del modelo entrenado. Ajustar segun el
# dataset real que se use para el fine-tuning.
CLASES_ARMA = {"pistol", "gun", "knife", "rifle", "weapon"}


class DetectorDeArmas:
    def __init__(self, ruta_pesos: str = _DEFAULT_WEIGHTS, umbral_confianza: float = 0.45):
        if not os.path.exists(ruta_pesos):
            raise FileNotFoundError(
                f"No se encontro el archivo de pesos '{ruta_pesos}'.\n"
                "Debes entrenar/descargar un modelo YOLOv8 afinado para "
                "deteccion de armas y colocarlo en esa ruta. Ver docstring "
                "de este modulo para datasets sugeridos."
            )
        self.modelo = YOLO(ruta_pesos)
        self.umbral = umbral_confianza

    def detectar(self, frame_bgr):
        """Devuelve una lista de detecciones:
        [(x1, y1, x2, y2, clase, confianza), ...]"""
        resultados = self.modelo.predict(
            frame_bgr, conf=self.umbral, verbose=False
        )[0]

        detecciones = []
        for caja in resultados.boxes:
            clase_id = int(caja.cls[0])
            nombre_clase = self.modelo.names[clase_id]
            confianza = float(caja.conf[0])
            x1, y1, x2, y2 = map(int, caja.xyxy[0])
            detecciones.append((x1, y1, x2, y2, nombre_clase, confianza))

        return detecciones


def dibujar_armas(frame_bgr, detecciones):
    for (x1, y1, x2, y2, clase, conf) in detecciones:
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
        etiqueta = f"{clase} {conf:.2f}"
        cv2.putText(
            frame_bgr,
            etiqueta,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )
    return frame_bgr
