"""
face_module.py
----------------
Deteccion de rostros (Haar Cascade, igual que el script base del profesor)
+ identificacion simple de personas dentro de la misma sesion de video
  (Persona 1, Persona 2, Persona 3, ...) usando 'face_recognition'
  (encodings de 128 dimensiones basados en dlib).

No requiere una base de datos previa: cada rostro nuevo que aparece se
registra en memoria y se le asigna un identificador incremental. Si el
mismo rostro vuelve a aparecer (misma persona), se reconoce y se le
asigna el mismo identificador ya existente.

Para identificacion "permanente" entre sesiones distintas, ver la funcion
`cargar_base_de_datos()` mas abajo: basta con guardar los encodings en
un .pkl junto con el nombre real de la persona.
"""

import os
import pickle
import numpy as np
import cv2

try:
    import face_recognition
    HAS_FACE_RECOGNITION = True
except ImportError:
    HAS_FACE_RECOGNITION = False
    print(">> ADVERTENCIA: No se pudo importar 'face_recognition' (requiere dlib).")
    print(">> El sistema usará Haar Cascade y seguimiento de centroides para identificar rostros.")

# ---------------------------------------------------------------------
# Deteccion rapida de la region del rostro (Haar Cascade, liviano, CPU)
# ---------------------------------------------------------------------
_CASCADE_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "haarcascade_frontalface_default.xml"
)
face_classifier = cv2.CascadeClassifier(_CASCADE_PATH)


class GestorDeIdentidades:
    """Mantiene en memoria los encodings faciales vistos durante la sesion
    y asigna un ID legible (Persona 1, Persona 2, ...) a cada uno."""

    def __init__(self, tolerancia: float = 0.55, ruta_bd: str | None = None):
        self.tolerancia = tolerancia
        self.encodings_conocidos: list[np.ndarray] = []
        self.nombres: list[str] = []
        self.contador = 0
        self.ultimo_centroides = {}  # Para rastreo de fallback
        if ruta_bd and os.path.exists(ruta_bd):
            self.cargar_base_de_datos(ruta_bd)

    def cargar_base_de_datos(self, ruta_bd: str):
        """Carga encodings previamente guardados (personas ya conocidas
        de antemano, por ejemplo, personal autorizado)."""
        with open(ruta_bd, "rb") as f:
            datos = pickle.load(f)
        self.encodings_conocidos = datos["encodings"]
        self.nombres = datos["nombres"]
        self.contador = len(self.nombres)

    def guardar_base_de_datos(self, ruta_bd: str):
        with open(ruta_bd, "wb") as f:
            pickle.dump(
                {"encodings": self.encodings_conocidos, "nombres": self.nombres}, f
            )

    def identificar(self, encoding: np.ndarray) -> str:
        """Compara un encoding nuevo contra los conocidos. Si coincide,
        devuelve el nombre existente; si no, crea una nueva identidad."""
        if self.encodings_conocidos:
            distancias = face_recognition.face_distance(
                self.encodings_conocidos, encoding
            )
            idx_min = int(np.argmin(distancias))
            if distancias[idx_min] < self.tolerancia:
                return self.nombres[idx_min]

        # Nueva persona -> se registra
        self.contador += 1
        nombre_nuevo = f"Persona {self.contador}"
        self.encodings_conocidos.append(encoding)
        self.nombres.append(nombre_nuevo)
        return nombre_nuevo

    def actualizar_tracking_fallback(self, boxes):
        """Actualiza el rastreo por centroides para el fallback sin dlib."""
        detecciones_actuales = []
        for (x, y, w, h) in boxes:
            cx = x + w // 2
            cy = y + h // 2
            detecciones_actuales.append((cx, cy, (x, y, w, h)))
        
        nuevos_resultados = []
        usados_anteriores = set()
        
        # Intentar asociar con centroides anteriores
        for cx, cy, box in detecciones_actuales:
            mejor_dist = float('inf')
            mejor_nombre = None
            
            for nombre, (ocx, ocy) in self.ultimo_centroides.items():
                if nombre in usados_anteriores:
                    continue
                dist = np.sqrt((cx - ocx)**2 + (cy - ocy)**2)
                if dist < mejor_dist:
                    mejor_dist = dist
                    mejor_nombre = nombre
            
            # Umbral de distancia razonable en pixeles
            if mejor_dist < 120 and mejor_nombre is not None:
                usados_anteriores.add(mejor_nombre)
                nuevos_resultados.append((*box, mejor_nombre))
            else:
                # Registrar nueva identidad
                self.contador += 1
                nombre_nuevo = f"Persona {self.contador}"
                nuevos_resultados.append((*box, nombre_nuevo))
        
        # Actualizar el diccionario de centroides para el proximo frame
        self.ultimo_centroides = {}
        for x, y, w, h, nombre in nuevos_resultados:
            cx = x + w // 2
            cy = y + h // 2
            self.ultimo_centroides[nombre] = (cx, cy)
            
        return nuevos_resultados


def detectar_rostros_haar(frame_bgr: np.ndarray):
    """Deteccion rapida (misma logica que el script del profesor).
    Util como primer filtro antes de calcular encodings, que es mas
    costoso computacionalmente."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    boxes = face_classifier.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    return boxes  # lista de (x, y, w, h)


def procesar_rostros(frame_bgr: np.ndarray, gestor: GestorDeIdentidades):
    """Devuelve una lista de tuplas (x, y, w, h, nombre) para cada rostro
    detectado e identificado en el frame."""
    if not HAS_FACE_RECOGNITION:
        # Fallback: usar Haar Cascade + Centroid Tracking
        boxes = detectar_rostros_haar(frame_bgr)
        return gestor.actualizar_tracking_fallback(boxes)

    resultados = []

    # face_recognition trabaja en RGB y con coordenadas (top, right, bottom, left)
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    ubicaciones = face_recognition.face_locations(rgb, model="hog")
    encodings = face_recognition.face_encodings(rgb, ubicaciones)

    for (top, right, bottom, left), encoding in zip(ubicaciones, encodings):
        nombre = gestor.identificar(encoding)
        x, y, w, h = left, top, right - left, bottom - top
        resultados.append((x, y, w, h, nombre))

    return resultados


def dibujar_rostros(frame_bgr: np.ndarray, rostros):
    for (x, y, w, h, nombre) in rostros:
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame_bgr,
            nombre,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    return frame_bgr
