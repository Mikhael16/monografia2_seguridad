"""
concealment_module.py
------------------------
LIMITACION IMPORTANTE (dejarla explicita en el paper):
Una camara RGB comun NO puede "ver a traves de la ropa". La deteccion
confiable de un arma oculta en un bolsillo requiere sensores que la
vision por computador con camara normal no tiene: camaras termicas,
radar de onda milimetrica (los escaneres de aeropuerto) o rayos X.
Este modulo, por lo tanto, NO detecta el arma oculta en si, sino que
implementa una heuristica de apoyo, de baja confianza, que solo marca
"anomalias de silueta" (bultos rigidos y geometricos en la ropa que no
siguen el contorno normal del cuerpo) como candidatas a revision humana.
Debe presentarse como una linea de trabajo futuro / limitacion conocida,
no como una deteccion certera.

Enfoque implementado (heuristico, sin entrenamiento):
 1. Se segmenta a la persona con un detector de personas (HOG+SVM de
    OpenCV, ya incluido en la libreria, sin dependencias extra).
 2. Sobre la region del torso/bolsillos se analiza el contorno con Canny
    + contornos de OpenCV.
 3. Se buscan formas con bordes muy rectos/angulos marcados (baja
    "circularidad", alta relacion de aspecto rectangular) que no son
    tipicas de pliegues de tela, y se marcan como "posible objeto
    oculto - revisar" con un nivel de confianza bajo.

Este submodulo es deliberadamente simple: su valor en el proyecto es
mostrar honestamente los limites de la vision por computador con una
sola camara RGB y dejar planteada la mejora (sensor termico, fusion de
camaras, etc.) para trabajo futuro.
"""

import cv2
import numpy as np

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())


def detectar_personas(frame_bgr):
    """Detecta personas completas (no solo el rostro) en el frame."""
    personas, _ = hog.detectMultiScale(
        frame_bgr, winStride=(8, 8), padding=(8, 8), scale=1.05
    )
    return personas  # lista de (x, y, w, h)


def _region_torso(x, y, w, h):
    """Aproxima la region del torso/bolsillo a partir de la caja de la
    persona completa (tercio medio del cuerpo)."""
    ty = y + int(h * 0.35)
    th = int(h * 0.30)
    return x, ty, w, th


def buscar_anomalias_silueta(frame_bgr, caja_persona, umbral_area=250):
    """Heuristica de bajo costo: devuelve una lista de rectangulos
    candidatos a 'objeto oculto', SIEMPRE con confianza baja."""
    x, y, w, h = caja_persona
    tx, ty, tw, th = _region_torso(x, y, w, h)
    tx, ty = max(tx, 0), max(ty, 0)
    torso = frame_bgr[ty:ty + th, tx:tx + tw]
    if torso.size == 0:
        return []

    gris = cv2.cvtColor(torso, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    bordes = cv2.Canny(gris, 50, 150)
    contornos, _ = cv2.findContours(
        bordes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    candidatos = []
    for c in contornos:
        area = cv2.contourArea(c)
        if area < umbral_area:
            continue
        perimetro = cv2.arcLength(c, True)
        if perimetro == 0:
            continue
        circularidad = 4 * np.pi * area / (perimetro ** 2)
        # Formas muy poco circulares (bordes rectos/angulosos) -> candidato
        if circularidad < 0.35:
            bx, by, bw, bh = cv2.boundingRect(c)
            candidatos.append((tx + bx, ty + by, bw, bh, "posible objeto oculto (revisar)"))

    return candidatos


def dibujar_anomalias(frame_bgr, anomalias):
    for (x, y, w, h, etiqueta) in anomalias:
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), (0, 165, 255), 2)
        cv2.putText(
            frame_bgr,
            etiqueta,
            (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 165, 255),
            1,
        )
    return frame_bgr
