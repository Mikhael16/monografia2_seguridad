"""
main.py
---------
Sistema de Seguridad Ciudadana - Vision por Computador
Punto de entrada: replica la estructura del script del profesor
(captura -> procesa frame -> muestra ventana -> 'q' para salir) pero
integrando los 3 modulos del proyecto:

  1. face_module         -> deteccion + identificacion de rostros (Persona 1, Persona 2, ...)
  2. weapon_module        -> deteccion de armas con YOLOv8
  3. concealment_module   -> heuristica de "posible objeto oculto" (limitada, ver docstring del modulo)

y el modulo de alertas (Telegram / alarma local).

Uso:
    python main.py                     # usa la webcam (indice 0)
    python main.py --fuente video.mp4  # usa un archivo de video
    python main.py --sin-armas         # corre solo con deteccion de rostros
                                          (util si aun no tienes el modelo YOLO entrenado)
"""

import argparse
import cv2

from modules.face_module import GestorDeIdentidades, procesar_rostros, dibujar_rostros
from modules.weapon_module import DetectorDeArmas, dibujar_armas, CLASES_ARMA
from modules.concealment_module import (
    detectar_personas,
    buscar_anomalias_silueta,
    dibujar_anomalias,
)
from modules.alert_module import GestorDeAlertas


def parsear_argumentos():
    ap = argparse.ArgumentParser(description="Sistema de Seguridad Ciudadana")
    ap.add_argument("--fuente", default=0, help="Indice de camara o ruta de video o imagen")
    ap.add_argument("--sin-armas", action="store_true", help="Desactiva la deteccion de armas (YOLO)")
    ap.add_argument("--sin-ocultos", action="store_true", help="Desactiva la heuristica de objetos ocultos")
    ap.add_argument("--pesos-yolo", default=None, help="Ruta al modelo YOLOv8 entrenado (.pt)")
    ap.add_argument("--sin-gui", action="store_true", help="Desactiva la visualizacion de ventana (util para servidores o pruebas)")
    ap.add_argument("--salida", default=None, help="Ruta del archivo de video/imagen para guardar el resultado")
    return ap.parse_args()


def procesar_frame(frame, gestor_identidades, detector_armas, gestor_alertas, sin_ocultos):
    """Procesa un frame individual aplicando rostros, armas y heuristica de ocultos."""
    # 1) Rostros -> identificacion de personas
    rostros = procesar_rostros(frame, gestor_identidades)
    dibujar_rostros(frame, rostros)

    if rostros:
        gestor_alertas.alertar_telegram(
            f"Se detecto presencia de {len(rostros)} persona(s): "
            + ", ".join(n for *_, n in rostros),
            frame_bgr=frame,
            tipo="presencia",
        )

    # 2) Armas (YOLOv8)
    if detector_armas is not None:
        detecciones = detector_armas.detectar(frame)
        dibujar_armas(frame, detecciones)
        armas_detectadas = [d for d in detecciones if d[4].lower() in CLASES_ARMA]
        if armas_detectadas:
            nombres = ", ".join(d[4] for d in armas_detectadas)
            gestor_alertas.alertar_telegram(
                f"¡ALERTA! Arma detectada: {nombres}", frame_bgr=frame, tipo="arma"
            )
            gestor_alertas.activar_alarma_local(tipo="arma")

    # 3) Heuristica de objetos ocultos (opcional, baja confianza)
    if not sin_ocultos:
        personas = detectar_personas(frame)
        for caja in personas:
            anomalias = buscar_anomalias_silueta(frame, caja)
            dibujar_anomalias(frame, anomalias)
            
    return frame


def main():
    args = parsear_argumentos()
    fuente = int(args.fuente) if str(args.fuente).isdigit() else args.fuente

    gestor_identidades = GestorDeIdentidades()
    gestor_alertas = GestorDeAlertas(cooldown_segundos=15)

    detector_armas = None
    if not args.sin_armas:
        try:
            kwargs = {"ruta_pesos": args.pesos_yolo} if args.pesos_yolo else {}
            detector_armas = DetectorDeArmas(**kwargs)
        except FileNotFoundError as e:
            print(e)
            print(">> Continuando SOLO con deteccion de rostros. Usa --pesos-yolo para indicar el modelo.")

    # Verificar si es una imagen estatica
    es_imagen = False
    if isinstance(fuente, str) and fuente.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        es_imagen = True

    if es_imagen:
        print(f">> Procesando imagen estatica: {fuente}")
        frame = cv2.imread(fuente)
        if frame is None:
            raise FileNotFoundError(f"No se pudo cargar la imagen: {fuente}")
        
        frame = procesar_frame(frame, gestor_identidades, detector_armas, gestor_alertas, args.sin_ocultos)
        
        if args.salida:
            cv2.imwrite(args.salida, frame)
            print(f">> Resultado guardado en: {args.salida}")
            
        if not args.sin_gui:
            cv2.imshow("Sistema de Seguridad Ciudadana", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    # De lo contrario, procesar como flujo de video
    camara = cv2.VideoCapture(fuente)
    if not camara.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente de video: {fuente}")

    escritor_video = None
    if args.salida:
        ancho = int(camara.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(camara.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = camara.get(cv2.CAP_PROP_FPS) or 20.0
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        escritor_video = cv2.VideoWriter(args.salida, fourcc, fps, (ancho, alto))
        print(f">> Guardando video procesado en: {args.salida}")

    try:
        while True:
            ok, frame = camara.read()
            if not ok:
                break

            frame = procesar_frame(frame, gestor_identidades, detector_armas, gestor_alertas, args.sin_ocultos)

            if escritor_video is not None:
                escritor_video.write(frame)

            if not args.sin_gui:
                cv2.imshow("Sistema de Seguridad Ciudadana", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                # Mostrar progreso simple en modo consola/headless
                print(".", end="", flush=True)
        if args.sin_gui:
            print()
    finally:
        camara.release()
        if escritor_video is not None:
            escritor_video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
