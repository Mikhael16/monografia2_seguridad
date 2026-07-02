"""
alert_module.py
------------------
Envio de alertas por Telegram (y, opcionalmente, WhatsApp via Twilio)
cuando el sistema detecta un arma, o una persona en un entorno donde no
deberia haber presencia (segun el enunciado del trabajo: "Detecta la
presencia de personas, envia alertas por Telegram y/o Whatsapp y/o
activa una Alarma").

Se incluye ademas un "anti-flood": no reenvia la misma alerta si ya se
envio una en los ultimos N segundos, para no saturar el chat cuando el
arma sigue en pantalla frame tras frame.

Configuracion necesaria (variables de entorno, NO hardcodear tokens):
  TELEGRAM_BOT_TOKEN   -> token del bot (te lo da @BotFather)
  TELEGRAM_CHAT_ID     -> chat/grupo destino
  (opcional) TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN / TWILIO_WHATSAPP_FROM / TWILIO_WHATSAPP_TO
"""

import os
import time
import cv2
import requests

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")


class GestorDeAlertas:
    def __init__(self, cooldown_segundos: int = 15):
        self.cooldown = cooldown_segundos
        self.ultima_alerta_por_tipo = {}

    def _en_cooldown(self, tipo: str) -> bool:
        ahora = time.time()
        ultima = self.ultima_alerta_por_tipo.get(tipo, 0)
        if ahora - ultima < self.cooldown:
            return True
        self.ultima_alerta_por_tipo[tipo] = ahora
        return False

    def alertar_telegram(self, mensaje: str, frame_bgr=None, tipo: str = "general"):
        if self._en_cooldown(tipo):
            return False
        if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
            print(f"[ALERTA - Telegram no configurado] {mensaje}")
            return False

        try:
            if frame_bgr is not None:
                ok, buffer = cv2.imencode(".jpg", frame_bgr)
                url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
                archivos = {"photo": ("alerta.jpg", buffer.tobytes(), "image/jpeg")}
                datos = {"chat_id": TELEGRAM_CHAT_ID, "caption": mensaje}
                r = requests.post(url, data=datos, files=archivos, timeout=10)
            else:
                url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
                datos = {"chat_id": TELEGRAM_CHAT_ID, "text": mensaje}
                r = requests.post(url, data=datos, timeout=10)
            return r.ok
        except requests.RequestException as e:
            print(f"[ERROR enviando alerta Telegram] {e}")
            return False

    def activar_alarma_local(self, tipo: str = "alarma"):
        """Marcador de posicion para activar un rele/alarma fisica
        (por ejemplo via GPIO en una Raspberry Pi). Se deja como stub
        para adaptarlo al hardware real del grupo."""
        if self._en_cooldown(tipo):
            return
        print("[ALARMA LOCAL ACTIVADA] (conectar aqui el GPIO / buzzer / sirena)")
