# Sistema de Seguridad Ciudadana — Software

Software base para el Trabajo Monográfico 02 (SI904 — Seguridad Ciudadana).

## Instalación

```bash
python -m venv venv
source venv/bin/activate      # en Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`face_recognition` depende de `dlib`, que necesita CMake y un compilador
de C++ instalados en el sistema:

- **Ubuntu/Debian:** `sudo apt install cmake build-essential`
- **Windows:** instalar "Build Tools for Visual Studio" o usar
  `conda install -c conda-forge dlib` antes del `pip install`.

## Estructura

```
software/
├── main.py                    # punto de entrada (bucle de video)
├── requirements.txt
├── models/
│   ├── haarcascade_frontalface_default.xml   (incluido)
│   └── weapon_yolov8.pt        (NO incluido, ver abajo)
└── modules/
    ├── face_module.py          # deteccion + identificacion de rostros
    ├── weapon_module.py        # deteccion de armas (YOLOv8)
    ├── concealment_module.py   # heuristica de objetos ocultos (limitada)
    └── alert_module.py         # alertas Telegram / alarma local
```

## Modelo de armas (YOLOv8)

Este repositorio **no incluye pesos entrenados para detectar armas**
porque eso requiere entrenar sobre un dataset etiquetado. Pasos sugeridos:

1. Descargar un dataset público, por ejemplo "Weapon Detection Dataset"
   de Roboflow Universe o "Guns Object Detection" de Kaggle (formato YOLO).
2. Afinar (fine-tune) un modelo base pequeño:
   ```bash
   yolo detect train data=weapons.yaml model=yolov8n.pt epochs=80 imgsz=640
   ```
3. Copiar el `best.pt` resultante a `models/weapon_yolov8.pt`.

Mientras tanto puedes correr el sistema solo con rostros:
```bash
python main.py --sin-armas
```

## Alertas por Telegram

1. Crear un bot con [@BotFather](https://t.me/BotFather) y obtener el token.
2. Obtener el `chat_id` del grupo/chat destino.
3. Exportar variables de entorno antes de correr `main.py`:
   ```bash
   export TELEGRAM_BOT_TOKEN="tu_token"
   export TELEGRAM_CHAT_ID="tu_chat_id"
   ```

## Ejecución

```bash
python main.py                       # webcam
python main.py --fuente video.mp4    # archivo de video
python main.py --sin-armas           # solo rostros
python main.py --sin-ocultos         # sin la heuristica de objetos ocultos
```

Presiona `q` para cerrar la ventana.

## Limitación importante

La heurística de "objetos ocultos" (`concealment_module.py`) **no
detecta realmente un arma escondida bajo la ropa**: una cámara RGB no
tiene esa capacidad física. Solo marca siluetas anómalas como candidatas
a revisión humana. Ver el docstring del módulo para más detalle — esto
se documenta también como limitación/trabajo futuro en el paper.
