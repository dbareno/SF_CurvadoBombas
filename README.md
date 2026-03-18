# SF_CurvadoBombas

Sistema inteligente de control para el proceso de curvado de bombas en hornos industriales. Utiliza visión artificial (Roboflow + Depth Anything V2) para monitorear el descenso de las piezas mediante tizas de referencia (papel cerámico) y sus reflejos, con el objetivo de balancear las resistencias automáticamente.

> **Arquitectura de Servicio**: Este repositorio funciona como el **backend de visión** que expone una API REST en el puerto `8310`. Es consumido por el frontend de [Web_SmartBending](https://github.com/AGP-CO-SmartFactory/Web_SmartBending) a través de la pestaña **Curvado Autónomo**.

---

## Características Principales

- **Detección de Papel Cerámico**: Modelos Roboflow (v8) con umbral de confianza configurable (`ai_confidence_threshold`), complementado con procesamiento de contornos tradicional como fallback.
- **Estimación de Profundidad Híbrida**:
    - **Depth Anything V2** (`ViT_S` / `ViT_L`): Mapa de profundidad monocular en tiempo real.
    - **Reglas Estáticas (Position Rules)**: Modos específicos para posiciones conocidas de papel cerámico — `HORIZONTAL` (1150 mm), `VERTICAL_DOBLE` (780 / 1500 mm), `LATERALES_4`, `LATERALES_2`.
- **Lógica de Control por Máquina de Estados**:
    - `TRABAJO` → `FRENADO PREDICTIVO` → `ARRIBO` → `ENFRIAMIENTO`
    - Cálculo de **velocidad de descenso** individual por pareja de tizas.
    - **Frenado Local**: Apagado preventivo basado en velocidad e inercia térmica (`dstop = v × K + min_stop`).
    - **Propagación por Vecindad**: Apagado de zonas vacías colindantes cuando una pieza llega a su meta.
- **Streaming Multicámara (3 cámaras RTSP)**: Izquierda, Centro y Derecha, con 9 streams simultáneos servidos como JPEG (3 originales + 3 detecciones IA + 3 mapas de profundidad).
- **Mapa Global 2D**: Proyección de todas las cámaras a un mapa maestro del horno dividido en 3 canales.
- **Dashboard Móvil**: Interfaz Glassmorphism optimizada para tabletas (`mobile_app.py`, puerto 5500).

---

## Arquitectura e Integración con Web_SmartBending

```
┌────────────────────────────────────────────────────────────┐
│                    Web_SmartBending                         │
│  (FastAPI Backend + React Frontend)                        │
│                                                            │
│  ┌──────────────────────┐   ┌───────────────────────────┐  │
│  │  bombas_bridge.py    │──▶│  Pestaña Curvado Autónomo  │  │
│  │  (Singleton Service) │   │  Grid 3×3 de cámaras      │  │
│  │  httpx → :8310       │   │  Métricas en tiempo real   │  │
│  └──────────────────────┘   └───────────────────────────┘  │
└────────────────────┬───────────────────────────────────────┘
                     │ HTTP (polling)
                     ▼
┌────────────────────────────────────────────────────────────┐
│                SF_CurvadoBombas (este repo)                 │
│             api_bridge.py — Puerto 8310                     │
│                                                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Roboflow     │  │ Depth        │  │ ChalkMapping     │  │
│  │ Analyzer     │  │ Anything V2  │  │ System           │  │
│  │ (horno2/8)   │  │ (ViT_S/L)   │  │ (State Machine)  │  │
│  └──────┬───────┘  └──────┬───────┘  └────────┬─────────┘  │
│         └──────────────────┴───────────────────┘            │
│                         │                                   │
│              ┌──────────┴───────────┐                       │
│              │   3 Cámaras RTSP     │                       │
│              │  (IZQ / CEN / DER)   │                       │
│              └──────────────────────┘                       │
└────────────────────────────────────────────────────────────┘
```

### Flujo de Datos

1. **`api_bridge.py`** ejecuta un loop en background (cada ~60 s) que se conecta a las 3 cámaras RTSP, toma un snapshot fresco de cada una (`get_fresh_snapshot`), y procesa cada frame con:
   - **Roboflow Analyzer** → Detecta papel cerámico y genera el frame con anotaciones.
   - **Depth Anything V2** → Genera el mapa de profundidad coloreado (JET).
   - **ChalkMappingSystem** → Fusiona detecciones de las 3 cámaras, calcula velocidades y ejecuta la máquina de estados.

2. **Web_SmartBending** consume los datos vía:
   - `GET /vision/latest` → Métricas, estado, off_list, alertas e imágenes Base64.
   - `GET /vision/stream/<type>` → Frame JPEG individual por tipo (`cam_izq`, `detections_cen`, `depth_der`, etc.).
   - `GET /vision/config` / `POST /vision/save_config` → Lectura y escritura de `oven_config.json`.
   - `POST /vision/command` → Comandos manuales (overrides).
   - `POST /vision/ping` → Watchdog heartbeat.

3. **`bombas_bridge.py`** (en Web_SmartBending) actúa como puente singleton que consulta `http://localhost:8310/vision/latest` vía `httpx` asíncrono y expone las métricas al frontend React.

---

## Integraciones Realizadas con Web_SmartBending

A continuación se detalla **cada archivo creado o modificado** en ambos repositorios para hacer funcionar la pestaña de **Curvado Autónomo** como sistema integrado.

### En SF_CurvadoBombas (este repo)

| Archivo | Tipo | Descripción |
| :--- | :---: | :--- |
| `api_bridge.py` | **NUEVO** | Servidor Flask (puerto 8310) diseñado exclusivamente para servir datos al frontend React. Incluye CORS habilitado (`flask-cors`), loop de procesamiento en background con `threading`, y endpoints `/vision/*` que exponen métricas, frames JPEG/Base64 e imágenes de profundidad. |
| `web_app.py` | **MODIFICADO** | Se agregaron endpoints `/vision/config`, `/vision/save_config`, `/vision/latest` y `/vision/stream/<cam_id>` para compatibilidad directa. Se incorporó CORS (`flask-cors`), la clase `CameraStream` con threading para 3 cámaras RTSP, y soporte para streams de IA (`detections_*`) y profundidad (`depth_*`) con FPS diferenciados. |
| `.env` | **MODIFICADO** | Se añadieron las variables `CAM_IZQ`, `CAM_CEN`, `CAM_DER` con las URLs RTSP de las 3 cámaras del horno, reemplazando la variable única `CAMERA_URL`. |
| `oven_config.json` | **MODIFICADO** | Se expandieron las secciones `cameras` (3 ventanas con rangos X/Z), `resistors` (15 zonas), `control_params` (nuevo `ai_confidence_threshold`, `position_rules`, `shutdown_untracked_zones`, `depth_model_type`, etc.) y `position_rules` para soportar modos de posición fija. |
| `requirements.txt` | **MODIFICADO** | Se añadió `flask-cors` como dependencia para permitir peticiones cross-origin desde el frontend React. |
| `src/functions/chalk_mapping.py` | **MODIFICADO** | Se refactorizó a una **Máquina de Estados** (`TrabajoState`, `FrenadoState`, `ArriboState`, `EnfriamientoState`) con patrón State. Se añadió método `reload_config()` para hot-reload desde el frontend, y `determine_switches_to_off()` con cálculo de velocidad por derivada temporal y frenado predictivo por inercia. |
| `src/functions/camera_connector.py` | **MODIFICADO** | Se creó la clase `HybridCameraManager` con soporte para RTSP (forzando TCP), HTTP snapshots, webcams USB (con `CAP_DSHOW` en Windows) y decodificación Base64. Reconnect automático con timeouts configurables. |

### En Web_SmartBending (repo externo)

| Archivo | Tipo | Descripción |
| :--- | :---: | :--- |
| `backend/services/bombas_bridge.py` | **NUEVO** | Servicio singleton (`BombasBridge`) que actúa como puente HTTP. Usa `httpx.AsyncClient` para consultar `GET /vision/latest` en SF_CurvadoBombas (`:8310`) con timeout de 5s. Almacena `last_metrics` (`fall_distance`, `inertia_speed`). La URL se configura vía `VISION_SERVICE_URL`. |
| `backend/api/routers/vision.py` | **NUEVO** | Router FastAPI que actúa como **Gateway/Proxy** completo. Endpoints: `GET /status` (heartbeat), `GET /latest` (polling con fallback a simulación si offline), `GET /config` y `POST /save_config` (proxy a `:8310`), `POST /ping` (envía watchdog al PLC vía Modbus), `POST /command` (traduce `off_list` a escrituras Modbus en direcciones PLC como 2600–2610), `GET /stream/{cam_id}` (proxy MJPEG streaming vía `httpx.stream`). |
| `frontend/src/pages/AutonomousBending.tsx` | **NUEVO** | Página React completa de Curvado Autónomo con: selector de hornos (7 opciones, solo Horno 2 activo), **grid 3×3** de cámaras (3 columnas: IZQ/CEN/DER × 3 filas: Original/IA/Profundidad), mapa SVG interactivo de resistencias (15 zonas con colores ON/OFF), panel de estado con indicadores de los 4 estados, gráficas de telemetría en tiempo real (Recharts: distancia + velocidad), toggle AUTO/MANUAL, zoom fullscreen por cámara, panel lateral de configuración, y watchdog overlay. Las imágenes se consumen primero como Base64 desde `visionData.images_b64` o como fallback directo a `:8310/api/vision/stream/`. |
| `backend/main.py` | **MODIFICADO** | Se registró el router `vision` con `app.include_router(vision.router, prefix="/api/vision", tags=["Vision System"])`. |
| `backend/config.py` | **MODIFICADO** | Se añadieron variables `CAMERA_1_IP`, `CAMERA_1_PORT`, `CAMERA_2_IP`, `CAMERA_2_PORT`, `VISION_MODEL_PATH` en la clase `Settings`. |
| `.env` | **MODIFICADO** | Se añadió la sección `# VISION SYSTEM` con `VISION_SERVICE_URL=http://localhost:8310` y las URLs de las 3 cámaras RTSP (`VISION_CAM_IZQ`, `VISION_CAM_CEN`, `VISION_CAM_DER`). |
| `backend/utils/logger.py` | **MODIFICADO** | Se añadió el logger `vision_logger` dedicado para el subsistema de visión. |
| `tests/test_bombas_import.py` | **NUEVO** | Test de verificación de que `ContourAnalyzer` se puede importar directamente desde el path de SF_CurvadoBombas (`sys.path.append`). |

### Contrato API (Interfaz entre repos)

El contrato de comunicación entre ambos repositorios está definido por la respuesta de `GET /vision/latest`:

```json
{
    "streams": {
        "cam_izq": "/vision/stream/cam_izq",
        "cam_cen": "/vision/stream/cam_cen",
        "cam_der": "/vision/stream/cam_der",
        "detections_izq": "/vision/stream/detections_izq",
        "detections_cen": "/vision/stream/detections_cen",
        "detections_der": "/vision/stream/detections_der",
        "depth_izq": "/vision/stream/depth_izq",
        "depth_cen": "/vision/stream/depth_cen",
        "depth_der": "/vision/stream/depth_der"
    },
    "images_b64": {
        "cam_izq": "<base64>",
        "detections_izq": "<base64>",
        "depth_izq": "<base64>"
    },
    "metrics": {
        "fall_distance": 12.5,
        "inertia_speed": 0.03
    },
    "off_list": ["IZQ_TECHO_A", "CEN_FONDO"],
    "state": "TRABAJO",
    "alerts": [],
    "heartbeat": 1742312400.0
}
```

### Flujo de Red

```
React Frontend (localhost:5173)
       │
       │ axios → /api/vision/latest
       │ axios → /api/vision/stream/{cam_id}
       │ axios → /api/vision/config
       │ axios → /api/vision/save_config
       │ axios → /api/vision/command
       │ axios → /api/vision/ping
       ▼
FastAPI Backend (localhost:8200)
       │  vision.py router (proxy/gateway)
       │
       │ httpx → /vision/latest
       │ httpx → /vision/stream/{cam_id}
       │ httpx → /vision/config
       │ httpx → /vision/save_config
       ▼
SF_CurvadoBombas — Flask (localhost:8310)
       │  api_bridge.py
       │
       ├── Roboflow API (cloud) ← detecciones
       ├── Depth Anything V2 (local GPU) ← profundidad
       └── 3× Cámaras RTSP (red interna) ← frames
```

---

## Flujo de Funcionamiento (The Pipeline)

### 1. Captura e Inteligencia Espacial
* **RTSP via Fresh Snapshot**: Reconexión por snapshot para evitar frames atascados en el buffer RTSP (purga de 5 frames iniciales).
* **Detección IA (Roboflow)**: Modelo `horno2/8` detecta papel cerámico con confidence configurable.
* **Profundidad**: Depth Anything V2 genera un mapa de profundidad monocular.
* **ID Global**: Cada detección recibe un ID único por cámara (ej. `izq_0`, `cen_1`) para seguimiento persistente.

### 2. Análisis de Reflejos
* **Triangulación**: El sistema empareja cada tiza con su reflejo en el vidrio.
* **Metrología**: Calcula la distancia real en milímetros (mm) entre la pieza y el molde usando parámetros ópticos calibrados (focal, sensor, distancia de cámara).

### 3. Mapeo y Segmentación
* **Mapa Maestro**: Proyecta las detecciones de todas las cámaras a un mapa global del horno (2900mm × 2337mm) dividido en 3 canales:
  - **Izquierda** (0–966 mm), **Centro** (966–1933 mm), **Derecha** (1933–2900 mm).
* **Agrupamiento por Resistencia**: Las tizas se clasifican por su "resistencia de influencia" usando los rangos `x_range` / `z_range` de `oven_config.json`.

### 4. Máquina de Estados (Control del Horno)

| Estado | Setpoint | Condición de Entrada | Acción |
| :--- | :---: | :--- | :--- |
| **TRABAJO** | 600°C | Ninguna pieza en frenado ni arribo | Calor máximo |
| **FRENADO** | 540°C | `dist ≤ dstop` y `dist > final_threshold` | Apagado local predictivo |
| **ARRIBO** | 500°C | Todas las piezas `dist ≤ final_threshold` | Marcado de arribo |
| **ENFRIAMIENTO** | 500°C | Post-arribo | Rampa de enfriamiento con delay configurable |

**Fórmula de Frenado Predictivo**:
```
dstop = final_threshold + min_stop_distance + (velocidad × thermal_inertia_constant)
```

---

## Endpoints API (Puerto 8310)

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/vision/latest` | Datos completos: métricas, estado, off_list, alertas, imágenes B64 |
| `GET` | `/vision/status` | Watchdog (heartbeat activo/stale) |
| `GET` | `/vision/config` | Leer configuración actual del horno |
| `POST` | `/vision/save_config` | Guardar cambios de configuración desde el frontend |
| `POST` | `/vision/command` | Enviar comandos manuales (overrides) |
| `POST` | `/vision/ping` | Heartbeat ping desde frontend |
| `GET` | `/vision/stream/<type>` | Último frame JPEG procesado |

**Tipos de stream soportados** (parámetro `<type>`):
```
cam_izq, cam_cen, cam_der           → Frame original
detections_izq, detections_cen, detections_der  → Con detecciones IA
depth_izq, depth_cen, depth_der     → Mapa de profundidad (JET colormap)
```

---

## Estructura del Proyecto

```
SF_CurvadoBombas/
├── api_bridge.py          # Servidor API principal (Puerto 8310) — consumido por Web_SmartBending
├── web_app.py             # Servidor Flask alternativo con streaming MJPEG continuo
├── mobile_app.py          # Dashboard móvil (Puerto 5500) con modos Tizas y Resistencias
├── main.py                # Punto de entrada CLI: python main.py --mode [video|images] --method [roboflow|contour|rtdetr]
├── oven_config.json       # Configuración espacial del horno (Resistencias, Cámaras, Parámetros de control)
├── config.yaml            # Configuración general de la aplicación
├── requirements.txt       # Dependencias Python
├── .env                   # Variables de entorno (API Keys, URLs de cámaras RTSP)
│
├── src/functions/
│   ├── analyzer.py        # Analizadores: ContourAnalyzer, RoboflowAnalyzer, RTDETRAnalyzer
│   ├── chalk_mapping.py   # Sistema de Mapeo Espacial + Máquina de Estados (TRABAJO → FRENADO → ARRIBO → ENFRIAMIENTO)
│   ├── depth_estimator.py # Integración con Depth Anything V2 (MiDaS) para mapas de profundidad
│   ├── geometry.py        # Módulo de metrología: conversión px→mm, modelo Pinhole, distancias verticales
│   ├── visualizer.py      # Motor gráfico: etiquetas, contornos, mapas de calor (Z), líneas de distancia
│   ├── camera_connector.py# HybridCameraManager: ingesta RTSP/HTTP/USB/Base64 con reconnect
│   ├── switch_detector.py # Detección de estado de interruptores físicos (muletillas) por análisis de inclinación
│   └── core.py            # Funciones de ejecución para modos video/imágenes (OpenCV)
│
├── data_loader/
│   ├── config.py          # Gestor de variables de entorno (.env) con python-dotenv
│   ├── calendario.env     # Configuración de calendario
│   ├── mantenimiento.env  # Configuración de mantenimiento
│   ├── mongo.env          # Configuración de MongoDB
│   └── img/               # Imágenes de demostración
│
├── templates/
│   ├── index.html         # Interfaz web desktop (landing page)
│   └── mobile.html        # Interfaz Glassmorphism para tableta/celular (55KB)
│
├── static/                # Archivos estáticos (CSS, JS, iconos)
├── debug_output/          # Imágenes de depuración (mapas globales generados)
├── results_switches/      # Resultados del detector de interruptores
├── saved_video/           # Videos grabados
├── test/                  # Scripts de prueba
└── logs/                  # Archivos de log
```

---

## Configuración del Horno (`oven_config.json`)

### Resistencias (15 zonas)
El horno está dividido en **15 zonas de resistencia** distribuidas en:
- **7 Techos**: `IZQ_TECHO_A/B/C`, `CEN_TECHO`, `DER_TECHO_C/B/A`
- **3 Frentes**: `IZQ_FRENTE`, `CEN_FRENTE`, `DER_FRENTE` (0–300mm profundidad)
- **3 Fondos**: `IZQ_FONDO`, `CEN_FONDO`, `DER_FONDO` (2037–2337mm profundidad)
- **2 Puertas**: `IZQ_PUERTA`, `DER_PUERTA`

### Cámaras (3 ventanas)
| Cámara | Rango X (mm) | Rango Z (mm) | Fuente RTSP |
| :--- | :---: | :---: | :--- |
| `CAM_IZQ` | 0 – 966 | 0 – 2337 | `CAM_IZQ` en `.env` |
| `CAM_CEN` | 966 – 1933 | 0 – 2337 | `CAM_CEN` en `.env` |
| `CAM_DER` | 1933 – 2900 | 0 – 2337 | `CAM_DER` en `.env` |

### Parámetros de Control (`control_params`)

| Parámetro | Valor | Función |
| :--- | :---: | :--- |
| `final_threshold_mm` | 4.0 | Umbral de arribo (mm) — proceso terminado |
| `approach_threshold_mm` | 8.0 | Umbral de inicio de frenado suave |
| `balance_tolerance_mm` | 4.0 | Diferencia máxima entre frente/fondo |
| `max_depth_limit_mm` | 2337 | Largo total del horno (mm) |
| `work_setpoint` | 600 | Temperatura de trabajo (°C) |
| `approach_setpoint` | 540 | Temperatura de aproximación/frenado (°C) |
| `cooling_setpoint` | 540 | Temperatura de enfriamiento (°C) |
| `cooling_delay_s` | 5 | Tiempo de estabilización post-arribo (s) |
| `thermal_inertia_constant` | 1.0 | Factor K de inercia térmica |
| `min_stop_distance_mm` | 2.0 | Margen mínimo de seguridad (mm) |
| `min_recovery_velocity_mm_s` | 0.1 | Velocidad mínima para modo RECALENTANDO |
| `ai_confidence_threshold` | 0.7 | Umbral de confianza para detección IA |
| `depth_model_type` | `DepthAnythingV2_ViT_L` | Modelo de profundidad |
| `focal_length_mm` | 4.3 | Distancia focal física de la cámara |
| `sensor_height_mm` | 4.5 | Altura del sensor de imagen |
| `default_cam_distance_mm` | 800 | Distancia estimada cámara → vidrio |
| `depth_bias_mm` | 0 | Offset fijo al resultado de profundidad |
| `shutdown_untracked_zones` | true | Apagar zonas sin tizas |

### Reglas de Posición (`position_rules`)
| Regla | Posiciones (mm) | Caso de Uso |
| :--- | :--- | :--- |
| `HORIZONTAL` | 1150 | 1 PBS horizontal (puerta a puerta) |
| `VERTICAL_DOBLE` | 780, 1500 | 2 tizas verticales por mirilla |
| `LATERALES_4` | 610, 810, 1520, 1720 | 4 laterales |
| `LATERALES_2` | 610, 810 | 2 laterales |

---

## Variables de Entorno (`.env`)

```env
ROBOFLOW_API_KEY=<your_api_key>
CAM_IZQ=rtsp://user:pass@192.168.x.x:554/cam/realmonitor?channel=9&subtype=0
CAM_CEN=rtsp://user:pass@192.168.x.x:554/cam/realmonitor?channel=4&subtype=0
CAM_DER=rtsp://user:pass@192.168.x.x:554/cam/realmonitor?channel=7&subtype=0
```

---

## Cómo Ejecutar

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Ejecutar el Servidor API (Curvado Autónomo)
```bash
python api_bridge.py
```
> Se levanta en `http://0.0.0.0:8310`. Este es el servidor que consume Web_SmartBending.

### 3. Ejecutar el Servidor Web Desktop (alternativo)
```bash
python web_app.py
```
> Streaming MJPEG continuo con ruta `/live_feed` y procesamiento IA.

### 4. Ejecutar el Dashboard Móvil
```bash
python mobile_app.py
```
> Acceder desde el celular a `https://server_ip:5500` (aceptar certificado autofirmado).

### 5. Modo CLI (Testing/Offline)
```bash
python main.py --mode video --method roboflow --api_key YOUR_KEY
python main.py --mode images --method contour
```

---

## Grid 3×3 en Web_SmartBending

La pestaña de **Curvado Autónomo** en Web_SmartBending muestra un grid de 3×3 celdas que consume los streams de este servicio:

|  | Izquierda | Centro | Derecha |
| :---: | :---: | :---: | :---: |
| **Original** | `/vision/stream/cam_izq` | `/vision/stream/cam_cen` | `/vision/stream/cam_der` |
| **IA (Detecciones)** | `/vision/stream/detections_izq` | `/vision/stream/detections_cen` | `/vision/stream/detections_der` |
| **Profundidad** | `/vision/stream/depth_izq` | `/vision/stream/depth_cen` | `/vision/stream/depth_der` |

Cada celda se actualiza periódicamente con la imagen JPEG más reciente. Los frames originales se sirven a 15 FPS (vía `web_app.py`) o como snapshots estáticos (vía `api_bridge.py`).

---

## Raspberry Pi Live Stream (Guía de Réplica)
*Esta sección detalla cómo enviar video desde una RPi hacia este servidor.*

### 1. Preparación del Sistema
En cada Raspberry Pi nueva, instala FFmpeg:
```bash
sudo apt update && sudo apt install ffmpeg -y
```

### 2. Ejecución del Servidor (Raspberry Pi)
```bash
rpicam-vid -t 0 --inline --codec h264 -o - | ffmpeg -f h264 -i - -vcodec copy -f mpegts -listen 1 http://0.0.0.0:5000
```

### 3. Acceso desde el PC
- **VLC**: Abrir red y usar `http://[IP_DE_LA_RPI]:5000` (Caché recomendado 100ms).
- **Python**: Usar `cv2.VideoCapture("http://[IP_DE_LA_RPI]:5000")`.

---

## Dependencias

```
opencv-contrib-python
numpy
matplotlib
python-dotenv
flask
flask-cors
werkzeug
ultralytics
pyopenssl
cryptography
inference-sdk
transformers
timm
torch
torchvision
```