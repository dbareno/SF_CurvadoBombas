# SF_CurvadoBombas
Sistema inteligente de control para el proceso de curvado de bombas en hornos. Utiliza visión artificial para monitorear el descenso de la pieza mediante tizas de referencia (y su reflejo) para balancear las resistencias automáticamente.

## Características Principales
- **Análisis Progresivo**: Detección de tizas de tiza mediante modelos de Roboflow o procesamiento de imagen tradicional.
- **Estimación de Profundidad (3D)**: Integración con MiDaS para calcular la ubicación espacial de la pieza sin necesidad de cámaras con sensores de profundidad.
- **Lógica de Balanceo del curvado**: 
    - Compara el descenso entre las tizas del de los laterales de la pieza para cargues de parabrisas unicos y a lo largo del horno.
    - Ajusta estados de resistencias (Encendido/Apagado) para asegurar un descenso al unísono de ambas tizas de los extremos.
    - Umbral de arribo configurable (por defecto 5.0mm) para finalización de proceso.
- **Escalabilidad Multicámara**: Soporte para múltiples ventanas de visión proyectadas a un mapa global del horno.
- **Dashboard Móvil**: Interfaz optimizada para celulares con reporte de estados en cuadrícula 3x3 y tabla técnica de validación.

## Flujo de Funcionamiento (The Pipeline)
El sistema opera en un ciclo de 4 etapas clave para asegurar un curvado perfecto:

### 1. Captura e Inteligencia Espacial
* **Visión Artificial**: Identificación de tizas mediante Roboflow (v5) o algoritmos de contornos.
* **Profundidad IA (Core 3D)**: Generación de coordenadas **Z** dinámicas. El sistema permite tres modos de calibración:
    - **Fixed Depth**: Distancia constante configurada manualmente.
    - **Auto-Calibration**: Uso de una tiza física de ancho conocido (`reference_width_mm`) para escalar automáticamente el universo 3D.
    - **Background Anchoring**: Anclaje del mapa de profundidad al centro de la imagen para correcciones automáticas de perspectiva.

### 2. Análisis de Reflejos 
* **Triangulación**: El sistema empareja cada tiza con su reflejo en el vidrio.
* **Metrología**: Calcula la distancia real en milímetros (mm) entre la pieza y el molde. Este dato es el indicador crítico de avance del curvado.

### 3. Mapeo y Segmentación 
* **Mapa Maestro**: Proyecta las detecciones de todas las cámaras a un mapa global del horno dividido en 3 canales: **Izquierda, Centro y Derecha**.
* **Agrupamiento**: Las tizas se clasifican por su "resistencia de influencia" basándose en el archivo `oven_config.json`.

### 4. Lógica de Control y "Cerebro" del Horno
El sistema toma decisiones dinámicas basadas en el estado global (fusionando datos de todas las cámaras):

1.  **Estado Global Persistente**: El sistema recuerda la última posición vista por cada cámara. Esto permite que el operario tome fotos en secuencia (Izquierda -> Centro -> Derecha) y el sistema construya un panorama 2D total del horno.
2.  **Gestión de Inicio Inteligente**: Si se detectan tizas pero no hay reflejos aún (inicio de curva), el sistema mantiene el setpoint máximo (600°C) y todas las resistencias ON para asegurar el calentamiento.
3.  **Fases de Temperatura**:
    *   **TRABAJO (600°C)**: Calor máximo para iniciar el descenso.
    *   **APROXIMACIÓN / FLOTADO (540°C)**: Cuando el vidrio está cerca de su forma final, el sistema baja suavemente la temperatura para estabilizarlo y evitar que el enfriamiento brusco recupere la forma (memoria del vidrio).
    *   **ARRIBO / ENFRIAMIENTO (500°C)**: Una vez alcanzada la meta, se activa una rampa de enfriamiento controlada.
4.  **Regla de Adyacencia Térmica**: Si una zona baja demasiado rápido, el sistema no solo apaga la resistencia superior, sino que apaga las resistencias en un radio de 60cm para crear un "vacío térmico" efectivo y nivelar la pieza.
5.  **Balanceo 2D Real**: Las decisiones de ON/OFF ahora filtran tizas por coordenadas X y Z, influyendo solo en las resistencias donde la tiza tiene impacto físico directo según el mapa del horno.

## Estructura del Proyecto
- `mobile_app.py`: Servidor Flask principal optimizado para acceso móvil (Puerto 5500). Gestiona modos de Tizas y Resistencias.
- `chalk_mapping.py`: El "Cerebro" de decisión. Procesa coordenadas espaciales y aplica reglas de balanceo dinámico.
- `oven_config.json`: Configuración espacial del horno (Resistencias, Cámaras, Límites de Profundidad).
- `src/functions/`:
    - `analyzer.py`: Controlador principal de detección. Orquestra modelos de Roboflow, RT-DETR y procesamiento tradicional.
    - `geometry.py`: Módulo matemático de metrología. Cálculos de distancias verticales, solapamiento y conversión Pinhole (px a mm).
    - `visualizer.py`: Motor gráfico dedicado para el renderizado de etiquetas, contornos, mapas de calor (Z) y líneas de distancia.
    - `depth_estimator.py`: Integración con MiDaS para generación de mapas de profundidad.
    - `core.py`: Lógica de ejecución para video/imágenes, ahora acelerada mediante OpenCV nativo.
- `templates/mobile.html`: Interfaz de usuario "Glassmorphism" con controles táctiles para calibración en tiempo real.

## Configuración del Horno (`oven_config.json`)
Este archivo permite escalar el proyecto a cualquier número de cámaras o resistencias sin tocar el código:

### Parámetros de Calibración (`control_params`)

| Parámetro | Función | Impacto |
| :--- | :--- | :--- |
| **`final_threshold_mm`** | Umbral de arribo. | Si la tiza está a esta distancia (o menos), se considera proceso terminado. |
| **`balance_tolerance_mm`** | Tolerancia de balanceo. | Diferencia máxima permitida entre frente/fondo antes de sugerir un cambio. |
| **`max_depth_limit_mm`** | Largo del Horno. | Distancia total en Z del horno (usado para normalizar el mapa global). |
| **`depth_calibration_factor`** | Escala de Profundidad. | Multiplica el resultado de Z (1.0 = Neutro). Útil para estirar/encoger el mapa. |
| **`reference_width_mm`** | Ancho de Tiza. | Si es > 0, usa el ancho real de la tiza para autocalibrar la distancia. |
| **`focal_length_mm`** | Lente (f). | Distancia focal física de la cámara. |
| **`sensor_height_mm`** | Sensor (h). | Altura física del sensor de imagen. |
| **`default_cam_distance_mm`** | Distancia Base. | Distancia estimada de la cámara al centro del vidrio (punto de anclaje). |
| **`midas_model_type`** | Modelo IA. | `DPT_Large` (Preciso), `DPT_Hybrid` (Medio), `MiDaS_small` (Rápido). |
| **`depth_bias_mm`** | Bias/Offset. | Suma o resta mm fijos al resultado final (corrección de error constante). |

## Cómo Ejecutar
1. Instalar dependencias: `pip install -r requirements.txt`
2. Iniciar la App Móvil: `python mobile_app.py`
3. Acceder desde el celular a: `https://server_ip:5500` (Aceptar certificado autofirmado).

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