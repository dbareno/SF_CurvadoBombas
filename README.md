# SF_CurvadoBombas
Sistema inteligente de control para el proceso de curvado de bombas en hornos. Utiliza visión artificial para monitorear el descenso de la pieza mediante tizas de referencia (y su reflejo) para balancear las resistencias automáticamente.

## Características Principales
- **Análisis Progresivo**: Detección de tizas de tiza mediante modelos de Roboflow o procesamiento de imagen tradicional.
- **Estimación de Profundidad Híbrida**: 
    - Integración con **MiDaS (Depth Anything V2)** para cálculo 3D dinámico.
    - **Reglas Estáticas (LWIR)**: Modos específicos para cámaras térmicas (Horizontal 1150mm / Vertical 780-1500mm) para asegurar precisión total sin depender de la IA.
- **Lógica de Control Predictiva**: 
    - Cálculo de **Velocidad de Descenso** individual por pareja de tizas.
    - **Frenado Local**: Apagado preventivo de resistencias basado en velocidad e inercia térmica.
    - **Propagación por Vecindad**: Apagado de zonas vacías colindantes cuando una pieza llega a su meta.
- **Escalabilidad Multicámara**: Soporte para múltiples ventanas de visión con IDs globales únicos (`CAM_IZQ_P1`, etc.).
- **Dashboard Móvil**: Interfaz optimizada con visualización de velocidad en tiempo real y mapa global 2D interactivo.

## Flujo de Funcionamiento (The Pipeline)
El sistema opera en un ciclo de 4 etapas clave para asegurar un curvado perfecto:

### 1. Captura e Inteligencia Espacial
* **Visión Artificial**: Identificación de tizas mediante Roboflow (v5) o algoritmos de contornos.
* **Profundidad y Posicionamiento**: Permite tres modos de operación:
    - **IA / Auto-Calibration**: Uso de MiDaS y anclaje de fondo para profundidad dinámica.
    - **Regla HORIZONTAL**: Fuerza la posición a 1150mm (meta de puerta a puerta).
    - **Regla VERTICAL**: Clasifica automáticamente tizas a 780mm (frente) o 1500mm (fondo).
* **ID Global**: Cada pareja detectada recibe un ID único por cámara (ej. `CAM_DER_P1`) para seguimiento persistente.

### 2. Análisis de Reflejos 
* **Triangulación**: El sistema empareja cada tiza con su reflejo en el vidrio.
* **Metrología**: Calcula la distancia real en milímetros (mm) entre la pieza y el molde. Este dato es el indicador crítico de avance del curvado.

### 3. Mapeo y Segmentación 
* **Mapa Maestro**: Proyecta las detecciones de todas las cámaras a un mapa global del horno dividido en 3 canales: **Izquierda, Centro y Derecha**.
* **Agrupamiento**: Las tizas se clasifican por su "resistencia de influencia" basándose en el archivo `oven_config.json`.

### 4. Lógica de Control y "Cerebro" del Horno
El sistema toma decisiones dinámicas basadas en el estado global (fusionando datos de todas las cámaras):

1.  **Estado Global Persistente**: El sistema recuerda la última posición vista por cada cámara mediante una **Memoria Rodante**.
2.  **Cálculo de Velocidad**: Al comparar capturas en el tiempo (ej. 2-4 minutos), el sistema mide la velocidad exacta de aproximación de la pieza.
3.  **Frenado Predictivo Individual**: Si una zona baja muy rápido, sus resistencias se apagan antes de llegar a la meta (`BRAKE`) para compensar la inercia térmica.
4.  **Propagación de Apagado por Vecindad**: Cuando una pieza llega a la meta, las resistencias vecinas que estén vacías se apagan automáticamente para detener el avance térmico lateral.
5.  **Fases de Temperatura**:
    *   **TRABAJO (600°C)**: Calor máximo.
    *   **APROXIMACIÓN (540°C)**: Disminución preventiva al detectar cercanía o velocidad alta.
    *   **ARRIBO (500°C) / ENFRIAMIENTO**: Rampa final de estabilización.
6.  **Zonas Funcionales**: Resistencias especiales (Puertas, Frentes, Fondos) siguen el comportamiento de su zona (IZQ, CEN, DER) aunque no tengan tizas directamente encima.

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