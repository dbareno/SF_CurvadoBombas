"""
Aplicación Web Principal (Escritorio):
Servidor Flask diseñado para ejecutarse en una PC de escritorio/servidor.
Provee una interfaz web completa para monitorear el video en vivo y procesar archivos de video grabados.

Rutas Clave:
- /live_feed: Streaming MJPEG continuo de la cámara procesada.
- /upload: Permite subir videos grabados para analiziarlos offline.
- Integración: Usa 'camera_connector' para obtener video y 'analyzer' para procesarlo antes de enviarlo al navegador.
"""
import os
import cv2
import time
import json
import threading
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, send_from_directory, jsonify, Response
from werkzeug.utils import secure_filename
from src.functions.analyzer import ContourAnalyzer
from src.functions.depth_estimator import DepthEstimator
from src.functions.camera_connector import get_rpi_stream_connection
from data_loader.config import Config
from flask_cors import CORS

app = Flask(__name__)
CORS(app) 
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['PROCESSED_FOLDER'] = 'processed'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024 

# Inicializar Analizadores
analyzer = ContourAnalyzer()
try:
    depth_engine = DepthEstimator(model_type="DepthAnythingV2_ViT_S") # Small for speed
except Exception as e:
    print(f"Error loading depth engine: {e}")
    depth_engine = None

# --- THREADED CAMERA MANAGER ---
class CameraStream:
    def __init__(self, source):
        self.source = source
        self.cap = cv2.VideoCapture(source)
        self.frame = None
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        print(f"DEBUG: Started stream for {source}")

    def _update(self):
        while self.running:
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(self.source)
                time.sleep(1)
                continue
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame
            else:
                self.cap.release()
                time.sleep(0.5)

    def get_frame(self):
        return self.frame

    def stop(self):
        self.running = False
        self.cap.release()

ACTIVE_STREAMS = {}

def get_camera_stream(source):
    if source not in ACTIVE_STREAMS:
        ACTIVE_STREAMS[source] = CameraStream(source)
    return ACTIVE_STREAMS[source]

# Configuración de Cámaras desde .env
CAMERA_SOURCES = {
    "izq": os.getenv("CAM_IZQ", os.getenv("CAMERA_URL", "0")),
    "cen": os.getenv("CAM_CEN"),
    "der": os.getenv("CAM_DER")
}

# Convertir strings "0", "1" a int para webcams locales
for key in ["izq", "cen", "der"]:
    val = CAMERA_SOURCES[key]
    if val and val.isdigit():
        CAMERA_SOURCES[key] = int(val)

#Asegurar que los directorios existan
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

#Inicializar Analizador (CV Tradicional)
try:
    print("Initializing Contour Analyzer...")
    analyzer = ContourAnalyzer()
except Exception as e:
    print(f"Error initializing analyzer: {e}")
    analyzer = None

@app.route('/')
def index():
    return render_template('index.html')

# --- CONFIG (Autonomous Bending Backend) ---
CONFIG_FILE = "data_loader/oven_config.json"

def load_oven_config():
    if not os.path.exists(CONFIG_FILE):
        default_config = {
            "thermal_thresholds": {"min": 580, "max": 620},
            "inertia": 1.5,
            "safety_distances": {"min_fall": 1150, "max_fall": 1250},
            "heartbeat_timeout": 5
        }
        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        with open(CONFIG_FILE, "w") as f:
            json.dump(default_config, f, indent=4)
        return default_config
    try:
        with open(CONFIG_FILE, "r") as f:
            return json.load(f)
    except:
        return load_oven_config() # En caso de archivo corrupto

@app.route('/vision/config', methods=['GET'])
def get_config_endpoint():
    return jsonify(load_oven_config())

@app.route('/vision/save_config', methods=['POST'])
def save_config_endpoint():
    try:
        config_data = request.json
        os.makedirs(os.path.dirname(CONFIG_FILE), exist_ok=True)
        with open(CONFIG_FILE, "w") as f:
            json.dump(config_data, f, indent=4)
        return jsonify({"success": True, "message": "Configuración guardada en SF_CurvadoBombas"})
    except Exception as e:
        return {"success": False, "error": str(e)}, 500


@app.route('/vision/latest')
def get_latest_data():
    """API Contract para Web_SmartBending metrics"""
    # Usamos la cámara 'izq' como principal para analítica por ahora
    stream = get_camera_stream(CAMERA_SOURCES["izq"]) if CAMERA_SOURCES["izq"] is not None else None
    frame = stream.get_frame() if stream else None
    
    metrics = {"fall_distance": 0.0, "inertia_speed": 0.0}
    off_list = []
    
    if frame is not None and analyzer:
        try:
            # Procesar frame
            mask = analyzer.create_combined_mask(frame)
            p_mask = analyzer.process_mask(mask)
            analyzer.find_contours_traditional(p_mask)
            analyzer.calculate_distances(frame.shape)
            
            if analyzer.distances:
                best_pair = analyzer.distances[0]
                dist_mm = analyzer.get_mm_distance_for_pair(best_pair[2], best_pair[0], best_pair[1], frame.shape)
                metrics["fall_distance"] = round(dist_mm, 2)
                metrics["inertia_speed"] = round(analyzer.current_velocity_mm_s, 3)
                
                # Ejemplo de lógica de decisión
                if dist_mm > 25:
                    off_list = ["IZQ_TECHO_A", "CEN_TECHO"]
        except Exception as e:
            print(f"Error in vision analysis: {e}")

    return jsonify({
        "timestamp": datetime.now().isoformat(),
        "state": "Trabajo" if metrics["fall_distance"] > 0 else "Buscando",
        "metrics": metrics,
        "off_list": off_list,
        "alerts": ["Fondo cerca de limite"] if metrics["fall_distance"] > 28 else []
    })

@app.route('/vision/stream/<cam_id>')
def vision_stream(cam_id):
    """Ruta de streaming optimizada. Soporta: izq, cen, der, detections_izq, depth_izq, etc."""
    fps = 15
    if "detections" in cam_id or "depth" in cam_id:
        fps = 5 # Menos FPS para procesos pesados
    return Response(generate_frames_v2(cam_id, fps), mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_frames_v2(stream_id, fps):
    """Generador que soporta IA y Profundidad para CUALQUIER cámara"""
    delay = 1.0 / fps
    
    # Determinar fuente real
    base_cam = "izq"
    if "cen" in stream_id: base_cam = "cen"
    elif "der" in stream_id: base_cam = "der"
    
    source = CAMERA_SOURCES.get(base_cam)

    while True:
        frame = None
        if source is not None:
            stream = get_camera_stream(source)
            frame = stream.get_frame()

        if frame is not None:
            # 1. ANALÍTICA IA (Detector de papel cerámico)
            if "detections" in stream_id and analyzer:
                try:
                    mask = analyzer.create_combined_mask(frame)
                    p_mask = analyzer.process_mask(mask)
                    analyzer.find_contours_traditional(p_mask)
                    analyzer.calculate_distances(frame.shape)
                    frame = analyzer.draw_results(frame)
                except: pass
            
            # 2. MAPA DE PROFUNDIDAD (Depth Anything V2)
            elif "depth" in stream_id and depth_engine:
                try:
                    _, depth_map = depth_engine.get_metric_depth(frame, 1000.0)
                    # Normalizar para visualizar (COLORMAP_JET)
                    depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                    frame = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
                except: pass

            ret, buffer = cv2.imencode('.jpg', frame)
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        else:
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(black, f"NO SIGNAL: {stream_id}", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            ret, buffer = cv2.imencode('.jpg', black)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        time.sleep(delay)

@app.route('/live_feed')
def live_feed():
    """Legacy route for backward compatibility"""
    return Response(generate_frames_v2("izq", 15), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file part'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and analyzer:
        filename = secure_filename(file.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(upload_path)
        
        #Procesamiento de video
        processed_filename = f"processed_{filename}"
        processed_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_filename)
        
        try:
            process_video_file(upload_path, processed_path)
            return jsonify({
                'success': True, 
                'video_url': f'/processed/{processed_filename}'
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500
            
    return jsonify({'error': 'Model not loaded or file invalid'}), 500

@app.route('/processed/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['PROCESSED_FOLDER'], filename)

@app.route('/demo_images/<path:filename>')
def serve_demo_images(filename):
    return send_from_directory('data_loader/img', filename)

@app.route('/debug_output/<path:filename>')
def serve_debug_images(filename):
    return send_from_directory('debug_output', filename)

def process_video_file(input_path, output_path):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open input video")
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    #Definición de códec y creación de VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Starting processing of {total_frames} frames...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        #Análisis de frame
        combined_mask = analyzer.create_combined_mask(frame)
        processed_mask = analyzer.process_mask(combined_mask)
        analyzer.find_contours(processed_mask)
        
        #Dibujo de resultados
        if len(analyzer.contours) >= 2:
            analyzer.calculate_distances()
            final_frame = analyzer.draw_results(frame)
        else:
            final_frame = frame
            
        out.write(final_frame)
        frame_count += 1
        if frame_count % 10 == 0:
            print(f"Processed {frame_count}/{total_frames} frames")
            
    cap.release()
    out.release()
    print("Processing complete.")

if __name__ == '__main__':
    # Usar puerto 8310 como se espera en Web_SmartBending .env
    app.run(host='0.0.0.0', debug=True, port=8310, threaded=True)
