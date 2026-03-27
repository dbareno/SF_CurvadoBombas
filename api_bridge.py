"""
API de Visión Robotizada (Bridge):
Este script es el corazón de la inteligencia artificial en el servidor.
Gestiona el acceso a las cámaras RTSP y procesa las imágenes para la toma de decisiones críticas.

Funcionalidades:
- Stream de video (MJPEG) de 3 cámaras simultáneas.
- Integración con Roboflow para la detección de tizas y papel cerámico.
- Cálculo de distancias y toma de decisiones para apagar resistencias (off_list).
- Provee los datos necesarios para el Dashboard de escritorio y el plc_bridge.
"""
import base64
import cv2
import datetime
import json
import numpy as np
import os
import time
import threading
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from src.functions.analyzer import RoboflowAnalyzer
from src.functions.camera_connector import HybridCameraManager
from src.functions.chalk_mapping import ChalkMappingSystem
from dotenv import load_dotenv

load_dotenv(override=True) # Cargar variables desde .env y forzar sobrescritura

app = Flask(__name__)
CORS(app) # Enable CORS for cross-repo frontend

# Desactivar logs de peticiones rutinarias para no ensuciar la terminal
import logging
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

# --- GLOBAL CORE OBJECTS ---
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "YOUR_API_KEY_HERE")
chalk_mapper = ChalkMappingSystem(method='roboflow', api_key=ROBOFLOW_API_KEY)

# Rutas de las cámaras
camera_urls = {
    "izq": os.environ.get("CAM_IZQ"),
    "cen": os.environ.get("CAM_CEN"),
    "der": os.environ.get("CAM_DER")
}

print(f"--- Configuración de Cámaras ---")
print(f"IZQ: {camera_urls['izq']}")
print(f"CEN: {camera_urls['cen']}")
print(f"DER: {camera_urls['der']}")

# Shared state for the API
latest_data = {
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
    "images_b64": {}, # Para que el frontend no tenga que lidiar con cachés
    "metrics": {
        "fall_distance": 0,
        "inertia_speed": 0
    },
    "off_list": [],
    "state": "TRABAJO",
    "alerts": [],
    "global_chalks": [],
    "heartbeat": time.time()
}

latest_frames = {}
for cam in ["izq", "cen", "der"]:
    latest_frames[f"cam_{cam}"] = None
    latest_frames[f"detections_{cam}"] = None
    latest_frames[f"depth_{cam}"] = None

def get_fresh_snapshot(url):
    """
    Obtiene un snapshot real reconectando a la cámara
    para evitar frames atascados en el buffer de RTSP.
    """
    if not url: return False, None
    if isinstance(url, str) and url.isdigit(): url = int(url)
    
    cap = None
    try:
        if isinstance(url, int):
            cap = cv2.VideoCapture(url, cv2.CAP_DSHOW)
        else:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000)
            
        if not cap.isOpened():
            return False, None
            
        # Purgar el buffer inicial para tener la imagen más reciente
        for _ in range(5):
            cap.read()
            
        ret, frame = cap.read()
        cap.release()
        return ret, frame
    except Exception as e:
        if cap: cap.release()
        print(f"Error tomando snapshot de {url}: {e}")
        return False, None

def processing_loop():
    """Background thread to process monitoring frames sequentially."""
    global latest_data, latest_frames
    print("--- Starting AI Vision Processing Loop (3 Cameras) ---")
    while True:
        try:
            inicio_ciclo = time.time()
            all_reflections = []
            all_chalks = []
            
            # Scannear cada cámara
            for cam_id, url in camera_urls.items():
                if not url: 
                    continue
                    
                print(f"Obteniendo snapshot de {cam_id}...")
                success, frame = get_fresh_snapshot(url)
                
                if success and frame is not None:
                    # Guardamos el frame y generamos el b64 al instante
                    latest_frames[f"cam_{cam_id}"] = frame
                    _, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                    latest_data["images_b64"][f"cam_{cam_id}"] = base64.b64encode(buf).decode('utf-8')
                    
                    analyzer = chalk_mapper.analyzer
                    
                    # Analizar IA
                    processed_frame = analyzer.analyze(frame)
                    latest_frames[f"detections_{cam_id}"] = processed_frame
                    _, buf = cv2.imencode('.jpg', processed_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                    latest_data["images_b64"][f"detections_{cam_id}"] = base64.b64encode(buf).decode('utf-8')
                    
                    if analyzer.depth_map is not None:
                        depth_img = analyzer.get_depth_map_image(target_shape=frame.shape, original_image=frame)
                        latest_frames[f"depth_{cam_id}"] = depth_img
                        _, buf = cv2.imencode('.jpg', depth_img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
                        latest_data["images_b64"][f"depth_{cam_id}"] = base64.b64encode(buf).decode('utf-8')
                        
                    # Recolectar métricas
                    h, w = frame.shape[:2]
                    if hasattr(analyzer, 'detections'):
                        for i, det in enumerate(analyzer.detections):
                            cnt = det.get('contour')
                            if cnt is None: continue
                            M = cv2.moments(cnt)
                            cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                            z_depth = float(det.get('z_depth', 0.0))
                            all_chalks.append({'id': f"{cam_id}_{i}", 'x_map': float(cx/w), 'z_mm': z_depth})
                            
                    if hasattr(analyzer, 'distances') and analyzer.distances:
                        for idx1, idx2, dist_px, p1, p2 in analyzer.distances:
                            dist_mm = float(analyzer.get_mm_distance_for_pair(dist_px, idx1, idx2, frame.shape))
                            all_reflections.append({'pair': (int(idx1), int(idx2)), 'dist_mm': dist_mm})
                else:
                    print(f"Offline: {cam_id}")

            # Consolidar lógica general (solo actualizar si al menos vimos algo en CEN o en general)
            if all_reflections or all_chalks:
                off_list, status_msg, global_chalks, extra_data = chalk_mapper.determine_switches_to_off(
                    all_chalks, all_reflections, camera_id="CAM_CEN"
                )
                
                avg_dist = np.mean([r['dist_mm'] for r in all_reflections]) if all_reflections else 0
                latest_data["metrics"]["fall_distance"] = round(avg_dist, 1)
                latest_data["metrics"]["inertia_speed"] = chalk_mapper.global_state["last_decision"]["processed_metrics"].get("avg_velocity_mm_s", 0)
                latest_data["off_list"] = off_list
                latest_data["state"] = extra_data.get('phase', 'TRABAJO')
                latest_data["global_chalks"] = global_chalks
                latest_data["alerts"] = [extra_data['alert']] if 'alert' in extra_data else []
                latest_data["heartbeat"] = time.time()
                
            # Esperar para cumplir el minuto (o 60 segundos por ciclo)
            tiempo_transcurrido = time.time() - inicio_ciclo
            sleep_time = max(0, 60.0 - tiempo_transcurrido)
            print(f"Ciclo terminado. Esperando {int(sleep_time)} segundos para la próxima actualización...")
            time.sleep(sleep_time)
            
        except Exception as e:
            print(f"Loop Error: {e}")
            time.sleep(5)

# Start background thread
thread = threading.Thread(target=processing_loop, daemon=True)
thread.start()

# --- API ENDPOINTS (AutonomousBending.tsx Compatibility) ---

@app.route('/vision/latest')
def get_latest():
    """Main polling endpoint for the frontend."""
    return jsonify(latest_data)

@app.route('/vision/status')
def get_status():
    """Watchdog endpoint."""
    return jsonify({
        "heartbeat": latest_data["heartbeat"],
        "status": "active" if time.time() - latest_data["heartbeat"] < 10 else "stale"
    })

@app.route('/vision/config')
def get_config():
    """Load current oven configuration."""
    return jsonify(chalk_mapper.config)

@app.route('/vision/save_config', methods=['POST'])
def save_config():
    """Save configuration changes from frontend UI."""
    try:
        new_config = request.json
        # Validation could go here
        with open('oven_config.json', 'w', encoding='utf-8') as f:
            json.dump(new_config, f, indent=4)
        chalk_mapper.reload_config()
        return jsonify({"success": True})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/vision/command', methods=['POST'])
def handle_command():
    """Handle control commands (Manual overrides)."""
    data = request.json
    print(f"Command Received: {data}")
    return jsonify({"success": True, "received": data})

@app.route('/vision/ping', methods=['POST'])
def ping():
    """Watchdog ping from frontend."""
    return jsonify({"pong": True, "timestamp": time.time()})

@app.route('/vision/stream/<type>')
@app.route('/api/vision/stream/<type>')
def get_stream_frame(type):
    """Serve the latest processed frame as a single JPEG."""
    frame = latest_frames.get(type)
    
    if frame is None:
        placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
        cam_id = 'cen' if 'cen' in type else ('izq' if 'izq' in type else 'der')
        url_cfg = camera_urls.get(cam_id, 'UNKNOWN')
        msg = "OFFLINE" if not url_cfg else "WAITING FOR SIGNAL..."
        
        cv2.putText(placeholder, msg, (140, 240), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 100, 255), 2)
        cv2.putText(placeholder, f"URL: {url_cfg}", (20, 280), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        ret, buffer = cv2.imencode('.jpg', placeholder)
        return Response(buffer.tobytes(), mimetype='image/jpeg')
        
    ret, buffer = cv2.imencode('.jpg', frame)
    if not ret:
        return "Encoding error", 500
        
    return Response(buffer.tobytes(), mimetype='image/jpeg')

@app.route('/vision/upload', methods=['POST'])
def upload_analyze():
    """Compatibility with mobile base64 upload if needed."""
    data = request.json
    if 'image' in data:
        success, frame = camera_manager.decode_base64(data['image'])
        if success:
            # We don't update background loop here, just return results for this one-shot
            analyzer = chalk_mapper.analyzer
            res_img = analyzer.analyze(frame)
            return jsonify({
                "success": True, 
                "image": f"data:image/jpeg;base64,{base64.b64encode(cv2.imencode('.jpg', res_img)[1]).decode('utf-8')}"
            })
    return jsonify({"success": False, "error": "Invalid upload"}), 400

if __name__ == '__main__':
    print("AI Vision Bridge running on http://localhost:8310")
    app.run(host='0.0.0.0', port=8310, debug=False, threaded=True)
