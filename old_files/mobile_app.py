"""
API para Aplicación Móvil:
Servidor Flask ligero y optimizado para interactuar con la interfaz del celular (mobile.html).
Actúa como el "cerebro" remoto del celular.

Lógica de Flujo:
1. Recibe una foto en Base64 desde el celular (/analyze).
2. Decodifica la imagen y selecciona el analizador correcto (Tizas o Resistencias).
3. Ejecuta el análisis y tambien la lógica de decisión "ChalkMappingSystem".
4. Devuelve un JSON con:
   - La imagen procesada (pintada) en Base64.
   - Instrucciones claras (qué resistencias apagar).
   - Datos de estado para actualizar la interfaz del usuario.
"""
import base64
import cv2
import datetime
import json
import numpy as np
import os
from flask import Flask, render_template, request, jsonify
from src.functions.analyzer import ContourAnalyzer, RTDETRAnalyzer, RoboflowAnalyzer
from src.functions.camera_connector import HybridCameraManager
from src.functions.chalk_mapping import ChalkMappingSystem
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

#---CONFIG---
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "YOUR_API_KEY") 
# Modificado para usar Ingestor Híbrido
camera_manager = HybridCameraManager(sampling_interval=60) 
MODEL_ID_TIZAS = "horno2/8"          #ID del modelo para tizas
MODEL_ID_RESISTENCIAS = "muletillas-horno-2/1"        #ID del modelo para resistencias
#------------

#Inicializar Analizadores
analyzers = {}
init_errors = {}

print(f"Initializing Roboflow Analyzers with API Key: {ROBOFLOW_API_KEY}...")

#---1. Inicializar Sistema de Mapeo (Tizas)---
#ChalkMappingSystem lee oven_config.json y carga el modelo adecuado de una vez.
chalk_mapper = ChalkMappingSystem(method='roboflow', api_key=ROBOFLOW_API_KEY)
analyzers['tizas'] = chalk_mapper.analyzer

#---2. Resistencias (Modelo Diferente)---
try:
    print(f"Loading Resistencias Model: {MODEL_ID_RESISTENCIAS}...")
    analyzers['resistencias'] = RoboflowAnalyzer(api_key=ROBOFLOW_API_KEY, model_id=MODEL_ID_RESISTENCIAS)
    #Nota: El modelo de resistencias no suele necesitar MiDaS para profundidad
except Exception as e:
    print(f"Error initializing Resistencias model: {e}")
    analyzers['resistencias'] = None
    init_errors['resistencias'] = str(e)


@app.route('/heartbeat')
def heartbeat():
    """Endpoint para verificar el estado de los componentes."""
    status = {
        "backend": "alive",
        "vision_models": "loaded" if analyzers.get('tizas') else "error",
        "chalk_mapper": "online" if chalk_mapper else "offline",
        "timestamp": datetime.datetime.now().isoformat()
    }
    return jsonify(status)

@app.route('/get_config')
def get_config():
    return jsonify(chalk_mapper.config)

@app.route('/save_config', methods=['POST'])
def save_config():
    try:
        data = request.json
        if not data or 'control_params' not in data:
            return jsonify({'success': False, 'error': 'No control_params provided'})
        
        # VALIDACIÓN DE RANGOS INDUSTRIALES
        params = data['control_params']
        if not (400 <= params.get('work_setpoint', 600) <= 750):
            return jsonify({'success': False, 'error': 'Setpoint de trabajo fuera de rango (400-750C)'})
        if not (0.1 <= params.get('thermal_inertia_constant', 0.5) <= 2.0):
            return jsonify({'success': False, 'error': 'Constante de inercia fuera de rango (0.1-2.0)'})
            
        old_model = chalk_mapper.config['control_params'].get('depth_model_type')
        chalk_mapper.config['control_params'].update(params)
        new_model = chalk_mapper.config['control_params'].get('depth_model_type')
        
        if old_model != new_model and analyzers.get('tizas'):
            analyzers['tizas'].initialize_depth_engine(model_type=new_model)
            
        with open('oven_config.json', 'w', encoding='utf-8') as f:
            json.dump(chalk_mapper.config, f, indent=4)
            
        return jsonify({'success': True, 'message': 'Calibración industrial validada y guardada.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/analyze', methods=['POST'])
def analyze():
    chalk_mapper.reload_config()
    try:
        data = request.json or {}
        mode = data.get('mode', 'tizas')
        analyzer = analyzers.get(mode)
        
        # 1. INGESTA HÍBRIDA (Hybrid Ingestion)
        frame = None
        source_type = "base64"
        
        if 'image' in data and data['image'] != "data:,":
            success, frame = camera_manager.decode_base64(data['image'])
        elif 'rtsp_url' in data or camera_manager.rtsp_url:
            if 'rtsp_url' in data: camera_manager.rtsp_url = data['rtsp_url']
            success, frame = camera_manager.get_passive_frame()
            source_type = "rtsp_sampling"
            
        if frame is None:
            return jsonify({'success': False, 'error': 'No frame available (Wait for sampling or provide Base64)'})

        # 2. PROCESAMIENTO
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        res_img = analyzer.analyze(frame)
        
        # 3. LÓGICA DE CONTROL (State Pattern inside ChalkMapper)
        chalks_data, reflections_data = [], []
        h, w = frame.shape[:2]
        if hasattr(analyzer, 'detections') and analyzer.detections:
            for i, det in enumerate(analyzer.detections):
                cnt = det.get('contour')
                if cnt is None: continue
                M = cv2.moments(cnt)
                cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                z_depth = float(det.get('z_depth', 0.0))
                chalks_data.append({
                    'id': i+1, 
                    'x_map': float(cx/w), 
                    'z_mm': z_depth
                })
        
        if hasattr(analyzer, 'distances'):
            for idx1, idx2, dist_px, p1, p2 in analyzer.distances:
                dist_mm = float(analyzer.get_mm_distance_for_pair(dist_px, idx1, idx2, frame.shape))
                reflections_data.append({
                    'pair': (int(idx1), int(idx2)),
                    'dist_mm': dist_mm
                })
        
        off_switches, status_msg, global_chalks, extra_data = chalk_mapper.determine_switches_to_off(
            chalks_data, reflections_data, camera_id=data.get('camera_id', 'CAM1')
        )

        # API CONTRACT RESPONSE
        response = {
            'success': True,
            'source_type': source_type,
            'raw_detections': {
                'count': len(getattr(analyzer, 'detections', [])),
                'classes': [d['class'] for d in getattr(analyzer, 'detections', [])]
            },
            'processed_metrics': {
                'distances_mm': [r['dist_mm'] for r in (reflections_data if 'reflections_data' in locals() else [])],
                'global_chalks': global_chalks,
                'monitoring': chalk_mapper.global_state.get('last_decision', {}).get('processed_metrics', {})
            },
            'control_signals': {
                'off_list': off_switches,
                'target_setpoint': extra_data.get('target_setpoint', 600),
                'phase': extra_data.get('phase', 'UNKNOWN'),
                'alert': extra_data.get('alert', None)
            },
            'visual_payload': {
                'image': f"data:image/jpeg;base64,{base64.b64encode(cv2.imencode('.jpg', res_img)[1]).decode('utf-8')}"
            }
        }
        return jsonify(response)

    except Exception as e:
        print(f"CRITICAL API ERROR: {e}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/reset_mapping', methods=['POST'])
def reset_mapping():
    try:
        chalk_mapper.reset_memory()
        return jsonify({'success': True, 'message': 'Memoria del mapa reiniciada correctamente.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    #Ejecución en 192.168.2.112:3301 con HTTPS para acceso LAN móvil
    print("Starting Mobile API at https://192.168.2.112:3301")
    print("IMPORTANTE: Aceptar la advertencia de seguridad en el navegador de tu celular (Certificado Autofirmado) para poder usar la cámara.")
    app.run(host='192.168.2.112', port=3301, debug=True, ssl_context='adhoc')
