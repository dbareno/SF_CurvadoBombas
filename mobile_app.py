import base64
import cv2
import numpy as np
import os
from flask import Flask, render_template, request, jsonify
from src.functions.analyzer import ContourAnalyzer, RTDETRAnalyzer, RoboflowAnalyzer
from chalk_mapping import ChalkMappingSystem

app = Flask(__name__)

# --- CONFIG ---
ROBOFLOW_API_KEY = "DTjjEXbFlgaVAQiTA8Ys" # API Key Provided
MODEL_ID_TIZAS = "horno2/5"          # REPLACE WITH ACTUAL MODEL ID FOR TIZAS
MODEL_ID_RESISTENCIAS = "muletillas-horno-2/1"        # REPLACE WITH ACTUAL MODEL ID FOR RESISTENCIAS
# --------------

# Initialize Analyzers
analyzers = {}
init_errors = {}

print(f"Initializing Roboflow Analyzers with API Key: {ROBOFLOW_API_KEY}...")

# --- 1. Inicializar Sistema de Mapeo (Tizas) ---
# ChalkMappingSystem lee oven_config.json y carga el modelo correcto (Small, Hybrid o Large) de una vez.
chalk_mapper = ChalkMappingSystem(method='roboflow', api_key=ROBOFLOW_API_KEY)
analyzers['tizas'] = chalk_mapper.analyzer

# --- 2. Resistencias (Model Diferente) ---
try:
    print(f"Loading Resistencias Model: {MODEL_ID_RESISTENCIAS}...")
    analyzers['resistencias'] = RoboflowAnalyzer(api_key=ROBOFLOW_API_KEY, model_id=MODEL_ID_RESISTENCIAS)
    # Nota: El modelo de resistencias no suele necesitar MiDaS para profundidad
except Exception as e:
    print(f"Error initializing Resistencias model: {e}")
    analyzers['resistencias'] = None
    init_errors['resistencias'] = str(e)


@app.route('/')
def index():
    return render_template('mobile.html')

@app.route('/get_config')
def get_config():
    return jsonify(chalk_mapper.config)

@app.route('/save_config', methods=['POST'])
def save_config():
    try:
        data = request.json
        if not data or 'control_params' not in data:
            return jsonify({'success': False, 'error': 'No control_params provided'})
            
        import json
        chalk_mapper.config['control_params'].update(data['control_params'])
        
        with open('oven_config.json', 'w', encoding='utf-8') as f:
            json.dump(chalk_mapper.config, f, indent=4)
            
        return jsonify({'success': True, 'message': 'Calibración guardada permanentemente.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/analyze', methods=['POST'])
def analyze():
    # Recargar configuración del horno automáticamente
    chalk_mapper.reload_config()
    
    try:
        data = request.json
        if not data or 'image' not in data:
            return jsonify({'success': False, 'error': 'No image data received'})

        image_data = data['image']
        
        if image_data == "data:,":
            return jsonify({'success': False, 'error': 'Empty image data (Camera not ready?)'})

        # Select Analyzer based on mode
        mode = data.get('mode', 'tizas') # Default to tizas
        analyzer = analyzers.get(mode)
        
        if not analyzer:
             error_detail = init_errors.get(mode, "Unknown error")
             return jsonify({
                 'success': False, 
                 'error': f"El modelo '{mode}' asignado no se encuentra inicializado. Error: {error_detail}"
             })

        # Decode Base64
        if "," in image_data:
            header, encoded = image_data.split(",", 1)
        else:
            encoded = image_data

        decoded = base64.b64decode(encoded)
        nparr = np.frombuffer(decoded, np.uint8)

        if nparr.size == 0:
            return jsonify({'success': False, 'error': 'Empty image buffer'})

        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({'success': False, 'error': 'Failed to decode image'})

        # LOGGING: Guardar captura para dataset/debug
        try:
            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = os.path.join(os.getcwd(), "logs", "captures")
            os.makedirs(log_path, exist_ok=True)
            cv2.imwrite(os.path.join(log_path, f"cap_{timestamp}.jpg"), frame)
        except Exception as log_e:
            print(f"Error logging image: {log_e}")

        # --- UPDATE CAMERA DEPTH Params ---
        dist_mm_val = data.get('distance_mm', '1000') 
        focal_len_val = data.get('focal_len', '4.3')
        sensor_h_val = data.get('sensor_h', '4.0')
        depth_factor_val = data.get('depth_calibration_factor', '1.0')
        depth_bias_val = data.get('depth_bias_mm', '0.0')
        
        view_depth = data.get('view_depth', False)
        camera_id = data.get('camera_id', 'CAM_PILOTO')
        task_type = data.get('task_type', 'resistencias' if mode == 'resistencias' else 'general')
        
        try:
            dist_mm = float(dist_mm_val)
            f_len = float(focal_len_val)
            s_h = float(sensor_h_val)
            d_factor = float(depth_factor_val)
            d_bias = float(depth_bias_val)
            
            # 1. Update Analyzer (Hardware & Distance)
            max_z = chalk_mapper.config['control_params'].get('max_depth_limit_mm', 2337.0)
            analyzer.set_camera_params(distance_mm=dist_mm, focal_length_mm=f_len, sensor_height_mm=s_h, max_depth_limit_mm=max_z)
            analyzer.depth_bias_mm = d_bias
            analyzer.depth_factor = d_factor
            analyzer.use_background_anchoring = data.get('use_bg_anchor', True)
            analyzer.use_fixed_depth = data.get('use_fixed_depth', False) # Nuevo
            
            mode_str = "FIXED" if analyzer.use_fixed_depth else ("AUTO-FONDO" if analyzer.use_background_anchoring else "RELATIVO MANUAL")
            print(f"Calibration Mode: {mode_str} | Distance: {dist_mm}mm")
            
            # 2. Update Global Mapper Calibration (For this run)
            chalk_mapper.config['control_params']['depth_calibration_factor'] = d_factor
            chalk_mapper.config['control_params']['depth_bias_mm'] = d_bias
            
        except Exception as e:
            print(f"Error parseando parametros: {e}")
        # ---------------------------------------
        msg = ""
        off_switches = []
        # ---------------------------------------

        # Lógica de Mapeo (Si estamos en modo tizas y no solo viendo profundidad)
        off_switches = []
        if mode == 'tizas' and not view_depth:
            # Procesamos la escena para obtener coordenadas y decisiones
            # Simulamos el flujo de chalk_mapping.py pero con el frame actual
            h, w = frame.shape[:2]
            reflections_data = [] # Initialize here
            
            # El analizador ya procesó (o procesará) el frame. 
            # RoboflowAnalyzer inside chalk_mapper.analyzer will do it.
            
            # Re-producir la lógica de chalk_mapping sin re-analizar (optimizando)
            res_img = analyzer.analyze(frame, task_type=task_type, view_depth=view_depth)
            
            # Construir datos de tizas para el mapeo
            chalks_data = []
            if hasattr(analyzer, 'detections') and analyzer.detections:
                for i, det in enumerate(analyzer.detections):
                    cnt = det.get('contour')
                    M = cv2.moments(cnt)
                    cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                    cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                    z_depth = float(det.get('z_depth', 0.0))
                    chalks_data.append({
                        'id': i+1, 
                        'x_map': float(cx/w), 
                        'z_mm': z_depth, # Requerido por la lógica de balanceo
                        'y_map': float(min(z_depth/2000.0, 1.0))
                    })
            
            # Construir datos de reflejos (distancias entre tizas)
            reflections_data = []
            if hasattr(analyzer, 'distances'):
                for idx1, idx2, dist_px, p1, p2 in analyzer.distances:
                    dist_mm = float(analyzer.pixels_to_mm(dist_px, h))
                    reflections_data.append({
                        'pair': (int(idx1), int(idx2)),
                        'dist_mm': dist_mm
                    })

            # Determinar resistencias a apagar usando la lógica de balanceo y arribo
            off_switches, status_msg, global_chalks = chalk_mapper.determine_switches_to_off(chalks_data, reflections_data, camera_id=camera_id)
            msg = status_msg
        else:
            res_img = analyzer.analyze(frame, task_type=task_type, view_depth=view_depth)

        # Get result message override for resistances mode
        if mode == 'resistencias':
             states = [det.get('class', 'Unknown') for det in getattr(analyzer, 'detections', [])]
             on_count = sum(1 for s in states if "ON" in s.upper())
             off_count = sum(1 for s in states if "OFF" in s.upper())
             msg = f"Detectado: {len(states)} Resistencias. (ON: {on_count}, OFF: {off_count})"
        # If msg is not already set (e.g. view_depth mode or other errors), set a default
        elif not msg:
             msg = "No se detectaron tizas."
             if getattr(analyzer, 'distances', None):
                 dist_px = analyzer.distances[0][2]
                 dist_mm_res = analyzer.pixels_to_mm(dist_px, frame.shape[0])
                 msg = f"Tiza detectada a {dist_mm_res:.1f} mm."

        # Encode result back to Base64
        _, buffer = cv2.imencode('.jpg', res_img)
        result_b64 = base64.b64encode(buffer).decode('utf-8')
        
        # Also get Depth Map if available
        depth_b64 = None
        if analyzer.midas is not None:
             depth_img = analyzer.get_depth_map_image(target_shape=frame.shape)
             if depth_img is not None:
                  _, d_buffer = cv2.imencode('.jpg', depth_img)
                  depth_b64 = base64.b64encode(d_buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': f"data:image/jpeg;base64,{result_b64}",
            'depth_image': f"data:image/jpeg;base64,{depth_b64}" if depth_b64 else None,
            'message': msg,
            'off_switches': off_switches,
            'detections': [d['class'] for d in getattr(analyzer, 'detections', [])],
            'reflections': reflections_data if 'reflections_data' in locals() else [],
            'global_chalks': global_chalks if 'global_chalks' in locals() else [],
            'oven_config': chalk_mapper.config['resistors'],
            'camera_config': chalk_mapper.config['cameras'],
            'full_config': chalk_mapper.config,
            'active_camera': camera_id
        })

    except Exception as e:
        print(f"Error processing: {e}")
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # Host 0.0.0.0 is crucial for mobile access from same LAN
    # Port 5500 to differentiate from main web app
    # ssl_context='adhoc' enables HTTPS (required for camera access on mobile)
    print("Starting Mobile API at https://0.0.0.0:5500")
    print("IMPORTANTE: Acepta la advertencia de seguridad en el navegador de tu celular (Certificado Autofirmado).")
    app.run(host='0.0.0.0', port=5500, debug=True, ssl_context='adhoc')
