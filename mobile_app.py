import base64
import cv2
import numpy as np
import os
from flask import Flask, render_template, request, jsonify
from src.functions.analyzer import ContourAnalyzer, RTDETRAnalyzer, RoboflowAnalyzer

app = Flask(__name__)

# --- CONFIG ---
ROBOFLOW_API_KEY = "DTjjEXbFlgaVAQiTA8Ys" # API Key Provided
MODEL_ID_TIZAS = "horno2/2"          # REPLACE WITH ACTUAL MODEL ID FOR TIZAS
MODEL_ID_RESISTENCIAS = "muletillas-horno-2/1"        # REPLACE WITH ACTUAL MODEL ID FOR RESISTENCIAS
# --------------

# Initialize Analyzers
analyzers = {}
init_errors = {}

print(f"Initializing Roboflow Analyzers with API Key: {ROBOFLOW_API_KEY}...")

# 1. Tizas (Roboflow)
try:
    print(f"Loading Tizas Model: {MODEL_ID_TIZAS}")
    analyzers['tizas'] = RoboflowAnalyzer(api_key=ROBOFLOW_API_KEY, model_id=MODEL_ID_TIZAS)
    
    # --- CONFIGURATION FOR DEPTH CALCULATION ---
    # Method 1: Reference Object Width (ROBUST to depth)
    # Set this to the actual physical width of a Tiza in mm.
    # analyzers['tizas'].set_reference_width(width_mm=19.0) 
    
    # Method 2: Fixed Camera Distance (Backup)
    # analyzers['tizas'].set_camera_params(distance_mm=300, focal_length_mm=4.0, sensor_height_mm=3.6) 

    # Activate MiDaS for variable depth
    analyzers['tizas'].initialize_midas() 
    
except Exception as e:
    err_msg = f"Error initializing Tizas model: {e}"
    print(err_msg)
    analyzers['tizas'] = None
    init_errors['tizas'] = str(e)

# 2. Resistencias (Roboflow)
try:
    print(f"Loading Resistencias Model: {MODEL_ID_RESISTENCIAS}")
    analyzers['resistencias'] = RoboflowAnalyzer(api_key=ROBOFLOW_API_KEY, model_id=MODEL_ID_RESISTENCIAS)
except Exception as e:
    err_msg = f"Error initializing Resistencias model: {e}"
    print(err_msg)
    analyzers['resistencias'] = None
    init_errors['resistencias'] = str(e)



@app.route('/')
def index():
    return render_template('mobile.html')

@app.route('/analyze', methods=['POST'])
def analyze():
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

        # --- UPDATE CAMERA DEPTH Params ---
        dist_cm_str = data.get('distance_cm', '30') # Default 30cm
        focal_len_str = data.get('focal_len', '4.0')
        sensor_h_str = data.get('sensor_h', '3.6')
        ref_width_str = data.get('ref_width', '19.0') # Default 19mm for Tiza
        
        try:
            dist_mm = float(dist_cm_str) * 10.0
            f_len = float(focal_len_str)
            s_h = float(sensor_h_str)
            ref_w = float(ref_width_str)
            
            # Use dynamic focal/sensor params
            analyzer.set_camera_params(distance_mm=dist_mm, focal_length_mm=f_len, sensor_height_mm=s_h)
            analyzer.set_reference_width(ref_w)
        except Exception as e:
            print(f"Error setting camera params: {e}")
            pass # Use previous defaults if invalid
        # ---------------------------------------

        # Process
        # Determine task type
        task_type = 'general'
        if mode == 'resistencias':
             task_type = 'resistencias'
        
        view_depth = data.get('view_depth', False)
             
        result_image = analyzer.analyze(frame, task_type=task_type, view_depth=view_depth)

        # Get result message
        msg = ""
        
        if mode == 'resistencias':
             # Extract states variables
             states = []
             if hasattr(analyzer, 'detections'):
                 for det in analyzer.detections:
                     states.append(det.get('class', 'Unknown'))
             
             if states:
                 # Count or list
                 # Just listing first few or summarizing
                 on_count = sum(1 for s in states if "ON" in s.upper())
                 off_count = sum(1 for s in states if "OFF" in s.upper())
                 msg = f"Detectado: {len(states)} Resistencias. (ON: {on_count}, OFF: {off_count})"
                 # Detail: "R1: ON, R2: OFF..." - This depends on if we can ID them uniquely by position.
                 # For now, summary is safer.
             else:
                 msg = "No se detectaron resistencias."
                 
        else:
            # Tizas (Standard)
            msg = "No se detectaron pares válidos."
             
            if analyzer.distances:
                # Format top distance
                # analyzer.distances format: [(idx1, idx2, dist_px, p1, p2), ...]
                top_result = analyzer.distances[0]
                dist_px = top_result[2]
                
                img_h = frame.shape[0]
                
                # Check directly with new params
                dist_mm_res = analyzer.pixels_to_mm(dist_px, img_h)
                
                if dist_mm_res > 0:
                    msg = f"Distancia detectada: {dist_px:.1f} px ({dist_mm_res:.1f} mm)"
                else:
                    msg = f"Distancia detectada: {dist_px:.1f} px"
        
        # Encode result back to Base64
        _, buffer = cv2.imencode('.jpg', result_image)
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
            'detections': [d['class'] for d in getattr(analyzer, 'detections', [])] # Return raw classes just in case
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
