import base64
import cv2
import numpy as np
import os
from flask import Flask, render_template, request, jsonify
from src.functions.analyzer import ContourAnalyzer, RTDETRAnalyzer, RoboflowAnalyzer

app = Flask(__name__)

# --- CONFIG ---
ROBOFLOW_API_KEY = "DTjjEXbFlgaVAQiTA8Ys"
ROBOFLOW_MODEL_ID = "horno2/2"
USE_ROBOFLOW = True # Set to True to prioritize Roboflow if key is valid
# --------------

# Initialize Analyzer
analyzer = None

if USE_ROBOFLOW and ROBOFLOW_API_KEY:
    try:
        print(f"Using Roboflow Analyzer ({ROBOFLOW_MODEL_ID})")
        analyzer = RoboflowAnalyzer(api_key=ROBOFLOW_API_KEY, model_id=ROBOFLOW_MODEL_ID)
    except Exception as e:
        print(f"Failed to init Roboflow: {e}")

if analyzer is None:
    MODEL_PATH = "rtdetr.pt"
    if os.path.exists(MODEL_PATH):
        print("Using RT-DETR Analyzer")
        analyzer = RTDETRAnalyzer(MODEL_PATH)
    else:
        print("Using Traditional Contour Analyzer")
        analyzer = ContourAnalyzer()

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
        
        # Check for empty data URI
        if image_data == "data:,":
            return jsonify({'success': False, 'error': 'Empty image data (Camera not ready?)'})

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

        # Process
        # analyze returns image (Contour) or image (RTDETR)
        # analyze signature in Refactored analyzer code: analyze(image, return_intermediates=False)
        result_image = analyzer.analyze(frame)
        
        # Get distance info
        msg = "No se detectaron pares válidos."
        if analyzer.distances:
            # Format top distance
            dist_val = analyzer.distances[0][2]
            msg = f"Distancia detectada: {dist_val:.2f} px"
        
        # Encode result back to Base64
        _, buffer = cv2.imencode('.jpg', result_image)
        result_b64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': f"data:image/jpeg;base64,{result_b64}",
            'message': msg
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
