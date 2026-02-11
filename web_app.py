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
import numpy as np
from flask import Flask, render_template, request, send_from_directory, jsonify, Response
from werkzeug.utils import secure_filename
from src.functions.analyzer import ContourAnalyzer
from src.functions.camera_connector import get_rpi_stream_connection
from data_loader.config import Config

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['PROCESSED_FOLDER'] = 'processed'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  #Tamaño máximo de 100MB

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

@app.route('/live_feed')
def live_feed():
    """Ruta de streaming de video para la cámara RPi."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_frames():
    """Función generadora para transmitir frames de video procesados."""
    #Conexión a la cámara con IP específica
    camera = get_rpi_stream_connection("172.16.51.73")
    if not camera:
        print("Could not connect to RPi Camera")
        return

    while True:
        ret, frame = camera.get_frame()
        if not ret:
            print("Lost connection to camera frame")
            break
            
        #Procesamiento de frame
        if analyzer:
            try:
                #Replicación de pasos de procesamiento para retroalimentación visual
                combined_mask = analyzer.create_combined_mask(frame)
                processed_mask = analyzer.process_mask(combined_mask)
                analyzer.find_contours(processed_mask)
                analyzer.calculate_distances()
                final_frame = analyzer.draw_results(frame)
            except Exception as e:
                print(f"Error processing frame: {e}")
                final_frame = frame
        else:
            final_frame = frame

        #Codificación de frame
        ret, buffer = cv2.imencode('.jpg', final_frame)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    camera.release()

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
    app.run(host='0.0.0.0', debug=True, port=5100)
