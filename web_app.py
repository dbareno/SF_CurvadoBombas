import os
import cv2
import time
import numpy as np
from flask import Flask, render_template, request, send_from_directory, jsonify
from werkzeug.utils import secure_filename
from src.functions.analyzer import ContourAnalyzer
from data_loader.config import Config

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['PROCESSED_FOLDER'] = 'processed'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max size

# Ensure directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

# Initialize Analyzer (Traditional CV)
try:
    print("Initializing Contour Analyzer...")
    analyzer = ContourAnalyzer()
except Exception as e:
    print(f"Error initializing analyzer: {e}")
    analyzer = None

@app.route('/')
def index():
    return render_template('index.html')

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
        
        # Process video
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
    
    # Define codec and create VideoWriter
    # mp4v is widely supported for .mp4 containers
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Starting processing of {total_frames} frames...")
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Analyze frame
        combined_mask = analyzer.create_combined_mask(frame)
        processed_mask = analyzer.process_mask(combined_mask)
        analyzer.find_contours(processed_mask)
        
        # Draw results
        if len(analyzer.contours) >= 2:
            analyzer.calculate_distances()
            img_drawn = analyzer.draw_results(processed_mask)
            
            # Helper to visualize: We want to overlay the results on the original frame
            # The analyzer.draw_results draws on the mask if gray or image if color.
            # Let's customize it slightly here or just use what we have.
            # analyzer.draw_results actually creates a new image usually based on input.
            # Let's look at analyzer.draw_results implementation again.
            # It copies the input image. If we pass the original frame, it handles it?
            # analyzer.draw_results(processed_mask) draws on the mask (converted to BGR).
            # We want to draw on the ORIGINAL FRAME.
            
            # Let's manually draw on the frame to be safe and clear, reusing logic if possible
            # But analyzer stores state (contours, distances).
            # So we can just call draw_results passing the FRAME.
            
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
