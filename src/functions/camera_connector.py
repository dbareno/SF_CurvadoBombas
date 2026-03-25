"""
SECUECNIA DE CODIGO PARA LA RASPBERRY PI:
Para utilizar este conector, debes ejecutar un script en la Raspberry Pi que emita el video.
Crea un archivo (ej: `stream_server.py`) en la Raspberry con el siguiente contenido:

```python
import cv2
from flask import Flask, Response

app = Flask(__name__)
#Inicializar la cámara (0 es usualmente la cámara USB o CSI predeterminada)
camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def video_feed():
    #Esta ruta responde a la raíz, funcionando para '?action=stream' también
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    #Escuchar en todas las interfaces en el puerto 5300
    app.run(host='0.0.0.0', port=5300, threaded=True)
```

Requisitos en Raspberry Pi:
pip install flask opencv-python-headless
"""

import cv2
import time
import base64
import numpy as np
import os
import requests
from typing import Tuple, Optional, Union

class HybridCameraManager:
    """
    Gestiona la ingesta híbrida de imágenes:
    1. Modo Reactivo: Procesa Base64 enviado por el cliente.
    2. Modo Pasivo/Monitoreo: Captura periódicamente de un stream RTSP/HTTP.
    """
    def __init__(self, rtsp_url: Optional[str] = None, sampling_interval: int = 60):
        self.rtsp_url = rtsp_url
        self.sampling_interval = sampling_interval
        self.last_sampling_time = 0
        self.cap = None

    def decode_base64(self, base64_string: str) -> Tuple[bool, Optional[np.ndarray]]:
        """Decodifica una imagen en Base64 a un array de NumPy (OpenCV)."""
        try:
            if "," in base64_string:
                base64_string = base64_string.split(",")[1]
            decoded = base64.b64decode(base64_string)
            nparr = np.frombuffer(decoded, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            return (True, frame) if frame is not None else (False, None)
        except Exception as e:
            print(f"Error decodificando Base64: {e}")
            return False, None

    def get_passive_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Captura un frame del stream (RTSP/HTTP/USB) de forma robusta."""
        if self.rtsp_url is None:
            return False, None
            
        current_time = time.time()
        if current_time - self.last_sampling_time < self.sampling_interval:
            return False, None

        # --- CASO A: URL de Imagen Estática (Snapshot) ---
        url_str = str(self.rtsp_url).lower()
        if url_str.startswith("http") and any(url_str.endswith(ext) for ext in [".jpg", ".jpeg", ".png"]):
            try:
                resp = requests.get(self.rtsp_url, timeout=3)
                if resp.status_code == 200:
                    nparr = np.frombuffer(resp.content, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        self.last_sampling_time = current_time
                        return True, frame
            except Exception as e:
                print(f"Error cargando snapshot HTTP: {e}")
                return False, None

        # --- CASO B: Stream de Video (RTSP/MJPEG/USB) ---
        # Forzar TCP para RTSP (más estable que UDP en redes inestables)
        if "rtsp" in url_str:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

        if self.cap is None or not self.cap.isOpened():
            print(f"Intentando abrir stream: {self.rtsp_url}")
            
            # --- MEJORA PARA WINDOWS Y WEBCAMS ---
            if isinstance(self.rtsp_url, int):
                # Usar CAP_DSHOW en Windows evita errores de backend como 'obsensor'
                self.cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(self.rtsp_url)
                
            # Configurar timeouts
            self.cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000) 
            
        if self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.last_sampling_time = current_time
                return True, frame
            else:
                # Si falló la lectura, cerramos para reintentar en el próximo intervalo
                self.cap.release()
                self.cap = None
        
        return False, None

    def release(self):
        if self.cap:
            self.cap.release()
            self.cap = None

# Mantenemos compatibilidad con el código anterior si es necesario
class RPICamera:
    def __init__(self, ip_address: str, port: str = "5310", protocol: str = "http"):
        self.url = f"{protocol}://{ip_address}:{port}"
        self.cap = cv2.VideoCapture(self.url)
    
    def get_frame(self):
        return self.cap.read() if self.cap else (False, None)
    
    def release(self):
        if self.cap: self.cap.release()
