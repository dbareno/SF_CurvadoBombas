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

"""
Módulo de Conexión de Cámara:
Gestiona la conexión de red con cámaras IP, especialmente Raspberry Pi.
Abstrae la complejidad de conectarse a un stream MJPEG (HTTP) o RTSP.

Lógica:
-RPICamera: Clase que construye la URL correcta (http://ip:puerto) y usa OpenCV para abrir el flujo de datos.
-get_frame: Recupera la imagen más reciente del buffer para asegurar baja latencia.
-Manejo de errores: Detecta si la cámara se desconecta o no responde.
"""
import cv2
import time

class RPICamera:
    def __init__(self, ip_address: str, port: str = "8080", protocol: str = "http"):
        """
        Inicializa la conexión con la cámara de la Raspberry Pi.
        
        Args:
            ip_address (str): Dirección IP de la Raspberry Pi (ej. 172.16.50.102).
            port (str): Puerto donde se emite el stream (default 8080 para mjpg-streamer).
            protocol (str): Protocolo de conexión 'http' o 'rtsp'.
        """
        self.ip = ip_address
        self.port = port
        self.protocol = protocol
        self.cap = None
        self.url = self._build_url()

    def _build_url(self):
        #Construir la URL completa basada en los parámetros
        if self.protocol == "rtsp":
            #Ejemplo: rtsp://172.16.50.102:8554/stream
            return f"rtsp://{self.ip}:{self.port}"
        elif self.protocol == "http":
            #Ejemplo: http://172.16.50.102:8080/?action=stream
            return f"http://{self.ip}:{self.port}"
        else:
            return f"{self.protocol}://{self.ip}:{self.port}"

    def connect(self):
        """Intenta abrir la conexión con el stream de video."""
        print(f"Intentando conectar a la cámara en: {self.url}")
        self.cap = cv2.VideoCapture(self.url)
        
        if not self.cap.isOpened():
            print("Error: No se pudo abrir el stream de video. Verifica la IP y que el servidor de streaming esté activo.")
            return False
        
        print("Conexión exitosa con la cámara Raspberry Pi.")
        return True

    def get_frame(self):
        """Lee el siguiente frame del stream."""
        if self.cap is None or not self.cap.isOpened():
            return False, None
        
        return self.cap.read()

    def release(self):
        """Libera los recursos."""
        if self.cap:
            self.cap.release()

#Función helper para uso rápido
def get_rpi_stream_connection(ip):
    #Configuración por defecto común para mjpg-streamer
    #Si la Pi usa otro sistema (como libcamera-vid con RTSP), cambiar aquí.
    #Ejemplo RTSP: cam = RPICamera(ip, port="8554", protocol="rtsp")
    
    cam = RPICamera(ip, port="5310", protocol="http")
    if cam.connect():
        return cam
    else:
        return None
