import cv2
import time

class RPICamera:
    def __init__(self, ip_address: str, port: str = "8080", protocol: str = "http", resource: str = "?action=stream"):
        """
        Inicializa la conexión con la cámara de la Raspberry Pi.
        
        Args:
            ip_address (str): Dirección IP de la Raspberry Pi (ej. 172.16.50.102).
            port (str): Puerto donde se emite el stream (default 8080 para mjpg-streamer).
            protocol (str): Protocolo de conexión 'http' o 'rtsp'.
            resource (str): Ruta del recurso (ej. '?action=stream' o '/h264_ulaw.sdp').
        """
        self.ip = ip_address
        self.port = port
        self.protocol = protocol
        self.resource = resource
        self.cap = None
        self.url = self._build_url()

    def _build_url(self):
        # Construir la URL completa basada en los parámetros
        if self.protocol == "rtsp":
            # Ejemplo: rtsp://172.16.50.102:8554/stream
            return f"rtsp://{self.ip}:{self.port}/{self.resource.lstrip('/')}"
        elif self.protocol == "http":
            # Ejemplo: http://172.16.50.102:8080/?action=stream
            return f"http://{self.ip}:{self.port}/{self.resource.lstrip('/')}"
        else:
            return f"{self.protocol}://{self.ip}:{self.port}/{self.resource}"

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

# Función helper para uso rápido
def get_rpi_stream_connection(ip="172.16.50.181"): #169.254.164.244
    # Configuración por defecto común para mjpg-streamer
    # Si la Pi usa otro sistema (como libcamera-vid con RTSP), cambiar aquí.
    # Ejemplo RTSP: cam = RPICamera(ip, port="8554", protocol="rtsp", resource="stream")
    
    cam = RPICamera(ip, port="5000", protocol="http", resource="?action=stream")
    if cam.connect():
        return cam
    else:
        return None
