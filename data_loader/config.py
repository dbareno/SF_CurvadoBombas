"""
Gestor de Configuración (Variables de Entorno):
Centraliza la lectura de variables de configuración sensibles o cambiantes.
Usa la librería python-dotenv para leer un archivo .env local, evitando hardcodear credenciales en el código.

Variables Típicas:
- MODEL_PATH: Ruta a modelos locales.
- CAMERA_URL: URL RTSP de la cámara IP o índice (0) de webcam USB.
- ROBOFLOW_API_KEY: Credencial para servicios en la nube.
"""
import os
from dotenv import load_dotenv

#Cargar variables del archivo .env
load_dotenv()

class Config:
    MODEL_PATH = os.getenv("MODEL_PATH", "best.pt")
    CAMERA_URL = os.getenv("CAMERA_URL", "0") #Por defecto usa webcam 0 si no hay RTSP
    IMAGES_DIR = os.getenv("IMAGES_DIR", "./imagenes_prueba")
    
    #Intento de convertir la URL a entero si es un número (para webcams USB)
    try:
        CAMERA_URL = int(CAMERA_URL)
    except ValueError:
        pass #Es una cadena RTSP