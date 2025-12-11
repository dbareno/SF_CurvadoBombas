import os
from dotenv import load_dotenv

# Cargar variables del archivo .env
load_dotenv()

class Config:
    MODEL_PATH = os.getenv("MODEL_PATH", "best.pt")
    CAMERA_URL = os.getenv("CAMERA_URL", "0") # Por defecto usa webcam 0 si no hay RTSP
    IMAGES_DIR = os.getenv("IMAGES_DIR", "./imagenes_prueba")
    
    # Intenta convertir la URL a entero si es un número (para webcams USB)
    try:
        CAMERA_URL = int(CAMERA_URL)
    except ValueError:
        pass # Es una cadena RTSP