import argparse
from data_loader.config import Config
from functions.analyzer import ContourAnalyzer
from functions.core import run_video_mode, run_images_mode

def main():
    # 1. Configuración de Argumentos de Consola
    parser = argparse.ArgumentParser(description="Sistema de Medición de Distancias YOLO")
    parser.add_argument('--mode', type=str, required=True, choices=['video', 'images'],
                        help="Modo de ejecución: 'video' para cámaras, 'images' para carpeta local")
    
    args = parser.parse_args()

    # 2. Inicializar Analizador (común para ambos modos)
    try:
        analyzer = ContourAnalyzer()
    except Exception as e:
        print(f"Error crítico cargando el analizador: {e}")
        return

    # 3. Selección de Modo
    if args.mode == 'video':
        print(f"--- MODO VIDEO (Fuente: {Config.CAMERA_URL}) ---")
        run_video_mode(analyzer, Config.CAMERA_URL)
        
    elif args.mode == 'images':
        print(f"--- MODO IMAGENES (Carpeta: {Config.IMAGES_DIR}) ---")
        run_images_mode(analyzer, Config.IMAGES_DIR)

if __name__ == "__main__":
    main()