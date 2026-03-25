"""
Punto de Entrada CLI (Línea de Comandos):
Script para ejecutar la aplicación desde la terminal, ideal para pruebas rápidas o despliegues sin interfaz web.

Uso: python main.py --mode [video|images] --method [roboflow|contour]

Lógica:
- Parsea los argumentos de la consola.
- Inicializa el analizador solicitado (Roboflow, RT-DETR, o Tradicional).
- Llama a las funciones de ejecución del 'core' (run_video_mode o run_images_mode) según lo solicitado.
"""
import argparse
import os
from data_loader.config import Config
from src.functions.analyzer import ContourAnalyzer, RTDETRAnalyzer, RoboflowAnalyzer
from src.functions.core import run_video_mode, run_images_mode

def main():
    #1. Configuración de Argumentos de Consola
    parser = argparse.ArgumentParser(description="Sistema de Medición de Distancias YOLO")
    parser.add_argument('--mode', type=str, required=True, choices=['video', 'images'],
                        help="Modo de ejecución: 'video' para cámaras, 'images' para carpeta local")
    parser.add_argument('--method', type=str, default='contour', choices=['contour', 'rtdetr', 'roboflow'],
                        help="Método de análisis: 'contour' (tradicional), 'rtdetr', o 'roboflow'")
    parser.add_argument('--model_path', type=str, default='rtdetr.pt',
                        help="Ruta al archivo del modelo .pt (solo si usa rtdetr)")
    parser.add_argument('--api_key', type=str, default=None,
                        help="Roboflow API Key (solo si usa roboflow). O usar env var ROBOFLOW_API_KEY")
    
    args = parser.parse_args()

    #2. Inicializar Analizador
    try:
        if args.method == 'roboflow':
            api_key = args.api_key or os.environ.get("ROBOFLOW_API_KEY")
            if not api_key:
                print("Error: Se requiere API Key para Roboflow. Use --api_key o setee ROBOFLOW_API_KEY.")
                return
            analyzer = RoboflowAnalyzer(api_key=api_key, model_id="horno2/2")
            print(f"Usando Roboflow Analyzer")
            
        elif args.method == 'rtdetr':
            if not os.path.exists(args.model_path):
                print(f"Error: El modelo no existe en {args.model_path}")
                return
            analyzer = RTDETRAnalyzer(args.model_path)
            print(f"Usando RT-DETR Analyzer con modelo: {args.model_path}")
        else:
            analyzer = ContourAnalyzer()
            print("Usando Contour Analyzer (Tradicional)")
            
    except Exception as e:
        print(f"Error crítico cargando el analizador: {e}")
        return

    #3. Selección de Modo
    if args.mode == 'video':
        print(f"--- MODO VIDEO (Fuente: {Config.CAMERA_URL}) ---")
        run_video_mode(analyzer, Config.CAMERA_URL)
        
    elif args.mode == 'images':
        print(f"--- MODO IMÁGENES (Carpeta: {Config.IMAGES_DIR}) ---")
        run_images_mode(analyzer, Config.IMAGES_DIR)

if __name__ == "__main__":
    main()