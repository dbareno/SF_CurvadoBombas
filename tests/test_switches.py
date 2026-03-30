"""
Script de Validación de Switches (Batch):
Procesa un lote de imágenes estáticas para validar la lógica de detección de interruptores.

Funcionalidad:
1. Carga todas las imágenes de 'data_loader/img'.
2. Detecta el estado de todos los switches en cada imagen.
3. Genera un reporte CSV ('switch_data.csv') con el estado de cada interruptor por imagen.
4. Guarda las imágenes procesadas visualmente en 'results_switches'.
Se usa para generar datasets de prueba y verificar la precisión del algoritmo masivamente.
"""
import os
import sys
import cv2
import glob

# Add current directory to path to allow imports
sys.path.append(os.getcwd())

try:
    from src.functions.switch_detector import SwitchStateAnalyzer
except ImportError:
    # Fallback if running relative to src is tricky without __init__
    sys.path.append(os.path.join(os.getcwd(), 'src', 'functions'))
    from switch_detector import SwitchStateAnalyzer

def main():
    img_dir = os.path.join('data_loader', 'img')
    output_dir = 'results_switches'
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Get all images
    extensions = ['*.jpg', '*.png', '*.jpeg']
    img_paths = []
    for ext in extensions:
        img_paths.extend(glob.glob(os.path.join(img_dir, ext)))
    
    print(f"Found {len(img_paths)} images in {img_dir}")
    
    analyzer = SwitchStateAnalyzer()
    
    import pandas as pd
    
    all_data = []

    for img_path in img_paths:
        print(f"\nProcessing {os.path.basename(img_path)}...")
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"FAILED to read {img_path}")
            continue
            
        try:
            switches = analyzer.detect_switches(img)
            print(f"  -> Detected {len(switches)} switches")
            
            # Timestamp simple para simulación
            timestamp = "2024-12-18 12:00:00"
            
            row_data = {"Image": os.path.basename(img_path), "Timestamp": timestamp}
            
            for s in switches:
                # Usar el nombre asignado como columna
                # Limpiar nombre para que sea valido como col
                col_name = s['name']
                row_data[col_name] = s['value']
                
                print(f"    {s['name']}: {s['state']} ({s['value']})")
                
            all_data.append(row_data)
            
            # Save visual result
            result_img = analyzer.draw_results(img, switches)
            out_name = os.path.basename(img_path)
            cv2.imwrite(os.path.join(output_dir, f"res_{out_name}"), result_img)
            
        except Exception as e:
            print(f"  -> ERROR: {e}")

    # Crear DataFrame
    df = pd.DataFrame(all_data)
    
    # Reordenar columnas si es posible para mantener lógica
    # Primero Image, Timestamp, luego los switches en orden definido si existen
    cols = ["Image", "Timestamp"] 
    switch_names = [
            "Techo Derecho A", "Techo Derecho B", "Techo Derecho C",
            "Techo Centro",
            "Techo Izquierdo C", "Techo Izquierdo B", "Techo Izquierdo A",
            "Fondo Derecho", "Fondo Centro", "Fondo Izquierdo",
            "Frente Derecho", "Frente Centro", "Frente Izquierdo",
            "Puerta Derecha", "Puerta Izquierda",
            "Parrilla Derecha", "Parrilla Izquierda"
    ]
    
    # Agregar las columnas que realmente existen en el df
    ordered_cols = cols + [c for c in switch_names if c in df.columns]
    # Agregar cualquier otra columna extra que haya salido (por si detectó más)
    remaining = [c for c in df.columns if c not in ordered_cols]
    ordered_cols += remaining
    
    df = df[ordered_cols]
    
    csv_path = os.path.join(output_dir, "switch_data.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"\nData saved to {csv_path}")
    print(df)

if __name__ == "__main__":
    main()
