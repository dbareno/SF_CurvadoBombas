"""
Script de Depuración de Imágenes:
Este script se utiliza para probar y visualizar paso a paso el proceso de detección en imágenes locales.

Funcionalidad:
1. Carga imágenes desde 'data_loader/img'.
2. Aplica el ContourAnalyzer (método tradicional).
3. Guarda cada etapa del proceso en 'debug_output':
   - Máscara original (detección de color).
   - Máscara procesada (limpieza de ruido morfológica).
   - Resultado final con contornos y distancias dibujadas.
Útil para ajustar umbrales de color y filtrar falsos positivos.
"""
import cv2
import os
import numpy as np
from src.functions.analyzer import ContourAnalyzer

def main():
    img_dir = 'data_loader/img'
    output_dir = 'debug_output'
    os.makedirs(output_dir, exist_ok=True)
    
    analyzer = ContourAnalyzer()
    
    # Tuning parameters based on user description
    # "White rectangular shapes from the middle left part"
    # Basic thresholding might pick up other things.
    # Let's run it with defaults first.
    
    images = [f for f in os.listdir(img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    for img_name in images:
        path = os.path.join(img_dir, img_name)
        image = cv2.imread(path)
        if image is None:
            print(f"Failed to read {path}")
            continue
            
        print(f"Processing {img_name}...")
        
        # 1. Mask
        mask = analyzer.create_combined_mask(image)
        cv2.imwrite(os.path.join(output_dir, f"mask_{img_name}"), mask)
        
        # 2. Process Mask
        processed_mask = analyzer.process_mask(mask)
        cv2.imwrite(os.path.join(output_dir, f"processed_mask_{img_name}"), processed_mask)
        
        # 3. Find Contours
        analyzer.find_contours(processed_mask)
        print(f"  Found {len(analyzer.contours)} contours.")
        
        # 4. Calculate Distances
        analyzer.calculate_distances()
        
        # 5. Draw
        result = analyzer.draw_results(image)
        cv2.imwrite(os.path.join(output_dir, f"result_{img_name}"), result)
        
        # Print detected distances
        for i, j, dist, _, _ in analyzer.distances:
            print(f"  Dist {i}-{j}: {dist:.2f}")

if __name__ == "__main__":
    main()
