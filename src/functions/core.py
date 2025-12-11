import cv2
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from .analyzer import ContourAnalyzer

def visualize_frame(axes, image_rgb, mask, roi):
    """Función auxiliar para actualizar los gráficos"""
    images = [image_rgb, mask, roi]
    titles = ["Fuente", "Mascara", "ROI + Distancias"]
    
    for ax, title, img in zip(axes, titles, images):
        ax.clear()
        if len(img.shape) == 2: # Si es escala de grises
            ax.imshow(img, cmap='gray')
        else:
            ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

def run_video_mode(analyzer: ContourAnalyzer, source):
    """Ejecuta el análisis sobre un stream de video (RTSP o USB)"""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir la fuente de video: {source}")
        return

    plt.ion()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    print("Iniciando video... Presiona Ctrl+C en la consola para detener.")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Reconectando...")
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(source)
                continue

            # Procesamiento
            # Frame viene en BGR
            combined_mask = analyzer.create_combined_mask(frame)
            processed_mask = analyzer.process_mask(combined_mask)
            analyzer.find_contours(processed_mask)
            
            roi_vis = np.zeros((100,100,3), dtype='uint8')
            
            if len(analyzer.contours) >= 2:
                analyzer.calculate_distances()
                # Dibujar sobre la mascara para mejor contraste
                img_drawn = analyzer.draw_results(processed_mask)
                roi_vis = analyzer.get_roi(img_drawn)
                # Imprimir distancia en consola
                if analyzer.distances:
                    print(f"Distancia: {analyzer.distances[0][2]:.2f} px")

            # Visualización
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            roi_rgb = cv2.cvtColor(roi_vis, cv2.COLOR_BGR2RGB) if len(roi_vis.shape) == 3 else roi_vis
            
            visualize_frame(axes, frame_rgb, combined_mask, roi_rgb)
            
            plt.draw()
            plt.pause(0.001)

    except KeyboardInterrupt:
        print("Detenido por usuario.")
    finally:
        cap.release()
        plt.close()

def run_images_mode(analyzer: ContourAnalyzer, folder_path):
    """Ejecuta el análisis sobre una carpeta de imágenes"""
    if not os.path.exists(folder_path):
        print(f"Error: La carpeta {folder_path} no existe.")
        return

    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Se encontraron {len(images)} imágenes en {folder_path}")

    # Modo no interactivo (bloqueante) para ver imagen por imagen
    for img_name in images:
        full_path = os.path.join(folder_path, img_name)
        print(f"Procesando: {img_name}")
        
        frame = cv2.imread(full_path)
        if frame is None: continue

        # Procesamiento
        combined_mask = analyzer.create_combined_mask(frame)
        processed_mask = analyzer.process_mask(combined_mask)
        analyzer.find_contours(processed_mask)
        
        roi_vis = np.zeros((100,100,3), dtype='uint8')
        
        if len(analyzer.contours) >= 2:
            analyzer.calculate_distances()
            img_drawn = analyzer.draw_results(processed_mask)
            roi_vis = analyzer.get_roi(img_drawn)
            for i, j, dist, _, _ in analyzer.distances:
                print(f"  -> Distancia entre {i} y {j}: {dist:.2f} px")
        else:
            print("  -> Menos de 2 contornos detectados.")

        # Mostrar
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        roi_rgb = cv2.cvtColor(roi_vis, cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        visualize_frame(axes, frame_rgb, combined_mask, roi_rgb)
        
        fig.suptitle(f"Archivo: {img_name} (Cierra la ventana para continuar)", fontsize=16)
        plt.show() # Bloquea hasta que el usuario cierra la ventana