"""
Núcleo de Ejecución (Core):
Este archivo orquesta el bucle principal de la aplicación cuando se ejecuta localmente (no web).
Conecta las piezas: Cámara -> Analizador -> Pantalla.

Funciones:
- run_video_mode: Bucle infinito para video en tiempo real. Captura frame, manda analizar, muestra resultado, gestiona tecla 'q' para salir.
- run_images_mode: Procesa una lista de imágenes estáticas una por una, útil para validación o depuración paso a paso.
- visualize_frame: Utilidad para mostrar múltiples ventanas (Original, Máscara, Resultado) usando Matplotlib.
"""
import cv2
import os
import time
import numpy as np
import matplotlib.pyplot as plt


def visualize_frame(axes, image_rgb, mask, roi):
    """Función auxiliar para actualizar los gráficos."""
    images = [image_rgb, mask, roi]
    titles = ["Fuente", "Mascara", "ROI + Distancias"]
    
    for ax, title, img in zip(axes, titles, images):
        ax.clear()
        if len(img.shape) == 2: #Si es escala de grises
            ax.imshow(img, cmap='gray')
        else:
            ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")

def run_video_mode(analyzer, source):
    """Ejecuta el análisis sobre un stream de video (RTSP o USB)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: No se pudo abrir la fuente de video: {source}")
        return

    print("Iniciando video... Presiona 'q' para detener.")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Reconectando...")
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(source)
                continue

            #Procesamiento usando el método de alto nivel 'analyze'
            try:
                res_img, combined_mask, processed_mask = analyzer.analyze(frame, return_intermediates=True)
            except Exception as e:
                print(f"Error en analisis: {e}")
                continue
            
            #Uso directo de la imagen de resultado
            final_display = res_img

            cv2.imshow("Smart Factory - Video Analysis", final_display)
            
            #Detener ciclo con la tecla 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("Detenido por usuario.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

def run_images_mode(analyzer, folder_path):
    """Ejecuta el análisis sobre una carpeta de imágenes."""
    if not os.path.exists(folder_path):
        print(f"Error: La carpeta {folder_path} no existe.")
        return

    images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"Se encontraron {len(images)} imágenes en {folder_path}")

    #Modo interactivo para ver imagen por imagen
    for img_name in images:
        full_path = os.path.join(folder_path, img_name)
        print(f"Procesando: {img_name}")
        
        frame = cv2.imread(full_path)
        if frame is None: continue

        #Procesamiento
        res_img, combined_mask, processed_mask = analyzer.analyze(frame, return_intermediates=True)
        
        roi_vis = np.zeros((100,100,3), dtype='uint8')
        
        if len(analyzer.contours) >= 2:
            if processed_mask is not None and np.max(processed_mask) > 0:
                img_drawn = analyzer.draw_results(processed_mask)
            else:
                img_drawn = res_img
                
            roi_vis = analyzer.get_roi(img_drawn)
            for i, j, dist, _, _ in analyzer.distances:
                print(f"  -> Distancia entre {i} y {j}: {dist:.2f} px")
        else:
            print("  -> Menos de 2 contornos detectados.")

        #Visualización
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        roi_rgb = cv2.cvtColor(roi_vis, cv2.COLOR_BGR2RGB)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        visualize_frame(axes, frame_rgb, combined_mask, roi_rgb)
        
        fig.suptitle(f"Archivo: {img_name} (Cierra la ventana para continuar)", fontsize=16)
        plt.show() #Bloqueo hasta cerrar la ventana