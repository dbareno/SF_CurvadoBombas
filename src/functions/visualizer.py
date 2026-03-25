"""
Módulo de Visualización:
Encargado únicamente de "pintar" sobre la imagen. Recibe datos crudos (coordenadas, textos) y devuelve una imagen bonita para el usuario.

Funciones Principales:
- draw_contours_and_labels: Dibuja las líneas azules alrededor de los objetos y etiquetas de texto (Clase, Z-Depth).
- draw_distance_lines: Dibuja las líneas rojas de medición y las cajas negras con el texto en verde de la distancia en mm.
- visualize_depth_map: Convierte la matriz de profundidad (datos abstractos) en una imagen de mapa de calor (colores Magma) para que sea visible por humanos.
"""
import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional

def draw_contours_and_labels(image: np.ndarray, 
                           contours: List[np.ndarray], 
                           detections: List[Dict],
                           draw_classes: bool = False) -> np.ndarray:
    """
    Dibuja los contornos y etiquetas (clases o profundidad) en la imagen.
    """
    if len(image.shape) == 2:
        output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        output = image.copy()

    #1. Dibujar Contornos
    cv2.drawContours(output, contours, -1, (255, 0, 0), 2)

    #2. Dibujar Etiquetas (Clases / Profundidad)
    if detections:
        for det in detections:
            cnt = det.get('contour')
            if cnt is None: continue
            
            labels = []
            if draw_classes:
                labels.append(det.get('class', ''))
                
            z_depth = det.get('z_depth')
            if z_depth is not None:
                labels.append(f"Z:{z_depth:.0f}mm")

            if not labels: continue
            
            label_str = " | ".join(l for l in labels if l)

            #Encontrar centro
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
            else:
                x, y, w, h = cv2.boundingRect(cnt)
                cX, cY = x + w//2, y + h//2
                
            #Color basado en palabras clave
            color = (0, 255, 0) #Verde por defecto
            upper_lbl = label_str.upper()
            if "OFF" in upper_lbl: color = (0, 0, 255)
            elif "ON" in upper_lbl: color = (0, 255, 0)
            else: color = (255, 255, 0)

            cv2.putText(output, label_str, (cX - 20, cY - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            
    return output

def draw_distance_lines(image: np.ndarray, 
                       lines_data: List[Tuple[Tuple[int, int], Tuple[int, int], str]]) -> np.ndarray:
    """
    Dibuja líneas de distancia y sus etiquetas de texto precalculadas.
    lines_data: Lista de tuplas (punto1, punto2, texto_etiqueta)
    """
    output = image
    
    for p1, p2, text_str in lines_data:
        cv2.line(output, p1, p2, (0, 0, 255), 2) #Línea Roja
        
        midpoint = ((p1[0] + p2[0])//2, (p1[1] + p2[1])//2)
        
        # Desplazar el texto un poco a la derecha de la línea para evitar solapamiento con Z:nnnmm
        text_pos = (midpoint[0] + 15, midpoint[1])
        
        # Fondo oscuro suave (Navy/Slate) para texto en lugar de negro puro
        (tw, th), _ = cv2.getTextSize(text_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(output, (text_pos[0], text_pos[1] - th - 5), (text_pos[0] + tw, text_pos[1] + 5), (42, 34, 28), -1)
        
        # Texto Verde
        cv2.putText(output, text_str, text_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
                    
    return output


def visualize_depth_map(depth_map: np.ndarray, target_shape: Optional[Tuple[int, int]] = None, original_image: np.ndarray = None) -> Optional[np.ndarray]:
    """Genera una visualización coloreada y mezclada con la realidad."""
    if depth_map is None:
        return None
        
    d_min, d_max = depth_map.min(), depth_map.max()
    
    p_low, p_high = np.percentile(depth_map, [0.5, 99.5])
    diff = p_high - p_low
    
    # Si la escena es muy plana (menos de 0.1 metros de variación), 
    # suavizamos la normalización para no ver ruido (hormigueo)
    if diff < 0.1:
        d_norm = (depth_map - p_low) / 0.5 # Normalización suave
    else:
        d_norm = (depth_map - p_low) / (diff + 1e-6)
    
    d_norm = np.clip(d_norm, 0, 1)
    
    # Los modelos DepthAnything suelen entregar disparidad (Valores altos = Cerca)
    # Si d_norm ya tiene 1.0 para lo más cercano, NO invertimos para que sea Blanco/Brillante
    d_norm_visual = d_norm
    
    # Usar TURBO: Rango espectral completo para mayor contraste visual
    # Azul/Cian (Lejos/Fondo) -> Verde (Medio) -> Amarillo/Rojo (Cerca/Frente)
    try:
        colormap = cv2.COLORMAP_TURBO
    except AttributeError:
        colormap = cv2.COLORMAP_JET # Fallback para versiones antiguas de OpenCV
        
    color_map = cv2.applyColorMap((d_norm_visual * 255).astype(np.uint8), colormap)
    
    if target_shape is not None:
         color_map = cv2.resize(color_map, (target_shape[1], target_shape[0]))
    
    if original_image is not None:
        # 85% profundidad, 15% realidad (Sólido y profesional)
        gray_img = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
        blended = cv2.addWeighted(gray_bgr, 0.15, color_map, 0.85, 0)
        return blended
         
    return color_map

def get_roi_crop(image: np.ndarray, contours: List[np.ndarray], padding: int = 20) -> np.ndarray:
    """Recorta la región de interés que contiene todos los contornos."""
    if not contours:
        return np.zeros((100, 100, 3), dtype='uint8')
        
    try:
        all_points = np.vstack(contours).reshape(-1, 2)
        x, y, w, h = cv2.boundingRect(all_points)
        H, W = image.shape[:2]
        
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(W, x + w + padding)
        y2 = min(H, y + h + padding)
        
        return image[y1:y2, x1:x2]
    except Exception:
        return image
