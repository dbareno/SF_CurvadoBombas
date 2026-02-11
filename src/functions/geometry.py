
"""
Módulo de Geometría Matemática:
Este archivo es puramente matemático. No procesa imágenes, solo números y coordenadas.

Funciones Clave:
1. pixels_to_mm_pinhole: La fórmula maestra. Convierte una medida en píxeles a milímetros reales usando el Modelo de Cámara Estenopeica (Pinhole), basándose en la distancia focal y el tamaño del sensor.
2. calculate_vertical_distance: Determina la distancia vertical exacta entre dos contornos, buscando el punto más bajo del de arriba y el más alto del de abajo.
3. check_horizontal_overlap: Verifica si dos objetos están alineados verticalmente (solapados horizontalmente) para considerarlos un par válido (ej. tiza y su reflejo).
"""
import cv2
import numpy as np
from typing import Tuple, List, Optional

def calculate_vertical_distance(contour_top: np.ndarray, contour_bottom: np.ndarray, overlap_range: Tuple[int, int]) -> Tuple[float, Tuple[int, int], Tuple[int, int]]:
    """
    Calcula la distancia vertical entre dos contornos dentro de una zona de solapamiento horizontal.
    Retorna: distancia, p1, p2
    """
    start_overlap, end_overlap = overlap_range
    overlap = end_overlap - start_overlap
    
    mid_x = start_overlap + overlap // 2
    
    #Se debe encontrar el punto más bajo del contorno superior cerca de mid_x
    #Y el punto más alto del contorno inferior cerca de mid_x
    
    #Asegurar que los contornos sean Nx2
    c_top = contour_top.reshape(-1, 2)
    c_bottom = contour_bottom.reshape(-1, 2)
    
    #Filtrar puntos dentro del rango de solapamiento X para más precisión
    pts_top = c_top[(c_top[:, 0] >= start_overlap) & (c_top[:, 0] <= end_overlap)]
    pts_bottom = c_bottom[(c_bottom[:, 0] >= start_overlap) & (c_bottom[:, 0] <= end_overlap)]
    
    if len(pts_top) > 0 and len(pts_bottom) > 0:
        max_y_top = int(np.max(pts_top[:, 1]))
        min_y_bottom = int(np.min(pts_bottom[:, 1]))
    else:
        #Respaldo a max/min global si no hay puntos en el rango
        max_y_top = int(np.max(c_top[:, 1]))
        min_y_bottom = int(np.min(c_bottom[:, 1]))
    
    vertical_distance = max(0, min_y_bottom - max_y_top)
    
    p1 = (int(mid_x), max_y_top)
    p2 = (int(mid_x), min_y_bottom)
    
    return float(vertical_distance), p1, p2

def check_horizontal_overlap(rect1: Tuple[int, int, int, int], rect2: Tuple[int, int, int, int], min_overlap_ratio: float = 0.5) -> Optional[Tuple[int, int]]:
    """
    Verifica si dos rectángulos se solapan horizontalmente lo suficiente.
    Retorna el rango de solapamiento (inicio, fin) o None.
    """
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    
    start_overlap = max(x1, x2)
    end_overlap = min(x1 + w1, x2 + w2)
    overlap = end_overlap - start_overlap
    
    min_width = min(w1, w2)
    
    if overlap < (min_width * min_overlap_ratio):
        return None
        
    return (start_overlap, end_overlap)

def pixels_to_mm_pinhole(pixels: float, 
                        image_height_px: int, 
                        distance_mm: float, 
                        focal_length_mm: float, 
                        sensor_height_mm: float) -> float:
    """
    Convierte píxeles a mm usando el modelo de cámara estenopeica (pinhole).
    """
    if distance_mm is None or distance_mm <= 0:
        return 0.0
        
    if sensor_height_mm <= 0 or focal_length_mm <= 0:
        return 0.0
        
    f_px = (focal_length_mm * image_height_px) / sensor_height_mm
    
    if f_px == 0: return 0.0
    
    real_mm = (pixels * distance_mm) / f_px
    return real_mm

def calibrate_distance_from_width(known_width_mm: float, pixel_width: float, focal_length_px: float) -> float:
    """
    Calcula la distancia Z (profundidad) en mm sabiendo el ancho real de un objeto.
    """
    if pixel_width <= 0: return 0.0
    return (known_width_mm * focal_length_px) / pixel_width
