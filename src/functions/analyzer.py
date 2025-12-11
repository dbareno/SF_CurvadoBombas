import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple

class ContourAnalyzer:
    def __init__(self):
        print("Iniciando Analyzer con procesamiento de imagen tradicional...")
        self.contours = []
        self.distances = []
        # Parámetros por defecto para thresholding (se pueden ajustar)
        self.threshold_value = 127
        self.max_value = 255

    def create_combined_mask(self, image: np.ndarray) -> np.ndarray:
        """
        Genera una máscara binaria basada en procesamiento de imagen tradicional.
        1. Convierte a escala de grises.
        2. Aplica GaussianBlur para reducir ruido.
        3. Aplica Threshold binario (ajustar según iluminación).
        """
        # Convertir a escala de grises
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Suavizado para reducir ruido
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Thresholding
        # Tip: Usar cv2.THRESH_BINARY_INV si los objetos son oscuros en fondo claro
        _, mask = cv2.threshold(blurred, self.threshold_value, self.max_value, cv2.THRESH_BINARY)
        
        # Mascarar el área superior (aprox. 30%) para eliminar el reflejo/ruido
        h, w = mask.shape
        mask[0:int(h*0.30), :] = 0
        
        return mask

    def process_mask(self, mask: np.ndarray) -> np.ndarray:
        # Operaciones morfológicas para limpiar la máscara
        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(mask, kernel, iterations=1)
        dilated = cv2.dilate(eroded, kernel, iterations=1)
        return dilated

    def find_contours(self, processed_mask: np.ndarray):
        # Encontrar contornos en la máscara procesada
        contours, _ = cv2.findContours(
            processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filtro opcional por área mínima para descartar ruido
        min_area = 500
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
        
        # Ordenar por área (mayor a menor) y quedarse con los 2 más grandes
        valid_contours.sort(key=cv2.contourArea, reverse=True)
        self.contours = valid_contours[:2]

    def _calculate_pair_distance(self, pair: Tuple[int, int]) -> Tuple[int, int, float, tuple, tuple]:
        i, j = pair
        min_distance = float('inf')
        p1, p2 = None, None
        
        contour_i = self.contours[i].reshape(-1, 2)
        contour_j = self.contours[j].reshape(-1, 2)

        # Fuerza bruta optimizada con numpy para encontrar la distancia mínima entre dos contornos
        # Para muchos puntos esto puede ser lento, pero es exacto.
        for point_i in contour_i:
            distances = np.linalg.norm(contour_j - point_i, axis=1)
            idx_min = np.argmin(distances)
            dist = distances[idx_min]
            
            if dist < min_distance:
                min_distance = dist
                p1 = tuple(point_i)
                p2 = tuple(contour_j[idx_min])
        return (i, j, min_distance, p1, p2)

    def calculate_distances(self):
        self.distances = []
        # Si no hay contornos, salimos
        if len(self.contours) == 0:
            return

        # Si hay 1 solo contorno (y es lo suficientemente grande según el filtro anterior),
        # asumimos que las piezas se han unido, por lo tanto la distancia es 0.
        if len(self.contours) == 1:
            cnt = self.contours[0]
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                centroid = (cX, cY)
                self.distances.append((0, 0, 0.0, centroid, centroid))
            return

        # Limitamos a los 5 contornos más grandes para rendimiento si hay mucho ruido
        working_contours = sorted(self.contours, key=cv2.contourArea, reverse=True)[:5]
        # Nota: self.contours sigue teniendo todos para dibujo, pero calculamos distancia de los principales
        # Ajuste: Para mantener consistencia de índices, usaremos los índices originales de los filtrados.
        # Simplificación: Usar todos los contornos filtrados en find_contours (ya filtramos por área).
        
        pairs = [(i, j) for i in range(len(self.contours)) for j in range(i+1, len(self.contours))]
        
        if not pairs: return

        # ThreadPool puede añadir overhead en operaciones puramente numéricas de numpy (GIL), 
        # pero útil si hay muchos pares.
        with ThreadPoolExecutor() as executor:
            results = executor.map(self._calculate_pair_distance, pairs)
            for res in results:
                if res[2] != float('inf'):
                    self.distances.append(res)

    def draw_results(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            img_contours = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_contours = image.copy()

        # Dibujar todos los contornos encontrados
        cv2.drawContours(img_contours, self.contours, -1, (255, 0, 0), 2)

        # Dibujar líneas de distancia
        forStr = ""
        for _, _, dist, p1, p2 in self.distances:
            cv2.line(img_contours, p1, p2, (0, 255, 0), 2)
            midpoint = ((p1[0] + p2[0])//2, (p1[1] + p2[1])//2)
            cv2.putText(img_contours, f"{dist:.1f}px", midpoint,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return img_contours

    def get_roi(self, image: np.ndarray, padding: int = 20) -> np.ndarray:
        if not self.contours:
            return np.zeros((100, 100, 3), dtype='uint8')
        
        try:
            all_points = np.vstack(self.contours).reshape(-1, 2)
            x, y, w, h = cv2.boundingRect(all_points)
            
            H, W = image.shape[:2]
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(W, x + w + padding)
            y2 = min(H, y + h + padding)
            
            return image[y1:y2, x1:x2]
        except Exception:
            return image