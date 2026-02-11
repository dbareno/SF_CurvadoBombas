"""
Módulo de Análisis Principal:
Este archivo contiene la lógica central de detección y medición. Define clases para diferentes métodos de análisis:
1. BaseAnalyzer: Clase padre con funciones comunes de metrología (conversión píxeles a mm, calibración de profundidad).
2. RoboflowAnalyzer: Utiliza modelos de IA alojados en Roboflow para detectar objetos (tizas, resistencias).
3. RTDETRAnalyzer: Opción para usar modelos locales RT-DETR (más rápidos, requieren GPU).
4. ContourAnalyzer: Método tradicional basado en umbrales de color y formas (backup si falla la IA).

Funcionamiento Básico:
- Recibe una imagen.
- Detecta objetos (cajas delimitadoras o contornos).
- Calcula distancias entre pares de objetos (usando geometría y calibración).
- Dibuja los resultados visuales sobre la imagen.
"""
import cv2
import numpy as np
from typing import Tuple, List, Dict
import src.functions.geometry as geom
import src.functions.visualizer as viz

#importar ultralytics para la Opción B
try:
    from ultralytics import RTDETR
except ImportError:
    RTDETR = None

#importar inference_sdk para Roboflow
try:
    from inference_sdk import InferenceHTTPClient
except ImportError:
    InferenceHTTPClient = None

#importar Midas
try:
    from src.functions.depth_estimator import MidasDepthEstimator
except ImportError:
    MidasDepthEstimator = None

class BaseAnalyzer:
    def __init__(self):
        self.contours = []
        self.distances = []
        self.detections = [] #Inicializar lista de detecciones para todos los analizadores
        self.use_fixed_depth = False
        self.use_background_anchoring = False
        self.depth_bias_mm = 0.0
        self.depth_factor = 1.0
        self.known_width_mm = None #Ancho físico conocido del objeto para autocalibración
        self.midas = None
        self.midas_depth_map = None 
        self.metrology_offset_px = 0.0 #Compensación de margen IA (offset de calibración)
    def initialize_midas(self, model_type="MiDaS_small"):
        if MidasDepthEstimator:
            try:
                print(f"Initializing MiDaS Depth Estimator ({model_type})...")
                self.midas = MidasDepthEstimator(model_type=model_type)
            except Exception as e:
                print(f"Failed to load MiDaS: {e}")
                self.midas = None
        else:
            print("MidasDepthEstimator module not found.")

    def set_reference_width(self, width_mm: float):
        """
        Establecer el ancho físico conocido del objeto (Tiza) en mm.
        Esto permite calcular la distancia incluso si los objetos están a diferentes profundidades,
        asumiendo que todos los objetos tienen el mismo ancho físico.
        """
        self.known_width_mm = width_mm
        print(f"Reference Width Set: {width_mm}mm")

    def get_mm_distance_for_pair(self, dist_px: float, idx1: int, idx2: int, image_shape: Tuple[int, int]) -> float:
        """
        Calcular mm usando parámetros de cámara configurados o anulación de profundidad MiDaS.
        """
        image_height = image_shape[0]
        #Metodo 1: Escala de Referencia (Ancho Local)
        if not getattr(self, 'use_fixed_depth', False) and self.known_width_mm and self.known_width_mm > 0:
            if idx1 < len(self.contours) and idx2 < len(self.contours):
                 _, _, w1, _ = cv2.boundingRect(self.contours[idx1])
                 _, _, w2, _ = cv2.boundingRect(self.contours[idx2])
                 avg_px = (w1 + w2) / 2.0
                 if avg_px > 0:
                     return dist_px * (self.known_width_mm / avg_px)

        #Metodo 2: Profundidad Local MiDaS (Metrología con IA)
        base_dist = getattr(self, 'cam_distance_mm', None)
        if not getattr(self, 'use_fixed_depth', False) and self.midas_depth_map is not None and base_dist:
            h_map, w_map = self.midas_depth_map.shape
            
            #Obtener centros de los dos objetos
            pts = []
            for idx in [idx1, idx2]:
                M = cv2.moments(self.contours[idx])
                cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                pts.append((max(0, min(w_map-1, cx)), max(0, min(h_map-1, cy))))
            
            #Valor de profundidad promedio en el mapa MiDaS para este par
            val1 = self.midas_depth_map[pts[0][1], pts[0][0]]
            val2 = self.midas_depth_map[pts[1][1], pts[1][0]]
            avg_local_val = (val1 + val2) / 2.0
            
            #Referencia al centro (donde se asume que base_dist es correcto)
            center_val = self.midas_depth_map[h_map//2, w_map//2]
            
            if avg_local_val > 0 and center_val > 0:
                local_dist = base_dist * (center_val / avg_local_val)
                return self.pixels_to_mm(dist_px, image_shape, distance_mm_override=local_dist)

        #Metodo 3: Pinhole Global
        #Aplicar la compensación de pixeles antes de convertir a mm
        #(Si el hueco se ve más pequeño, se suman pixeles de compensación)
        adjusted_dist_px = max(0, dist_px + getattr(self, 'metrology_offset_px', 0.0))
        return self.pixels_to_mm(adjusted_dist_px, image_shape)

    def draw_results(self, image: np.ndarray, draw_classes: bool = False) -> np.ndarray:
        #Preparar datos de líneas para el visualizador
        lines_to_draw = []
        shape = image.shape
        
        for idx1, idx2, dist_px, p1, p2 in self.distances:
            dist_mm = self.get_mm_distance_for_pair(dist_px, idx1, idx2, shape)
            text = f"{dist_px:.0f}px"
            if dist_mm > 0:
                text += f" ({dist_mm:.1f}mm)"
            lines_to_draw.append((p1, p2, text))
            
        #1. Contornos y Etiquetas
        img_out = viz.draw_contours_and_labels(image, self.contours, self.detections, draw_classes)
        
        #2. Líneas
        img_out = viz.draw_distance_lines(img_out, lines_to_draw)
        
        return img_out

    def _calculate_pair_distance(self, pair):
        i, j = pair
        c_i = self.contours[i]
        c_j = self.contours[j]
        
        box_i = cv2.boundingRect(c_i)
        box_j = cv2.boundingRect(c_j)
        
        #Verificar parámetros
        xi, yi, wi, hi = box_i
        xj, yj, wj, hj = box_j
        
        overlap_metrics = geom.check_horizontal_overlap(box_i, box_j)
        if not overlap_metrics:
             return (i, j, float('inf'), None, None)
             
        #Determinar arriba/abajo
        ci_y = yi + hi/2
        cj_y = yj + hj/2
        
        if ci_y < cj_y:
            top, bottom = c_i, c_j
        else:
            top, bottom = c_j, c_i
            
        dist, p1, p2 = geom.calculate_vertical_distance(top, bottom, overlap_metrics)
        return (i, j, dist, p1, p2)

    def normalize_contours_and_classes(self, image_shape):
        """Ayuda para asegurar que self.contours y self.classes estén poblados después del análisis especializado."""
        #Para lógica legada en calculate_distances que depende de self.contours
        pass

    def calculate_distances(self):
        self.distances = []
        if len(self.contours) < 2: return
        
        pairs = [(i, j) for i in range(len(self.contours)) for j in range(i+1, len(self.contours))]
        
        if not pairs: return

        candidates = []
        for pair in pairs:
            #Se impone análisis vertical para las tizas esencialmente
            res = self._calculate_pair_distance(pair)
            if res[2] != float('inf'):
                candidates.append(res)
        
        candidates.sort(key=lambda x: x[2])
        
        final_distances = []
        
        for cand in candidates:
            _, _, dist, p1, p2 = cand
            cand_x = p1[0] 
            cand_y_range = (min(p1[1], p2[1]), max(p1[1], p2[1]))
            
            conflict = False
            for existing in final_distances:
                _, _, existing_dist, ex_p1, ex_p2 = existing
                ex_x = ex_p1[0]
                ex_y_range = (min(ex_p1[1], ex_p2[1]), max(ex_p1[1], ex_p2[1]))
                
                #Existe conflicto solo si están en la misma columna X y los segmentos se solapan verticalmente
                if abs(cand_x - ex_x) < 50:
                    #Verificar solapamiento de rangos Y
                    overlap_y = max(0, min(cand_y_range[1], ex_y_range[1]) - max(cand_y_range[0], ex_y_range[0]))
                    if overlap_y > 10: #Si se solapan más de 10px, es la misma medida
                        conflict = True
                        break
            
            if not conflict:
                final_distances.append(cand)
                
        self.distances = final_distances

    def set_camera_params(self, distance_mm: float, focal_length_mm: float = 4.0, sensor_height_mm: float = 3.6, max_depth_limit_mm: float = 2337.0):
        """
        Establecer parámetros para convertir píxeles a milímetros usando el Modelo de Cámara Pinhole.
        
        Args:
            distance_mm: Distancia de la cámara al objeto (Profundidad).
            focal_length_mm: Distancia focal física del lente.
            sensor_height_mm: Altura física del sensor.
            max_depth_limit_mm: Profundidad máxima considerada válida.
        """
        self.cam_distance_mm = distance_mm
        self.cam_focal_length_mm = focal_length_mm
        self.cam_sensor_height_mm = sensor_height_mm
        self.max_depth_limit_mm = max_depth_limit_mm
        print(f"Camera Params Set: D={distance_mm}mm, f={focal_length_mm}mm, SensorH={sensor_height_mm}mm, MaxZ={max_depth_limit_mm}mm")

    def calibrate_with_depth_map(self, image_height_px):
        """
        Calcula y actualiza la profundidad Z (distancia) para todos los objetos detectados.
        Maneja tres modos:
        1. Profundidad Fija: Todos los objetos usan la distancia global de la cámara.
        2. Autocalibración: Usa un ancho físico conocido de objetos para calibrar el mapa de profundidad.
        3. Anclaje de Fondo: Usa el mapa de profundidad anclado a la distancia global de la cámara.
        """
        if not self.contours or not hasattr(self, 'detections'):
            return

        #1. Inicializar Baseline Z
        base_z = getattr(self, 'cam_distance_mm', 1000.0)
        
        #Determinar Constante de Calibración si se usa Mapa de Profundidad con IA
        avg_const = None
        h_map, w_map = (0, 0)
        if self.midas_depth_map is not None:
            h_map, w_map = self.midas_depth_map.shape
            
            if self.known_width_mm and self.known_width_mm > 0:
                #Modo: Autocalibración (Ancho Métrico -> Z -> Constante)
                f_px = (self.cam_focal_length_mm * image_height_px) / self.cam_sensor_height_mm
                if f_px > 0:
                    consts = []
                    for cnt in self.contours:
                        _, _, w, _ = cv2.boundingRect(cnt)
                        if w <= 0: continue
                        
                        dist_mm_width = (self.known_width_mm * f_px) / w
                        M = cv2.moments(cnt)
                        cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                        cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                        cx, cy = max(0, min(w_map-1, cx)), max(0, min(h_map-1, cy))
                        
                        d_val = self.midas_depth_map[cy, cx]
                        if d_val > 0:
                            consts.append(dist_mm_width * d_val)
                    
                    if consts:
                        avg_const = np.median(consts)
                        #Actualizar también la distancia global de la cámara para que coincida con el "centro" de esta calibración
                        center_val = self.midas_depth_map[h_map//2, w_map//2]
                        if center_val > 0:
                            self.cam_distance_mm = avg_const / center_val
                            base_z = self.cam_distance_mm

            elif getattr(self, 'use_background_anchoring', False):
                #Modo: Anclaje de Fondo (Distancia Global -> Constante)
                center_val = self.midas_depth_map[h_map//2, w_map//2]
                if center_val > 0:
                    avg_const = base_z * center_val

        #2. Asignar Z a Detecciones
        for det in self.detections:
            cnt = det.get('contour')
            if cnt is None: continue
            
            final_z = base_z
            
            if getattr(self, 'use_fixed_depth', False):
                final_z = base_z
            elif avg_const is not None and self.midas_depth_map is not None:
                #Uso de valor de mapa de profundidad local
                M = cv2.moments(cnt)
                cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                cx, cy = max(0, min(w_map-1, cx)), max(0, min(h_map-1, cy))
                
                local_val = self.midas_depth_map[cy, cx]
                if local_val > 0:
                    final_z = avg_const / local_val
            
            #Aplicar Factores de Calibración Global (Bias y Factor)
            final_z = (final_z * getattr(self, 'depth_factor', 1.0)) + getattr(self, 'depth_bias_mm', 0.0)
            det['z_depth'] = final_z

        status_msg = f"Depth Applied: Mode={'FIXED' if getattr(self, 'use_fixed_depth', False) else ('AUTO' if avg_const else 'MANUAL')}"
        if avg_const: 
            print(f"Auto-Calibration: Calculated Avg_Const={avg_const:.2f} using {len(self.contours)} objects.")
        elif getattr(self, 'use_fixed_depth', False):
             pass
        else:
            print(f"Manual/Fixed Depth applied: {base_z:.1f}mm")

    def get_depth_map_image(self, target_shape=None):
        return viz.visualize_depth_map(self.midas_depth_map, target_shape)

    def pixels_to_mm(self, pixels: float, image_shape: Tuple[int, int, int], distance_mm_override: float = None) -> float:
        #1. Obtener distancia base
        dist = distance_mm_override if distance_mm_override is not None else getattr(self, 'cam_distance_mm', 1000.0)
        
        #2. Aplicar Factores de Calibración
        if distance_mm_override is None:
            factor = getattr(self, 'depth_factor', 1.0)
            bias = getattr(self, 'depth_bias_mm', 0.0)
            calibrated_dist = (dist * factor) + bias
        else:
            calibrated_dist = dist
        
        #3. Metrología Pinhole Standard
        f_mm = getattr(self, 'cam_focal_length_mm', 4.3)
        s_h = getattr(self, 'cam_sensor_height_mm', 4.5)
        
        #IMPORTANTE: El sensor_height_mm (4.5) siempre se asocia al lado CORTO del sensor/imagen
        h_px = min(image_shape[0], image_shape[1]) 
        
        return geom.pixels_to_mm_pinhole(pixels, h_px, calibrated_dist, f_mm, s_h)

class RoboflowAnalyzer(BaseAnalyzer):
    def __init__(self, api_key: str, model_id: str):
        super().__init__()
        if InferenceHTTPClient is None:
            raise ImportError("inference-sdk not found. Please install it.")
        
        print(f"Loading Roboflow model {model_id}...")
        self.client = InferenceHTTPClient(
            api_url="https://serverless.roboflow.com",
            api_key=api_key
        )
        self.model_id = model_id
        self.detections = [] #Almacenamiento de metadatos de detección

    def analyze(self, image: np.ndarray, return_intermediates=False, task_type='general', view_depth: bool = False) -> np.ndarray:
        #Tipo de tarea: 'general' (Tizas) o 'classification_only' (Resistencias)
        if self.midas is not None:
            self.midas_depth_map = self.midas.predict_depth(image)
            
            if view_depth:
                return self.get_depth_map_image(target_shape=image.shape)

        import tempfile
        import os
        
        fd, temp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        cv2.imwrite(temp_path, image)
        
        try:
            results = self.client.infer(temp_path, model_id=self.model_id)
        finally:
            os.remove(temp_path)
            
        self.contours = []
        self.detections = []
        
        if 'predictions' in results:
            for pred in results['predictions']:
                #Extraer clase
                class_name = pred.get('class', 'unknown')
                confidence = pred.get('confidence', 0.0)

                #Extracción de geometría (Raw)
                cnt = None
                
                if 'points' in pred and len(pred['points']) > 0:
                    pts = []
                    for p in pred['points']:
                        pts.append([int(p['x']), int(p['y'])])
                    cnt = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                else:
                    x, y = int(pred['x']), int(pred['y'])
                    w, h = int(pred['width']), int(pred['height'])
                    x1, y1 = int(x - w/2), int(y - h/2)
                    x2, y2 = int(x + w/2), int(y + h/2)
                    cnt = np.array([[[x1, y1]],[[x2, y1]],[[x2, y2]],[[x1, y2]]], dtype=np.int32)
                
                if cnt is not None:
                    self.contours.append(cnt)
                    self.detections.append({'class': class_name, 'confidence': confidence, 'contour': cnt})

        #Rama lógica basada en el uso esperado
        if task_type == 'resistencias':
             self.contours.sort(key=lambda c: cv2.boundingRect(c)[0]) #Ordenar por x (izquierda a derecha)
             res_img = self.draw_results(image, draw_classes=True)
        else:
            #Estándar (Tizas) - Llamada a calibración
            self.calibrate_with_depth_map(image.shape[0])
            self.contours.sort(key=cv2.contourArea, reverse=True)
            self.calculate_distances()
            res_img = self.draw_results(image, draw_classes=False)
        
        if return_intermediates:
            return res_img, np.zeros_like(image[:,:,0]), np.zeros_like(image[:,:,0])
            
        return res_img

    def get_roi(self, image: np.ndarray, padding: int = 20) -> np.ndarray:
        return viz.get_roi_crop(image, self.contours, padding)

class ContourAnalyzer(BaseAnalyzer):
    def __init__(self):
        super().__init__()
        print("Iniciando Analyzer con procesamiento de imagen tradicional...")
        self.threshold_value = 127 
        self.max_value = 255

    def create_combined_mask(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l_channel)
        _, mask = cv2.threshold(cl, 225, 255, cv2.THRESH_BINARY)
        h, w = mask.shape
        mask[0:int(h*0.05), :] = 0
        return mask

    def process_mask(self, mask: np.ndarray) -> np.ndarray:
        kernel = np.ones((5, 5), np.uint8)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        closed = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
        return closed

    def find_contours_traditional(self, processed_mask: np.ndarray):
        contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 500: continue
            x, y, w, h = cv2.boundingRect(cnt)
            rect_area = w * h
            extent = float(area) / rect_area
            aspect_ratio = float(w) / h
            if extent > 0.6 and (0.2 < aspect_ratio < 5.0):
                valid_contours.append(cnt)
        valid_contours.sort(key=cv2.contourArea, reverse=True)
        self.contours = valid_contours

    def find_missing_partners(self, image: np.ndarray):
        if not self.contours: return
        new_contours = []
        existing_rects = [cv2.boundingRect(c) for c in self.contours]
        l_threshold_lenient = 190 
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, _, _ = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l_clahe = clahe.apply(l_channel)
        H, W = l_channel.shape
        for cnt in self.contours:
            x, y, w, h = cv2.boundingRect(cnt)
            margin_x = int(w * 0.2)
            search_x1 = max(0, x - margin_x)
            search_x2 = min(W, x + w + margin_x)
            roi_l = l_clahe[0:H, search_x1:search_x2]
            _, roi_mask = cv2.threshold(roi_l, l_threshold_lenient, 255, cv2.THRESH_BINARY)
            kernel = np.ones((3, 3), np.uint8)
            roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel, iterations=1)
            roi_contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for sub_cnt in roi_contours:
                area = cv2.contourArea(sub_cnt)
                if area < 300: continue
                sub_cnt_global = sub_cnt.copy()
                sub_cnt_global[:, 0, 0] += search_x1
                sx, sy, sw, sh = cv2.boundingRect(sub_cnt_global)
                is_new = True
                center_new = (sx + sw//2, sy + sh//2)
                for ex, ey, ew, eh in existing_rects:
                    center_ex = (ex + ew//2, ey + eh//2)
                    dist = np.hypot(center_new[0]-center_ex[0], center_new[1]-center_ex[1])
                    if dist < 20: 
                        is_new = False
                        break
                if is_new:
                    if (float(area) / (sw * sh)) > 0.4: 
                         new_contours.append(sub_cnt_global)
                         existing_rects.append((sx, sy, sw, sh))
        self.contours.extend(new_contours)
        self.contours.sort(key=cv2.contourArea, reverse=True)

    def analyze(self, image: np.ndarray, return_intermediates=False) -> np.ndarray:
        mask = self.create_combined_mask(image)
        processed_mask = self.process_mask(mask)
        self.find_contours_traditional(processed_mask)
        self.find_missing_partners(image)
        self.calculate_distances()
        res_img = self.draw_results(image)
        if return_intermediates:
            return res_img, mask, processed_mask
        return res_img

class RTDETRAnalyzer(BaseAnalyzer):
    def __init__(self, model_path: str):
        super().__init__()
        if RTDETR is None:
            raise ImportError("Ultralytics libraries not found. Option B (RT-DETR) cannot be used.")
        print(f"Loading RT-DETR model from {model_path}...")
        self.model = RTDETR(model_path)

    def analyze(self, image: np.ndarray, conf_threshold: float = 0.5, return_intermediates=False) -> np.ndarray:
        results = self.model(image, conf=conf_threshold, verbose=False)
        self.contours = []
        if results:
            result = results[0]
            if result.masks is not None:
                for seg in result.masks.xy:
                    if len(seg) > 0:
                        cnt = seg.reshape(-1, 1, 2).astype(np.int32)
                        self.contours.append(cnt)
            elif result.boxes is not None:
                for box in result.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box[:4])
                    cnt = np.array([[[x1, y1]],[[x2, y1]],[[x2, y2]],[[x1, y2]]], dtype=np.int32)
                    self.contours.append(cnt)
        self.contours.sort(key=cv2.contourArea, reverse=True)
        self.calculate_distances()
        res_img = self.draw_results(image)
        if return_intermediates:
            return res_img, np.zeros_like(image[:,:,0]), np.zeros_like(image[:,:,0])
        return res_img


if __name__ == "__main__":
    import os
    import glob
    import sys

    #---CONFIG---
    USE_OPTION_B = False #RT-DETR
    USE_OPTION_C = True #Roboflow (Cambiado a True por defecto para pruebas)
    
    #Verificar argumentos o hardcodear para pruebas
    if len(sys.argv) > 1 and sys.argv[1] == 'roboflow':
        USE_OPTION_C = True
    elif len(sys.argv) > 1 and sys.argv[1] == 'rtdetr':
        USE_OPTION_B = True
    
    MODEL_PATH = "rtdetr.pt" 
    ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "YOUR_API_KEY") 
    ROBOFLOW_MODEL_ID = "horno2/2"
    #--------------

    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    IMG_DIR = os.path.join(BASE_DIR, "data_loader", "img")
    OUTPUT_DIR = os.path.join(BASE_DIR, "debug_output")
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    search_pattern = os.path.join(IMG_DIR, "b*")
    image_files = glob.glob(search_pattern)
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = [f for f in image_files if os.path.splitext(f)[1].lower() in valid_extensions]

    print(f"Found {len(image_files)} images starting with 'b' in {IMG_DIR}")

    #Selección de Analizador
    analyzer = None
    
    if USE_OPTION_C:
        print(f"Using Option C: Roboflow Analyzer ({ROBOFLOW_MODEL_ID})")
        analyzer = RoboflowAnalyzer(api_key=ROBOFLOW_API_KEY, model_id=ROBOFLOW_MODEL_ID)
        
    elif USE_OPTION_B:
         #Verificar archivo de modelo si se solicita la Opción B
        full_model_path = os.path.join(BASE_DIR, MODEL_PATH)
        if not os.path.exists(full_model_path):
            print(f"Model file not found at {full_model_path}. Defaulting to Option A.")
            analyzer = ContourAnalyzer()
        else:
            print("Using Option B: RT-DETR Analyzer")
            analyzer = RTDETRAnalyzer(full_model_path)
            
    if analyzer is None:
        print("Using Option A: Traditional Contour Analyzer")
        analyzer = ContourAnalyzer()

    for img_path in image_files:
        filename = os.path.basename(img_path)
        print(f"Processing {filename}...")
        
        image = cv2.imread(img_path)
        if image is None: continue

        if isinstance(analyzer, RTDETRAnalyzer):
            result_image = analyzer.analyze(image)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"result_rtdetr_{filename}"), result_image)
            print(f"Saved RT-DETR result for {filename}")
        elif isinstance(analyzer, RoboflowAnalyzer):
            result_image = analyzer.analyze(image)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"result_roboflow_{filename}"), result_image)
            print(f"Saved Roboflow result for {filename}")
        else:
            #Tradicional
            result_image, mask, processed_mask = analyzer.analyze(image, return_intermediates=True)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"mask_{filename}"), mask)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"result_{filename}"), result_image)
            print(f"Saved Traditional result for {filename}")