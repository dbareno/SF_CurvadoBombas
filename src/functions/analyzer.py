"""
Módulo de Análisis Principal:
Este archivo contiene la lógica central de detección y medición. Define clases para diferentes métodos de análisis:
1. BaseAnalyzer: Clase padre con funciones comunes de metrología.
2. RoboflowAnalyzer: Utiliza modelos de IA alojados en Roboflow para detectar objetos.
3. RTDETRAnalyzer: Opción para usar modelos locales RT-DETR.
4. ContourAnalyzer: Método tradicional basado en umbrales de color y formas.
"""
import cv2
import numpy as np
import os
import tempfile
import time
from typing import Tuple, List, Dict
import src.functions.geometry as geom
import src.functions.visualizer as viz
from src.functions.geometry_validator import ChalkGeometryValidator

# Importar ultralytics opcional
try:
    from ultralytics import RTDETR
except ImportError:
    RTDETR = None

# Importar inference_sdk opcional
try:
    from inference_sdk import InferenceHTTPClient
except ImportError:
    InferenceHTTPClient = None

# Importar motor de profundidad
try:
    from src.functions.depth_estimator import DepthEstimator
except ImportError as e:
    print(f"DEBUG: ImportError loading DepthEstimator: {e}")
    DepthEstimator = None
except Exception as e:
    print(f"DEBUG: Unexpected error loading DepthEstimator: {e}")
    DepthEstimator = None

class BaseAnalyzer:
    def __init__(self):
        self.contours = []
        self.distances = []
        self.detections = [] 
        self.use_fixed_depth = False
        self.use_background_anchoring = False
        self.depth_bias_mm = 0.0
        self.depth_factor = 1.0
        self.known_width_mm = None 
        self.depth_engine = None
        self.depth_map = None # Mapa de profundidad crudo generado por el motor AI
        self.metrology_offset_px = 0.0 
        self.cam_distance_mm = 1000.0
        self.cam_focal_length_mm = 4.3
        self.cam_sensor_height_mm = 4.5
        self.max_depth_limit_mm = 2337.0
        
        # Validacion de Geometria de Cargues
        self.geometry_validator = ChalkGeometryValidator()
        self.loading_id = None
        self.camera_x_window = [0.0, 2900.0] # Default total width
        
        # Atributos de Control Predictivo
        self.prev_time = None
        self.prev_dist_mm = None
        self.current_velocity_mm_s = 0.0
        self.braking_distance_mm = 0.0
        self.recommended_setpoint = 600 # Default to work setpoint
        
        # Parametros de Control (Defaults)
        self.thermal_inertia_constant = 0.5
        self.min_stop_distance_mm = 2.0
        self.final_threshold_mm = 4.0
        self.approach_setpoint = 540
        self.work_setpoint = 600
        self.min_recovery_velocity_mm_s = 0.1
        self.pos_mode = "IA"
        self.position_rules = {}
        self.ai_confidence_threshold = 0.5 # Default fallback
        self.camera_id = "CAM_PILOTO"
        self.use_pos_rules = False
        self.depth_error_count = 0

    def update_control_params(self, **kwargs):
        """Actualiza parámetros de control dinámicamente."""
        if 'thermal_inertia_constant' in kwargs: self.thermal_inertia_constant = kwargs['thermal_inertia_constant']
        if 'min_stop_distance_mm' in kwargs: self.min_stop_distance_mm = kwargs['min_stop_distance_mm']
        if 'final_threshold_mm' in kwargs: self.final_threshold_mm = kwargs['final_threshold_mm']
        if 'approach_setpoint' in kwargs: self.approach_setpoint = kwargs['approach_setpoint']
        if 'work_setpoint' in kwargs: self.work_setpoint = kwargs['work_setpoint']
        if 'min_recovery_velocity_mm_s' in kwargs: self.min_recovery_velocity_mm_s = kwargs['min_recovery_velocity_mm_s']
        if 'position_rules' in kwargs: self.position_rules = kwargs['position_rules']
        if 'pos_mode' in kwargs: self.pos_mode = kwargs['pos_mode']
        if 'ai_confidence_threshold' in kwargs: self.ai_confidence_threshold = kwargs['ai_confidence_threshold']

    def calculate_braking_distance(self):
        """Calcula la distancia de seguridad: s_stop = d_final + d_seguridad + (v * k_inertia)."""
        # Asumimos velocidad positiva si la distancia está disminuyendo (vidrio cayendo)
        effective_velocity = max(0, self.current_velocity_mm_s)
        # s_stop debe ser relativo a la meta final para que el frenado ocurra ANTES de llegar
        self.braking_distance_mm = self.final_threshold_mm + self.min_stop_distance_mm + (effective_velocity * self.thermal_inertia_constant)
        return self.braking_distance_mm
    def _get_contour_center(self, contour):
        """Obtiene el centro (cx, cy) de un contorno usando momentos."""
        M = cv2.moments(contour)
        if M["m00"] != 0:
            return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        x, y, w, h = cv2.boundingRect(contour)
        return x + w // 2, y + h // 2

    def _get_depth_average(self, x, y, window=5):
        """Obtiene el promedio de profundidad en una ventana para evitar ruido."""
        if self.depth_map is None: return 0
        h, w = self.depth_map.shape
        x1, x2 = max(0, x - window), min(w, x + window + 1)
        y1, y2 = max(0, y - window), min(h, y + window + 1)
        roi = self.depth_map[y1:y2, x1:x2]
        return np.mean(roi) if roi.size > 0 else 0

    def initialize_depth_engine(self, model_type="DepthAnythingV2_ViT_S"):
        if DepthEstimator:
            try:
                print(f"Inicializando motor de profundidad ({model_type})...")
                self.depth_engine = DepthEstimator(model_type=model_type)
            except Exception as e:
                print(f"Error al inicializar motor de profundidad: {e}")
                self.depth_engine = None
        else:
            print("Módulo DepthEstimator no encontrado.")

    def _get_pixel_roi(self, target_x_mm: float, target_z_mm: float, tolerance_mm: float, image_shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
        """Convierte una coordenada real (mm) a un rectangulo de pixeles (x1, y1, x2, y2)."""
        h, w = image_shape[:2]
        x_min_cam, x_max_cam = self.camera_x_window
        
        # Invertir la formula de map_to_global: relative_x = (x_global - x_min) / (x_max - x_min)
        rel_x = (target_x_mm - x_min_cam) / (x_max_cam - x_min_cam)
        cx_px = rel_x * w
        
        # Para Z, usamos una aproximacion o lo dejamos libre si no hay mapa de profundidad previo
        # Pero aqui necesitamos ROI en la imagen 2D. 
        # La tolerancia en pixeles depende de la profundidad (Z).
        # Usamos pinhole inverso para estimar el tamaño de la tolerancia en pixeles
        # pixels = (mm * f_px) / distance_mm
        f_px = (self.cam_focal_length_mm * h) / self.cam_sensor_height_mm
        tol_px = (tolerance_mm * f_px) / target_z_mm if target_z_mm > 0 else 100
        
        x1 = int(max(0, cx_px - tol_px))
        x2 = int(min(w, cx_px + tol_px))
        # Y queda mas libre o centrado segun el modelo de camara (usualmente las tizas estan en el centro Y)
        y1, y2 = 0, h 
        
        return (x1, y1, x2, y2)

    def _is_contour_in_loading_rois(self, contour: np.ndarray, image_shape: Tuple[int, int]) -> bool:
        """Verifica si un contorno cae dentro de alguna de las ROIs calculadas dinamicamente."""
        if not self.loading_id: return True # Modo libre
        
        # Obtener mapa de piezas para el cargue actual
        pieces = self.geometry_validator.get_dynamic_loading_map(self.loading_id)
        if not pieces: return True
        
        cx, cy = self._get_contour_center(contour)
        h, w = image_shape[:2]
        
        # Ver si el centro del contorno esta dentro de alguna ROI proyectada
        for piece in pieces:
            # Hit-test en espacio real (ya que tenemos cx, cy en pixeles)
            gx = self._get_global_x(cx, w)
            # Para Z no tenemos profundidad aun, asi que solo validamos X por ahora en el ROI preventivo
            # o usamos la tolerancia adaptativa
            
            target_x = piece['x_target']
            width_mm = piece.get('width_mm', 0)
            base_tol = self.geometry_validator._load_config().get("control_params", {}).get("loading_tolerance_mm", 50.0)
            adapted_tol = base_tol + (width_mm * 0.15) # ROI mas amplia
            
            if abs(gx - target_x) <= adapted_tol:
                return True
        return False

    def set_reference_width(self, width_mm: float):
        self.known_width_mm = width_mm
        print(f"Referencia de ancho establecida: {width_mm}mm")

    def get_mm_distance_for_pair(self, dist_px: float, idx1: int, idx2: int, image_shape: Tuple[int, int]) -> float:
        """
        Calcular mm usando parámetros de cámara o mapa de profundidad.
        """
        # 0. Metodo Detección: Usar profundidad ya calibrada por calibrate_with_depth_map
        if not self.use_fixed_depth and idx1 < len(self.detections) and idx2 < len(self.detections):
            z1 = self.detections[idx1].get('z_depth')
            z2 = self.detections[idx2].get('z_depth')
            if z1 is not None and z2 is not None:
                avg_local_z = (z1 + z2) / 2.0
                return self.pixels_to_mm(dist_px, image_shape, distance_mm_override=avg_local_z)

    def get_depth_map_image(self, target_shape: Tuple[int, int] = None, original_image: np.ndarray = None) -> np.ndarray:
        """Genera una visualización del mapa de profundidad actual usando el visualizador."""
        if self.depth_map is None:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        return viz.visualize_depth_map(self.depth_map, target_shape=target_shape, original_image=original_image)

        # 1. Metodo Base: Tamaño de Referencia Local (Ancho conocido de la tiza)
        if not self.use_fixed_depth and self.known_width_mm and self.known_width_mm > 0:
            if idx1 < len(self.contours) and idx2 < len(self.contours):
                 _, _, w1, _ = cv2.boundingRect(self.contours[idx1])
                 _, _, w2, _ = cv2.boundingRect(self.contours[idx2])
                 avg_px = (w1 + w2) / 2.0
                 if avg_px > 0:
                     return dist_px * (self.known_width_mm / avg_px)

        # Metodo Fallback: Pinhole Global
        adjusted_dist_px = max(0, dist_px + self.metrology_offset_px)
        return self.pixels_to_mm(adjusted_dist_px, image_shape)

    def draw_results(self, image: np.ndarray, draw_classes: bool = False) -> np.ndarray:
        lines_to_draw = []
        shape = image.shape
        for idx1, idx2, dist_px, p1, p2 in self.distances:
            dist_mm = self.get_mm_distance_for_pair(dist_px, idx1, idx2, shape)
            text = f"{dist_mm:.1f}mm" if dist_mm > 0 else f"{dist_px:.0f}px"
            lines_to_draw.append((p1, p2, text))
            
        # En modos estáticos, ocultar profundidad de objetos sin pareja (evita ruido de 351mm etc)
        display_detections = self.detections
        static_modes = ["VERTICAL", "HORIZONTAL", "LATERALES_4", "LATERALES_2"]
        if self.pos_mode in static_modes:
            display_detections = []
            for det in self.detections:
                d = det.copy()
                if not d.get('is_standardized', False):
                    d['z_depth'] = None
                display_detections.append(d)

        img_out = viz.draw_contours_and_labels(image, self.contours, display_detections, draw_classes)
        img_out = viz.draw_distance_lines(img_out, lines_to_draw)
        return img_out

    def _calculate_pair_distance(self, pair):
        i, j = pair
        c_i, c_j = self.contours[i], self.contours[j]
        box_i, box_j = cv2.boundingRect(c_i), cv2.boundingRect(c_j)
        overlap_metrics = geom.check_horizontal_overlap(box_i, box_j)
        if not overlap_metrics: return (i, j, float('inf'), None, None)
        ci_y, cj_y = (box_i[1] + box_i[3]/2), (box_j[1] + box_j[3]/2)
        top, bottom = (c_i, c_j) if ci_y < cj_y else (c_j, c_i)
        dist, p1, p2 = geom.calculate_vertical_distance(top, bottom, overlap_metrics)
        return (i, j, dist, p1, p2)

    def calculate_distances(self, image_shape: Tuple[int, int] = None, validation_dt: float = None):
        self.distances = []
        if len(self.contours) < 2: return
        pairs = [(i, j) for i in range(len(self.contours)) for j in range(i+1, len(self.contours))]
        if not pairs: return
        candidates = []
        for pair in pairs:
            # FILTRADO DE CARGUE: Ignorar detecciones validadas como ruido por profundidad
            if self.detections[pair[0]].get('is_noise') or self.detections[pair[1]].get('is_noise'):
                continue
                
            res = self._calculate_pair_distance(pair)
            if res[2] != float('inf'): candidates.append(res)
        candidates.sort(key=lambda x: x[2])
        final_distances = []
        for cand in candidates:
            _, _, dist_px_val, p1, p2 = cand # Rename to avoid confusion
            cand_x = p1[0]
            cand_y_range = (min(p1[1], p2[1]), max(p1[1], p2[1]))
            conflict = False
            for existing in final_distances:
                _, _, _, ex_p1, ex_p2 = existing
                ex_x = ex_p1[0]
                ex_y_range = (min(ex_p1[1], ex_p2[1]), max(ex_p1[1], ex_p2[1]))
                if abs(cand_x - ex_x) < 50:
                    overlap_y = max(0, min(cand_y_range[1], ex_y_range[1]) - max(cand_y_range[0], ex_y_range[0]))
                    if overlap_y > 10:
                        conflict = True
                        break
            if not conflict: final_distances.append(cand)
        self.distances = final_distances
        
        # --- RE-CALIBRACIÓN POR REGLAS DE POSICIÓN (RANKING RELATIVO) ---
        if self.use_pos_rules and self.pos_mode != "IA":
            # 1. Agrupar Detecciones por Proximidad en X (Columnas Lógicas)
            # Priorizamos las parejas ya identificadas por el motor de distancias
            paired_indices = set()
            logical_entities = []
            
            # Incorporar parejas geométricas primero
            for p in self.distances:
                idx1, idx2 = p[0], p[1]
                paired_indices.add(idx1)
                paired_indices.add(idx2)
                avg_z = (self.detections[idx1].get('z_depth', 0) + self.detections[idx2].get('z_depth', 0)) / 2.0
                logical_entities.append({'indices': [idx1, idx2], 'avg_z': avg_z})
            
            # Agrupar huérfanos por proximidad en X (más tolerante para laterales)
            unprocessed_orphans = [i for i in range(len(self.detections)) if i not in paired_indices]
            
            while unprocessed_orphans:
                base_idx = unprocessed_orphans.pop(0)
                base_det = self.detections[base_idx]
                M = cv2.moments(base_det['contour'])
                bx = M["m10"] / M["m00"] if M["m00"] > 0 else 0
                
                current_group = [base_idx]
                to_remove = []
                for idx in unprocessed_orphans:
                    other_det = self.detections[idx]
                    Mo = cv2.moments(other_det['contour'])
                    ox = Mo["m10"] / Mo["m00"] if Mo["m00"] > 0 else 0
                    
                    # Umbral aumentado a 100px para tolerar inclinación lateral y linterna
                    if abs(bx - ox) < 100: 
                        current_group.append(idx)
                        to_remove.append(idx)
                
                for r_idx in to_remove:
                    unprocessed_orphans.remove(r_idx)
                
                avg_z = sum(self.detections[i].get('z_depth', 0) for i in current_group) / len(current_group)
                logical_entities.append({'indices': current_group, 'avg_z': avg_z})
            
            # 2. Ordenar Entes por proximidad (Ranking)
            logical_entities.sort(key=lambda x: x['avg_z'], reverse=True)
            
            # 3. Asignar Profundidades Estándar
            if self.pos_mode == "VERTICAL":
                lat_rules = self.position_rules.get("VERTICAL_DOBLE", [780, 1500])
            elif self.pos_mode in ["LATERALES_4", "LATERALES_2"]:
                lat_rules = self.position_rules.get(self.pos_mode, [610, 810])
            else: # HORIZONTAL
                lat_rules = [self.position_rules.get("HORIZONTAL", 1150)]

            for i, ent in enumerate(logical_entities):
                # Si hay más objetos detectados que reglas definidas, NO estandarizar el resto
                if i < len(lat_rules):
                    std_z = lat_rules[i]
                    for idx in ent['indices']:
                        self.detections[idx]['z_depth'] = std_z
                        self.detections[idx]['is_standardized'] = True
                        if len(ent['indices']) == 1: self.detections[idx]['is_orphan'] = True
                else:
                    # Objetos fuera de ranking mantienen su profundidad IA real
                    for idx in ent['indices']:
                        self.detections[idx]['is_standardized'] = False

            else: # HORIZONTAL
                std_z = self.position_rules.get("HORIZONTAL", 1150)
                for p in self.distances:
                    self.detections[p[0]]['z_depth'] = std_z
                    self.detections[p[1]]['z_depth'] = std_z
                    self.detections[p[0]]['is_standardized'] = True
                    self.detections[p[1]]['is_standardized'] = True

        # Lógica de Control Predictivo
        if image_shape and self.distances:
            # Usar la mejor distancia (la menor detectada, idealmente vidrio-molde)
            best_pair = self.distances[0]
            dist_px = best_pair[2]
            
            # Obtener distancia real en mm
            dist_mm = self.get_mm_distance_for_pair(dist_px, best_pair[0], best_pair[1], image_shape)
            
            # Cálculo de Velocidad (v = delta_d / delta_t)
            current_time = time.time()
            
            # A. Modo Manual / Validación (el usuario define el tiempo transcurrido)
            if validation_dt is not None and validation_dt > 0:
                if self.prev_dist_mm is not None:
                    dd = self.prev_dist_mm - dist_mm
                    self.current_velocity_mm_s = dd / validation_dt
                else:
                    self.current_velocity_mm_s = 0.0
            
            # B. Modo Automático (tiempo real)
            elif self.prev_time is not None:
                dt = current_time - self.prev_time
                # Filtrar saltos de tiempo muy grandes (ej. pausas, lag)
                if dt > 0 and dt < 1.0: 
                    # Si el vidrio cae, la distancia disminuye. Delta D positivo implica velocidad de caída.
                    # d_prev (may) - d_curr (men) = positivo
                    if self.prev_dist_mm is not None:
                        dd = self.prev_dist_mm - dist_mm
                        self.current_velocity_mm_s = dd / dt
                else:
                    self.current_velocity_mm_s = 0.0 # Reiniciar si pasa mucho tiempo
            
            # Actualizar estado previo
            self.prev_time = current_time
            self.prev_dist_mm = dist_mm
            
            # Calcular Distancia de Frenado
            self.calculate_braking_distance()
            
            # Decisión de Setpoint:
            # 1. Impulso: Si vamos muy lento, volver a 600 aunque estemos cerca.
            # 2. Frenado: Si hay buena velocidad y estamos en la distancia de frenado, bajar a 540.
            if self.current_velocity_mm_s < self.min_recovery_velocity_mm_s:
                self.recommended_setpoint = self.work_setpoint
            elif dist_mm <= self.braking_distance_mm:
                self.recommended_setpoint = self.approach_setpoint
            else:
                self.recommended_setpoint = self.work_setpoint
        else:
            # Si no hay mediciones, conservar estado o reiniciar de forma segura?
            # Por seguridad, si perdemos tracking, no cambiamos setpoint abruptamente, 
            # pero reseteamos velocidad
            self.current_velocity_mm_s = 0.0
            self.prev_time = None
            self.prev_dist_mm = None

    def set_camera_params(self, distance_mm: float, focal_length_mm: float = 4.3, sensor_height_mm: float = 4.5, max_depth_limit_mm: float = 2337.0, x_window: List[float] = None):
        self.cam_distance_mm = distance_mm
        self.cam_focal_length_mm = focal_length_mm
        self.cam_sensor_height_mm = sensor_height_mm
        self.max_depth_limit_mm = max_depth_limit_mm
        if x_window:
            self.camera_x_window = x_window

    def calibrate_with_depth_map(self, image_height_px):
        if not self.contours or not self.detections: return
        
        h_map, w_map = (0, 0)
        is_metric = getattr(self.depth_engine, 'is_metric', False)
        avg_const = None

        if self.depth_map is not None:
            h_map, w_map = self.depth_map.shape
            
            if self.use_background_anchoring:
                # MODO 1: AUTO-FONDO (Anclaje al fondo del horno)
                # El punto más lejano detectado por la IA se mapea a los 2337mm (fondo del horno)
                valid_vals = self.depth_map[self.depth_map > 0]
                if valid_vals.size > 0:
                    if is_metric:
                        # DepthAnything V2: Valor MÁXIMO es el más lejano
                        max_val = np.max(valid_vals)
                        avg_const = self.max_depth_limit_mm / max_val
                    else:
                        # Otros: Valor MÍNIMO es el más lejano
                        min_val = np.min(valid_vals)
                        avg_const = self.max_depth_limit_mm * min_val
                    
                    print(f"--- ANCLAJE AL FONDO OK (Fondo Ref: {self.max_depth_limit_mm}mm) ---")
                    self.depth_error_count = 0 # Reset error count on success
                else:
                    self.depth_error_count += 1
            else:
                self.depth_error_count = 0

        # --- PREPARACIÓN DE CANDIDATOS PARA EMPAREJAMIENTO RELATIVO ---
        candidates_to_match = []
        for det in self.detections:
            cnt = det.get('contour')
            if cnt is None: continue
            
            # 1. Calculamos profundidad base (IA o Fija)
            if self.use_fixed_depth:
                z_raw = self.cam_distance_mm
            else:
                cx_local, cy_local = self._get_contour_center(cnt)
                val = self._get_depth_average(cx_local, cy_local)
                if val > 0:
                    if avg_const:
                        z_raw = (val * avg_const) if is_metric else (avg_const / val)
                    else:
                        h_m, w_m = self.depth_map.shape
                        c_val = self.depth_map[h_m//2, w_m//2]
                        z_raw = self.cam_distance_mm * (val / c_val) if is_metric and c_val > 0 else self.cam_distance_mm
                else:
                    z_raw = self.cam_distance_mm

            # 2. Registramos posicion Global X
            cx, cy = self._get_contour_center(cnt)
            gx = self._get_global_x(cx, w_map)
            
            det['z_raw'] = (z_raw * self.depth_factor) + self.depth_bias_mm
            det['global_x'] = gx
            candidates_to_match.append(det)

        # 3. EJECUTAR EMPAREJAMIENTO POR RANKING (Jerarquia de Piezas)
        # En lugar de rechazar por valor absoluto, asignamos por cercania relativa
        self.geometry_validator.match_detections_by_hierarchy(candidates_to_match, self.loading_id)
        
        # 4. APLICACIÓN DE Z_TARGET (Anclaje de Metrologia)
        for det in candidates_to_match:
            if not det.get('is_noise', False):
                # Usamos el z_target como ancla para evitar fluctuaciones de la IA en la medida final
                det['z_depth'] = det.get('z_target', det['z_raw'])
            else:
                det['z_depth'] = None


    def get_depth_map_image(self, target_shape=None, original_image=None):
        return viz.visualize_depth_map(self.depth_map, target_shape, original_image)

    def pixels_to_mm(self, pixels: float, image_shape: Tuple[int, int, int], distance_mm_override: float = None) -> float:
        dist = distance_mm_override if distance_mm_override is not None else self.cam_distance_mm
        calibrated_dist = (dist * self.depth_factor) + self.depth_bias_mm if distance_mm_override is None else dist
        h_px = min(image_shape[0], image_shape[1]) 
        return geom.pixels_to_mm_pinhole(pixels, h_px, calibrated_dist, self.cam_focal_length_mm, self.cam_sensor_height_mm)

    def _get_global_x(self, local_x_px: float, image_width: int) -> float:
        """Convierte pixel X local de la camara a milimetros globales en el horno."""
        x_min, x_max = self.camera_x_window
        return x_min + (local_x_px / image_width) * (x_max - x_min)

class RoboflowAnalyzer(BaseAnalyzer):
    def __init__(self, api_key: str, model_id: str):
        super().__init__()
        print(f"Loading AI Detector: {model_id}...")
        self.client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=api_key)
        self.model_id = model_id

    def analyze(self, image: np.ndarray, task_type='general', view_depth: bool = False, validation_dt: float = None) -> np.ndarray:
        if self.depth_engine is not None:
            self.depth_map = self.depth_engine.predict_depth(image)
            if view_depth: return self.get_depth_map_image(target_shape=image.shape, original_image=image)

        fd, temp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        cv2.imwrite(temp_path, image)
        try: results = self.client.infer(temp_path, model_id=self.model_id)
        finally: 
            if os.path.exists(temp_path): os.remove(temp_path)
            
        self.contours, self.detections = [], []
        if 'predictions' in results:
            for pred in results['predictions']:
                class_name = pred.get('class', 'unknown')
                confidence = pred.get('confidence', 0.0)
                if confidence < self.ai_confidence_threshold:
                    continue
                pts = [[int(p['x']), int(p['y'])] for p in pred.get('points', [])]
                if pts:
                    cnt = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                else:
                    x, y, w, h = pred['x'], pred['y'], pred['width'], pred['height']
                    cnt = np.array([[[int(x-w/2), int(y-h/2)]], [[int(x+w/2), int(y-h/2)]], [[int(x+w/2), int(y+h/2)]], [[int(x-w/2), int(y+h/2)]]], dtype=np.int32)
                self.contours.append(cnt)
                self.detections.append({'class': class_name, 'confidence': confidence, 'contour': cnt})

        # FILTRADO DE BUSQUEDA (ROI DINAMICO): Ignorar lo que esta fuera de las zonas SQL
        if self.loading_id:
            valid_indices = [i for i, cnt in enumerate(self.contours) if self._is_contour_in_loading_rois(cnt, image.shape)]
            self.contours = [self.contours[i] for i in valid_indices]
            self.detections = [self.detections[i] for i in valid_indices]
            if len(valid_indices) < len(self.contours):
                logging.info(f"ROI Dinamico: Se descartaron {len(self.contours) - len(valid_indices)} detecciones fuera de zona.")

        if task_type == 'resistencias':
             self.contours.sort(key=lambda c: cv2.boundingRect(c)[0])
             return self.draw_results(image, draw_classes=True)
        else:
            self.calibrate_with_depth_map(image.shape[0])
            self.calculate_distances(image.shape, validation_dt=validation_dt)
            return self.draw_results(image)

    def get_roi(self, image: np.ndarray, padding: int = 20) -> np.ndarray:
        return viz.get_roi_crop(image, self.contours, padding)

class ContourAnalyzer(BaseAnalyzer):
    def __init__(self):
        super().__init__()
        print("Iniciando Analyzer con procesamiento de imagen tradicional...")

    def create_combined_mask(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, _, _ = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l_channel)
        _, mask = cv2.threshold(cl, 225, 255, cv2.THRESH_BINARY)
        mask[0:int(mask.shape[0]*0.05), :] = 0
        return mask

    def process_mask(self, mask: np.ndarray) -> np.ndarray:
        kernel = np.ones((5, 5), np.uint8)
        cleaned = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        return cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    def find_contours_traditional(self, processed_mask: np.ndarray):
        contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 500: continue
            x, y, w, h = cv2.boundingRect(cnt)
            if (float(area) / (w * h)) > 0.6 and (0.2 < (w/h) < 5.0): valid.append(cnt)
        valid.sort(key=cv2.contourArea, reverse=True)
        self.contours = valid

    def analyze(self, image: np.ndarray, return_intermediates=False, validation_dt: float = None) -> np.ndarray:
        mask = self.create_combined_mask(image)
        p_mask = self.process_mask(mask)
        self.find_contours_traditional(p_mask)
        
        # FILTRADO DE BUSQUEDA (ROI DINAMICO): Hidratacion de coordenadas preventivas
        if self.loading_id:
            self.contours = [cnt for cnt in self.contours if self._is_contour_in_loading_rois(cnt, image.shape)]
            self.detections = [{'class': 'tiza', 'contour': cnt} for cnt in self.contours]
            
        self.calculate_distances(image.shape, validation_dt=validation_dt)
        res_img = self.draw_results(image)
        return (res_img, mask, p_mask) if return_intermediates else res_img

class RTDETRAnalyzer(BaseAnalyzer):
    def __init__(self, model_path: str):
        super().__init__()
        if RTDETR is None: raise ImportError("Ultralytics not found.")
        self.model = RTDETR(model_path)

    def analyze(self, image: np.ndarray, conf_threshold: float = 0.5, validation_dt: float = None) -> np.ndarray:
        results = self.model(image, conf=conf_threshold, verbose=False)
        self.contours = []
        if results:
            res = results[0]
            if res.masks is not None:
                for seg in res.masks.xy:
                    if len(seg) > 0: self.contours.append(seg.reshape(-1, 1, 2).astype(np.int32))
            elif res.boxes is not None:
                for box in res.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box[:4])
                    self.contours.append(np.array([[[x1, y1]],[[x2, y1]],[[x2, y2]],[[x1, y2]]], dtype=np.int32))
                    
        # FILTRADO DE BUSQUEDA (ROI DINAMICO)
        if self.loading_id:
            self.contours = [cnt for cnt in self.contours if self._is_contour_in_loading_rois(cnt, image.shape)]
            self.detections = [{'class': 'tiza', 'contour': cnt} for cnt in self.contours]

        self.contours.sort(key=cv2.contourArea, reverse=True)
        self.calculate_distances(image.shape, validation_dt=validation_dt)
        return self.draw_results(image)