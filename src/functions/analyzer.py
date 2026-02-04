import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple, List

# Try importing ultralytics for Option B
try:
    from ultralytics import RTDETR
except ImportError:
    RTDETR = None

# Try importing inference_sdk for Roboflow
try:
    from inference_sdk import InferenceHTTPClient
except ImportError:
    InferenceHTTPClient = None

# Try importing Midas
try:
    from src.functions.depth_estimator import MidasDepthEstimator
except ImportError:
    MidasDepthEstimator = None

class BaseAnalyzer:
    def __init__(self):
        self.contours = []
        self.distances = []
        self.known_width_mm = None # Known physical width of the object for auto-calibration
        self.midas = None
        self.midas_depth_map = None 

    def initialize_midas(self):
        if MidasDepthEstimator:
            try:
                print("Initializing MiDaS Depth Estimator...")
                self.midas = MidasDepthEstimator(model_type="MiDaS_small")
            except Exception as e:
                print(f"Failed to load MiDaS: {e}")
                self.midas = None
        else:
            print("MidasDepthEstimator module not found.")

    def set_reference_width(self, width_mm: float):
        """
        Set the known physical width of the object (Tiza) in mm.
        This allows calculating distance even if objects are at different depths,
        assuming all objects have the same physical width.
        """
        self.known_width_mm = width_mm
        print(f"Reference Width Set: {width_mm}mm")

    def get_mm_distance_for_pair(self, dist_px: float, idx1: int, idx2: int, image_height: int) -> float:
        """
        Calculate mm distance trying Reference Scale first, then Pinhole Model (Fixed or MiDaS).
        """
        # Method 1: Reference Object Width (Depth invariant-ish)
        if self.known_width_mm is not None and self.known_width_mm > 0:
            # Get width of both objects
            _, _, w1, _ = cv2.boundingRect(self.contours[idx1])
            _, _, w2, _ = cv2.boundingRect(self.contours[idx2])
            
            # Use average width of the pair to determine local scale
            avg_w_px = (w1 + w2) / 2.0
            if avg_w_px > 0:
                scale = self.known_width_mm / avg_w_px # mm per pixel
                return dist_px * scale

        # Method 2: MiDaS Depth (Variable Depth)
        if self.midas_depth_map is not None and hasattr(self, 'cam_distance_mm'):
            # Calculate local depth for this pair
            # Get centroids
            M1 = cv2.moments(self.contours[idx1])
            cx1 = int(M1["m10"] / M1["m00"]) if M1["m00"] != 0 else 0
            cy1 = int(M1["m01"] / M1["m00"]) if M1["m00"] != 0 else 0
            
            M2 = cv2.moments(self.contours[idx2])
            cx2 = int(M2["m10"] / M2["m00"]) if M2["m00"] != 0 else 0
            cy2 = int(M2["m01"] / M2["m00"]) if M2["m00"] != 0 else 0
            
            mid_x = (cx1 + cx2) // 2
            mid_y = (cy1 + cy2) // 2
            
            # Get relative inverse depth at midpoint
            h_map, w_map = self.midas_depth_map.shape
            mid_x = max(0, min(w_map-1, mid_x))
            mid_y = max(0, min(h_map-1, mid_y))
            
            local_val = self.midas_depth_map[mid_y, mid_x]
            
            # Calibration: We assume self.cam_distance_mm is accurate for the CENTER of the image
            center_val = self.midas_depth_map[h_map//2, w_map//2]
            
            if local_val > 0 and center_val > 0:
                # relative_depth ~ 1/distance
                # local_dist / center_dist = center_val / local_val
                # local_dist = center_dist * (center_val / local_val)
                
                local_distance_mm = self.cam_distance_mm * (center_val / local_val)
                
                # Now use Pinhole with LOCAL distance
                return self.pixels_to_mm(dist_px, image_height, distance_mm_override=local_distance_mm)

        # Method 3: Fixed Camera Distance (Global depth assumption)
        return self.pixels_to_mm(dist_px, image_height)


    def draw_results(self, image: np.ndarray, draw_classes: bool = False) -> np.ndarray:
        if len(image.shape) == 2:
            img_contours = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_contours = image.copy()
            
        h, w = img_contours.shape[:2]

        # Dibujar contornos
        cv2.drawContours(img_contours, self.contours, -1, (255, 0, 0), 2)

        # Draw Classes if requested (For Resistencias)
        if draw_classes and hasattr(self, 'detections'):
            for det in self.detections:
                 label = det.get('class', '')
                 if not label: continue
                 
                 # Find center of contour for label
                 cnt = det['contour']
                 M = cv2.moments(cnt)
                 if M["m00"] != 0:
                     cX = int(M["m10"] / M["m00"])
                     cY = int(M["m01"] / M["m00"])
                 else:
                     x, y, w, h = cv2.boundingRect(cnt)
                     cX, cY = x + w//2, y + h//2
                     
                 # Color based on state (ON/OFF guess)
                 color = (0, 255, 0)
                 if "OFF" in label.upper():
                     color = (0, 0, 255)
                 elif "ON" in label.upper():
                     color = (0, 255, 0)
                 else:
                     color = (255, 255, 0)

                 cv2.putText(img_contours, label, (cX - 20, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


        # Dibujar líneas de distancia
        for idx1, idx2, dist, p1, p2 in self.distances:
            cv2.line(img_contours, p1, p2, (0, 0, 255), 2) # Roja para resaltar
            midpoint = ((p1[0] + p2[0])//2, (p1[1] + p2[1])//2)
            
            # Prepare Text
            text_str = f"{dist:.0f}px"
            
            # Calculate distance in mm (handling variable depth if known_width_mm is set)
            dist_mm = self.get_mm_distance_for_pair(dist, idx1, idx2, h)
            
            if dist_mm > 0:
                text_str += f" ({dist_mm:.1f}mm)"

            # Fondo para texto
            (tw, th), _ = cv2.getTextSize(text_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_contours, (midpoint[0], midpoint[1] - th - 5), (midpoint[0] + tw, midpoint[1] + 5), (0,0,0), -1)
            cv2.putText(img_contours, text_str, midpoint,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return img_contours
    def _calculate_pair_distance(self, pair):
        i, j = pair
        
        # Obtener bounding boxes para verificar alineación vertical
        xi, yi, wi, hi = cv2.boundingRect(self.contours[i])
        xj, yj, wj, hj = cv2.boundingRect(self.contours[j])
        
        # Calcular solapamiento horizontal
        start_overlap = max(xi, xj)
        end_overlap = min(xi + wi, xj + wj)
        overlap = end_overlap - start_overlap
        
        min_width = min(wi, wj)
        if overlap < (min_width * 0.5):
            return (i, j, float('inf'), None, None)

        ci_y = yi + hi/2
        cj_y = yj + hj/2
        
        if ci_y < cj_y:
            contour_top = self.contours[i].reshape(-1, 2)
            contour_bottom = self.contours[j].reshape(-1, 2)
        else:
            contour_top = self.contours[j].reshape(-1, 2)
            contour_bottom = self.contours[i].reshape(-1, 2)
            
        max_y_top = np.max(contour_top[:, 1])
        min_y_bottom = np.min(contour_bottom[:, 1])
        
        vertical_distance = min_y_bottom - max_y_top
        
        if vertical_distance < 0: vertical_distance = 0
            
        mid_x = start_overlap + overlap // 2
        p1 = (int(mid_x), int(max_y_top))
        p2 = (int(mid_x), int(min_y_bottom))
        
        return (i, j, float(vertical_distance), p1, p2)

    def normalize_contours_and_classes(self, image_shape):
        """Helper to ensure self.contours and self.classes are populated after specialized analysis."""
        # For legacy logic in calculate_distances which relies on self.contours
        pass

    def calculate_distances(self):
        self.distances = []
        if len(self.contours) < 2: return
        
        pairs = [(i, j) for i in range(len(self.contours)) for j in range(i+1, len(self.contours))]
        
        if not pairs: return

        candidates = []
        for pair in pairs:
            # We enforce vertical analysis for 'Tizas' essentially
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
                
                # Existe conflicto solo si están en la misma columna X Y los segmentos se solapan verticalmente
                if abs(cand_x - ex_x) < 50:
                    # Verificar solapamiento de rangos Y
                    overlap_y = max(0, min(cand_y_range[1], ex_y_range[1]) - max(cand_y_range[0], ex_y_range[0]))
                    if overlap_y > 10: # Si se solapan más de 10px, es la misma medida
                        conflict = True
                        break
            
            if not conflict:
                final_distances.append(cand)
                
        self.distances = final_distances

    def set_camera_params(self, distance_mm: float, focal_length_mm: float = 4.0, sensor_height_mm: float = 3.6):
        """
        Set parameters for converting pixels to millimeters using Pinhole Camera Model.
        
        Args:
            distance_mm: Distance from camera to object (Depth).
            focal_length_mm: Physical focal length of lens.
            sensor_height_mm: Physical height of the sensor.
        """
        self.cam_distance_mm = distance_mm
        self.cam_focal_length_mm = focal_length_mm
        self.cam_sensor_height_mm = sensor_height_mm
        # print(f"Camera Params Set: D={distance_mm}mm, f={focal_length_mm}mm, SensorH={sensor_height_mm}mm")

    def calibrate_with_depth_map(self, image_height_px):
        """
        Uses known reference width of detected objects to calibrate the MiDaS depth map.
        Updates self.cam_distance_mm to represent the 'reference plane' distance more accurately.
        Also stores the estimated Z-depth for each object.
        """
        if not self.contours or self.known_width_mm is None or self.midas_depth_map is None:
            return

        distances = []
        depth_values = []
        
        # Calculate focal length in pixels
        f_px = (self.cam_focal_length_mm * image_height_px) / self.cam_sensor_height_mm
        if f_px == 0: return

        # Get map dimensions
        h_map, w_map = self.midas_depth_map.shape
        
        # Assuming self.detections aligns with self.contours. 
        # RoboflowAnalyzer fills both.
        # We iterate by index to update self.detections if available.

        for i, cnt in enumerate(self.contours):
            # Get geometry
            x, y, w, h = cv2.boundingRect(cnt)
            if w <= 0: continue
            
            # 1. Calculate Metric Distance based on Reference Width (Pinhole inverse)
            dist_mm = (self.known_width_mm * f_px) / w
            
            # Store in detections if possible
            if hasattr(self, 'detections') and i < len(self.detections):
                self.detections[i]['z_depth'] = dist_mm
            
            # 2. Get Depth Value from MiDaS Map at centroid
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                cx = x + w//2
                cy = y + h//2
            
            cx = max(0, min(w_map-1, cx))
            cy = max(0, min(h_map-1, cy))
            
            d_val = self.midas_depth_map[cy, cx]
            
            if d_val > 0:
                distances.append(dist_mm)
                depth_values.append(d_val)
                
        if not distances:
            return
            
        # We need to find a relationship. 
        # The existing logic assumes: distance = const / relative_depth
        # So: const = distance * relative_depth
        
        consts = [d * v for d, v in zip(distances, depth_values)]
        
        # Use median to be robust
        avg_const = np.median(consts)
        
        # 2. Actualizar Distancia Base de la Cámara (Centro)
        center_val = self.midas_depth_map[h_map//2, w_map//2]
        if center_val <= 0: center_val = 0.0001
        
        new_cam_distance = avg_const / center_val
        self.cam_distance_mm = new_cam_distance

        # 3. Retro-alimentar los Z_DEPTH de cada objeto usando el mapa ya calibrado
        # Esto asegura que cosas en el mismo plano tengan la misma Z, 
        # independientemente de pequeñas variaciones en el bounding box.
        if hasattr(self, 'detections'):
            for det in self.detections:
                cnt = det.get('contour')
                if cnt is None: continue
                M = cv2.moments(cnt)
                cx = int(M["m10"] / M["m00"]) if M["m00"] != 0 else 0
                cy = int(M["m01"] / M["m00"]) if M["m00"] != 0 else 0
                cx = max(0, min(w_map-1, cx))
                cy = max(0, min(h_map-1, cy))
                
                local_val = self.midas_depth_map[cy, cx]
                if local_val > 0:
                    # Usamos el avg_const (que es robusto por la mediana) para recalcular cada Z
                    det['z_depth'] = avg_const / local_val
        
        print(f"Auto-Calibration: Updated Camera Distance to {new_cam_distance:.1f}mm based on {len(distances)} objects.")

    def get_depth_map_image(self, target_shape=None):
        """Returns the visualized depth map of the last analysis."""
        if self.midas_depth_map is None:
            return None
            
        d_min = self.midas_depth_map.min()
        d_max = self.midas_depth_map.max()
        d_norm = (self.midas_depth_map - d_min) / (d_max - d_min + 1e-6)
        d_norm = (d_norm * 255).astype(np.uint8)
        
        if target_shape is not None:
             d_norm = cv2.resize(d_norm, (target_shape[1], target_shape[0]))
             
        return cv2.applyColorMap(d_norm, cv2.COLORMAP_MAGMA)

    def draw_results(self, image: np.ndarray, draw_classes: bool = False) -> np.ndarray:
        if len(image.shape) == 2:
            img_contours = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_contours = image.copy()
            
        h, w = img_contours.shape[:2]

        # Dibujar contornos
        cv2.drawContours(img_contours, self.contours, -1, (255, 0, 0), 2)

        # Draw Labels (Classes or Depth)
        if hasattr(self, 'detections'):
            for det in self.detections:
                 cnt = det.get('contour')
                 if cnt is None: continue
                 
                 labels = []
                 if draw_classes:
                    labels.append(det.get('class', ''))
                    
                 # Show Z-Depth if available (from calibrate_with_depth_map)
                 z_depth = det.get('z_depth')
                 if z_depth is not None:
                     labels.append(f"Z:{z_depth:.0f}mm")

                 if not labels: continue
                 
                 label_str = " | ".join(l for l in labels if l)

                 # Find center
                 M = cv2.moments(cnt)
                 if M["m00"] != 0:
                     cX = int(M["m10"] / M["m00"])
                     cY = int(M["m01"] / M["m00"])
                 else:
                     x, y, w, h = cv2.boundingRect(cnt)
                     cX, cY = x + w//2, y + h//2
                     
                 # Color
                 color = (0, 255, 0)
                 if "OFF" in label_str.upper(): color = (0, 0, 255)
                 elif "ON" in label_str.upper(): color = (0, 255, 0)
                 else: color = (255, 255, 0)

                 cv2.putText(img_contours, label_str, (cX - 20, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


        # Dibujar líneas de distancia
        for idx1, idx2, dist, p1, p2 in self.distances:
            cv2.line(img_contours, p1, p2, (0, 0, 255), 2) # Roja para resaltar
            midpoint = ((p1[0] + p2[0])//2, (p1[1] + p2[1])//2)
            
            # Prepare Text
            text_str = f"{dist:.0f}px"
            
            # Calculate distance in mm (handling variable depth if known_width_mm is set)
            dist_mm = self.get_mm_distance_for_pair(dist, idx1, idx2, h)
            
            if dist_mm > 0:
                text_str += f" ({dist_mm:.1f}mm)"

            # Fondo para texto
            (tw, th), _ = cv2.getTextSize(text_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_contours, (midpoint[0], midpoint[1] - th - 5), (midpoint[0] + tw, midpoint[1] + 5), (0,0,0), -1)
            cv2.putText(img_contours, text_str, midpoint,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return img_contours



    def pixels_to_mm(self, pixels: float, image_height_px: int, distance_mm_override: float = None) -> float:
        """
        Convert pixels to mm.
        Formula: Real_Size = (Pixel_Size * Distance) / Focal_Length_Pixels
        Focal_Length_Pixels = (Focal_Length_mm * Image_Height_Pixels) / Sensor_Height_mm
        """
        dist = distance_mm_override if distance_mm_override is not None else getattr(self, 'cam_distance_mm', None)
        
        if dist is None:
            return 0.0
            
        if self.cam_sensor_height_mm <= 0 or self.cam_focal_length_mm <= 0:
            return 0.0
            
        f_px = (self.cam_focal_length_mm * image_height_px) / self.cam_sensor_height_mm
        if f_px == 0: return 0.0
        
        real_mm = (pixels * dist) / f_px
        return real_mm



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
        self.detections = [] # Store detection metadata

    def analyze(self, image: np.ndarray, return_intermediates=False, task_type='general', view_depth: bool = False) -> np.ndarray:
        # Task type: 'general' (Tizas) or 'classification_only' (Resistencias)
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
                # Extract class
                class_name = pred.get('class', 'unknown')
                confidence = pred.get('confidence', 0.0)

                # Geometry
                cnt = None
                if 'points' in pred and len(pred['points']) > 0:
                    pts = []
                    for p in pred['points']:
                        pts.append([int(p['x']), int(p['y'])])
                    cnt = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                else:
                    x = int(pred['x'])
                    y = int(pred['y'])
                    w = int(pred['width'])
                    h = int(pred['height'])
                    x1 = int(x - w/2)
                    y1 = int(y - h/2)
                    x2 = int(x + w/2)
                    y2 = int(y + h/2)
                    cnt = np.array([[[x1, y1]],[[x2, y1]],[[x2, y2]],[[x1, y2]]], dtype=np.int32)
                
                self.contours.append(cnt)
                self.detections.append({'class': class_name, 'confidence': confidence, 'contour': cnt})

        # Logic Branch based on expected usage
        if task_type == 'resistencias':
             self.contours.sort(key=lambda c: cv2.boundingRect(c)[0]) # Sort by x (left to right)
             res_img = self.draw_results(image, draw_classes=True)
        else:
            # Standard (Tizas) - Call calibration
            self.calibrate_with_depth_map(image.shape[0])
            self.contours.sort(key=cv2.contourArea, reverse=True)
            self.calculate_distances()
            res_img = self.draw_results(image, draw_classes=False)
        
        if return_intermediates:
            return res_img, np.zeros_like(image[:,:,0]), np.zeros_like(image[:,:,0])
            
        return res_img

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

    # --- CONFIG ---
    USE_OPTION_B = False # RT-DETR
    USE_OPTION_C = False # Roboflow
    
    # Check args or hardcode for testing
    if len(sys.argv) > 1 and sys.argv[1] == 'roboflow':
        USE_OPTION_C = True
    elif len(sys.argv) > 1 and sys.argv[1] == 'rtdetr':
        USE_OPTION_B = True
    
    MODEL_PATH = "rtdetr.pt" 
    ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "YOUR_API_KEY") 
    ROBOFLOW_MODEL_ID = "horno2/2"
    # --------------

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

    # Analyzer Selection
    analyzer = None
    
    if USE_OPTION_C:
        print(f"Using Option C: Roboflow Analyzer ({ROBOFLOW_MODEL_ID})")
        analyzer = RoboflowAnalyzer(api_key=ROBOFLOW_API_KEY, model_id=ROBOFLOW_MODEL_ID)
        
    elif USE_OPTION_B:
         # Check for model file if Option B is requested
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
            # Traditional
            result_image, mask, processed_mask = analyzer.analyze(image, return_intermediates=True)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"mask_{filename}"), mask)
            cv2.imwrite(os.path.join(OUTPUT_DIR, f"result_{filename}"), result_image)
            print(f"Saved Traditional result for {filename}")