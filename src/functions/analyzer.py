import cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Tuple, List

# Try importing ultralytics for Option B
try:
    from ultralytics import RTDETR
except ImportError:
    RTDETR = None

class BaseAnalyzer:
    def __init__(self):
        self.contours = []
        self.distances = []

    def _calculate_pair_distance(self, pair: Tuple[int, int]) -> Tuple[int, int, float, tuple, tuple]:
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

    def calculate_distances(self):
        self.distances = []
        if len(self.contours) < 2: return
        
        pairs = [(i, j) for i in range(len(self.contours)) for j in range(i+1, len(self.contours))]
        
        if not pairs: return

        candidates = []
        for pair in pairs:
            res = self._calculate_pair_distance(pair)
            if res[2] != float('inf'):
                candidates.append(res)
        
        # Filtrar distancias ilógicas (ej. muy grandes) si es necesario
        # o priorizar la menor distancia vertical encontrada de forma razonable (ej. < 300px)
        
        # Filtro de "Única coincidencia por eje vertical".
        # Si dos pares se solapan en X, nos quedamos con el que tenga menor distancia vertical
        candidates.sort(key=lambda x: x[2])
        
        final_distances = []
        
        for cand in candidates:
            # Check overlap with already accepted pairs
            _, _, dist, p1, p2 = cand
            cand_x = p1[0] 
            
            conflict = False
            for existing in final_distances:
                _, _, existing_dist, ex_p1, ex_p2 = existing
                ex_x = ex_p1[0]
                
                # Si están muy cerca en X (ej. 50px), compiten por la misma columna
                if abs(cand_x - ex_x) < 50:
                    conflict = True
                    break
            
            if not conflict:
                final_distances.append(cand)
                
        self.distances = final_distances

    def draw_results(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            img_contours = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_contours = image.copy()

        # Dibujar contornos
        cv2.drawContours(img_contours, self.contours, -1, (255, 0, 0), 2)

        # Dibujar líneas de distancia
        for _, _, dist, p1, p2 in self.distances:
            cv2.line(img_contours, p1, p2, (0, 0, 255), 2) # Roja para resaltar
            midpoint = ((p1[0] + p2[0])//2, (p1[1] + p2[1])//2)
            # Fondo para texto
            (tw, th), _ = cv2.getTextSize(f"{dist:.1f}px", cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_contours, (midpoint[0], midpoint[1] - th - 5), (midpoint[0] + tw, midpoint[1] + 5), (0,0,0), -1)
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

class ContourAnalyzer(BaseAnalyzer):
    def __init__(self):
        super().__init__()
        print("Iniciando Analyzer con procesamiento de imagen tradicional...")
        self.threshold_value = 127 
        self.max_value = 255

    def create_combined_mask(self, image: np.ndarray) -> np.ndarray:
        """
        Genera una máscara usando el espacio de color LAB.
        """
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l_channel)
        
        # Threshold estricto para "Blanco Puro".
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
        contours, _ = cv2.findContours(
            processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_contours = []
        min_area = 500
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            
            x, y, w, h = cv2.boundingRect(cnt)
            rect_area = w * h
            extent = float(area) / rect_area
            aspect_ratio = float(w) / h
            
            if extent > 0.6 and (0.2 < aspect_ratio < 5.0):
                valid_contours.append(cnt)
        
        valid_contours.sort(key=cv2.contourArea, reverse=True)
        self.contours = valid_contours

    def find_missing_partners(self, image: np.ndarray):
        if not self.contours:
            return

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
            search_y1 = 0
            search_y2 = H
            
            roi_l = l_clahe[search_y1:search_y2, search_x1:search_x2]
            _, roi_mask = cv2.threshold(roi_l, l_threshold_lenient, 255, cv2.THRESH_BINARY)
            
            kernel = np.ones((3, 3), np.uint8)
            roi_mask = cv2.morphologyEx(roi_mask, cv2.MORPH_OPEN, kernel, iterations=1)
            
            roi_contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for sub_cnt in roi_contours:
                area = cv2.contourArea(sub_cnt)
                if area < 300: continue
                
                sub_cnt_global = sub_cnt.copy()
                sub_cnt_global[:, 0, 0] += search_x1
                sub_cnt_global[:, 0, 1] += search_y1
                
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
                    rect_area = sw * sh
                    extent = float(area) / rect_area
                    if extent > 0.4: 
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
        # Run inference
        results = self.model(image, conf=conf_threshold, verbose=False)
        
        self.contours = []
        if results:
            result = results[0]
            # Priority: Segmentation Masks
            if result.masks is not None:
                for seg in result.masks.xy:
                    if len(seg) > 0:
                        cnt = seg.reshape(-1, 1, 2).astype(np.int32)
                        self.contours.append(cnt)
            # Fallback: Bounding Boxes
            elif result.boxes is not None:
                for box in result.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box[:4])
                    cnt = np.array([[[x1, y1]],[[x2, y1]],[[x2, y2]],[[x1, y2]]], dtype=np.int32)
                    self.contours.append(cnt)
        
        # Sort by area
        self.contours.sort(key=cv2.contourArea, reverse=True)
        
        # Calculate distances logic (reused from Base)
        self.calculate_distances()
        
        res_img = self.draw_results(image)
        
        if return_intermediates:
            # RT-DETR doesn't have same intermediate masks, so we return dummies or None
            # Returning res_img as "mask" and "processed_mask" dummy for now to avoid breaking core.py visualization
            return res_img, np.zeros_like(image[:,:,0]), np.zeros_like(image[:,:,0])
            
        return res_img

try:
    from inference_sdk import InferenceHTTPClient
except ImportError:
    InferenceHTTPClient = None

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

    def analyze(self, image: np.ndarray, return_intermediates=False) -> np.ndarray:
        # Roboflow client expects file path or numpy array (if supported properly by sdk locally or via encoding)
        # The infer method typically takes a file path or URL. Passing numpy array directly might require "infer_from_numpy" or similar if supported,
        # but standardized way is often sending the image file content or path.
        # Alternatively, for simplicity, we can save temp frame if needed, but let's try direct inference if supported or handle it.
        # Checking docs: client.infer(image, ...) where image can be path. For numpy, we might need a workaround or check support.
        # efficient way: cv2.imencode -> base64 or temp file.
        
        # Quick temp file approach to ensure compatibility
        import tempfile
        import os
        
        # Save temp image
        fd, temp_path = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)
        cv2.imwrite(temp_path, image)
        
        try:
            results = self.client.infer(temp_path, model_id=self.model_id)
        finally:
            os.remove(temp_path)
            
        self.contours = []
        
        # Parse results
        # Expected format: {'predictions': [{'x':..., 'y':..., 'width':..., 'height':..., 'points': [...]}, ...]}
        if 'predictions' in results:
            for pred in results['predictions']:
                # If segmentation 'points' exist
                if 'points' in pred and len(pred['points']) > 0:
                    pts = []
                    for p in pred['points']:
                        pts.append([int(p['x']), int(p['y'])])
                    cnt = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                    self.contours.append(cnt)
                else:
                    # Fallback to bbox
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