"""
Estimador de Profundidad (MiDaS):
Encapsula el modelo de Inteligencia Artificial 'MiDaS' (Monocular Depth Estimation).
Su función es estimar qué tan lejos está cada píxel de la cámara basándose solo en una imagen 2D.

Lógica:
- Carga el modelo de redes neuronales (PyTorch).
- predict_depth: Recibe una imagen RGB y devuelve una matriz (mapa de calor) donde valores altos significan "cerca" y bajos "lejos".
- get_metric_depth: Intenta convertir ese mapa abstracto a milímetros reales si se le da una referencia de distancia conocida.
"""
import torch
import cv2
import numpy as np
import os

class MidasDepthEstimator:
    def __init__(self, model_type="MiDaS_small"):
        """
        Inicialización del modelo MiDaS.
        Opciones de model_type: "MiDaS_small" (más rápido), "DPT_Hybrid" (más preciso), "DPT_Large" (máxima precisión)
        """
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        print(f"Loading MiDaS ({model_type}) on {self.device}...")
        
        try:
            #Primer intento: carga estándar desde torch.hub (requiere internet)
            self.midas = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
            self.midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        except Exception as e:
            print(f"Error loading from torch.hub: {e}")
            local_path = os.path.join(os.getcwd(), "intel-isl", "MiDaS")
            
            if os.path.exists(local_path):
                 print(f"Attempting to load from local path: {local_path}...")
                 try:
                     self.midas = torch.hub.load(local_path, model_type, source='local')
                     self.midas_transforms = torch.hub.load(local_path, "transforms", source='local')
                 except Exception as local_e:
                     print(f"Local load failed: {local_e}")
                     raise local_e
            else:
                 print("Local MiDaS repository not found. Depth estimation will be unavailable.")
                 raise e

        self.midas.to(self.device)
        self.midas.eval()
        
        #Selección de la transformación adecuada
        if model_type == "MiDaS_small":
            self.transform = self.midas_transforms.small_transform
        else:
            self.transform = self.midas_transforms.dpt_transform

    def predict_depth(self, image: np.ndarray, use_flip_aug: bool = True) -> np.ndarray:
        """
        Retorna un mapa de profundidad relativa inversa en float32.
        """
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        #1. Preparación del batch
        input_batch = self.transform(img_rgb).to(self.device)
        
        if use_flip_aug:
            img_flipped = cv2.flip(img_rgb, 1)
            input_flip = self.transform(img_flipped).to(self.device)
            input_batch = torch.cat([input_batch, input_flip], dim=0)

        with torch.no_grad():
            prediction = self.midas(input_batch)
            
            #2. Redimensionamiento
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze(1)

            if use_flip_aug:
                pred_normal = prediction[0]
                pred_flipped = torch.flip(prediction[1], dims=[1])
                prediction = (pred_normal + pred_flipped) / 2.0
            else:
                prediction = prediction.squeeze()

        depth_map = prediction.cpu().numpy()
        
        #3. Refinamiento Seguro
        try:
            if hasattr(cv2, 'ximgproc'):
                #Uso de filtro guiado si está disponible la versión contrib (mejor calidad)
                d_min, d_max = depth_map.min(), depth_map.max()
                d_norm = ((depth_map - d_min) / (d_max - d_min + 1e-6) * 255).astype(np.uint8)
                refined = cv2.ximgproc.guidedFilter(guide=image, src=d_norm, radius=8, eps=50)
                #Retorno a escala float original
                return (refined.astype(np.float32) / 255.0) * (d_max - d_min) + d_min
            else:
                #Respaldo: Suavizado bilateral para preservar bordes
                return cv2.bilateralFilter(depth_map.astype(np.float32), 9, 75, 75)
        except Exception as e:
            print(f"Refinement failed, returning raw depth: {e}")
            return depth_map

    def get_metric_depth(self, image: np.ndarray, known_distance_mm: float, ref_point: tuple = None) -> np.ndarray:
        """
        Retorna un mapa de profundidad métrica estimado en mm.
        Requiere una distancia conocida en un punto de referencia para calibrar la escala.
        Si ref_point es None, usa el centro de la imagen.
        """
        relative_depth_map = self.predict_depth(image)
        
        h, w = relative_depth_map.shape
        if ref_point is None:
            ref_x, ref_y = w // 2, h // 2
        else:
            ref_x, ref_y = ref_point
            
        #Limitación de las coordenadas
        ref_x = max(0, min(w-1, int(ref_x)))
        ref_y = max(0, min(h-1, int(ref_y)))
        
        pred_at_ref = relative_depth_map[ref_y, ref_x]
        
        #Evitar división por cero
        if pred_at_ref <= 0: pred_at_ref = 0.0001
        
        #Cálculo de la constante de calibración
        scale_factor = known_distance_mm * pred_at_ref
        
        #Mapa de profundidad métrica (mm) = escala / mapa_de_profundidad_relativa
        safe_relative = relative_depth_map.copy()
        safe_relative[safe_relative <= 0] = 0.0001
        
        metric_depth_map_mm = scale_factor / safe_relative
        
        return metric_depth_map_mm, relative_depth_map
