"""
Módulo de Estimación de Profundidad:
Encapsula diferentes modelos de Inteligencia Artificial para Monocular Depth Estimation.
Su función es estimar qué tan lejos está cada píxel de la cámara basándose solo en una imagen 2D.

Modelos Soportados:
- Depth Anything V2 (Carga vía Transformers/HuggingFace)
- ZoeDepth (Métrico)
- MiDaS (Relativo)
"""
import torch
import cv2
import numpy as np
import os

# --- PARCHEO DE COMPATIBILIDAD (timm 1.0+) ---
try:
    import timm
    from timm.layers import DropPath
    import timm.models.vision_transformer as vit
    if not hasattr(vit, 'DropPath'):
        vit.DropPath = DropPath
    import timm.models.layers as layers
    if not hasattr(layers, 'DropPath'):
        layers.DropPath = DropPath
except Exception:
    pass
# ---------------------------------------------

class DepthEstimator:
    def __init__(self, model_type="DepthAnythingV2_ViT_L"):
        """
        Motor de Profundidad optimizado para Depth Anything V2.
        Eliminado soporte legado para MiDaS y ZoeDepth.
        """
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        self.model_type = model_type
        # Depth Anything V2 en su implementación de Transformers/HF suele ser proporcional a la profundidad
        self.is_metric = True 
        
        print(f"--- Inicializando Depth Anything V2 ({model_type}) en {self.device} ---")
        
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            
            # Mapeo de modelos soportados
            hf_mapping = {
                "DepthAnythingV2_ViT_S": "depth-anything/Depth-Anything-V2-Small-hf",
                "DepthAnythingV2_ViT_B": "depth-anything/Depth-Anything-V2-Base-hf",
                "DepthAnythingV2_ViT_L": "depth-anything/Depth-Anything-V2-Large-hf"
            }
            
            model_id = hf_mapping.get(model_type, "depth-anything/Depth-Anything-V2-Large-hf")
            print(f"Cargando desde Hugging Face: {model_id}")
            
            self.image_processor = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id)
            
        except Exception as e:
            print(f"ERROR CRÍTICO: No se pudo cargar Depth Anything V2: {e}")
            raise e

        self.model.to(self.device).eval()

    def predict_depth(self, image: np.ndarray) -> np.ndarray:
        """
        Obtiene el mapa de profundidad relativo usando Depth Anything V2.
        """
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Procesamiento vía Transformers
        from PIL import Image
        pil_img = Image.fromarray(img_rgb)
        
        inputs = self.image_processor(images=pil_img, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            prediction = outputs.predicted_depth
            
            # Interpolación bicúbica al tamaño original
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
            
            depth_map = prediction.cpu().numpy()
        
        # Refinamiento Universal de Bordes (Opcional pero recomendado)
        try:
            # Normalizar para el filtro guiado
            d_min, d_max = depth_map.min(), depth_map.max()
            d_norm = ((depth_map - d_min) / (d_max - d_min + 1e-6) * 255).astype(np.uint8)
            
            # Usar la imagen original como guía para preservar bordes
            if hasattr(cv2, 'ximgproc'):
                refined = cv2.ximgproc.guidedFilter(guide=image, src=d_norm, radius=10, eps=100)
                # Des-normalizar
                return (refined.astype(np.float32) / 255.0) * (d_max - d_min) + d_min
            else:
                return depth_map
                
        except Exception:
            return depth_map

    def get_metric_depth(self, image: np.ndarray, known_distance_mm: float, ref_point: tuple = None) -> np.ndarray:
        """
        Convierte la profundidad relativa a métrica (mm) usando un punto de referencia conocido.
        Depth Anything es relativo (disparidad inversa), por lo que:
        Distancia = Escala / Profundidad_Predicha
        """
        depth_map = self.predict_depth(image)
        h, w = depth_map.shape
        rx, ry = (w//2, h//2) if ref_point is None else ref_point
        
        # Obtener valor en el punto de referencia
        pred_at_ref = depth_map[int(ry), int(rx)]
        if pred_at_ref <= 0: pred_at_ref = 0.0001

        # Calcular factor de escala: Scale = Distancia_Real * Valor_Predicho
        scale = known_distance_mm * pred_at_ref
        
        # Evitar división por cero
        safe_d = np.maximum(depth_map, 0.0001)
        
        # Mapa en mm = Escala / Mapa_Predicho
        depth_mm = scale / safe_d
        
        return depth_mm, depth_map
