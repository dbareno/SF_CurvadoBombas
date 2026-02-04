import torch
import cv2
import numpy as np

class MidasDepthEstimator:
    def __init__(self, model_type="MiDaS_small"):
        """
        Initialize MiDaS model.
        model_type options: "MiDaS_small" (fastest), "DPT_Hybrid" (more accurate), "DPT_Large" (most accurate)
        """
        self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        print(f"Loading MiDaS ({model_type}) on {self.device}...")
        
        try:
            # Force reload to ensure dependencies are met if cached incorrectly
            self.midas = torch.hub.load("intel-isl/MiDaS", model_type, trust_repo=True)
        except Exception as e:
            print(f"Error loading from torch.hub: {e}")
            print("Attempting to load from local cache if available...")
            self.midas = torch.hub.load("intel-isl/MiDaS", model_type, source='local')

        self.midas.to(self.device)
        self.midas.eval()
        
        # Load Transforms
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        if model_type == "MiDaS_small":
            self.transform = midas_transforms.small_transform
        else:
            self.transform = midas_transforms.dpt_transform

    def predict_depth(self, image: np.ndarray) -> np.ndarray:
        """
        Returns a relative inverse depth map (values are arbitrary, higher = closer).
        """
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(img_rgb).to(self.device)

        with torch.no_grad():
            prediction = self.midas(input_batch)
            
            # Resize to original image resolution
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        return prediction.cpu().numpy()

    def get_metric_depth(self, image: np.ndarray, known_distance_mm: float, ref_point: tuple = None) -> np.ndarray:
        """
        Returns an estimated metric depth map in mm.
        Requires one known distance at a reference point (x, y) to calibrate scale.
        If ref_point is None, uses the center of the image.
        
        Formula:
        Distance = C / Prediction
        C = KnownDistance * Prediction_at_Ref
        """
        relative_depth_map = self.predict_depth(image)
        
        h, w = relative_depth_map.shape
        if ref_point is None:
            ref_x, ref_y = w // 2, h // 2
        else:
            ref_x, ref_y = ref_point
            
        # Clamp coordinates
        ref_x = max(0, min(w-1, int(ref_x)))
        ref_y = max(0, min(h-1, int(ref_y)))
        
        pred_at_ref = relative_depth_map[ref_y, ref_x]
        
        # Avoid division by zero
        if pred_at_ref <= 0: pred_at_ref = 0.0001
        
        # Calculate calibration constant
        # relative_depth ~ 1 / distance
        # distance = scale / relative_depth
        # scale = distance * relative_depth
        
        scale_factor = known_distance_mm * pred_at_ref
        
        # Metric Depth Map (mm) = scale / relative_depth_map
        # Avoid div by zero in map
        safe_relative = relative_depth_map.copy()
        safe_relative[safe_relative <= 0] = 0.0001
        
        metric_depth_map_mm = scale_factor / safe_relative
        
        return metric_depth_map_mm, relative_depth_map
