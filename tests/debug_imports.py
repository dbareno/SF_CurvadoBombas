
try:
    import torch
    print("torch OK")
except ImportError as e:
    print(f"torch FAILED: {e}")

try:
    import cv2
    print("cv2 OK")
except ImportError as e:
    print(f"cv2 FAILED: {e}")

try:
    import numpy
    print("numpy OK")
except ImportError as e:
    print(f"numpy FAILED: {e}")

try:
    import timm
    print("timm OK")
except ImportError as e:
    print(f"timm FAILED: {e}")

try:
    from src.functions.depth_estimator import DepthEstimator
    print("DepthEstimator Class Import OK")
except ImportError as e:
    print(f"DepthEstimator Class Import FAILED: {e}")
    import traceback
    traceback.print_exc()
