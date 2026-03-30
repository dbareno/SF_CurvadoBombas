import sys
import os
sys.path.append(os.getcwd())
try:
    print("Testing src.functions.camera_connector...")
    import src.functions.camera_connector
    print("CC_OK")
    print("Testing src.functions.analyzer...")
    import src.functions.analyzer
    print("ANALYZER_OK")
    print("Testing chalk_mapping...")
    import chalk_mapping
    print("MAPPING_OK")
    print("Testing mobile_app...")
    import mobile_app
    print("MOBILE_OK")
except Exception as e:
    print(f"FAIL: {e}")
    import traceback
    traceback.print_exc()
