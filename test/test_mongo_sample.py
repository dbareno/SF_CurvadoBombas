import sys
import os
import datetime
import time

# Añadir el directorio raíz al path para poder importar desde src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.functions.mongo_connector import MongoConnector

def test_upload_sample():
    print("--- Probando Carga de Ejemplo a MongoDB ---")
    
    # 1. Inicializar Conector
    try:
        mongo = MongoConnector()
        if not mongo.client:
            print("ERROR: No se pudo establecer conexión con MongoDB. Verifica el host y el archivo .env.")
            return
    except Exception as e:
        print(f"ERROR al inicializar MongoConnector: {e}")
        return

    # 2. Definir Documento de Ejemplo (Simulando una decisión de la IA)
    now_ts = time.time()
    sample_document = {
        "timestamp": now_ts,
        "iso_time": datetime.datetime.fromtimestamp(now_ts).isoformat(),
        "camera_id": "TEST_CAM_01",
        "status_msg": "PRUEBA DE CARGA MANUAL",
        "off_list": ["IZQ_TECHO_A", "DER_FRENTE"],
        "num_chalks": 2,
        "metrics": {
            "avg_velocity_mm_s": 0.25,
            "max_velocity_mm_s": 0.30,
            "depth_failsafe": False
        },
        "extra_data": {
            "target_setpoint": 540,
            "phase": "TEST_DEBUG",
            "notes": "Generado por script de prueba"
        }
    }

    # 3. Insertar Documento
    print(f"Subiendo documento de prueba a la colección: {os.getenv('MONGO_COLLECTION', 'DecisionesCurvado')}...")
    success = mongo.insert_single_document(sample_document)

    if success:
        print("OK - CARGA EXITOSA: El documento ya debería estar visible en MongoDB Compass.")
        print(f"ID del documento (aprox): {sample_document['iso_time']}")
    else:
        print("ERROR - FALLO EN LA CARGA: Revisa los logs de error.")

if __name__ == "__main__":
    test_upload_sample()
