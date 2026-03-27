"""
PUENTE MODBUS - MODO ESCÁNER (Buscando al PLC)
- Prueba puerto 10002.
- Prueba IDs: 0 y 1.
- Prueba Direcciones: 0 y 2048.
"""

import time
import logging
from pymodbus.client import ModbusTcpClient

PLC_IP = "127.0.0.1"
PLC_PORT = 10002

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [AUTO-SCAN] - %(message)s')
logger = logging.getLogger(__name__)

def test_write(client, address, unit):
    """Intenta escribir y retorna True si el PLC respondió."""
    try:
        # Probamos escribir con la función 15 (múltiples) que es más tolerante
        response = client.write_coils(address, [True], slave=unit)
        if not response.isError():
            return True
    except:
        pass
    return False

def main():
    logger.info(f"Iniciando escaneo de PLC en {PLC_IP}:{PLC_PORT}...")
    client = ModbusTcpClient(PLC_IP, port=PLC_PORT, timeout=3)
    
    if not client.connect():
        logger.error("No se pudo conectar al puerto 10002.")
        return

    # Combinaciones a probar
    scan_configs = [
        {"id": 1, "offset": 2048, "desc": "Estándar Delta (ID 1, Offset 2048)"},
        {"id": 0, "offset": 2048, "desc": "Broadcast Delta (ID 0, Offset 2048)"},
        {"id": 1, "offset": 0,    "desc": "Mapeo Directo (ID 1, Offset 0)"},
        {"id": 0, "offset": 0,    "desc": "Mapeo Directo (ID 0, Offset 0)"},
    ]

    while True:
        for config in scan_configs:
            logger.info(f"Buscando PLC: {config['desc']}...")
            if test_write(client, config['offset'], config['id']):
                logger.info(f"¡ÉXITO! El PLC respondió en ID {config['id']} con Dirección {config['offset']}")
                
                # Una vez encontrado, nos quedamos en este modo
                while True:
                    logger.info(f"Simulando encendido de M0 en {config['desc']}...")
                    client.write_coils(config['offset'], [True], slave=config['id'])
                    time.sleep(2)
                    logger.info(f"Simulando apagado de M0...")
                    client.write_coils(config['offset'], [False], slave=config['id'])
                    time.sleep(2)
            else:
                logger.warning(f"Sin respuesta en {config['desc']}. Probando siguiente...")
        
        logger.info("Ciclo de escaneo terminado sin éxito. Reintentando en 5 segundos...")
        time.sleep(5)

if __name__ == "__main__":
    main()
