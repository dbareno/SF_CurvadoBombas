"""
PUENTE DE COMUNICACIÓN MONGODB -> PLC (MODBUS ASCII VÍA SOCKETS)
DISEÑO ROBUSTO CON CONTROL DE CAMBIOS DE ESTADO

Este script actúa como un daemon que:
1. Consulta continuamente MongoDB para obtener la última decisión de la IA.
2. Solo envía comandos al PLC si detecta que la decisión ha CAMBIADO (evita saturación).
3. Utiliza Modbus ASCII mediante sockets puros para compatibilidad con Delta DVP.
"""

import socket
import time
import os
import sys
import logging

# Añadir el directorio raíz al path para poder importar desde src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

# Importamos el conector nativo de MongoDB del proyecto
from src.functions.mongo_connector import MongoConnector

# --- CONFIGURACIÓN ---
POLL_INTERVAL_SEC = 10  # Frecuencia de consulta a MongoDB
PLC_IP = "127.0.0.1"
PLC_PORT = 10002
STATION_ID = 1  

# MAPEAMIENTO FÍSICO: ID de IA -> Número de Marca M
PLC_MAPPING = {
    "IZQ_TECHO_A": 100, "IZQ_TECHO_B": 101, "IZQ_TECHO_C": 102,
    "CEN_TECHO": 103,   "DER_TECHO_C": 104, "DER_TECHO_B": 105, "DER_TECHO_A": 106,
    "IZQ_FRENTE": 107,  "CEN_FRENTE": 108,  "DER_FRENTE": 109,
    "IZQ_FONDO": 110,   "CEN_FONDO": 111,   "DER_FONDO": 112,
    "IZQ_PUERTA": 113,  "DER_PUERTA": 114
}

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [PLC-BRIDGE-MONITOR] - %(message)s')
logger = logging.getLogger(__name__)

# --- MEMORIA INTERNA ---
ultimo_off_list_procesado = None # Para detectar cambios reales

def calcular_lrc(lista_bytes):
    suma = sum(lista_bytes) & 0xFF
    lrc = (0x100 - suma) & 0xFF
    return lrc

def generar_trama_ascii(id_esclavo, funcion, direccion_modbus, estado):
    valor = 0xFF00 if estado else 0x0000
    cuerpo = [id_esclavo, funcion, (direccion_modbus>>8)&0xFF, direccion_modbus&0xFF, (valor>>8)&0xFF, valor&0xFF]
    lrc = calcular_lrc(cuerpo)
    cadena_hex = "".join(f"{b:02X}" for b in cuerpo)
    return f":{cadena_hex}{lrc:02X}\r\n".encode('ascii')

def enviar_modbus_socket(sock, id_m, estado_encendido):
    direccion = 2048 + id_m  # Base Delta DVP
    trama = generar_trama_ascii(STATION_ID, 5, direccion, estado_encendido)
    try:
        sock.sendall(trama)
        sock.settimeout(0.3)
        sock.recv(1024) # Recibimos respuesta pero no la bloqueamos
        return True
    except:
        return False

def main():
    global ultimo_off_list_procesado
    logger.info("Puente de Control Iniciado. Escuchando MongoDB...")
    
    try:
        mongo = MongoConnector()
        if not mongo.client:
            logger.error("No se pudo iniciar conexión con MongoDB. Abortando.")
            return
    except Exception as e:
        logger.error(f"Error de inicialización: {e}")
        return

    while True:
        try:
            # Consultamos la base de datos
            doc = mongo.get_last_document({})
            if not doc:
                logger.warning("Base de datos vacía. Esperando...")
                time.sleep(POLL_INTERVAL_SEC)
                continue

            current_off_list = doc.get("off_list", [])
            ts = doc.get("iso_time", "N/A")

            # 1. ¿Ha cambiado la decisión desde la última vez?
            if current_off_list == ultimo_off_list_procesado:
                # No hay cambios, no saturamos el PLC
                time.sleep(POLL_INTERVAL_SEC)
                continue

            # 2. Hay cambio: Actualizamos PLC
            logger.info("*" * 50)
            logger.info(f"NUEVA DECISIÓN DETECTADA [{ts}]")
            logger.info(f"Ristencias a apagar: {current_off_list if current_off_list else 'NINGUNA'}")
            logger.info("*" * 50)

            # Escribir comandos mediante socket
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(2.0)
                s.connect((PLC_IP, PLC_PORT))
                
                for res_id, m_number in PLC_MAPPING.items():
                    # Definimos el nuevo estado lógico
                    deberia_estar_encendido = False if res_id in current_off_list else True
                    
                    # Enviamos
                    exito = enviar_modbus_socket(s, m_number, deberia_estar_encendido)
                    if not exito:
                        logger.warning(f"Error enviando comando para M{m_number}")
                
            # 3. Guardamos el estado procesado
            ultimo_off_list_procesado = current_off_list.copy()
            logger.info("PLC sincronizado con éxito.")

        except Exception as e:
            logger.error(f"Falla en el ciclo de monitoreo: {e}. Reintentando...")
            time.sleep(2)
        
        time.sleep(POLL_INTERVAL_SEC)

if __name__ == "__main__":
    main()
