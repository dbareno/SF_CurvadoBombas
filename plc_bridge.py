"""
Puente de Comunicación Modbus TCP para PLC:
Este script actúa como un intermediario entre la API de Visión (IA) y el PLC de la planta.

Lógica:
1. Lee los resultados de la IA desde el endpoint /vision/latest (off_list).
2. Se conecta al PLC mediante Modbus TCP.
3. Mapea los nombres de las resistencias a direcciones de memoria M (Coils).
4. Escribe el estado (True/False) en el PLC para el control físico de las resistencias.
"""
import time
import requests
import logging
from pymodbus.client import ModbusTcpClient
from pymodbus.exceptions import ModbusException

# Configuración del servidor API de Visión (Donde la IA reporta)
VISION_API_URL = "http://localhost:8310/vision/latest"
POLL_INTERVAL_SEC = 10 # Frecuencia de lectura (segundos)

# Configuración del PLC
PLC_IP = "[IP_ADDRESS]" # Cambiar por la IP real del PLC
PLC_PORT = "[IP_PORT]"        # Puerto Modbus TCP por defecto

# Mapeo de resistencias (strings devueltos por la IA) a direcciones Modbus (Coils/Registros M)
# Modificar los valores numéricos (0, 1, 2...) por la dirección Coil real mapeada a los registros M libres del PLC.
PLC_MAPPING = {
    "IZQ_TECHO_A": 0,    # M0.0
    "IZQ_TECHO_B": 1,    # M0.1
    "IZQ_TECHO_C": 2,    # M0.2
    "CEN_TECHO": 3,      # M0.3
    "DER_TECHO_C": 4,    # M0.4
    "DER_TECHO_B": 5,    # M0.5
    "DER_TECHO_A": 6,    # M0.6
    "IZQ_FRENTE": 7,     # M0.7
    "CEN_FRENTE": 8,     # M1.0
    "DER_FRENTE": 9,     # M1.1
    "IZQ_FONDO": 10,     # M1.2
    "CEN_FONDO": 11,     # M1.3
    "DER_FONDO": 12,     # M1.4
    "IZQ_PUERTA": 13,    # M1.5
    "DER_PUERTA": 14    # M1.6
}

# Configuración de logs para ver en consola
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def update_plc(client, off_list):
    """
    Toma la lista de resistencias que la IA decide APAGAR y sincroniza las Coils del PLC.
    """
    for res_name, modbus_address in PLC_MAPPING.items():
        try:
            # Lógica:
            # Si el string está en "off_list", significa que hay que APAGAR la resistencia -> False (0 logic)
            # Si NO está en "off_list", entonces debe estar ENCENDIDA -> True (1 logic)
            # NOTA: Cambia "True" y "False" si la lógica de relés/contactores está invertida.
            valor_a_escribir = False if res_name in off_list else True
            
            # Escribir en un Coil del PLC usando la Función Modbus 05 (Write Single Coil)
            response = client.write_coil(modbus_address, valor_a_escribir)
            
            if response.isError():
                logger.error(f"Error escribiendo en dirección {modbus_address} ({res_name})")
            else:
                estado_str = "APAGADA (0)" if not valor_a_escribir else "ENCENDIDA (1)"
                logger.debug(f"Resistencia {res_name} (Coil: {modbus_address}) -> {estado_str}")
                
        except ModbusException as e:
            logger.error(f"Excepción Modbus al escribir {res_name}: {e}")

def main():
    logger.info(f"Iniciando puente Modbus TCP. Conectando al PLC en {PLC_IP}:{PLC_PORT}...")
    
    # Iniciar cliente Modbus TCP
    client = ModbusTcpClient(PLC_IP, port=PLC_PORT)
    
    if not client.connect():
        logger.error("No se pudo conectar al PLC. Verifica la IP, puerto, ping y el cable de red.")
        return

    logger.info("¡Conectado al PLC Modbus exitosamente! Iniciando ciclo de monitoreo...")

    try:
        while True:
            try:
                # 1. Hacer pooling al servidor web de Visión (IA) 
                response = requests.get(VISION_API_URL, timeout=2)
                
                if response.status_code == 200:
                    data = response.json()
                    
                    # Lista de resistencias que la IA detectó como necesarias para apagar
                    off_list = data.get("off_list", [])
                    
                    # Si alguna resistencia se manda apagar, hacer un log informativo
                    if off_list:
                        logger.info(f"IA dictamina apagar estas resistencias: {off_list}")
                    
                    # 2. Enviar esta información directamente a memoria M (Coils) del PLC
                    if client.connected:
                        update_plc(client, off_list)
                    else:
                        logger.warning("Se perdió conexión con TCP PLC, intentando reconectar...")
                        client.connect()
                else:
                    logger.warning(f"La API de Visión respondió con un error HTTP: {response.status_code}")
                    
            except requests.exceptions.RequestException as e:
                logger.error(f"No hay respuesta de Visión (API de Inteligencia Artificial apagada o inalcanzable).")
            except Exception as e:
                logger.error(f"Error principal inesperado en bucle PLC: {e}")
                
            # Descansar hasta la próxima lectura
            time.sleep(POLL_INTERVAL_SEC)
            
    except KeyboardInterrupt:
        logger.info("Ciclo interrumpido manualmente por el usuario. Deteniendo comunicación.")
    finally:
        logger.info("Cerrando conexión de red Modbus con el PLC...")
        client.close()

if __name__ == "__main__":
    main()
