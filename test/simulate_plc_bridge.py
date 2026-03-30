import socket
import time

# --- CONFIGURACIÓN ---
PLC_IP = "127.0.0.1"
PLC_PORT = 10002
STATION_ID = 1  # <--- REVISA ESTO EN COMMGR. Si no funciona, prueba con 0.

def calcular_lrc(lista_bytes):
    """Calcula el checksum LRC para Modbus ASCII"""
    suma = sum(lista_bytes) & 0xFF
    lrc = (0x100 - suma) & 0xFF
    return lrc

def generar_trama(id_esclavo, funcion, direccion, encender):
    """Genera la cadena ASCII exacta: : [ID][FC][ADDR][DATA][LRC] \r\n"""
    valor = 0xFF00 if encender else 0x0000
    
    # Construimos el cuerpo en bytes para calcular el LRC
    cuerpo = [
        id_esclavo,
        funcion,
        (direccion >> 8) & 0xFF,
        direccion & 0xFF,
        (valor >> 8) & 0xFF,
        valor & 0xFF
    ]
    
    lrc = calcular_lrc(cuerpo)
    
    # Convertimos a string Hexadecimal
    cadena_hex = "".join(f"{b:02X}" for b in cuerpo)
    trama_final = f":{cadena_hex}{lrc:02X}\r\n"
    return trama_final.encode('ascii')

def enviar_comando(sock, id_m, estado):
    """Calcula, envía y espera respuesta del PLC"""
    # M0 es 2048 (0x0800). Entonces M101 es 2048 + 101 = 2149
    direccion = 2048 + id_m
    trama = generar_trama(STATION_ID, 5, direccion, estado)
    
    accion = "ON" if estado else "OFF"
    print(f"M{id_m} (Dir {direccion}) -> {accion}...", end=" ", flush=True)
    
    try:
        # Limpiar basura del buffer
        sock.setblocking(False)
        try:
            while sock.recv(1024): pass
        except:
            pass
        sock.setblocking(True)

        # Enviar y recibir
        sock.sendall(trama)
        sock.settimeout(1.0)
        respuesta = sock.recv(1024)
        print(f"OK! [{respuesta.decode().strip()}]")
        return True
    except socket.timeout:
        print("TIMEOUT (El PLC no responde)")
        return False
    except Exception as e:
        print(f"ERROR: {e}")
        return False

def main():
    print(f"Conectando a {PLC_IP}:{PLC_PORT}...")
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.connect((PLC_IP, PLC_PORT))
        print("¡Conectado!\n")

        # --- ACCIÓN: APAGAR M101 HASTA M114 ---
        print("Iniciando limpieza de marcas M101-M114...")
        for i in range(101, 115):
            enviar_comando(s, i, False)
            time.sleep(0.05) # Delay para no saturar el simulador

        print("\nTarea finalizada.")

    except Exception as e:
        print(f"No se pudo conectar: {e}")
    finally:
        s.close()

if __name__ == "__main__":
    main()