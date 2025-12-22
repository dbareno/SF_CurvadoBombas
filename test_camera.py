import cv2
from src.functions.camera_connector import get_rpi_stream_connection

def main():
    ip = "172.16.50.181"
    print(f"Probando conexión a la cámara en {ip}...")
    
    cam = get_rpi_stream_connection(ip)
    
    if cam:
        print("Cámara conectada. Presiona 'q' para salir.")
        while True:
            ret, frame = cam.get_frame()
            if not ret:
                print("Error al leer frame (stream interrumpido o finalizado).")
                break
            
            cv2.imshow("Prueba Camara Raspberry Pi", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cam.release()
        cv2.destroyAllWindows()
    else:
        print("No se pudo conectar a la cámara.")

if __name__ == "__main__":
    main()
