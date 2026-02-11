"""
Script de Prueba de Cámara (Solo Video):
Valida la conexión con la cámara Raspberry Pi y la calidad del stream de video.

Funcionalidad:
1. Conecta a la IP de la cámara usando 'camera_connector'.
2. Muestra el video en tiempo real en una ventana.
3. Graba el video recibido en la carpeta 'saved_video' con marca de tiempo.
Sirve para verificar encuadre, enfoque y estabilidad de la red sin ejecutar ningún análisis pesado.
"""
import cv2
import os
import datetime
from src.functions.camera_connector import get_rpi_stream_connection

"""
En la raspberry el comando que se debe ejecutar previamente para liberar el puerto y activar la camara es:
rpicam-vid -t 0 --codec h264 --inline -l -o tcp://0.0.0.0:5310
"""

def main():
    ip = "172.16.50.224"
    print(f"Probando conexión a la cámara en {ip}...")
    
    cam = get_rpi_stream_connection(ip)
    
    if cam:
        print("Cámara conectada. Presiona 'q' para salir.")
        
        # Prepare for recording
        output_dir = "saved_video"
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"recording_{timestamp}.avi")
        out = None

        while True:
            ret, frame = cam.get_frame()
            if not ret:
                print("Error al leer frame (stream interrumpido o finalizado).")
                break
            
            # Initialize VideoWriter once we have the frame size
            if out is None:
                height, width = frame.shape[:2]
                # 'XVID' is a widely supported codec for .avi
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                # Assuming ~20 FPS, adjust if known
                out = cv2.VideoWriter(output_path, fourcc, 20.0, (width, height))
                print(f"Iniciando grabación en: {output_path}")

            # Write frame to video
            out.write(frame)

            cv2.imshow("Prueba Camara Raspberry Pi", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        if out:
            out.release()
            print("Guardado finalizado.")
            
        cam.release()
        cv2.destroyAllWindows()
    else:
        print("No se pudo conectar a la cámara.")

if __name__ == "__main__":
    main()


