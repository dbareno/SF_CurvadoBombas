import cv2
import os
import numpy as np

# Configuración de la fuente de video
RTSP_URL = "rtsp://admin:Sm4rt2023@192.168.2.229:554/Streaming/Channels/101"

def redimensionar_para_pantalla(imagen, ancho_max=1800):
    """Redimensiona la imagen si excede el ancho máximo sugerido para el monitor 1440p."""
    alto, ancho = imagen.shape[:2]
    if ancho > ancho_max:
        proporcion = ancho_max / ancho
        return cv2.resize(imagen, (ancho_max, int(alto * proporcion)), interpolation=cv2.INTER_AREA)
    return imagen

def realizar_zoom_digital(coordenadas=None):
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
    cap = cv2.VideoCapture(RTSP_URL)

    if not cap.isOpened():
        print("Error: No se pudo conectar al flujo RTSP.")
        return

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Ventanas redimensionables
    cv2.namedWindow("Zoom Final", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Camara Principal", cv2.WINDOW_NORMAL)

    print("\n" + "="*40)
    print(" CONFIGURACIÓN DE ZOOM (Limpio - Sin post-procesado)")
    print("="*40)

    while True:
        if coordenadas:
            # Validar y recortar frames
            ret, frame = cap.read()
            if not ret: break
            
            h_max, w_max = frame.shape[:2]
            x, y, w, h = coordenadas
            
            # Ajustar coordenadas si se salen del tamaño de la cámara (1920x1080)
            x = max(0, min(x, w_max - 1))
            y = max(0, min(y, h_max - 1))
            w = min(w, w_max - x)
            h = min(h, h_max - y)

            if w <= 0 or h <= 0:
                print(f"Error: Coordenadas invalidas para una camara de {w_max}x{h_max}")
                break

            print(f"Zoom Activo: {x, y, w, h} en camara de {w_max}x{h_max}")
            cv2.resizeWindow("Zoom Final", 2300, 1300)
            
            while True:
                ret, frame = cap.read()
                if not ret: break
                
                # Recorte puro
                recorte = frame[y:y+h, x:x+w]
                
                # Redimensionado Basico (INTER_LINEAR es el estandar mas limpio/neutro)
                zoom_digital = cv2.resize(recorte, (2300, 1300), interpolation=cv2.INTER_LINEAR)
                
                cv2.imshow("Zoom Final", zoom_digital)
                if cv2.waitKey(1) & 0xFF == 27: 
                    cv2.destroyWindow("Zoom Final")
                    break
            coordenadas = None

        else:
            ret, frame = cap.read()
            if not ret: break

            frame_vista = redimensionar_para_pantalla(frame)
            cv2.imshow("Camara Principal", frame_vista)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                roi = cv2.selectROI("Seleccione el area (ENTER)", frame_vista, fromCenter=False)
                xv, yv, wv, hv = roi
                if wv > 0 and hv > 0:
                    factor = frame.shape[1] / frame_vista.shape[1]
                    x, y, w, h = int(xv*factor), int(yv*factor), int(wv*factor), int(hv*factor)
                    
                    cv2.resizeWindow("Zoom Final", 1920, 1080)
                    while True:
                        ret_z, frame_z = cap.read()
                        if not ret_z: break
                        rec = frame_z[y:y+h, x:x+w]
                        z_dig = cv2.resize(rec, (2300, 1300), interpolation=cv2.INTER_LINEAR)
                        cv2.imshow("Zoom Final", z_dig)
                        if cv2.waitKey(1) & 0xFF == 27:
                            cv2.destroyWindow("Zoom Final")
                            break
            elif key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    #coordenadas=(x, y, ancho, alto)
    realizar_zoom_digital(coordenadas=(820, 730, 850, 520))
