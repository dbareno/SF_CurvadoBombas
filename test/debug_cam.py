import cv2

def test_cameras():
    print("Buscando cámaras disponibles (Rango extendido 0-10)...")
    
    found = False
    for i in range(10):
        print(f"Probando índice {i}...", end=" ", flush=True)
        cap = cv2.VideoCapture(i)
        
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"--> [ÉXITO] Cámara detectada en índice {i}!")
                found = True
                cap.release()
                break
            else:
                print("Abierta pero no entrega imagen.")
                cap.release()
        else:
            print("No disponible.")
            
    if not found:
        print("\n[!] No se detectó ninguna cámara. Revisa el interruptor físico o los permisos de privacidad de Windows.")
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_cameras()
