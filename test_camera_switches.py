"""
Script de Prueba de Integración (Cámara + Switches):
Prueba "Todo en Uno" para el sistema del panel de control.

Funcionalidad:
1. Conecta a la cámara del panel (IP específica).
2. Captura video en tiempo real.
3. Ejecuta el 'SwitchStateAnalyzer' en cada frame.
4. Calcula y muestra los FPS (cuadros por segundo) para medir rendimiento.
5. Dibuja los recuadros de estado (ON/OFF) sobre el video en vivo.
Ideal para validar la detección en el entorno real antes de desplegar.
"""
import cv2
import sys
import os
import time

# Add current directory to path to allow imports if running from root
sys.path.append(os.getcwd())

from src.functions.camera_connector import get_rpi_stream_connection
from src.functions.switch_detector import SwitchStateAnalyzer

def main():
    # IP Configuration - same as in test_camera.py
    ip = "172.16.20.74"
    
    print(f"Iniciando prueba de integración: Cámara ({ip}) + Detección de Switches")
    print("-----------------------------------------------------------------------")
    
    # 1. Connect to Camera
    print("Conectando a la cámara...")
    cam = get_rpi_stream_connection(ip)
    
    if not cam:
        print("ERROR: No se pudo conectar a la cámara.")
        return

    # 2. Initialize Switch Analyzer
    print("Inicializando analizador de switches...")
    analyzer = SwitchStateAnalyzer()
    
    print("Sistema listo. Presiona 'q' para salir.")
    
    fps_start_time = time.time()
    frame_count = 0
    fps = 0
    
    try:
        while True:
            # 3. Get Frame
            ret, frame = cam.get_frame()
            if not ret:
                print("Error al recibir frame. Reintentando...")
                time.sleep(0.1)
                continue
            
            # 4. Detect Switches
            # Validamos que el frame no sea None o vacío
            if frame is not None and frame.size > 0:
                try:
                    # Detect
                    switches = analyzer.detect_switches(frame)
                    
                    # Draw Results
                    result_frame = analyzer.draw_results(frame, switches)
                    
                    # Add FPS info to frame
                    frame_count += 1
                    if time.time() - fps_start_time >= 1.0:
                        fps = frame_count / (time.time() - fps_start_time)
                        frame_count = 0
                        fps_start_time = time.time()
                    
                    cv2.putText(result_frame, f"FPS: {fps:.1f}", (10, 30), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Add switch count info
                    cv2.putText(result_frame, f"Switches: {len(switches)}", (10, 70), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    
                    # 5. Display
                    cv2.imshow("Deteccion de Switches en Tiempo Real", result_frame)
                    
                except Exception as e:
                    print(f"Error durante el procesamiento del frame: {e}")
                    # En caso de error, mostramos el frame original al menos
                    cv2.imshow("Deteccion de Switches en Tiempo Real", frame)
            
            # Exit control
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nDetenido por el usuario.")
    finally:
        print("Cerrando recursos...")
        cam.release()
        cv2.destroyAllWindows()
        print("Finalizado.")

if __name__ == "__main__":
    main()
