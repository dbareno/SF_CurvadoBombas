"""
Módulo de Detección de Interruptores (Muletillas):
Especializado en analizar el panel de control físico del horno.

Lógica de Funcionamiento:
1. Preprocesamiento: Convierte la imagen a escala de grises y aplica umbralización inversa para encontrar objetos oscuros (las perillas negras) sobre el fondo claro del gabinete.
2. Filtrado: Descarta objetos que no sean interruptores (como luces indicadoras o etiquetas) analizando su color y forma.
3. Estimación de Estado: Calcula la inclinación (ángulo) de la elipse que mejor se ajusta al contorno del interruptor.
   - Vertical (~0°/180°) -> APAGADO
   - Inclinado Derecha (<90°) -> ENCENDIDO
4. Identificación: Asigna nombres a los interruptores basándose en su posición ordenada (fila/columna) en la imagen.
"""
import cv2
import numpy as np
from typing import List, Tuple, Dict
import sys

class SwitchStateAnalyzer:
    def __init__(self):
        print("Iniciando SwitchAnalyzer para detección de estado de interruptores...")
        #Parámetros configurables
        self.min_area = 400  #Reducido para detectar interruptores más pequeños o lejanos
        self.max_area = 10000 #Valor máximo de área
        self.threshold_value = 80 
        
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Convierte la imagen a escala de grises y aplica filtros."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        #Suavizado para reducir ruido
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        return blurred

    def detect_switches(self, image: np.ndarray) -> List[Dict]:
        """
        Detecta los interruptores en la imagen y determina su estado.
        Retorna una lista de diccionarios con la información de cada interruptor detectado.
        """
        gray = self.preprocess_image(image)
        
        #Threshold: Búsqueda de objetos oscuros (interruptores) sobre fondo claro
        #THRESH_BINARY_INV: Píxel > umbral -> 0 (negro), Píxel < umbral -> 255 (blanco)
        #Los objetos oscuros se vuelven blancos en la máscara.
        _, binary = cv2.threshold(gray, self.threshold_value, 255, cv2.THRESH_BINARY_INV)
        
        #Operaciones morfológicas de limpieza
        kernel = np.ones((3,3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        
        #Búsqueda de contornos
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        switches = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                
                aspect_ratio = float(w) / h
                #Filtrado de formas basado en relación de aspecto
                if 0.4 < aspect_ratio < 2.2:
                    
                    #Análisis de color para descartar indicadores verdes
                    roi_color = image[y:y+h, x:x+w]
                    if self.is_green_indicator(roi_color, cnt):
                        continue
                    
                    #Análisis de color para descartar señales amarillas
                    if self.is_yellow_sign(roi_color):
                        continue

                    #Análisis de orientación basado en la forma del contorno
                    angle, tilt = self.get_switch_orientation(cnt)
                    
                    switches.append({
                        'bbox': (x, y, w, h),
                        'center': (x + w//2, y + h//2),
                        'angle': angle,
                        'tilt': tilt,
                        'state': 'Pending', #Se calcula tras el ordenamiento
                        'contour': cnt
                    })
        
        #Ordenamiento (Arriba->Abajo, Izquierda->Derecha)
        #Agrupación por filas de aproximadamente 100px
        switches.sort(key=lambda s: (s['center'][1] // 100, s['center'][0]))
        
        #Asignación de nombres esperada
        switch_names = [
            "Techo Derecho A", "Techo Derecho B", "Techo Derecho C",
            "Techo Centro",
            "Techo Izquierdo C", "Techo Izquierdo B", "Techo Izquierdo A",
            "Fondo Derecho", "Fondo Centro", "Fondo Izquierdo",
            "Frente Derecho", "Frente Centro", "Frente Izquierdo",
            "Puerta Derecha", "Puerta Izquierda",
            "Parrilla Derecha", "Parrilla Izquierda"
        ]

        total_switches = len(switches)
        
        for i, sw in enumerate(switches):
            name = switch_names[i] if i < len(switch_names) else f"Switch {i+1}"
            tilt = sw['tilt']
            
            #Identificación de interruptores especiales (Parrilla)
            is_special = (i >= total_switches - 2) and (total_switches > 2)
            if total_switches == 17:
                is_special = (i >= 15)
            
            state = "Unknown"
            val = 0
            
            if is_special:
                #Lógica especial para Parrilla
                if tilt == "Vertical":
                    state = "OFF"
                    val = 0
                elif tilt == "Left Tilted":
                    state = "ON"
                    val = 1
                elif tilt == "Right Tilted":
                    state = "ON (Intermittent)"
                    val = 1
            else:
                #Lógica general para interruptores estándar
                if tilt == "Vertical":
                    state = "OFF"
                    val = 0
                elif tilt == "Right Tilted":
                    state = "ON"
                    val = 1
                elif tilt == "Left Tilted":
                    state = "OFF"
                    val = 0
            
            sw['state'] = state
            sw['name'] = name
            sw['value'] = val
        
        return switches

    def is_yellow_sign(self, roi_color: np.ndarray) -> bool:
        """Determina si el objeto es una señal amarilla para descartarlo."""
        if roi_color.size == 0: return False
        
        hsv = cv2.cvtColor(roi_color, cv2.COLOR_BGR2HSV)
        
        #Rango amarillo en HSV
        lower_yellow = np.array([15, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        
        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        total = roi_color.shape[0] * roi_color.shape[1]
        
        if total == 0: return False
        ratio = cv2.countNonZero(mask) / total
        
        #Se descarta si tiene una proporción significativa de amarillo
        return ratio > 0.20

    def is_green_indicator(self, roi_color: np.ndarray, contour) -> bool:
        """Determina si el objeto es un indicador verde basado en color y forma."""
        if roi_color.size == 0:
            return False

        hsv = cv2.cvtColor(roi_color, cv2.COLOR_BGR2HSV)
        
        #Rango verde en HSV
        lower_green = np.array([35, 20, 20])
        upper_green = np.array([95, 255, 255])
        
        mask = cv2.inRange(hsv, lower_green, upper_green)
        total_pixels = roi_color.shape[0] * roi_color.shape[1]
        
        if total_pixels == 0: return False
        ratio = cv2.countNonZero(mask) / total_pixels
        
        if ratio > 0.20:
            return True
            
        #Análisis de circularidad para formas de indicadores
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0: return False
        area = cv2.contourArea(contour)
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        
        if circularity > 0.85:
             #Verificación de saturación para distinguir de negro puro
             avg_sat = np.mean(hsv[:, :, 1])
             if avg_sat > 15: 
                 return True
            
        return False


    def get_switch_orientation(self, contour) -> Tuple[float, str]:
        """Determina la orientación básica: Vertical, Inclinación Izquierda, Inclinación Derecha."""
        if len(contour) < 5:
            return 0.0, "Unknown"

        #Ajuste de elipse para obtener el ángulo
        (cx, cy), (MA, ma), angle = cv2.fitEllipse(contour)
        angle = angle % 180
        
        tilt = "Unknown"
        
        #Clasificación según el ángulo de inclinación
        if (angle < 25) or (angle > 155):
            tilt = "Vertical"
        elif angle < 90:
            tilt = "Right Tilted"
        else:
            tilt = "Left Tilted"
            
        return angle, tilt

    def draw_results(self, image: np.ndarray, switches: List[Dict]) -> np.ndarray:
        """Dibuja los resultados de la detección en la imagen."""
        output = image.copy()
        for sw in switches:
            x, y, w, h = sw['bbox']
            state = sw['state']
            angle = sw['angle']
            
            #Asignación de colores según el estado
            if "ON" in state: color = (0, 255, 0) #Verde para encendido
            elif "OFF" in state: color = (0, 0, 255) #Rojo para apagado
            else: color = (0, 255, 255)
            
            cv2.rectangle(output, (x, y), (x+w, y+h), color, 2)
            
            #Dibujo de vector de dirección
            cx, cy = sw['center']
            length = w // 2
            rad = np.radians(angle)
            end_x = int(cx + length * np.cos(rad))
            end_y = int(cy + length * np.sin(rad))
            cv2.line(output, (cx, cy), (end_x, end_y), (0, 0, 255), 2)
            cv2.circle(output, (end_x, end_y), 3, (0, 255, 255), -1)
            
            label = f"{state.split(' ')[0]}"
            cv2.putText(output, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
        return output

if __name__ == "__main__":
    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        print(f"Procesando {img_path}...")
        
        analyzer = SwitchStateAnalyzer()
        img = cv2.imread(img_path)
        
        if img is None:
            print("Error al cargar imagen")
            sys.exit(1)
            
        switches = analyzer.detect_switches(img)
        print(f"Detectados {len(switches)} switches.")
        
        result = analyzer.draw_results(img, switches)
        
        #Guardado de imagen de resultado
        output_name = "result_" + img_path.replace("\\", "/").split("/")[-1]
        cv2.imwrite(output_name, result)
        print(f"Guardado resultado en {output_name}")
        
        for i, s in enumerate(switches):
            print(f"Switch {i+1}: {s['state']} (Ángulo: {s['angle']:.1f})")
    else:
        print("Uso: python switch_detector.py <ruta_imagen>")
