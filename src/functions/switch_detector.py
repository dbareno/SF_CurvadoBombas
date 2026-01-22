import cv2
import numpy as np
from typing import List, Tuple, Dict
import sys

class SwitchStateAnalyzer:
    def __init__(self):
        print("Iniciando SwitchAnalyzer para detección de estado de interruptores...")
        # Parámetros configurables
        self.min_area = 400  # Reducido para detectar switches más pequeños/lejanos
        self.max_area = 10000 # Aumentado por si acaso
        self.threshold_value = 80 
        
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Convierte la imagen a escala de grises y aplica filtros."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
            
        # Suavizado reducir ruido
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        return blurred

    def detect_switches(self, image: np.ndarray) -> List[Dict]:
        """
        Detecta los switches en la imagen y determina su estado.
        Retorna una lista de diccionarios con la info de cada switch detectado.
        """
        gray = self.preprocess_image(image)
        
        # Threshold: Buscamos objetos oscuros (switches)
        # El gabinete es claro, los switches son oscuros.
        # THRESH_BINARY_INV: Pixel > thresh -> 0 (negro), Pixel < thresh -> 255 (blanco)
        # Asi que los objetos oscuros se vuelven blancos en la máscara.
        _, binary = cv2.threshold(gray, self.threshold_value, 255, cv2.THRESH_BINARY_INV)
        
        # Operaciones morfológicas para limpiar
        kernel = np.ones((3,3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        switches = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            if self.min_area < area < self.max_area:
                x, y, w, h = cv2.boundingRect(cnt)
                
                aspect_ratio = float(w) / h
                # Filtramos formas
                # Ampliamos rango para tolerar switches vistos de ángulo o con sombras
                if 0.4 < aspect_ratio < 2.2:
                    
                    # Analizar color para descartar luces verdes
                    roi_color = image[y:y+h, x:x+w]
                    if self.is_green_indicator(roi_color, cnt):
                        continue
                    
                    # Analizar color para descartar señal amarilla (triangulo de riesgo)
                    if self.is_yellow_sign(roi_color):
                        continue

                    # Analizar orientación basado en la forma (minAreaRect/fitEllipse)
                    # Usamos el contorno original 'cnt'
                    angle, tilt = self.get_switch_orientation(cnt)
                    
                    switches.append({
                        'bbox': (x, y, w, h),
                        'center': (x + w//2, y + h//2),
                        'angle': angle,
                        'tilt': tilt,
                        'state': 'Pending', # Se calcula al final tras ordenar
                        'contour': cnt
                    })
        
        # Ordenar (Arriba->Abajo, Izquierda->Derecha)
        # Agrupamos por filas de aprox 100px para tolerar pequeña desalineación vertical
        switches.sort(key=lambda s: (s['center'][1] // 100, s['center'][0]))
        
        # Aplicar lógica de estados basada en posición
        # Definición de nombres en orden esperado (Arriba->Abajo, Izq->Der o como esté el sort)
        # El usuario proveyó esta lista ordenada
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
            # Asignar nombre si existe en la lista
            name = switch_names[i] if i < len(switch_names) else f"Switch {i+1}"
            
            tilt = sw['tilt']
            
            # Identificar si es uno de los 2 especiales (Parrilla)
            # Son los últimos 2 de la lista de names (índices 15 y 16)
            is_special = (i >= total_switches - 2) and (total_switches > 2)
            
            # Si detectamos exactamente 17, podemos ser más específicos con índices
            if total_switches == 17:
                is_special = (i >= 15) # 15 y 16
            
            state = "Unknown"
            val = 0
            
            if is_special:
                # Lógica Especial (Parrilla: Bottom-Right)
                # Vertical -> OFF (Asumido)
                # Left Tilted (>=90) -> ON
                # Right Tilted (<90) -> ON (Intermittent)
                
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
                # Lógica General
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
        """
        Determina si el objeto es una señal amarilla (ej. riesgo electrico) para descartarla.
        """
        if roi_color.size == 0: return False
        
        hsv = cv2.cvtColor(roi_color, cv2.COLOR_BGR2HSV)
        
        # Rango Amarillo en HSV
        lower_yellow = np.array([15, 100, 100])
        upper_yellow = np.array([35, 255, 255])
        
        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        total = roi_color.shape[0] * roi_color.shape[1]
        if total == 0: return False
        
        ratio = cv2.countNonZero(mask) / total
        
        # Si tiene mucho amarillo, es la señal
        return ratio > 0.20

    def is_green_indicator(self, roi_color: np.ndarray, contour) -> bool:
        """
        Determina si el objeto es un indicador verde basándose en color y forma.
        Mejorado para detectar verdes oscuros usando HSV.
        """
        if roi_color.size == 0:
            return False

        # Convertir a HSV para mejor segmentación de color
        hsv = cv2.cvtColor(roi_color, cv2.COLOR_BGR2HSV)
        
        # Rango de Verde en HSV (OpenCV Hue es 0-180)
        # Verde suele estar entre 35 y 85.
        # Permitimos baja luminosidad (Value) para detectar verdes oscuros (e.g. Value >= 20)
        # Saturation >= 20 para asegurar que tenga algo de "color" y no sea gris/negro puro
        lower_green = np.array([35, 20, 20])
        upper_green = np.array([95, 255, 255])
        
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        total_pixels = roi_color.shape[0] * roi_color.shape[1]
        if total_pixels == 0: return False
        
        ratio = cv2.countNonZero(mask) / total_pixels
        
        # Si una parte significativa es verde (incluso oscuro), es un indicador
        if ratio > 0.20: # >20% de pixeles en rango verde
            return True
            
        # Analisis de forma (Circularidad)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0: return False
        area = cv2.contourArea(contour)
        circularity = 4 * np.pi * (area / (perimeter * perimeter))
        
        # Los indicadores son botones circulares. Los switches suelen ser perillas (menos circulares).
        # Ajustamos el umbral para ser estricto con la circularidad si no detectamos color claro.
        if circularity > 0.85:
             # Verificación secundaria: Si es muy circular, asegurémonos que NO sea negro profundo (switch)
             # Los indicadores "apagados" (verde oscuro) tienen algo de color/saturación comparado con negro puro.
             avg_sat = np.mean(hsv[:, :, 1])
             avg_val = np.mean(hsv[:, :, 2])
             
             # Si es muy oscuro y sin saturación, podría ser un switch redondo (start button?)
             # Pero asumimos switches son las perillas negras.
             # Si es verde oscuro, la saturación suele mantenerse.
             if avg_sat > 15: 
                 return True
            
        return False

    def analyze_switch_orientation_by_shape(self, contour) -> Tuple[float, str]:
        """
        Determina la orientación (ON/OFF) basado en la inclinación del contorno.
        """
        if len(contour) < 5:
            return 0.0, "Unknown"

        # Ajustar elipse
        (cx, cy), (MA, ma), angle = cv2.fitEllipse(contour)
        
        # OpenCV fitEllipse angle: [0, 180)
        # Angulo del eje mayor respecto a la vertical (aprox, depende v)
        # Empíricamente en muchas versiones:
        # < 90 es inclinado hacia la derecha (/) -> ON
        # > 90 es inclinado hacia la izquierda (\) -> OFF
        
        state = "Unknown"
        
        # Ajustamos rangos con "zona muerta" para verticales/horizontales claras si fuera necesario
        # Pero según usuario: Left Tilted = OFF, Right Tilted = ON.
        
    def get_switch_orientation(self, contour) -> Tuple[float, str]:
        """
        Determina la orientación básica: Vertical, Left Tilted, Right Tilted.
        """
        if len(contour) < 5:
            return 0.0, "Unknown"

        # Ajustar elipse
        (cx, cy), (MA, ma), angle = cv2.fitEllipse(contour)
        
        # Normalizar a 0-180
        angle = angle % 180
        
        tilt = "Unknown"
        
        # Vertical: Cerca de 0 o 180 (tolerancia ajustada a 25 grados)
        # 20 era muy estricto (falsos ON), 35 muy laxo (falsos OFF en fila superior).
        if (angle < 25) or (angle > 155):
            tilt = "Vertical"
        # Resto dividimos en Left/Right
        # < 90 Inclinado a derecha (/)
        # >= 90 Inclinado a izquierda (\)
        elif angle < 90:
            tilt = "Right Tilted"
        else:
            tilt = "Left Tilted"
            
        return angle, tilt

    def draw_results(self, image: np.ndarray, switches: List[Dict]) -> np.ndarray:
        output = image.copy()
        for sw in switches:
            x, y, w, h = sw['bbox']
            state = sw['state']
            angle = sw['angle']
            
            # Color: Verde ON, Rojo OFF, Amarillo Unsure
            if "ON" in state: color = (0, 255, 0)
            elif "OFF" in state: color = (0, 0, 255) # Rojo para OFF
            else: color = (0, 255, 255)
            
            cv2.rectangle(output, (x, y), (x+w, y+h), color, 2)
            
            # Dibujar vector de dirección
            cx, cy = sw['center']
            # Calcular punta del vector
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
        
        # Save to current directory
        output_name = "result_" + img_path.split("\\")[-1]
        if "/" in output_name: output_name = output_name.split("/")[-1]
            
        cv2.imwrite(output_name, result)
        print(f"Guardado resultado en {output_name}")
        
        for i, s in enumerate(switches):
            print(f"Switch {i+1}: {s['state']} (Angulo: {s['angle']:.1f})")
    else:
        print("Uso: python switch_detector.py <ruta_imagen>")
