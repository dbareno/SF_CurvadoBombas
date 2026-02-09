import cv2
import numpy as np
import os
import sys
import json
import matplotlib.pyplot as plt

# Añadir el path actual para importaciones
sys.path.append(os.getcwd())

from src.functions.analyzer import RoboflowAnalyzer, ContourAnalyzer
from src.functions.depth_estimator import MidasDepthEstimator

class ChalkMappingSystem:
    def __init__(self, method='roboflow', api_key=None, config_path='oven_config.json'):
        """
        Sistema de Mapeo Espacial con soporte Multicámara y zonas dinámicas.
        """
        print(f"--- Inicializando Sistema de Mapeo ({method}) ---")
        
        # 1. Cargar Configuración Espacial
        self.config = self._load_config(config_path)
        
        # 2. Inicializar Analizador
        if method == 'roboflow':
            api_key = api_key or os.environ.get("ROBOFLOW_API_KEY", "YOUR_API_KEY")
            self.analyzer = RoboflowAnalyzer(api_key=api_key, model_id="horno2/2")
        else:
            self.analyzer = ContourAnalyzer()
            
        midas_type = self.config['control_params'].get('midas_model_type', 'MiDaS_small')
        self.analyzer.initialize_midas(model_type=midas_type)
        
        # 3. Configuración de Hardware de Cámara (Defaults)
        cam_dist = self.config['control_params'].get('default_cam_distance_mm', 1000.0)
        f_len = self.config['control_params'].get('focal_length_mm', 4.0)
        s_h = self.config['control_params'].get('sensor_height_mm', 3.6)
        max_z = self.config['control_params'].get('max_depth_limit_mm', 2337.0)
        
        self.analyzer.set_camera_params(distance_mm=cam_dist, focal_length_mm=f_len, sensor_height_mm=s_h, max_depth_limit_mm=max_z) 
        
        ref_w = self.config['control_params'].get('reference_width_mm', 0.0)
        self.analyzer.set_reference_width(width_mm=ref_w)

    def _load_config(self, path):
        if not os.path.exists(path):
            print(f"ADVERTENCIA: {path} no encontrado. Creando configuración básica.")
            default_config = {
                "cameras": [{"id": "DEFAULT", "x_window": [0.0, 1.0], "z_window": [0.0, 1.0]}],
                "resistors": [],
                "control_params": {"final_threshold_mm": 5.0, "balance_tolerance_mm": 2.0, "max_depth_limit_mm": 2000.0}
            }
            return default_config
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def reload_config(self, path='oven_config.json'):
        """Vuelve a cargar la configuración desde el disco y actualiza parámetros."""
        new_config = self._load_config(path)
        
        # 1. Verificar si el modelo MiDaS ha cambiado para recargarlo
        old_midas_type = self.config.get('control_params', {}).get('midas_model_type', 'MiDaS_small')
        new_midas_type = new_config.get('control_params', {}).get('midas_model_type', 'MiDaS_small')
        
        if old_midas_type != new_midas_type:
            print(f"--- Cambio de modelo MiDaS detectado: {old_midas_type} -> {new_midas_type} ---")
            self.analyzer.initialize_midas(model_type=new_midas_type)

        self.config = new_config

        # 2. Actualizar parámetros en el analizador
        p = self.config.get('control_params', {})
        cam_dist = p.get('default_cam_distance_mm', 1000.0)
        f_len = p.get('focal_length_mm', 4.0)
        s_h = p.get('sensor_height_mm', 3.6)
        ref_w = p.get('reference_width_mm', 0.0)
        bias = p.get('depth_bias_mm', 0.0)
        depth_factor = p.get('depth_calibration_factor', 1.0)
        max_z = p.get('max_depth_limit_mm', 2337.0)
        
        self.analyzer.set_camera_params(distance_mm=cam_dist, focal_length_mm=f_len, sensor_height_mm=s_h, max_depth_limit_mm=max_z) 
        self.analyzer.set_reference_width(width_mm=ref_w)
        self.analyzer.depth_bias_mm = bias
        self.analyzer.depth_factor = depth_factor
        # print("--- Configuración Recargada ---")

    def _get_camera_config(self, camera_id):
        """Helper para obtener la configuración de una cámara por su ID."""
        return next((c for c in self.config['cameras'] if c['id'] == camera_id), self.config['cameras'][0])

    def map_to_global(self, camera_id, x_local, z_mm):
        """
        Toma una detección local de una cámara y la proyecta al espacio global del horno.
        """
        cam_conf = self._get_camera_config(camera_id)
        x_min_win, x_max_win = cam_conf['x_window']
        z_min_win, z_max_win = cam_conf['z_window']

        # 1. Proyectar X (Relativo al ancho de la ventana de la cámara)
        x_global = x_min_win + (x_local * (x_max_win - x_min_win))

        # 2. Aplicar Factor de Calibración Global y Bias
        depth_factor = self.config['control_params'].get('depth_calibration_factor', 1.0)
        depth_bias = self.config['control_params'].get('depth_bias_mm', 0.0)
        
        # Z_calibrada = (Z_detectada * Factor) + Bias
        z_mm_calibrated = (z_mm * depth_factor) + depth_bias
        
        # 3. Proyectar Z (Normalizado al límite del horno)
        max_z = self.config['control_params'].get('max_depth_limit_mm', 2000.0)
        z_norm = min(max(z_mm_calibrated / max_z, 0.0), 1.0)
        
        # Ajustar por la ventana de profundidad de la cámara
        z_global = z_min_win + (z_norm * (z_max_win - z_min_win))
        
        return x_global, z_global

    def determine_switches_to_off(self, chalks, reflections, camera_id="CAM_PILOTO"):
        """
        Lógica de Balanceo Local por Zona:
        - Agrupa tizas por zona X (Izq, Cen, Der).
        - Balancea Frente vs Fondo independientemente en cada zona.
        """
        off_list = set()
        params = self.config['control_params']
        
        # 1. Mapear tizas al espacio global
        global_chalks = []
        for c in chalks:
            gx, gz = self.map_to_global(camera_id, c['x_map'], c['z_mm'])
            global_chalks.append({**c, 'gx': gx, 'gz': gz})

        # Helper para estados
        def get_res_state(off_set):
            res = []
            for r in self.config['resistors']:
                state = "Apagado" if r['name'] in off_set else "Encendido"
                res.append(f"{r['id']}: {state}")
            return " | ".join(res)

        if not global_chalks:
            return [], "Esperando tizas...\n" + get_res_state(off_list)

        # 2. Verificar Condición de Arribo Global (Si todas las tizas detectadas llegaron)
        all_arrived = True
        relevant_dists = []
        for c in global_chalks:
            # Encontrar el reflejo de esta tiza (distancia más pequeña entre sus pares)
            dists = [ref['dist_mm'] for ref in reflections if c['id'] in [chalks[ref['pair'][0]]['id'], chalks[ref['pair'][1]]['id']]]
            if dists:
                min_d = min(dists)
                relevant_dists.append(min_d)
                if min_d > params['final_threshold_mm']:
                    all_arrived = False
            else:
                all_arrived = False # Falta información de alguna tiza

        if global_chalks and relevant_dists and all_arrived:
            off_list.update([r['name'] for r in self.config['resistors']])
            return sorted(list(off_list)), ">>> ARRIBO: Proceso Finalizado.\n" + get_res_state(off_list)

        # 3. LÓGICA DE BALANCEO POR ZONA
        # Identificar zonas X únicas de las resistencias
        zones_x = []
        for r in self.config['resistors']:
            if r['x_range'] not in zones_x:
                zones_x.append(r['x_range'])

        status_reports = []
        
        for z_range in zones_x:
            # Tizas en esta zona
            zone_chalks = [c for c in global_chalks if z_range[0] <= c['gx'] <= z_range[1]]
            
            if len(zone_chalks) < 2:
                continue # No hay suficiente info para balancear esta zona
            
            # Ordenar por profundidad (gz) para identificar Frente y Fondo
            sorted_by_gz = sorted(zone_chalks, key=lambda c: c['gz'])
            frente_c = sorted_by_gz[0]
            fondo_c = sorted_by_gz[-1]
            
            # Obtener distancias de reflejos
            df = None
            db = None
            for ref in reflections:
                pair_ids = [chalks[ref['pair'][0]]['id'], chalks[ref['pair'][1]]['id']]
                if frente_c['id'] in pair_ids: df = ref['dist_mm']
                if fondo_c['id'] in pair_ids: db = ref['dist_mm']
            
            if df is not None and db is not None:
                diff = df - db
                zone_name = "Zona"
                # Intentar deducir nombre de zona (Izq, Cen, Der) del ID de la primera resistencia que coincide
                for r in self.config['resistors']:
                    if r['x_range'] == z_range:
                        zone_name = r['id'].split('_')[0]
                        break
                
                if abs(diff) > params['balance_tolerance_mm']:
                    if df < db:
                        status_reports.append(f"{zone_name}: Ajuste F")
                        # Apagar resistencias FRENTE y TECHO de esta zona
                        for r in self.config['resistors']:
                            if r['x_range'] == z_range and r['z_range'][1] < 0.6: # Es frente o techo
                                off_list.add(r['name'])
                    else:
                        status_reports.append(f"{zone_name}: Ajuste B")
                        # Apagar resistencias FONDO de esta zona
                        for r in self.config['resistors']:
                            if r['x_range'] == z_range and r['z_range'][0] > 0.4: # Es fondo
                                off_list.add(r['name'])
                else:
                    status_reports.append(f"{zone_name}: OK")

        final_msg = " | ".join(status_reports) if status_reports else "Monitoreando..."
        return sorted(list(off_list)), f"{final_msg}\n{get_res_state(off_list)}", global_chalks

    def visualize_oven_map(self, global_chalks):
        """Muestra la ubicación de las tizas en el mapa global del horno."""
        plt.figure(figsize=(8, 10))
        # Dibujar resistencias
        for r in self.config['resistors']:
            x1, x2 = r['x_range']
            z1, z2 = r['z_range']
            rect = plt.Rectangle((x1, z1), x2-x1, z2-z1, alpha=0.1, color='blue', label=r['id'])
            plt.gca().add_patch(rect)
            plt.text(x1+0.05, z1+0.05, r['id'], fontsize=9, color='blue')

        # Dibujar tizas
        for c in global_chalks:
            plt.scatter(c['gx'], c['gz'], marker='X', s=200, color='red')
            plt.text(c['gx'], c['gz']+0.02, f"Tiza {c['id']}", ha='center')

        plt.xlim(0, 1)
        plt.ylim(1, 0) # Invertido: 0 arriba (Frente), 1 abajo (Fondo)
        plt.title("Mapa Global del Horno (Fusión Multicámara)")
        plt.xlabel("Ancho (Normalizado)")
        plt.ylabel("Profundidad (Normalizada)")
        plt.grid(True, alpha=0.3)
        plt.show()

if __name__ == "__main__":
    system = ChalkMappingSystem(method='contour')
    
    # Simulación Multicámara
    # Cámara 1 (Izquierda) detecta una tiza de frente
    cam1_chalks = [{'id': 1, 'x_map': 0.5, 'z_mm': 100.0}] # gx=0.25 si cam1 mira [0, 0.5]
    
    # Ejemplo de mapeo global
    gx, gz = system.map_to_global("CAM_PILOTO", 0.5, 300.0)
    print(f"Mapeo de Prueba (Piloto): X_Local=0.5, Z=300mm -> Global X={gx:.2f}, Z={gz:.2f}")

    # Ejecutar lógica de balanceo con datos del config
    mock_chalks = [{'id': 1, 'z_mm': 200.0, 'x_map': 0.5}, {'id': 3, 'z_mm': 800.0, 'x_map': 0.5}]
    mock_refl = [{'pair': (0, 1), 'dist_mm': 15.0}, {'pair': (1,0), 'dist_mm': 25.0}]
    
    off, msg = system.determine_switches_to_off(mock_chalks, mock_refl)
    print(f"\nResultado Lógica:\n{msg}")
