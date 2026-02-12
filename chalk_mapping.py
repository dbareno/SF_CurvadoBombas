"""
Sistema de Mapeo y Lógica de Control:
Este es el archivo de toma de decisiones. Convierte coordenadas visuales en acciones físicas (apagar resistencias).

Lógica Principal:
1. map_to_global: Convierte coordenadas locales (de una cámara específica) a un sistema de coordenadas global del horno.
2. determine_switches_to_off (por zona, no global):
   - Clasifica cada tiza en 3 estados: LLEGÓ (< final_threshold), ACERCÁNDOSE (< approach_threshold), LEJOS.
   - CASO 1: Todas llegaron en una zona → apagar TODA la zona (FRENTE + TECHO + FONDO).
   - CASO 2: Algunas llegaron/acercándose, otras lejos → mantener TECHO encendido, apagar FRENTE o FONDO
     de la tiza rápida para frenarla y que las demás la alcancen.
   - CASO 3: Ninguna llegó pero hay desbalance → apagar solo FRENTE o FONDO del lado más rápido.
3. Carga y gestiona la configuración del horno (oven_config.json) para saber dónde está cada resistencia.
"""
import numpy as np
import os
import sys
import json
import matplotlib.pyplot as plt

#Añadir el path actual para importaciones
sys.path.append(os.getcwd())

from src.functions.analyzer import RoboflowAnalyzer, ContourAnalyzer

class ChalkMappingSystem:
    def __init__(self, method='roboflow', api_key=None, config_path='oven_config.json'):
        """
        Sistema de Mapeo Espacial con soporte Multicámara y zonas dinámicas.
        """
        print(f"--- Inicializando Sistema de Mapeo ({method}) ---")
        
        #1. Cargar Configuración Espacial
        self.config = self._load_config(config_path)
        
        #2. Inicializar Analizador
        if method == 'roboflow':
            api_key = api_key or os.environ.get("ROBOFLOW_API_KEY", "YOUR_API_KEY")
            self.analyzer = RoboflowAnalyzer(api_key=api_key, model_id="horno2/2")
        else:
            self.analyzer = ContourAnalyzer()
            
        midas_type = self.config['control_params'].get('midas_model_type', 'MiDaS_small')
        self.analyzer.initialize_midas(model_type=midas_type)
        
        #3. Configuración de Hardware de Cámara (Valores por defecto)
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
        """Recarga la configuración desde el disco y actualiza parámetros."""
        new_config = self._load_config(path)
        
        #1. Verificar si el modelo MiDaS ha cambiado para recargarlo
        old_midas_type = self.config.get('control_params', {}).get('midas_model_type', 'MiDaS_small')
        new_midas_type = new_config.get('control_params', {}).get('midas_model_type', 'MiDaS_small')
        
        if old_midas_type != new_midas_type:
            print(f"--- Cambio de modelo MiDaS detectado: {old_midas_type} -> {new_midas_type} ---")
            self.analyzer.initialize_midas(model_type=new_midas_type)

        self.config = new_config

        #2. Actualizar parámetros en el analizador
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

    def _get_camera_config(self, camera_id):
        """Ayuda para obtener la configuración de una cámara por su ID."""
        return next((c for c in self.config['cameras'] if c['id'] == camera_id), self.config['cameras'][0])

    def map_to_global(self, camera_id, x_local, z_mm):
        """
        Toma una detección local de una cámara y la proyecta al espacio global del horno.
        """
        cam_conf = self._get_camera_config(camera_id)
        x_min_win, x_max_win = cam_conf['x_window']
        z_min_win, z_max_win = cam_conf['z_window']

        #1. Proyectar X (Relativo al ancho de la ventana de la cámara)
        x_global = x_min_win + (x_local * (x_max_win - x_min_win))

        #2. Aplicar Factor de Calibración Global y Bias
        depth_factor = self.config['control_params'].get('depth_calibration_factor', 1.0)
        depth_bias = self.config['control_params'].get('depth_bias_mm', 0.0)
        
        #Z_calibrada = (Z_detectada * Factor) + Bias
        z_mm_calibrated = (z_mm * depth_factor) + depth_bias
        
        #3. Proyectar Z (Normalizado al límite del horno)
        max_z = self.config['control_params'].get('max_depth_limit_mm', 2000.0)
        z_norm = min(max(z_mm_calibrated / max_z, 0.0), 1.0)
        
        #Ajustar por la ventana de profundidad de la cámara
        z_global = z_min_win + (z_norm * (z_max_win - z_min_win))
        
        return x_global, z_global

    def _get_chalk_ref_dist(self, chalk, chalks_list, reflections):
        """Obtiene la menor distancia de reflejo asociada a una tiza."""
        dists = []
        for ref in reflections:
            pair_ids = [chalks_list[ref['pair'][0]]['id'], chalks_list[ref['pair'][1]]['id']]
            if chalk['id'] in pair_ids:
                dists.append(ref['dist_mm'])
        return min(dists) if dists else None

    def _classify_resistor_type(self, resistor):
        """Clasifica una resistencia como FRENTE, TECHO, o FONDO basándose en su ID."""
        rid = resistor['id'].upper()
        if 'FRENTE' in rid:
            return 'FRENTE'
        elif 'FONDO' in rid:
            return 'FONDO'
        elif 'TECHO' in rid:
            return 'TECHO'
        return 'UNKNOWN'

    def _get_zone_name(self, z_range):
        """Obtiene el nombre legible de la zona (IZQ, CEN, DER)."""
        for r in self.config['resistors']:
            if r['x_range'] == z_range:
                return r['id'].split('_')[0]
        return "Zona"

    def _get_unique_zones(self):
        """Obtiene las zonas X únicas de las resistencias."""
        zones = []
        for r in self.config['resistors']:
            if r['x_range'] not in zones:
                zones.append(r['x_range'])
        return zones

    def determine_switches_to_off(self, chalks, reflections, camera_id="CAM_PILOTO"):
        """
        Lógica de Control por Zona con 3 niveles de proximidad:
        Cada tiza se clasifica como LLEGÓ, ACERCÁNDOSE, o LEJOS.

        Reglas por zona:
        1. TODAS llegaron -> Apagar TODA la zona (FRENTE + TECHO + FONDO).
        2. ALGUNAS llegaron/acercándose, OTRAS lejos -> Mantener TECHO encendido.
           Apagar solo FRENTE o FONDO según dónde está la tiza rápida, para frenarla.
        3. NINGUNA llegó pero hay desbalance -> Apagar FRENTE o FONDO del lado que baja más rápido.
        """
        off_list = set()
        params = self.config['control_params']
        final_thresh = params['final_threshold_mm']
        approach_thresh = params.get('approach_threshold_mm', final_thresh * 3)
        balance_tol = params['balance_tolerance_mm']

        #Ayuda para estados de resistencias
        def get_res_state(off_set):
            res = []
            for r in self.config['resistors']:
                state = "OFF" if r['name'] in off_set else "ON"
                res.append(f"{r['id']}: {state}")
            return " | ".join(res)

        #1. Mapear tizas al espacio global y obtener distancia de reflejo
        global_chalks = []
        for c in chalks:
            gx, gz = self.map_to_global(camera_id, c['x_map'], c['z_mm'])
            ref_dist = self._get_chalk_ref_dist(c, chalks, reflections)
            global_chalks.append({**c, 'gx': gx, 'gz': gz, 'ref_dist': ref_dist})

        if not global_chalks:
            return [], "Esperando tizas...\n" + get_res_state(off_list), []

        #2. Procesamiento POR ZONA
        zones_x = self._get_unique_zones()
        status_reports = []

        for z_range in zones_x:
            zone_name = self._get_zone_name(z_range)

            #Tizas en esta zona
            zone_chalks = [c for c in global_chalks if z_range[0] <= c['gx'] <= z_range[1]]
            if not zone_chalks:
                continue

            #Clasificar cada tiza por proximidad
            arrived = []    #ref_dist <= final_threshold
            approaching = [] #ref_dist <= approach_threshold
            far = []         #ref_dist > approach_threshold o sin dato

            for c in zone_chalks:
                if c['ref_dist'] is not None:
                    if c['ref_dist'] <= final_thresh:
                        arrived.append(c)
                    elif c['ref_dist'] <= approach_thresh:
                        approaching.append(c)
                    else:
                        far.append(c)
                else:
                    far.append(c) #Sin reflejo = se considera lejos

            #--- CASO 1: TODAS las tizas de esta zona llegaron ---
            if arrived and not approaching and not far:
                status_reports.append(f"{zone_name}: ARRIBO")
                for r in self.config['resistors']:
                    if r['x_range'] == z_range:
                        off_list.add(r['name'])
                continue

            #--- CASO 2: ALGUNAS ya llegaron o están cerca, otras aún faltan ---
            # Si hay tizas en 'arrived' o 'approaching' y hay otras que están más atrás,
            # frenamos las que van adelante apagando su Frente/Fondo, pero manteniendo Techo.
            pending_chalks = approaching + far
            
            # Si alguna ya llegó (arrived) o si hay una combinación de adelantadas (approaching) vs rezagadas (far)
            if arrived or (approaching and far):
                current_fast_chalks = arrived + approaching
                status_msg_parts = []
                
                for fast_c in current_fast_chalks:
                    # Determinar si la tiza rápida está en el FRENTE o FONDO del horno
                    max_z = params.get('max_depth_limit_mm', 2337.0)
                    midpoint_z = max_z / 2.0
                    is_front = fast_c['z_mm'] < midpoint_z

                    rtype_to_off = 'FRENTE' if is_front else 'FONDO'
                    for r in self.config['resistors']:
                        if r['x_range'] == z_range and self._classify_resistor_type(r) == rtype_to_off:
                            off_list.add(r['name'])
                    
                    if fast_c in arrived:
                        status_msg_parts.append(f"{'F' if is_front else 'B'} LISTO")
                    else:
                        status_msg_parts.append(f"FRENANDO {'F' if is_front else 'B'}")

                status_reports.append(f"{zone_name}: " + "/".join(set(status_msg_parts)))
                continue

            #--- CASO 3: NINGUNA llegó -> Balanceo estándar (desbalance front vs back) ---
            if len(zone_chalks) >= 2:
                sorted_by_gz = sorted(zone_chalks, key=lambda c: c['gz'])
                frente_c = sorted_by_gz[0]
                fondo_c = sorted_by_gz[-1]

                df = frente_c.get('ref_dist')
                db = fondo_c.get('ref_dist')

                if df is not None and db is not None:
                    diff = df - db

                    if abs(diff) > balance_tol:
                        if df < db:
                            #Frente baja más rápido -> apagar FRENTE (mantener TECHO y FONDO)
                            for r in self.config['resistors']:
                                if r['x_range'] == z_range and self._classify_resistor_type(r) == 'FRENTE':
                                    off_list.add(r['name'])
                            status_reports.append(f"{zone_name}: Ajuste F")
                        else:
                            #Fondo baja más rápido -> apagar FONDO (mantener TECHO y FRENTE)
                            for r in self.config['resistors']:
                                if r['x_range'] == z_range and self._classify_resistor_type(r) == 'FONDO':
                                    off_list.add(r['name'])
                            status_reports.append(f"{zone_name}: Ajuste B")
                    else:
                        status_reports.append(f"{zone_name}: OK")
                else:
                    status_reports.append(f"{zone_name}: SIN DATO")
            else:
                #Solo 1 tiza en esta zona, monitorear
                status_reports.append(f"{zone_name}: 1 TIZA")

        final_msg = " | ".join(status_reports) if status_reports else "Monitoreando..."
        return sorted(list(off_list)), f"{final_msg}\n{get_res_state(off_list)}", global_chalks

    def visualize_oven_map(self, global_chalks):
        """Muestra la ubicación de las tizas en el mapa global del horno."""
        plt.figure(figsize=(8, 10))
        #Dibujar resistencias
        for r in self.config['resistors']:
            x1, x2 = r['x_range']
            z1, z2 = r['z_range']
            rect = plt.Rectangle((x1, z1), x2-x1, z2-z1, alpha=0.1, color='blue', label=r['id'])
            plt.gca().add_patch(rect)
            plt.text(x1+0.05, z1+0.05, r['id'], fontsize=9, color='blue')

        #Dibujar tizas
        for c in global_chalks:
            plt.scatter(c['gx'], c['gz'], marker='X', s=200, color='red')
            plt.text(c['gx'], c['gz']+0.02, f"Tiza {c['id']}", ha='center')

        plt.xlim(0, 1)
        plt.ylim(1, 0) #Invertido: 0 arriba (Frente), 1 abajo (Fondo)
        plt.title("Mapa Global del Horno (Fusión Multicámara)")
        plt.xlabel("Ancho (Normalizado)")
        plt.ylabel("Profundidad (Normalizada)")
        plt.grid(True, alpha=0.3)
        plt.show()
