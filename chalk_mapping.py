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
        import time
        self.last_process_time = time.time()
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

        #4. Estado de Control Dinámico
        self.cooling_mode = False
        self.cooling_start_time = None
        self.current_setpoint = self.config['control_params'].get('work_setpoint', 600)

    def _load_config(self, path):
        if not os.path.exists(path):
            print(f"ADVERTENCIA: {path} no encontrado. Creando configuración básica.")
            default_config = {
                "cameras": [],
                "resistors": [],
                "control_params": {"final_threshold_mm": 5.0, "balance_tolerance_mm": 2.0, "max_depth_limit_mm": 2000.0, "num_cameras": 2}
            }
            return default_config
        with open(path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            
        # Ajustar ventanas de cámaras dinámicamente según num_cameras
        params = config.get('control_params', {})
        num_cams = params.get('num_cameras', 2)
        
        # El ancho total del horno es el final de la zona DER_TECHO_A (2900mm)
        total_width = 2900 
        
        if num_cams == 3:
            # 3 Cámaras: Reparto homogéneo [0-966, 966-1933, 1933-2900]
            # Esto centra cada cámara en la mitad de IZQ (0-966), CEN (966-1934) y DER (1934-2900)
            w = total_width / 3.0
            config['cameras'] = [
                {"id": "CAM_IZQ", "x_window": [0, w], "z_window": [0, 2337]},
                {"id": "CAM_CEN", "x_window": [w, w*2], "z_window": [0, 2337]},
                {"id": "CAM_DER", "x_window": [w*2, total_width], "z_window": [0, 2337]}
            ]
        else:
            # 2 Cámaras (Default): Mitad y mitad
            config['cameras'] = [
                {"id": "CAM_IZQ", "x_window": [0, total_width/2], "z_window": [0, 2337]},
                {"id": "CAM_DER", "x_window": [total_width/2, total_width], "z_window": [0, 2337]}
            ]
            
        return config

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
        elif 'PUERTA' in rid:
            return 'PUERTA'
        return 'UNKNOWN'

    def _get_zone_name(self, z_range):
        """Obtiene el nombre legible de la zona (IZQ, CEN, DER)."""
        for r in self.config['resistors']:
            if tuple(r['x_range']) == tuple(z_range):
                return r['id'].split('_')[0]
        return "Zona"

    def _get_unique_zones(self):
        """Obtiene las zonas X únicas de las resistencias."""
        zones = []
        for r in self.config['resistors']:
            xr = tuple(r['x_range'])
            if xr not in zones:
                zones.append(xr)
        return zones

    def determine_switches_to_off(self, chalks, reflections, camera_id="CAM_PILOTO"):
        """
        Lógica de Control Refinada:
        1. Fase Normal (600°C): Balanceo agresivo de zonas.
        2. Fase Aproximación (540°C): Cuando todas las tizas están cerca, se baja el setpoint 
           para evitar ráfagas térmicas y se busca el balanceo final.
        3. Fase Enfriamiento (500°C): Arribo total -> Apagado controlado y rampa.
        """
        off_list = set()
        params = self.config['control_params']
        final_thresh = params['final_threshold_mm']
        approach_thresh = params.get('approach_threshold_mm', 12.0)
        balance_tol = params['balance_tolerance_mm']
        
        # Tiempos y Setpoints
        work_sp = params.get('work_setpoint', 600)
        approach_sp = params.get('approach_setpoint', 540)
        cool_sp = params.get('cooling_setpoint', 500)
        delay = params.get('cooling_delay_s', 5)

        # Ayuda para estados de resistencias
        def get_res_state(off_set):
            res = []
            for r in self.config['resistors']:
                state = "OFF" if r['name'] in off_set else "ON"
                res.append(f"{r['id']}: {state}")
            return " | ".join(res)

        # 1. Mapear tizas y calcular distancias globales
        global_chalks = []
        for c in chalks:
            gx, gz = self.map_to_global(camera_id, c['x_map'], c['z_mm'])
            ref_dist = self._get_chalk_ref_dist(c, chalks, reflections)
            global_chalks.append({**c, 'gx': gx, 'gz': gz, 'ref_dist': ref_dist})

        if not global_chalks:
            self.current_setpoint = work_sp
            self.cooling_mode = False
            return [], "Esperando tizas...\n" + get_res_state(off_list), [], {'target_setpoint': work_sp}

        # 2. EVALUACIÓN GLOBAL
        all_arrived = all(c.get('ref_dist') is not None and c['ref_dist'] <= final_thresh for c in global_chalks)
        all_approaching = all(c.get('ref_dist') is not None and c['ref_dist'] <= approach_thresh for c in global_chalks)
        
        # Calcular avance por zona (Mínima distancia en cada zona X)
        zones_x = self._get_unique_zones()
        zone_min_dist = {}
        for z_range in zones_x:
            z_chalks = [c for c in global_chalks if z_range[0] <= c['gx'] <= z_range[1]]
            dists = [c['ref_dist'] for c in z_chalks if c['ref_dist'] is not None]
            if dists:
                zone_min_dist[z_range] = min(dists)
        
        # Balance Global entre zonas
        is_globally_balanced = True
        if len(zone_min_dist) >= 2:
            diff_global = max(zone_min_dist.values()) - min(zone_min_dist.values())
            is_globally_balanced = diff_global <= balance_tol

        # 3. DETERMINAR SETPOINT Y MODO
        import time
        now = time.time()
        
        if all_arrived:
            # --- MODO ENFRIAMIENTO (RAMPA FINAL 500°C) ---
            if not self.cooling_mode:
                self.cooling_mode = True
                self.cooling_start_time = now
                self.current_setpoint = cool_sp
                print(f"--- ARRIBO TOTAL: Modo Enfriamiento ({cool_sp}C) ---")
            
            if now - self.cooling_start_time < delay:
                for r in self.config['resistors']: off_list.add(r['name'])
                status_msg = f"ARRIBO: ENFRIANDO (OFF {int(delay - (now - self.cooling_start_time))}s)"
            else:
                off_list = set() # Todo ON para rampa a 500
                status_msg = f"ARRIBO: RAMPA ACTIVA ({cool_sp}C)"
            
            return sorted(list(off_list)), f"{status_msg}\n{get_res_state(off_list)}", global_chalks, {'target_setpoint': cool_sp, 'cooling_mode': True}

        # No estamos en enfriamiento total
        self.cooling_mode = False
        self.cooling_start_time = None
        
        if all_approaching:
            self.current_setpoint = approach_sp
            phase_name = "APROXIMACIÓN"
        else:
            self.current_setpoint = work_sp
            phase_name = "TRABAJO"

        # 4. PROCESAMIENTO RESISTOR-CENTRIC
        status_reports = []
        
        # Filtramos para mostrar solo reporte de TECHO en la lista de texto (para no saturar la UI)
        # pero la lógica de off_list aplica para todos.
        
        for r in self.config['resistors']:
            zone_chalks = [c for c in global_chalks 
                           if r['x_range'][0] <= c['gx'] <= r['x_range'][1] 
                           and r['z_range'][0] <= c['gz'] <= r['z_range'][1]]
            rtype = self._classify_resistor_type(r)
            
            if not zone_chalks:
                if rtype == 'TECHO': status_reports.append(f"{r['id'].replace('TECHO_','')}: -")
                continue

            # Menor distancia de tiza que afecta a esta resistencia
            z_dist = min(c['ref_dist'] for c in zone_chalks if c['ref_dist'] is not None) if any(c['ref_dist'] is not None for c in zone_chalks) else 9999
            
            # REGLAS DE APAGADO:
            # A. Arribo local
            if z_dist <= final_thresh:
                off_list.add(r['name'])
                if rtype == 'TECHO': status_reports.append(f"{r['id'].replace('TECHO_','')}: LISTO")
                continue

            # B. Flotado (540C) - Solo aplica si todo está balanceado globalmente
            if all_approaching and is_globally_balanced:
                # Todo se mantiene ON en la rampa de 540C
                if rtype == 'TECHO': status_reports.append(f"{r['id'].replace('TECHO_','')}: FLOAT")
                continue

            # C. Balanceo Agresivo (Unbalanced)
            # Si esta sección de tizas está más adelantada que el promedio global, frenarla
            is_fastest_area = (z_dist == min(zone_min_dist.values())) if zone_min_dist else False
            
            if not is_globally_balanced and is_fastest_area:
                if rtype == 'TECHO' or rtype == 'PUERTA':
                    # Techo y puertas se apagan si la zona es la más rápida
                    off_list.add(r['name'])
                    if rtype == 'TECHO': status_reports.append(f"{r['id'].replace('TECHO_','')}: OFF")
                else:
                    # Frente/Fondo: Solo si la tiza más rápida de esta zona está de ese lado
                    max_z = params.get('max_depth_limit_mm', 2337.0)
                    mid_z = max_z / 2.0
                    fast_c = min(zone_chalks, key=lambda c: c['ref_dist'] if c['ref_dist'] is not None else 9999)
                    is_front = fast_c['z_mm'] < mid_z
                    
                    if (rtype == 'FRENTE' and is_front) or (rtype == 'FONDO' and not is_front):
                        off_list.add(r['name'])
                continue
            
            if rtype == 'TECHO': status_reports.append(f"{r['id'].replace('TECHO_','')}: OK")

        final_msg = f"{phase_name} ({self.current_setpoint}C) | " + " | ".join(status_reports)
        return sorted(list(off_list)), f"{final_msg}\n{get_res_state(off_list)}", global_chalks, {'target_setpoint': self.current_setpoint, 'cooling_mode': False}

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
