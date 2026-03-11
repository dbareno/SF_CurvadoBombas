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
            self.analyzer = RoboflowAnalyzer(api_key=api_key, model_id="horno2/8")
        else:
            self.analyzer = ContourAnalyzer()
            
        depth_type = self.config['control_params'].get('depth_model_type', 'DepthAnythingV2_ViT_S')
        self.analyzer.initialize_depth_engine(model_type=depth_type)
        
        #3. Configuración de Hardware de Cámara (Valores por defecto)
        cam_dist = self.config['control_params'].get('default_cam_distance_mm', 1000.0)
        f_len = self.config['control_params'].get('focal_length_mm', 4.3)
        s_h = self.config['control_params'].get('sensor_height_mm', 4.5)
        max_z = self.config['control_params'].get('max_depth_limit_mm', 2337.0)
        
        self.analyzer.set_camera_params(distance_mm=cam_dist, focal_length_mm=f_len, sensor_height_mm=s_h, max_depth_limit_mm=max_z) 
        
        ref_w = self.config['control_params'].get('reference_width_mm', 0.0)
        self.analyzer.set_reference_width(width_mm=ref_w)

        # 4. Estado de Control Dinámico y Memoria Global
        self.cooling_mode = False
        self.cooling_start_time = None
        self.current_setpoint = self.config['control_params'].get('work_setpoint', 600)

        # Sincronizar parámetros iniciales
        self.analyzer.update_control_params(
            thermal_inertia_constant=self.config['control_params'].get('thermal_inertia_constant', 0.5),
            min_stop_distance_mm=self.config['control_params'].get('min_stop_distance_mm', 2.0),
            final_threshold_mm=self.config['control_params'].get('final_threshold_mm', 4.0),
            work_setpoint=self.current_setpoint,
            approach_setpoint=self.config['control_params'].get('approach_setpoint', 540),
            min_recovery_velocity_mm_s=self.config['control_params'].get('min_recovery_velocity_mm_s', 0.1)
        )
        
        # MEMORIA SENSOR (Punto 5): Almacena detecciones por cámara para tener visión completa
        import time

        # MEMORIA SENSOR (Punto 5): Almacena detecciones por cámara para tener visión completa
        self.global_state = {
            "cameras": {}, # {cam_id: {"chalks": [], "reflections": [], "timestamp": float}}
            "last_decision": {"off_list": [], "status_msg": "", "extra_data": {}}
        }
        
        # HISTORIAL DE MOVIMIENTO (Para cálculo de velocidad por cámara)
        # {cam_id: {"chalks": [{id, gx, gz...}], "timestamp": float}}
        self.camera_history = {}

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
#purueba
    def reload_config(self, path='oven_config.json'):
        """Recarga la configuración desde el disco y actualiza parámetros."""
        new_config = self._load_config(path)
        
        #1. Verificar si el modelo de profundidad ha cambiado para recargarlo
        old_depth_type = self.config.get('control_params', {}).get('depth_model_type', 'DepthAnythingV2_ViT_S')
        new_depth_type = new_config.get('control_params', {}).get('depth_model_type', 'DepthAnythingV2_ViT_S')
        
        if old_depth_type != new_depth_type:
            print(f"--- Recargando Motor de Profundidad: {new_depth_type} ---")
            self.analyzer.initialize_depth_engine(model_type=new_depth_type)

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
        
        # Sincronizar parámetros de control predictivo
        self.analyzer.update_control_params(
            thermal_inertia_constant=p.get('thermal_inertia_constant', 0.5),
            min_stop_distance_mm=p.get('min_stop_distance_mm', 2.0),
            final_threshold_mm=p.get('final_threshold_mm', 4.0),
            work_setpoint=p.get('work_setpoint', 600),
            approach_setpoint=p.get('approach_setpoint', 540),
            min_recovery_velocity_mm_s=p.get('min_recovery_velocity_mm_s', 0.1)
        )

    def _get_camera_config(self, camera_id):
        """Ayuda para obtener la configuración de una cámara por su ID."""
        return next((c for c in self.config['cameras'] if c['id'] == camera_id), self.config['cameras'][0])

    def map_to_global(self, camera_id, x_local, z_mm, override_gz=None):
        """
        Toma una detección local de una cámara y la proyecta al espacio global del horno.
        """
        cam_conf = self._get_camera_config(camera_id)
        x_min_win, x_max_win = cam_conf['x_window']
        z_min_win, z_max_win = cam_conf['z_window']

        #1. Proyectar X (Relativo al ancho de la ventana de la cámara)
        x_global = x_min_win + (x_local * (x_max_win - x_min_win))

        # 2. Aplicar Posicionamiento Estático o IA
        if override_gz is not None:
            z_mm_calibrated = override_gz
        else:
            # IA / Calibración Normal
            depth_factor = self.config['control_params'].get('depth_calibration_factor', 1.0)
            depth_bias = self.config['control_params'].get('depth_bias_mm', 0.0)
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

    def _get_resistor_zone(self, resistor):
        """Retorna 'IZQ', 'CEN' o 'DER' basado en el ID."""
        rid = resistor['id'].upper()
        if rid.startswith('IZQ_'): return 'IZQ'
        if rid.startswith('CEN_'): return 'CEN'
        if rid.startswith('DER_'): return 'DER'
        return 'GLOBAL'

    def _get_chalk_zone(self, gx):
        """Asigna una zona IZQ/CEN/DER a una coordenada X global (basado en config)."""
        # Valores de corte basados en la estructura del horno (966, 1934 son los límites en config)
        if gx < 966: return 'IZQ'
        if gx < 1934: return 'CEN'
        return 'DER'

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

    def get_last_state(self):
        """Retorna el último estado calculado de tizas (para cuando estamos en modo resistencias)."""
        dec = self.global_state["last_decision"]
        
        # Recuperar tizas consolidadas de todas las cámaras
        all_chalks = []
        for cam_id, data in self.global_state["cameras"].items():
            # Nota: Esto es una simplificación, en producción se usaría el ranking global
            # Pero para visualización basta con los chalks de memoria
            all_chalks.extend(data.get("chalks", []))
            
        return dec.get("off_list", []), dec.get("status_msg", ""), all_chalks, dec.get("extra_data", {})

    def reset_memory(self):
        """Limpia manualmente la memoria de todas las cámaras."""
        print("--- Reiniciando Memoria del Mapa Global ---")
        self.global_state["cameras"] = {}
        self.global_state["last_decision"] = {"off_list": [], "status_msg": "Memoria reiniciada.", "extra_data": {}}
        return True

    def determine_switches_to_off(self, chalks, reflections, camera_id="CAM_PILOTO", pos_mode="IA", validation_dt=None):
        """
        Lógica de Control Refinada:
        pos_mode: "IA", "HORIZONTAL", "VERTICAL"
        validation_dt: Tiempo manual en segundos para cálculo de velocidad
        """
        off_list = set()
        params = self.config['control_params']
        final_thresh = params['final_threshold_mm']
        approach_thresh = params.get('approach_threshold_mm', 12.0)
        balance_tol = params['balance_tolerance_mm']
        shutdown_empty = params.get('shutdown_untracked_zones', False)
        
        # Tiempos y Setpoints
        work_sp = params.get('work_setpoint', 600)
        approach_sp = params.get('approach_setpoint', 540)
        cool_sp = params.get('cooling_setpoint', 500)
        delay = params.get('cooling_delay_s', 5)

        # Mapa de estados detallados para el reporte
        detailed_statuses = {r['id']: "-" for r in self.config['resistors']}
        RID_TO_NAME = {r['id']: r['name'] for r in self.config['resistors']}

        # Ayuda para estados de resistencias (Para el grid del frontend)
        def get_res_state_string():
            return " | ".join([f"{rid}: {state}" for rid, state in detailed_statuses.items()])

        import time
        # 1. ACTUALIZAR MEMORIA SENSORIAL (Punto 5: Visión Panorama)
        # Protección (Punto 1): Si la nueva detección es vacía pero teníamos datos de hace menos de 10s, 
        # mantenemos los anteriores un poco más para evitar "parpadeos" en el mapa.
        if not chalks and camera_id in self.global_state["cameras"]:
            last_entry = self.global_state["cameras"][camera_id]
            if time.time() - last_entry["timestamp"] < 10:
                # No sobreescribimos con vacío todavía
                pass
            else:
                self.global_state["cameras"][camera_id] = {"chalks": [], "reflections": [], "timestamp": time.time()}
        else:
            self.global_state["cameras"][camera_id] = {
                "chalks": chalks,
                "reflections": reflections,
                "timestamp": time.time()
            }

        # 2. CONSOLIDAR PAREJAS (Tiza + Reflejo) -> ENTIDADES ÚNICAS
        # El usuario indica que Tiza y Reflejo son "una sola cosa una encima de otra".
        # Solo procesamos PARES validados por el analyzer.
        
        # 2. CONSOLIDACIÓN GLOBAL (Anti-Fantasmas)
        # Recolectamos todos los pares de todas las cámaras primero
        all_raw_pairs = []
        for cam_id, data in self.global_state["cameras"].items():
            raw_chalks = data["chalks"]
            raw_refs = data["reflections"]
            if not raw_chalks: continue

            for k, ref in enumerate(raw_refs):
                idx1, idx2 = ref['pair']
                if idx1 >= len(raw_chalks) or idx2 >= len(raw_chalks): continue
                c1, c2 = raw_chalks[idx1], raw_chalks[idx2]
                
                # Coordenadas locales promedio
                lx = (c1['x_map'] + c2['x_map']) / 2.0
                lz = (c1['z_mm'] + c2['z_mm']) / 2.0
                
                # Proyección global inicial (usando IA para Z)
                gx, gz = self.map_to_global(cam_id, lx, lz)
                
                all_raw_pairs.append({
                    'cam_id': cam_id,
                    'gx': gx,
                    'gz_ia': gz, # Profundidad errónea de la IA
                    'lx': lx,
                    'lz': lz,
                    'ref_dist': ref['dist_mm'],
                    'cam_pair_idx': k
                })

        if not all_raw_pairs:
            self.current_setpoint = work_sp
            self.cooling_mode = False
            final_msg_early = "ESPERANDO TIZAS...\n" + get_res_state_string()
            self.global_state["last_decision"] = {
                "off_list": [],
                "status_msg": final_msg_early,
                "extra_data": {'target_setpoint': work_sp, 'cooling_mode': False}
            }
            return [], final_msg_early, [], {'target_setpoint': work_sp}

        # 3. FUSIÓN POR COLUMNA (X)
        # Agrupamos detecciones que están en el mismo canal vertical (X similar)
        # Esto evita que dos cámaras viendo la misma tiza la cuenten como dos.
        consolidated_columns = []
        for p in sorted(all_raw_pairs, key=lambda x: x['gx']):
            merged = False
            for col in consolidated_columns:
                # Si está a menos de 200mm en X, asumimos que es la misma línea de tizas
                if abs(p['gx'] - col['avg_gx']) < 200:
                    col['pairs'].append(p)
                    col['avg_gx'] = sum(x['gx'] for x in col['pairs']) / len(col['pairs'])
                    merged = True
                    break
            if not merged:
                consolidated_columns.append({'avg_gx': p['gx'], 'pairs': [p]})

        # 4. RANKING Y ASIGNACIÓN ESTÁNDAR POR COLUMNA
        global_chalks = []
        for col in consolidated_columns:
            # Dentro de cada "columna" de tizas, las ordenamos por Z (IA) para decidir orden
            # Aunque el valor sea malo, el orden relativo suele ser estable
            # Invertido: Mayor valor = más cerca de la cámara (Frente)
            pairs_in_col = sorted(col['pairs'], key=lambda x: x['gz_ia'], reverse=True)
            
            # Sin embargo, como varias cámaras pueden ver el mismo par, 
            # primero deduplicamos los pares dentro de la columna por su Z_IA (si están muy cerca en Z)
            unique_pairs_in_col = []
            for p in pairs_in_col:
                is_dup = False
                for up in unique_pairs_in_col:
                    if abs(p['gz_ia'] - up['gz_ia']) < 150: # 15cm de margen para error de IA
                        is_dup = True
                        # Quedarse con la mejor vista (la que esté más centrada en su cámara)
                        if abs(p['lx'] - 0.5) < abs(up['lx'] - 0.5):
                            unique_pairs_in_col.remove(up)
                            unique_pairs_in_col.append(p)
                        break
                if not is_dup: unique_pairs_in_col.append(p)
            
            # Ahora sí, ranking final sobre tizas únicas en esta columna
            unique_pairs_in_col.sort(key=lambda x: x['gz_ia'], reverse=True)
            
            for i, p in enumerate(unique_pairs_in_col):
                # Aplicar Regla de Posición
                override_gz = None
                rules = self.config['control_params'].get('position_rules', {})
                if pos_mode == "HORIZONTAL":
                    override_gz = rules.get("HORIZONTAL", 1150)
                elif pos_mode == "VERTICAL":
                    lat_rules = rules.get("VERTICAL_DOBLE", [780, 1500])
                    override_gz = lat_rules[i] if i < len(lat_rules) else lat_rules[-1]
                elif pos_mode in ["LATERALES_4", "LATERALES_2"]:
                    lat_rules = rules.get(pos_mode, [610, 810])
                    override_gz = lat_rules[i] if i < len(lat_rules) else lat_rules[-1]
                
                # 4.1 CÁLCULO DE VELOCIDAD INDIVIDUAL
                velocity = 0.0
                prev_cam_data = self.camera_history.get(p['cam_id'])
                if prev_cam_data:
                    current_time = self.global_state["cameras"][p['cam_id']]["timestamp"]
                    
                    # Si el historial tiene el mismo timestamp, ya calculamos la velocidad 
                    # de esta cámara en este mismo "macro-ciclo" (falso frame). ¡Reutilizar!
                    if current_time == prev_cam_data["timestamp"]:
                        best_match = None
                        min_dx = 0.15
                        for prev_p in prev_cam_data.get("pairs", []):
                            dx = abs(p['lx'] - prev_p.get('x_map', 0))
                            if dx < min_dx:
                                min_dx = dx
                                best_match = prev_p
                        if best_match:
                            velocity = best_match.get('velocity_mm_s', 0.0)
                    else:
                        dt = validation_dt if validation_dt is not None else (current_time - prev_cam_data["timestamp"])
                        if dt > 0:
                            # Buscar pareja anterior por proximidad en X local
                            best_match = None
                            min_dx = 0.15 # 15% de tolerancia
                            for prev_p in prev_cam_data.get("pairs", []):
                                dx = abs(p['lx'] - prev_p.get('x_map', 0))
                                if dx < min_dx:
                                    min_dx = dx
                                    best_match = prev_p
                            
                            if best_match:
                                # Velocidad positiva hacia abajo (cuando ref_dist disminuye)
                                velocity = (best_match['ref_dist'] - p['ref_dist']) / dt

                # Re-proyectar con la distancia estándar
                gx, gz = self.map_to_global(p['cam_id'], p['lx'], p['lz'], override_gz=override_gz)
                
                pair_final = {
                    'id': f"{p['cam_id']}_P{p['cam_pair_idx']+1}",
                    'gx': gx,
                    'gz': gz,
                    'ref_dist': p['ref_dist'],
                    'x_map': p['lx'], # Guardar para el siguiente frame
                    'velocity_mm_s': velocity
                }
                global_chalks.append(pair_final)

        # 5. ACTUALIZAR HISTORIAL DE CÁMARA ACTUAL (Solo para el siguiente frame real)
        # Solo actualizamos la historia de LA cámara que se está enviando en esta llamada
        # para no "picar" el cálculo de velocidad de las otras cámaras en el mismo ciclo (IZQ/CEN/DER)
        if camera_id in self.global_state["cameras"]:
            current_pairs = [c for c in global_chalks if c['id'].startswith(camera_id)]
            if current_pairs:
                self.camera_history[camera_id] = {
                    "pairs": current_pairs,
                    "timestamp": self.global_state["cameras"][camera_id]["timestamp"]
                }
        
        # 4. PUNTO 1: Gestión de Inicio (Sin Reflejos)
        has_reflections = any(c['ref_dist'] is not None for c in global_chalks)
        if not has_reflections:
            self.current_setpoint = work_sp
            return [], "INICIO | Calentando (Esperando Reflejos)\n" + get_res_state_string(), global_chalks, {'target_setpoint': work_sp}

        # 5. EVALUACIÓN DE ESTADO GLOBAL
        all_arrived = all(c['ref_dist'] <= final_thresh for c in global_chalks if c['ref_dist'] is not None)
        all_approaching = all(c['ref_dist'] <= approach_thresh for c in global_chalks if c['ref_dist'] is not None)
        
        zones_x = self._get_unique_zones()
        
        zone_min_dist = {}
        for z_range in zones_x:
            z_chalks = [c for c in global_chalks if z_range[0] <= c['gx'] <= z_range[1]]
            dists = [c['ref_dist'] for c in z_chalks if c['ref_dist'] is not None]
            if dists: zone_min_dist[tuple(z_range)] = min(dists)

        # 6. MANTENER VELOCIDAD EN GLOBAL
        # Ahora que tenemos 'velocity_mm_s' en los chalks locales, asegurarnos que pase a global
        # (Ya está en 'chalks' -> 'global_state' -> 'all_chalks_unfiltered')
        # Pero verificar si 'map_to_global' lo preserva... 
        # map_to_global retorna coords, no dicta. 
        # Lo estamos haciendo en bucle arriba: 
        # all_chalks_unfiltered.append({**c, ...}) -> SI COPIA todo. OK.

        # 7. PROMEDIO DE VELOCIDAD GLOBAL
        all_velocities = [c.get('velocity_mm_s', 0.0) for c in global_chalks]
        avg_velocity = sum(all_velocities) / len(all_velocities) if all_velocities else 0.0
        
        # Detectar Frenado necesario
        # D_stop = D_min + (v * k)
        k_inertia = self.config['control_params'].get('thermal_inertia_constant', 0.5)
        min_stop = self.config['control_params'].get('min_stop_distance_mm', 2.0)
        
        # Usamos la velocidad máxima detected para seguridad
        max_velocity = max(all_velocities) if all_velocities else 0.0
        # Velocidad efectiva (solo si cae/positiva)
        eff_vel = max(0, max_velocity)
        
        braking_dist_global = min_stop + (eff_vel * k_inertia)
        
        # 7.5 CÁLCULO DE FRENADO POR TIZA (Individual)
        should_brake_global = False
        for c in global_chalks:
            v_c = c.get('velocity_mm_s', 0.0)
            eff_v_c = max(0, v_c)
            # Distancia de frenado personalizada por tiza: s_stop = Meta + Seguridad + (V * K)
            c['personal_braking_dist'] = final_thresh + min_stop + (eff_v_c * k_inertia)
            
            if c.get('ref_dist') is not None:
                if c['ref_dist'] <= c['personal_braking_dist']:
                    c['needs_local_brake'] = True
                    should_brake_global = True
                else:
                    c['needs_local_brake'] = False
        
        diff_global = 0
        is_globally_balanced = True
        if len(zone_min_dist) >= 2:
            diff_global = max(zone_min_dist.values()) - min(zone_min_dist.values())
            is_globally_balanced = diff_global <= balance_tol

        # 3. DETERMINAR SETPOINT Y MODO
        import time
        now = time.time()
        
        if all_arrived:
            # ... (enfriamiento logic stays same)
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
            
            # Actualizar estados para el reporte
            for rid in detailed_statuses:
                detailed_statuses[rid] = "OFF" if RID_TO_NAME.get(rid) in off_list else "ON"
            
            return sorted(list(off_list)), f"{status_msg}\n{get_res_state_string()}", global_chalks, {'target_setpoint': cool_sp, 'cooling_mode': True}

        # No estamos en enfriamiento total
        self.cooling_mode = False
        self.cooling_start_time = None
        
        # LÓGICA DE SETPOINT DINÁMICO (Predicción + Aproximación + Recuperación)
        min_v_rec = params.get('min_recovery_velocity_mm_s', 0.1)
        avg_dist = sum(c['ref_dist'] for c in global_chalks if c['ref_dist'] is not None) / len([c for c in global_chalks if c['ref_dist'] is not None]) if any(c['ref_dist'] is not None for c in global_chalks) else 999
        
        # Caso A: El vidrio se detuvo o va muy lento -> Necesita impulso (600°C)
        if avg_velocity < min_v_rec and not all_arrived:
            self.current_setpoint = work_sp
            # Si estamos a menos de 15mm, es un recalentamiento por bloqueo
            if avg_dist < 15:
                phase_name = f"RECALENTANDO (Stall @ {avg_dist:.1f}mm)"
            else:
                phase_name = f"IMPULSO (v={avg_velocity:.2f})"
        
        # Caso B: Velocidad normal/alta pero estamos en zona de frenado -> Bajar a 540°C
        elif should_brake_global:
            self.current_setpoint = approach_sp
            phase_name = f"FRENADO (v={max_velocity:.1f})"
        
        # Caso C: A punto de llegar (Aproximación estándar)
        elif all_approaching:
            self.current_setpoint = approach_sp
            phase_name = "APROXIMACIÓN"
        
        # Caso D: Proceso normal de bajada
        else:
            self.current_setpoint = work_sp
            phase_name = "TRABAJO"

        # 7. PROCESAMIENTO RESISTOR-CENTRIC (Puntos 2, 4 y 6)
        status_reports = []
        
        for r in self.config['resistors']:
            r_zone = self._get_resistor_zone(r)
            rtype = self._classify_resistor_type(r)

            # 1. Tizas que afectan a esta resistencia: 
            # Prioridad A: Tizas FÍSICAMENTE encima (Precisión)
            direct_chalks = [c for c in global_chalks 
                           if r['x_range'][0] <= c['gx'] <= r['x_range'][1] 
                           and r['z_range'][0] <= c['gz'] <= r['z_range'][1]]
            
            # Prioridad B: Tizas en la misma ZONA funcional (IZQ/CEN/DER)
            # (Crucial para Puertas y zonas donde la tiza no cae exactamente encima del resistor)
            functional_chalks = [c for c in global_chalks if self._get_chalk_zone(c['gx']) == r_zone]
            
            # Decisión: Si no hay tizas directamente encima, usamos las de su zona funcional
            target_chalks = direct_chalks if direct_chalks else functional_chalks
            has_chalks = len(target_chalks) > 0
            
            # Nombre corto para el reporte
            r_label = r['id'].replace('TECHO_','').replace('PUERTA_','P.').replace('FRENTE_','F.').replace('FONDO_','B.')

            if not has_chalks:
                detailed_statuses[r['id']] = "-"
                status_reports.append(f"{r_label}: -")
                continue

            z_dist = min(c['ref_dist'] for c in target_chalks if c['ref_dist'] is not None) if any(c['ref_dist'] is not None for c in target_chalks) else 9999
            
            # REGLAS DE APAGADO:
            # A. Arribo local (Punto 6)
            if z_dist <= final_thresh:
                # El usuario pide que FIN sea ON físicamente a 540C para proteger el vidrio.
                # PERO: Si estamos en RECALENTAMIENTO (Setpoint 600) para desbloquear otra zona, 
                # es mejor apagar esta para no sobrecalentar lo que ya llegó.
                if "RECALENTANDO" in phase_name:
                    off_list.add(r['name'])
                    status_reports.append(f"{r_label}: FIN-OFF")
                    detailed_statuses[r['id']] = "FIN-OFF"
                else:
                    status_reports.append(f"{r_label}: FIN")
                    detailed_statuses[r['id']] = "FIN"
                
                # REGLA DE VECINDAD POR ARRIBO (Propagación del apagado):
                # Si esta resistencia llegó, apagar vecinos que NO tengan sus propias tizas activas
                for r_adj in self.config['resistors']:
                    if r_adj['name'] == r['name']: continue
                    cx1, cz1 = (r['x_range'][0]+r['x_range'][1])/2, (r['z_range'][0]+r['z_range'][1])/2
                    cx2, cz2 = (r_adj['x_range'][0]+r_adj['x_range'][1])/2, (r_adj['z_range'][0]+r_adj['z_range'][1])/2
                    dist_geo = ((cx1-cx2)**2 + (cz1-cz2)**2)**0.5
                    
                    if dist_geo < 600:
                        adj_zone = self._get_resistor_zone(r_adj)
                        adj_has_chalks = any(c for c in global_chalks 
                                             if (r_adj['x_range'][0] <= c['gx'] <= r_adj['x_range'][1] 
                                                 and r_adj['z_range'][0] <= c['gz'] <= r_adj['z_range'][1])
                                             or self._get_chalk_zone(c['gx']) == adj_zone)
                        
                        if not adj_has_chalks:
                            off_list.add(r_adj['name'])
                            detailed_statuses[r_adj['id']] = "PROPAGAC"

                status_reports.append(f"{r_label}: FIN")
                detailed_statuses[r['id']] = "FIN"
                continue

            # B. Frenado Predictivo LOCAL
            if any(c.get('needs_local_brake') for c in target_chalks):
                off_list.add(r['name'])
                status_reports.append(f"{r_label}: BRAKE")
                detailed_statuses[r['id']] = "BRAKE"
                continue

            # B. Flotado a 540C (Llegando a la meta balanceados)
            if all_approaching and is_globally_balanced:
                status_reports.append(f"{r_label}: FLOAT")
                detailed_statuses[r['id']] = "FLOAT"
                continue

            # C. Balanceo Agresivo y Adyacencias
            is_fastest_area = (z_dist == min(zone_min_dist.values())) if zone_min_dist else False
            
            if not is_globally_balanced and is_fastest_area:
                off_list.add(r['name'])
                
                if diff_global > (balance_tol * 1.5):
                    for r_adj in self.config['resistors']:
                        cx1, cz1 = (r['x_range'][0]+r['x_range'][1])/2, (r['z_range'][0]+r['z_range'][1])/2
                        cx2, cz2 = (r_adj['x_range'][0]+r_adj['x_range'][1])/2, (r_adj['z_range'][0]+r_adj['z_range'][1])/2
                        dist_geo = ((cx1-cx2)**2 + (cz1-cz2)**2)**0.5
                        if dist_geo < 600:
                            off_list.add(r_adj['name'])

                status_reports.append(f"{r_label}: OFF")
                detailed_statuses[r['id']] = "OFF"
                continue
            
            status_reports.append(f"{r_label}: OK")
            detailed_statuses[r['id']] = "OK"

        # 8. SINCRONIZACIÓN FINAL (Punto Crítico): 
        # Asegurar que el reporte de texto coincida con la lista real de switches apagados
        final_status_reports = []
        for r in self.config['resistors']:
            is_off_global = r['name'] in off_list
            local_state = detailed_statuses[r['id']]
            
            # Si está en la lista de apagado pero el estado local es ON o similar, corregir
            if is_off_global and local_state in ['OK', 'FIN', 'FLOAT', '-', 'ON']:
                # Decidir si es un apagado por balanceo o por predicción
                if "FRENADO" in phase_name or "BRAKE" in local_state:
                    detailed_statuses[r['id']] = "BRAKE"
                else:
                    detailed_statuses[r['id']] = "OFF"
            
            # Si NO está en la lista de apagado pero el estado local decía OFF, corregir a ON/OK
            elif not is_off_global and local_state in ['OFF', 'BRAKE', 'FIN-OFF']:
                 detailed_statuses[r['id']] = "OK"

            # Re-generar etiqueta corta para el reporte
            r_label = r['id'].replace('TECHO_','').replace('PUERTA_','P.').replace('FRENTE_','F.').replace('FONDO_','B.')
            final_status_reports.append(f"{r_label}: {detailed_statuses[r['id']]}")

        final_msg = f"{phase_name} ({self.current_setpoint}C) | " + " | ".join(final_status_reports)
        
        final_off_list = sorted(list(off_list))
        extra_data = {'target_setpoint': self.current_setpoint, 'cooling_mode': False}
        
        # PERSISTENCIA: Guardar esta decisión para cuando el usuario cambie a modo Resistencias
        full_status_msg = f"{final_msg}\n{get_res_state_string()}"
        self.global_state["last_decision"] = {
            "off_list": final_off_list,
            "status_msg": full_status_msg,
            "extra_data": extra_data
        }
        
        return final_off_list, full_status_msg, global_chalks, extra_data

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
