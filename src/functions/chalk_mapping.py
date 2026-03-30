"""
Sistema de Mapeo de Tizas y Lógica de Control de Horno:
Traduce las detecciones de píxeles en coordenadas reales (mm) y gestiona los estados de cocción.

Componentes:
- FurnaceState: Implementa el patrón 'State' para manejar los modos: TRABAJO, FRENADO, ARRIBO y ENFRIAMIENTO.
- ChalkMappingSystem: El orquestador principal que fusiona datos de múltiples cámaras, 
  mantiene el historial de velocidad y decide qué resistencias apagar (frenado predictivo).
- Integración: Reporta trazabilidad a MongoDB y guarda configuraciones en oven_config.json.
"""
import time
import os
import json
import datetime
import numpy as np
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional, Any
from src.functions.analyzer import RoboflowAnalyzer, ContourAnalyzer
from src.functions.mongo_connector import MongoConnector
from src.core.process_correlator import ProcessCorrelator
import src.core.geometry_validator as validator

class FurnaceState(ABC):
    @abstractmethod
    def process(self, context: 'ChalkMappingSystem', global_chalks: List[Dict]) -> Tuple[List[str], str, Dict]:
        pass

class TrabajoState(FurnaceState):
    def process(self, context, global_chalks):
        params = context.config['control_params']
        work_sp = params.get('work_setpoint', 600)
        off_list = []
        status_msg = f"TRABAJO ({work_sp}C)"
        
        # Lógica de balanceo agresivo si no es uniforme
        return off_list, status_msg, {'target_setpoint': work_sp, 'phase': 'TRABAJO'}

class FrenadoState(FurnaceState):
    def process(self, context, global_chalks):
        params = context.config['control_params']
        approach_sp = params.get('approach_setpoint', 540)
        off_list = []
        # Apagar resistencias predictivamente
        for c in global_chalks:
            if c.get('needs_local_brake'):
                # Encontrar resistencias asociadas a esta tiza
                for r in context.config['resistors']:
                    if r['x_range'][0] <= c['gx'] <= r['x_range'][1] and r['z_range'][0] <= c['gz'] <= r['z_range'][1]:
                        off_list.append(r['name'])
                        
        status_msg = f"FRENADO PREDICTIVO ({approach_sp}C)"
        return list(set(off_list)), status_msg, {'target_setpoint': approach_sp, 'phase': 'FRENADO'}

class ArriboState(FurnaceState):
    def process(self, context, global_chalks):
        params = context.config['control_params']
        cool_sp = params.get('cooling_setpoint', 500)
        return [], f"ARRIBO DETECTADO ({cool_sp}C)", {'target_setpoint': cool_sp, 'phase': 'ARRIBO'}

class EnfriamientoState(FurnaceState):
    def process(self, context, global_chalks):
        params = context.config['control_params']
        cool_sp = params.get('cooling_setpoint', 500)
        delay = params.get('cooling_delay_s', 5)
        now = time.time()
        elapsed = now - context.cooling_start_time
        
        if elapsed < delay:
            off_list = [r['name'] for r in context.config['resistors']]
            msg = f"ENFRIAMIENTO ACTIVO (OFF {int(delay - elapsed)}s)"
            return off_list, msg, {'target_setpoint': cool_sp, 'phase': 'ENFRIAMIENTO_TOTAL'}
        else:
            return [], f"ENFRIAMIENTO: MANTENIENDO {cool_sp}C", {'target_setpoint': cool_sp, 'phase': 'ENFRIAMIENTO_RAMPA'}

class ChalkMappingSystem:
    def __init__(self, method='roboflow', api_key=None, config_path='oven_config.json'):
        """
        Sistema de Mapeo Espacial con soporte Multicámara y lógica de Estados (PID Visual).
        """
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

        # 4. Estado de Control Dinámico
        self.state = TrabajoState()
        self.cooling_mode = False
        self.cooling_start_time = None
        self.current_setpoint = self.config['control_params'].get('work_setpoint', 600)
        self.depth_failsafe_active = False

        # Sincronizar parámetros iniciales
        self.analyzer.update_control_params(
            thermal_inertia_constant=self.config['control_params'].get('thermal_inertia_constant', 0.5),
            min_stop_distance_mm=self.config['control_params'].get('min_stop_distance_mm', 2.0),
            final_threshold_mm=self.config['control_params'].get('final_threshold_mm', 4.0),
            work_setpoint=self.current_setpoint,
            approach_setpoint=self.config['control_params'].get('approach_setpoint', 540),
            min_recovery_velocity_mm_s=self.config['control_params'].get('min_recovery_velocity_mm_s', 0.1)
        )
        
        self.global_state = {
            "cameras": {}, 
            "last_decision": {"off_list": [], "status_msg": "", "extra_data": {}}
        }
        self.camera_history = {}
        
        # 5. Inicializar el conector MongoDB para trazabilidad
        try:
            self.mongo = MongoConnector()
            print("MongoDB Connector inicializado para trazabilidad.")
        except Exception as e:
            print(f"Error inicializando MongoDB: {e}")
            self.mongo = None

        # 6. Inicializar el correlacionador de procesos
        self.correlator = ProcessCorrelator()

    def _load_config(self, path):
        if not os.path.exists(path):
            print(f"ADVERTENCIA: {path} no encontrado. Creando configuración básica.")
            default_config = {
                "cameras": [],
                "resistors": [],
                "control_params": {
                    "final_threshold_mm": 5.0, 
                    "balance_tolerance_mm": 2.0, 
                    "max_depth_limit_mm": 2337.0, 
                    "num_cameras": 2,
                    "thermal_inertia_constant": 0.5,
                    "min_stop_distance_mm": 2.0,
                    "approach_setpoint": 540,
                    "work_setpoint": 600,
                    "cooling_setpoint": 500,
                    "cooling_delay_s": 5
                }
            }
            return default_config
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def reload_config(self, path='oven_config.json'):
        self.config = self._load_config(path)
        p = self.config.get('control_params', {})
        self.analyzer.set_camera_params(
            distance_mm=p.get('default_cam_distance_mm', 1000.0), 
            focal_length_mm=p.get('focal_length_mm', 4.3), 
            sensor_height_mm=p.get('sensor_height_mm', 4.5), 
            max_depth_limit_mm=p.get('max_depth_limit_mm', 2337.0)
        )
        self.analyzer.update_control_params(
            thermal_inertia_constant=p.get('thermal_inertia_constant', 0.5),
            min_stop_distance_mm=p.get('min_stop_distance_mm', 2.0),
            final_threshold_mm=p.get('final_threshold_mm', 4.0),
            work_setpoint=p.get('work_setpoint', 600),
            approach_setpoint=p.get('approach_setpoint', 540)
        )

    def map_to_global(self, camera_id, x_local, z_mm, override_gz=None):
        cam_conf = next((c for c in self.config['cameras'] if c['id'] == camera_id), self.config['cameras'][0])
        x_min, x_max = cam_conf['x_window']
        z_min, z_max = cam_conf['z_window']
        
        x_global = x_min + (x_local * (x_max - x_min))
        
        if override_gz is not None:
            z_mm_calibrated = override_gz
        else:
            p = self.config['control_params']
            z_mm_calibrated = (z_mm * p.get('depth_calibration_factor', 1.0)) + p.get('depth_bias_mm', 0.0)
        
        max_z = self.config['control_params'].get('max_depth_limit_mm', 2337.0)
        z_norm = min(max(z_mm_calibrated / max_z, 0.0), 1.0)
        z_global = z_min + (z_norm * (z_max - z_min))
        
        return x_global, z_global

    def determine_switches_to_off(self, chalks, reflections, camera_id="CAM_PILOTO", pos_mode="IA", validation_dt=None):
        now_ts = time.time()
        params = self.config['control_params']
        final_thresh = params['final_threshold_mm']
        k_inertia = params.get('thermal_inertia_constant', 0.5)
        min_stop = params.get('min_stop_distance_mm', 2.0)
        
        # --- RASTREO FIFO Y TELEMETRÍA (PC1 -> CURVADO) ---
        # El correlador consulta su propia telemetría vía SQL pool
        self.correlator.run_tracking_cycle()
        
        # 1. ACTUALIZAR MEMORIA Y CÁLCULO DE VELOCIDAD (Derivada precisa)
        self.global_state["cameras"][camera_id] = {"chalks": chalks, "reflections": reflections, "timestamp": now_ts}
        
        global_chalks = []
        # Fusionar tizas de todas las cámaras y calcular velocidades mm/s
        for cam_id, data in self.global_state["cameras"].items():
            cam_ts = data["timestamp"]
            prev_data = self.camera_history.get(cam_id)
            dt = (cam_ts - prev_data["timestamp"]) if prev_data else 0
            
            for i, c in enumerate(data["chalks"]):
                # Buscar tiza anterior para velocidad
                velocity = 0.0
                if prev_data and dt > 0:
                    for pc in prev_data["chalks"]:
                        if abs(c['x_map'] - pc['x_map']) < 0.1: # Tolerancia 10%
                            # Ref dist es la métrica de bajada
                            # delta_d / delta_t
                            curr_dist = next((r['dist_mm'] for r in reflections if i in r['pair']), None)
                            prev_dist = next((r['dist_mm'] for r in prev_data["reflections"] if pc['id'] in r['pair']), None)
                            if curr_dist is not None and prev_dist is not None:
                                velocity = (prev_dist - curr_dist) / dt
                                break
                
                gx, gz = self.map_to_global(cam_id, c['x_map'], c['z_mm'])
                
                # Cálculo de Inercia Térmica: s_stop = meta + seguridad + (v * k)
                # Usamos curr_dist si existe para el s_stop
                c_dist = next((r['dist_mm'] for r in reflections if i in r['pair']), 0)
                braking_dist = final_thresh + min_stop + (max(0, velocity) * k_inertia)
                
                # --- ASOCIACIÓN DE ID PIEZA (JSON) ---
                tipo = validator.get_current_metadata().get("tipo_cargue", "ESTANDAR")
                loading_info = self.config.get("loading_types", {}).get(tipo, {})
                id_pieza = "DESCONOCIDO"
                if loading_info:
                    for piece in loading_info.get("pieces", []):
                        # Tolerancia de 300mm para asociar tiza a pieza
                        if abs(gx - piece['x_origin']) < 300:
                            id_pieza = piece['id_pieza']
                            break

                global_chalks.append({
                    'id': f"{cam_id}_{c['id']}",
                    'gx': gx, 'gz': gz,
                    'ref_dist': c_dist,
                    'velocity_mm_s': velocity,
                    'id_pieza': id_pieza,
                    'needs_local_brake': c_dist <= braking_dist and c_dist > final_thresh
                })
        
        # Guardar historial
        self.camera_history[camera_id] = {"chalks": chalks, "reflections": reflections, "timestamp": now_ts}

        # 2. TRANSICIÓN DE ESTADOS
        all_arrived = all(c['ref_dist'] <= final_thresh for c in global_chalks) if global_chalks else False
        any_braking = any(c['needs_local_brake'] for c in global_chalks)
        
        if all_arrived:
            if not self.cooling_mode:
                self.cooling_mode = True
                self.cooling_start_time = now_ts
                self.state = EnfriamientoState()
        elif any_braking:
            self.state = FrenadoState()
            self.cooling_mode = False
        else:
            self.state = TrabajoState()
            self.cooling_mode = False

        # 3. PROCESAR ESTADO
        off_list, status_msg, extra_data = self.state.process(self, global_chalks)
        
        # 4. FAILSAFE DE PROFUNDIDAD
        # Si la profundidad media de las tizas se aleja mucho de lo esperado o el mapa es nulo
        # En el analyzer se debe setear una flag si falla el anclaje
        if getattr(self.analyzer, 'depth_error_count', 0) > 5:
            self.depth_failsafe_active = True
            extra_data['alert'] = "CRITICAL: Fallo en Anclaje de Profundidad. Activando modo Fijo."
            self.analyzer.use_fixed_depth = True

        self.global_state["last_decision"] = {
            "off_list": off_list,
            "status_msg": status_msg,
            "extra_data": extra_data,
            "processed_metrics": {
                "avg_velocity_mm_s": np.mean([c['velocity_mm_s'] for c in global_chalks]) if global_chalks else 0,
                "max_velocity_mm_s": np.max([c['velocity_mm_s'] for c in global_chalks]) if global_chalks else 0,
                "depth_failsafe": self.depth_failsafe_active
            }
        }

        # 5. GUARDAR TRAZABILIDAD EN MONGODB
        if self.mongo and self.mongo.client:
             try:
                 document = {
                     "timestamp": now_ts,
                     "iso_time": datetime.datetime.fromtimestamp(now_ts).isoformat(),
                     "camera_id": camera_id,
                     "status_msg": status_msg,
                     "off_list": off_list,
                     "extra_data": extra_data,
                     "metrics": self.global_state["last_decision"]["processed_metrics"],
                     "num_chalks": len(global_chalks),
                     "global_chalks": global_chalks 
                 }
                 
                 # Sincronizar datos de correlacion (Cargues y Cola FIFO)
                 document = self.correlator.sync_log_entry(document)
                 
                 self.mongo.insert_single_document(document)
             except Exception as e:
                 print(f"Error al guardar trazabilidad en Mongo: {e}")
        
        return off_list, status_msg, global_chalks, extra_data

    def visualize_oven_map(self, global_chalks, save_path='debug_output/oven_global_map.png'):
        """Genera una imagen del mapa global del horno (Headless)."""
        import matplotlib
        matplotlib.use('Agg') # Modo sin ventana
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_facecolor('#1e293b') # Slate 800 (Themed)
        
        # 1. Dibujar resistencias
        resistors = self.config.get('resistors', [])
        max_x = 2900
        max_z = self.config.get('control_params', {}).get('max_depth_limit_mm', 2337)

        for r in resistors:
            x1, x2 = r['x_range']
            z1, z2 = r['z_range']
            # Normalizar para el plot si es necesario, o usar mm directamente
            rect = plt.Rectangle((x1, z1), x2-x1, z2-z1, alpha=0.2, color='#38bdf8', edit_edgecolor='#0ea5e9')
            ax.add_patch(rect)
            ax.text(x1 + (x2-x1)/2, z1 + (z2-z1)/2, r['id'], 
                    fontsize=8, color='white', ha='center', va='center', fontweight='bold')

        # 2. Dibujar tizas
        for c in global_chalks:
            # global_chalks gx/gz ya están normalizados 0-1 o en mm? 
            # ChalkMappingSystem usa mm para gx/gz internos.
            ax.scatter(c['gx'], c['gz'], marker='o', s=300, color='#f43f5e', edgecolors='white', zorder=5)
            ax.text(c['gx'], c['gz'] - 50, f"Tiza {c['id']}", color='white', ha='center', fontweight='bold', fontsize=10)

        ax.set_xlim(0, max_x)
        ax.set_ylim(max_z, 0) # 0 arriba (Entrada)
        ax.set_title("MAESTRO DE CALIBRACIÓN - FUSIÓN IA", color='white', pad=20, fontweight='bold')
        ax.set_xlabel("Ancho (mm)", color='#94a3b8')
        ax.set_ylabel("Profundidad (mm)", color='#94a3b8')
        
        # Styling
        for spine in ax.spines.values():
            spine.set_color('#334155')
        ax.tick_params(colors='#94a3b8')
        ax.grid(True, alpha=0.1, color='white')
        
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, facecolor='#0f172a')
        plt.close()
        print(f"Mapa global guardado en: {save_path}")
