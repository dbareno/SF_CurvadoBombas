import json
import os
import numpy as np
import logging
from typing import Tuple, Optional, Dict, Any, List
from src.functions.sql_bridge import SQLBridge

class ChalkGeometryValidator:
    """
    Gestiona la validacion de detecciones mediante Lógica de Emparejamiento Relativo.
    Prioriza la jerarquía y el orden de las piezas sobre los valores absolutos de profundidad.
    """
    _instance = None
    _config_cache = None
    _last_mtime = 0
    _dynamic_map_cache = {}
    _last_active_id = None

    def __new__(cls, config_path: str = "oven_config.json"):
        if cls._instance is None:
            cls._instance = super(ChalkGeometryValidator, cls).__new__(cls)
            cls._instance.config_path = config_path
            cls._instance.sql_bridge = SQLBridge()
        return cls._instance

    def _load_config(self) -> Dict[str, Any]:
        """Carga configuracion con sistema de cache."""
        try:
            if not os.path.exists(self.config_path):
                return {}
            mtime = os.path.getmtime(self.config_path)
            if self._config_cache is None or mtime > self._last_mtime:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    self._config_cache = json.load(f)
                self._last_mtime = mtime
                self._dynamic_map_cache = {}
            return self._config_cache
        except Exception as e:
            logging.error(f"Error al cargar configuracion: {e}")
            return {}

    def get_dynamic_loading_map(self, loading_id: str) -> List[Dict[str, Any]]:
        """Calcula el mapa teorico de tizas basado en proporciones SQL."""
        sql_data = self.sql_bridge.get_active_loading_data()
        active_id = sql_data[0]['id_cargue'] if sql_data else loading_id
        
        if active_id in self._dynamic_map_cache and active_id == self._last_active_id:
            return self._dynamic_map_cache[active_id]

        config = self._load_config()
        loading_types = config.get("loading_types", {})
        target_rules = loading_types.get(active_id, loading_types.get("TYPE_GENERIC", {}))
        json_pieces = target_rules.get("pieces", [])
        
        dynamic_map = []
        for rule in json_pieces:
            piece_sql = next((p for p in sql_data if p['id_pieza'] == rule['id_pieza']), None)
            width_mm = piece_sql['width_mm'] if piece_sql else 1500.0
            x_target = rule.get("x_origin", 0.0) + (width_mm * rule.get("x_percentage", 0.0))
            
            dynamic_map.append({
                "id_pieza": rule['id_pieza'],
                "x_target": x_target,
                "z_target": rule.get("z_target", 1150.0),
                "width_mm": width_mm
            })

        self._dynamic_map_cache[active_id] = dynamic_map
        self._last_active_id = active_id
        return dynamic_map

    def match_detections_by_hierarchy(self, detections_to_validate: List[Dict[str, Any]], loading_id: str) -> List[Dict[str, Any]]:
        """
        Algoritmo de Emparejamiento por Cercania (Nearest Neighbor Matching).
        Asigna IDs de pieza basándose en el ranking de profundidad para mitigar sesgos de la IA.
        """
        # 1. Obtener piezas teoricas y ordenarlas por profundidad (del frente hacia el fondo)
        target_map = self.get_dynamic_loading_map(loading_id)
        if not target_map:
            # Modo fallback: Si no hay mapa, todas las detecciones son ruido o libres
            for d in detections_to_validate: d['is_noise'] = False
            return detections_to_validate
            
        sorted_targets = sorted(target_map, key=lambda x: x['z_target'])
        
        # 2. Filtrado PREVENTIVO por X (ROI dinámico)
        # Solo aceptamos candidatos que esten en las franjas de X calculadas
        config = self._load_config()
        tolerance = config.get("control_params", {}).get("loading_tolerance_mm", 50.0)
        
        candidates = []
        for det in detections_to_validate:
            gx = det.get('global_x', 0)
            best_match_x = False
            for target in sorted_targets:
                # Tolerancia de busqueda ampliada en X para capturar candidatos
                x_tol = tolerance + (target['width_mm'] * 0.15)
                if abs(gx - target['x_target']) <= x_tol:
                    best_match_x = True
                    break
            if best_match_x:
                candidates.append(det)
            else:
                det['is_noise'] = True # Fuera de zona lateral

        if not candidates: return detections_to_validate

        # 3. ORDENAMIENTO POR RANKING (Jerarquia Relativa)
        # Ordenamos detecciones por el valor absoluto que entrego la IA
        candidates.sort(key=lambda x: x['z_raw'])
        
        # 4. ASIGNACION POR RANKING
        # El primero mas cercano detectado -> Primera pieza mas cercana teorica
        logging.info(f"Iniciando Emparejamiento Relativo para {len(candidates)} candidatos.")
        
        processed_count = 0
        for i, det in enumerate(candidates):
            if i < len(sorted_targets):
                target = sorted_targets[i]
                det['id_pieza'] = target['id_pieza']
                det['z_target'] = target['z_target']
                det['is_noise'] = False
                
                # Cálculo del Offset de Calibracion (Alucinacion de IA)
                # Este valor ayuda a entender si la IA esta viendo el horno movido
                offset = det['z_raw'] - target['z_target']
                det['ia_offset_mm'] = offset
                
                logging.info(f"MATCH: {target['id_pieza']} -> Z_IA: {det['z_raw']:.0f}, Z_OBJ: {target['z_target']:.0f} (Offset: {offset:+.0f}mm)")
                processed_count += 1
            else:
                # Detecciones extra en la misma zona se marcan como ruido (duplicados)
                det['is_noise'] = True
                
        return detections_to_validate

    def is_valid_loading_zone(self, detected_x: float, detected_z: float, loading_id: str) -> Tuple[bool, Optional[str], Optional[float]]:
        """Deprecated: Usar match_detections_by_hierarchy para mayor resiliencia."""
        # Se mantiene por compatibilidad pero con logica relajada
        pieces = self.get_dynamic_loading_map(loading_id)
        for p in pieces:
            if abs(detected_x - p['x_target']) < 200: # Rango amplio
                return True, p['id_pieza'], p['z_target']
        return False, None, None
