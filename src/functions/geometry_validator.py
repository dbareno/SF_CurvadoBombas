"""
Modulo de Validacion Geometria:
Este archivo mantiene la configuracion dinamica de la pieza identificada por el correlacionador.
Proporciona informacion sobre el tipo de cargue, dimensiones y distribucion de tizas esperada.
"""

from typing import Dict, List, Optional
import json
import os

# Almacenamiento global del estado de la pieza actual
_current_piece: Dict = {
    "power_app_id": "DESCONOCIDO",
    "tipo_cargue": "ESTANDAR",
    "dimensiones": {"ancho": 0, "alto": 0},
    "x_percentages": [25, 50, 75], # Porcentajes de busqueda de tizas en X
    "timestamp_asignacion": 0
}

def update_piece_metadata(id_powerapp: str, tipo_cargue: str, dimensiones: Dict, x_percentages: List[float]):
    """
    Actualiza los metadatos de la pieza en tiempo real.
    Llamado desde process_correlator.py tras detectar un evento fisico.
    """
    global _current_piece
    _current_piece["power_app_id"] = id_powerapp
    _current_piece["tipo_cargue"] = tipo_cargue
    _current_piece["dimensiones"] = dimensiones
    _current_piece["x_percentages"] = x_percentages
    _current_piece["timestamp_asignacion"] = 0 # Reservado para tiempo real
    
    print(f"[GEOMETRY-VALIDATOR] Metadata actualizada: {id_powerapp} ({tipo_cargue})")

def get_current_metadata() -> Dict:
    """Retorna los metadatos de la pieza que esta siendo procesada actualmente."""
    return _current_piece

def get_search_zones() -> List[float]:
    """Retorna los porcentajes de busqueda (x_percentages) para la IA."""
    return _current_piece.get("x_percentages", [])

def get_piece_info() -> str:
    """Retorna una cadena informativa de la pieza para logs y visualizacion."""
    id_p = _current_piece.get("power_app_id", "DESCONOCIDO")
    tipo = _current_piece.get("tipo_cargue", "N/A")
    return f"ID: {id_p} | TIPO: {tipo}"
