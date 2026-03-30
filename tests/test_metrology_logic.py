import sys
import os
import unittest
import numpy as np
from unittest.mock import MagicMock

# Ajuste manual del path para permitir importacion de modulos locales
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from src.functions.geometry_validator import ChalkGeometryValidator
    from src.functions.geometry import pixels_to_mm_pinhole
except ImportError as e:
    print(f"Error de importacion: {e}. Asegurese de ejecutar el test desde el root del proyecto.")
    sys.exit(1)

class TestMetrologyLogic(unittest.TestCase):
    """
    Test de Integridad Logica v2: Validacion de Emparejamiento Relativo.
    Verifica que el sistema sea resiliente a sesgos de profundidad de la IA.
    """

    def setUp(self):
        self.validator = ChalkGeometryValidator()
        self.validator.sql_bridge = MagicMock()
        self.validator._dynamic_map_cache = {}
        self.validator._last_active_id = None

    def test_dynamic_mapping_proportions(self):
        """Verifica que el calculo de X basado en porcentajes sea exacto."""
        self.validator.sql_bridge.get_active_loading_data.return_value = [
            {'id_cargue': 'TYPE_3', 'id_pieza': 'P1_CEN', 'width_mm': 2100, 'height_mm': 1200, 'rel_pos': 0.5}
        ]
        dynamic_map = self.validator.get_dynamic_loading_map("TYPE_3")
        expected_x = 250 + (2100 * 0.5)
        self.assertEqual(dynamic_map[0]['x_target'], expected_x)
        print(f"TEST PASSED: Calculo Proporcional TYPE_3 Correcto ({expected_x}mm)")

    def test_relative_matching_with_ai_bias(self):
        """
        Caso: La IA tiene un sesgo de 300mm de profundidad (hallucinación).
        Validacion: El sistema debe realizar el match por ranking jerarquico.
        """
        # Cargue TYPE_3: Se espera pieza a 1150mm
        self.validator.sql_bridge.get_active_loading_data.return_value = [
            {'id_cargue': 'TYPE_3', 'id_pieza': 'P1_CEN', 'width_mm': 2100, 'height_mm': 1200, 'rel_pos': 0.5}
        ]
        
        # Deteccion con sesgo masivo: 1450mm vs 1150mm esperado
        detections = [{'global_x': 1300, 'z_raw': 1450}]
        
        results = self.validator.match_detections_by_hierarchy(detections, "TYPE_3")
        
        target_det = results[0]
        self.assertEqual(target_det['id_pieza'], "P1_CEN")
        self.assertEqual(target_det['ia_offset_mm'], 300.0)
        self.assertFalse(target_det['is_noise'])
        print(f"TEST PASSED: Match Relativo exitoso con sesgo de +300mm")

    def test_hierarchy_multi_piece(self):
        """
        Caso: Dos piezas en TYPE_2.
        Validacion: El mas cercano detectado debe ir a la pieza mas cercana del mapa.
        """
        # TYPE_2: P1_IZQ (z=1150), P2_DER (z=1150) -> En este caso son iguales, el match es por X/orden
        self.validator.sql_bridge.get_active_loading_data.return_value = [
            {'id_cargue': 'TYPE_2', 'id_pieza': 'P1_IZQ', 'width_mm': 1000, 'height_mm': 1000, 'rel_pos': 0.5},
            {'id_cargue': 'TYPE_2', 'id_pieza': 'P2_DER', 'width_mm': 1000, 'height_mm': 1000, 'rel_pos': 0.5}
        ]
        
        # Simulamos dos detecciones
        detections = [
            {'global_x': 680, 'z_raw': 1200},  # Para P1_IZQ
            {'global_x': 2000, 'z_raw': 1210}  # Para P2_DER
        ]
        
        results = self.validator.match_detections_by_hierarchy(detections, "TYPE_2")
        
        self.assertEqual(results[0]['id_pieza'], "P1_IZQ")
        self.assertEqual(results[1]['id_pieza'], "P2_DER")
        print("TEST PASSED: Jerarquia Multi-pieza Correcta")

    def test_pinhole_math(self):
        """Verifica la conversion px -> mm."""
        result = pixels_to_mm_pinhole(10.0, 1080, 800.0, 4.3, 4.5)
        self.assertAlmostEqual(result, 7.7519, places=3)
        print("TEST PASSED: Matematica Pinhole Validada")

if __name__ == '__main__':
    unittest.main()
