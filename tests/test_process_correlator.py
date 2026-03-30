import sys
import os
import unittest
import json
from unittest.mock import patch, MagicMock
from collections import deque

# Añadir el root del proyecto al sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.functions.process_correlator import ProcessCorrelator

class TestProcessCorrelatorRobust(unittest.TestCase):
    def setUp(self):
        # Inicializamos con capacidad reducida para probar límites fácilmente
        self.correlator = ProcessCorrelator(capacity=3)

    def test_initialization(self):
        """Verifica el estado inicial del sistema."""
        self.assertEqual(self.correlator.pipeline_queue.maxlen, 3)
        self.assertEqual(len(self.correlator.pipeline_queue), 0)
        self.assertIsNone(self.correlator.current_cargue)
        self.assertEqual(self.correlator.last_pc3_value, 0.0)

    # --- PRUEBAS DE LÓGICA DE HISTÉRESIS ---
    
    def test_pc3_hysteresis_boundary_cases(self):
        """Prueba casos de borde para la histéresis de PC3."""
        # Caso 1: Exactamente en la referencia superior
        self.correlator.last_pc3_value = 450.0
        self.assertTrue(self.correlator.detect_pc3_hysteresis(419.9), "Debe disparar con 419.9 si antes estaba en 450")
        
        # Caso 2: Justo por debajo de la referencia de disparo pero sin haber subido a 450 antes
        self.correlator.last_pc3_value = 449.0
        self.assertFalse(self.correlator.detect_pc3_hysteresis(410.0), "No debe disparar si no alcanzó el upper_reference (450)")

        # Caso 3: Recuperación de temperatura (subida)
        self.correlator.last_pc3_value = 400.0
        self.assertFalse(self.correlator.detect_pc3_hysteresis(460.0), "No debe disparar al subir la temperatura")

    # --- PRUEBAS DE AGRUPACIÓN DE BD (MOCKS DE SQL) ---

    @patch('src.functions.process_correlator.pyodbc.connect')
    def test_query_latest_cargue_group_success(self, mock_connect):
        """Simula una consulta SQL exitosa con un cargue completo (A, B, C)."""
        mock_cursor = mock_connect.return_value.cursor.return_value
        # Filas simuladas (Orden, Posicion, Tipo, Dims) - Notar que vienen DESC por Fecha
        # Suponemos que el último cargue fue la orden 500
        mock_cursor.fetchall.return_value = [
            (500, 'C', 'FRONTAL', '{"x": 1}'),
            (500, 'B', 'FRONTAL', '{"x": 1}'),
            (500, 'A', 'FRONTAL', '{"x_percentages": [10, 20]}'),
            (499, 'A', 'LATERAL', '{}'),
            (498, 'B', 'LATERAL', '{}')
        ]
        
        result = self.correlator.query_latest_cargue_group()
        
        self.assertIsNotNone(result)
        self.assertEqual(result["id_cargue"], "500")
        self.assertEqual(len(result["items"]), 3, "Debe agrupar A, B y C de la misma orden/tipo")
        self.assertEqual(result["items"][0]["pos"], "A")
        self.assertEqual(result["dimensiones"]["x_percentages"], [10, 20])

    @patch('src.functions.process_correlator.pyodbc.connect')
    def test_query_latest_cargue_group_no_header_a(self, mock_connect):
        """Verifica que si no hay 'A' en los resultados, el cargue se ignora."""
        mock_cursor = mock_connect.return_value.cursor.return_value
        mock_cursor.fetchall.return_value = [
            (500, 'B', 'FRONTAL', '{}'),
            (500, 'C', 'FRONTAL', '{}')
        ]
        result = self.correlator.query_latest_cargue_group()
        self.assertIsNone(result, "Sin header 'A', no hay cargue válido.")

    # --- PRUEBAS DE PIPELINE FIFO ---

    @patch('src.functions.process_correlator.validator.update_piece_metadata')
    @patch.object(ProcessCorrelator, 'query_telemetry')
    @patch.object(ProcessCorrelator, 'query_latest_cargue_group')
    def test_full_fifo_sequence(self, mock_query_group, mock_telemetry, mock_validator):
        """Simula una secuencia completa: Entrada 1 -> Entrada 2 -> Salida 1 -> Salida 2."""
        
        # 1. Encola Cargue 101
        mock_query_group.return_value = {"id_cargue": "101", "items": [{"pos": "A"}], "tipo": "T1", "dimensiones": {}}
        mock_telemetry.return_value = {"yellow": 90.0, "pc3": 450.0} # Trigger PC1 (160 -> 90)
        self.correlator.last_pc1_value = 160.0
        self.correlator.run_tracking_cycle()
        
        self.assertEqual(len(self.correlator.pipeline_queue), 1)
        self.assertEqual(self.correlator.pipeline_queue[0]["id_cargue"], "101")

        # 2. Encola Cargue 102
        mock_query_group.return_value = {"id_cargue": "102", "items": [{"pos": "A"}], "tipo": "T2", "dimensiones": {}}
        mock_telemetry.return_value = {"yellow": 90.0, "pc3": 450.0} 
        self.correlator.last_pc1_value = 160.0 # Reset artificial para simular nuevo flanco
        self.correlator.run_tracking_cycle()
        
        self.assertEqual(len(self.correlator.pipeline_queue), 2)
        self.assertEqual(self.correlator.pipeline_queue[1]["id_cargue"], "102")

        # 3. Dispara Salida (PC3 Hysteresis) -> Debe salir el 101 (FIFO)
        mock_telemetry.return_value = {"yellow": 200.0, "pc3": 410.0} # PC3 cae
        self.correlator.last_pc3_value = 460.0
        self.correlator.run_tracking_cycle()
        
        self.assertEqual(self.correlator.current_cargue["id_cargue"], "101")
        self.assertEqual(len(self.correlator.pipeline_queue), 1)
        self.assertEqual(self.correlator.pipeline_queue[0]["id_cargue"], "102")

        # 4. Dispara segunda Salida -> Debe salir el 102
        self.correlator.last_pc3_value = 460.0 # Simulamos que subió y volvió a bajar
        self.correlator.run_tracking_cycle()
        
        self.assertEqual(self.correlator.current_cargue["id_cargue"], "102")
        self.assertEqual(len(self.correlator.pipeline_queue), 0)

    def test_queue_overflow_behavior(self):
        """Verifica que la cola respete el maxlen (capacidad=3)."""
        for i in range(5):
            self.correlator.pipeline_queue.append({"id_cargue": str(i)})
        
        self.assertEqual(len(self.correlator.pipeline_queue), 3)
        # Debe conservar los últimos 3 (2, 3, 4). El 0 y 1 se descartan por FIFO
        self.assertEqual(self.correlator.pipeline_queue[0]["id_cargue"], "2")
        self.assertEqual(self.correlator.pipeline_queue[-1]["id_cargue"], "4")

    # --- PRUEBAS DE INTEGRIDAD DE NEGOCIO ---

    def test_validate_cargue_integrity_triple_fail(self):
        """Verifica que un cargue TRIPLE con solo 2 piezas sea rechazado."""
        invalid_cargue = {
            "id_cargue": "999",
            "tipo": "TRIPLE",
            "items": [{"pos": "A"}, {"pos": "B"}] # Falla porque falta la C
        }
        self.assertFalse(self.correlator._validate_cargue_integrity(invalid_cargue))

    def test_validate_cargue_integrity_triple_success(self):
        """Verifica que un cargue TRIPLE con 3 piezas sea aceptado."""
        valid_cargue = {
            "id_cargue": "888",
            "tipo": "TRIPLE",
            "items": [{"pos": "A"}, {"pos": "B"}, {"pos": "C"}]
        }
        self.assertTrue(self.correlator._validate_cargue_integrity(valid_cargue))

    def test_validate_cargue_integrity_missing_id(self):
        """Verifica que un cargue sin ID sea rechazado de inmediato."""
        no_id_cargue = {
            "id_cargue": None,
            "tipo": "FRONTAL",
            "items": [{"pos": "A"}]
        }
        self.assertFalse(self.correlator._validate_cargue_integrity(no_id_cargue))

    def test_sync_log_entry_empty(self):
        """Verifica el log cuando no hay cargue activo."""
        self.correlator.current_cargue = None
        log = self.correlator.sync_log_entry({"data": 123})
        self.assertEqual(log["id_cargue"], "DESCONOCIDO")
        self.assertEqual(log["pipeline_snapshot"], [])

if __name__ == '__main__':
    unittest.main()
