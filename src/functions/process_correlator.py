"""
Modulo de Correlacion de Procesos (Version FIFO por Cargues):
Este archivo implementa el Rastreador de Piezas agrupadas por Cargue (Header 'A').
Gestiona la cola FIFO de cargues completos y la entrega sincronizada por PC3.
"""

import warnings
warnings.filterwarnings("ignore")
import time
import datetime
import logging
import os
import json
import pyodbc 
from collections import deque
from typing import Dict, List, Optional
import sys
sys.path.append(".") # Permite importar 'src.functions...' desde el root
import src.functions.geometry_validator as validator
from dotenv import load_dotenv

# Cargar variables de entorno de mantenimiento
load_dotenv(os.path.join("data_loader", "mantenimiento.env"))

# Configurar logging especializado para el pipeline de cargues
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [CARGUE-TRACKER] - %(message)s')
logger = logging.getLogger(__name__)

from src.functions.sql_utilities import SqlUtilities

class ProcessCorrelator:
    def __init__(self, capacity: int = 10):
        self.pipeline_queue = deque(maxlen=capacity)
        self.last_pc3_value = 0.0
        self.pc3_hysteresis_threshold = 420.0
        self.pc3_upper_reference = 450.0
        self.last_pc1_value = 0.0
        self.current_cargue = None
        
        # Opcional: Reconstruir la cola si el sistema arranca con el horno lleno
        # self.reconstruct_pipeline_from_history(hours=15)

    def query_telemetry(self) -> Dict[str, float]:
        """Consulta señales de PC1 y PC3 desde tablas individuales en Server .188."""
        try:
            # Query para PC1 (Entrada)
            q_pc1 = "SELECT TOP 1 DATO FROM [dbo].[Hornos_2_PC1_TemperaturaSetpoint] ORDER BY TIEMPO DESC"
            df_pc1 = SqlUtilities.get_database_mtto(q_pc1)
            val_pc1 = float(df_pc1.iloc[0, 0]) if not df_pc1.empty else 0.0

            # Query para PC3 (Salida)
            q_pc3 = "SELECT TOP 1 DATO FROM [dbo].[Hornos_2_PC3_TemperaturaSetpoint] ORDER BY TIEMPO DESC"
            df_pc3 = SqlUtilities.get_database_mtto(q_pc3)
            val_pc3 = float(df_pc3.iloc[0, 0]) if not df_pc3.empty else 0.0

            return {"pc1": val_pc1, "pc3": val_pc3}
            
        except Exception as e:
            logger.error(f"Error consultando telemetria SQL (Tablas separadas): {e}")
        return {"pc1": 0.0, "pc3": 0.0}

    def query_latest_cargue_group(self) -> Optional[Dict]:
        """Consulta registros de SAP usando nombres reales de SmartFactory (.23)."""
        try:
            # Columnas reales segun diagnostico: Orden, Posicion, Tipo_Cargue, Molde
            query = """
                SELECT TOP 5 Orden, Posicion, Tipo_Cargue, Molde 
                FROM [dbo].[SF_Cargue_SAP_Hornos] 
                ORDER BY Fecha_Cargue_SAP DESC
            """
            df = SqlUtilities.get_database_sf(query)
            if df.empty: return None
            
            rows = df.values.tolist()
            
            # Inicializamos objeto de cargue (Header 'A' define el contexto)
            cargue_obj = {"id_cargue": None, "tipo": None, "items": [], "molde": None}
            found_a = False
            
            # 1. Busqueda del Header 'A' mas reciente
            for row in rows:
                orden, pos, tipo, molde = str(row[0]), str(row[1]).strip().upper(), str(row[2]), str(row[3])
                if pos == 'A':
                    cargue_obj["id_cargue"] = orden
                    cargue_obj["tipo"] = tipo
                    cargue_obj["molde"] = molde
                    cargue_obj["items"].append({"pos": "A", "orden": orden})
                    found_a = True
                    break

            if not found_a:
                logger.warning("ALERTA: No se encontro Posicion 'A' en los ultimos registros.")
                return None

            # 2. Agrupar acompañantes (B, C) de la misma orden
            for row in rows:
                orden, pos, tipo = str(row[0]), str(row[1]).strip().upper(), str(row[2])
                if pos in ['B', 'C'] and orden == cargue_obj["id_cargue"]:
                    cargue_obj["items"].append({"pos": pos, "orden": orden})

            # Ordenar y validar
            cargue_obj["items"].sort(key=lambda x: x["pos"])
            
            if not self._validate_cargue_integrity(cargue_obj):
                return None
                
            logger.info(f"Cargue Detectado: {cargue_obj['id_cargue']} ({cargue_obj['molde']}) - {len(cargue_obj['items'])} piezas.")
            return cargue_obj

        except Exception as e:
            logger.error(f"Error agrupando cargue: {e}")
        return None

    def _validate_cargue_integrity(self, cargue: Dict) -> bool:
        """
        Valida que el cargue cumpla con las reglas de negocio de SF.
        """
        if not cargue["id_cargue"] or not cargue["items"]:
            logger.error("INTEGRIDAD FALLIDA: Cargue sin ID o sin items.")
            return False
            
        tipo = cargue.get("tipo", "").upper()
        num_items = len(cargue["items"])
        
        # Reglas por Tipo de Cargue
        if "TRIPLE" in tipo and num_items != 3:
            logger.warning(f"CONSISTENCIA: Cargue TRIPLE '{cargue['id_cargue']}' tiene solo {num_items} piezas.")
            return False
            
        if ("LATERAL" in tipo or "FRONTAL" in tipo) and num_items < 1:
            logger.warning(f"CONSISTENCIA: Cargue '{cargue['id_cargue']}' no tiene piezas.")
            return False

        return True

    def reconstruct_pipeline_from_history(self, hours: int = 48):
        """
        Sincronización Robusta: Conteo Físico 1-a-1.
        Confia en el numero de disparos de PC3 para avanzar en la lista de SAP.
        """
        logger.info(f"Sincronizando por Eventos Fisicos (Ventana: {hours}h)...")
        try:
            # 1. Cargar historial SAP cronologico
            q_sap = f"""
                SELECT Cargue_Unico, Orden, Posicion, Tipo_Cargue, Fecha_cargue_PowerAPP 
                FROM [dbo].[SF_Cargue_SAP_Hornos] 
                WHERE Fecha_cargue_PowerAPP >= DATEADD(hour, -{hours}, GETDATE()) AND Horno = '01-HCV002'
                ORDER BY Fecha_cargue_PowerAPP ASC
            """
            df_sap = SqlUtilities.get_database_sf(q_sap)
            if df_sap.empty: return

            # 2. Agrupar por Header 'A'
            total_history = deque()
            current_group = None
            for _, row in df_sap.iterrows():
                pos = str(row['Posicion']).strip().upper()
                if pos == 'A':
                    current_group = {
                        "id_cargue": str(row['Cargue_Unico']) if row['Cargue_Unico'] else f"ID-{row['Orden']}",
                        "tipo": str(row['Tipo_Cargue']),
                        "ts": row['Fecha_cargue_PowerAPP'].strftime('%H:%M:%S'),
                        "items": [{"pos": "A", "orden": str(row['Orden'])}]
                    }
                    total_history.append(current_group)
                elif pos in ['B', 'C', 'D'] and current_group:
                    current_group["items"].append({"pos": pos, "orden": str(row['Orden'])})

            # 3. Contar disparos reales de PC3 en el mismo periodo (Debounce 10min)
            q_pc3 = f"""
                SELECT TIEMPO, DATO FROM [dbo].[Hornos_2_PC3_TemperaturaSetpoint] 
                WHERE TIEMPO >= DATEADD(hour, -{hours}, GETDATE()) ORDER BY TIEMPO ASC
            """
            df_pc3 = SqlUtilities.get_database_mtto(q_pc3)
            pc3_events = 0
            event_log = []
            ready = False
            last_event_ts = None
            
            for _, row in df_pc3.iterrows():
                val = float(row['DATO'])
                ts = row['TIEMPO']
                if val >= 460: # Subimos el umbral de referencia a 460
                    ready = True
                if ready and val < 410: # Bajamos el umbral de trigger a 410
                    # Debounce: No contar otra si pasaron menos de 10 min
                    if last_event_ts is None or (ts - last_event_ts).total_seconds() > 600:
                        pc3_events += 1
                        last_event_ts = ts
                        event_log.append(ts.strftime('%H:%M:%S'))
                    ready = False
            
            logger.info(f"AUDITORIA PC3: Se detectaron {pc3_events} disparos en: {', '.join(event_log)}")

            # 4. Sincronizar por Ancla de Tiempo (3er disparo atras)
            # Regla: La pieza actual es la que se activo con el disparo de hace 3 estaciones.
            OFFSET_FISICO = 3
            self.pipeline_queue = deque()
            
            if pc3_events >= OFFSET_FISICO:
                # El timestamp del disparo "ancla" (el 4to si hay 7)
                indice_ancla = pc3_events - OFFSET_FISICO
                ts_ancla_str = event_log[indice_ancla - 1] # HH:MM:SS
                logger.info(f"Anclando sincronizacion al disparo de las: {ts_ancla_str}")
                
                # Buscamos en el inventario cual es la pieza que corresponde (Cargue < Ancla)
                self.pipeline_queue = deque()
                for cargue in total_history:
                    # Si el cargue es anterior al disparo ancla, es el candidato a "Activo"
                    if cargue['ts'] < ts_ancla_str:
                        self.current_cargue = cargue
                    else:
                        # Si el cargue es igual o posterior al ancla, ya es parte de la cola
                        self.pipeline_queue.append(cargue)
            else:
                # Si hay pocos disparos, no podemos aplicar el offset
                self.pipeline_queue = total_history
            
            logger.info(f"Sincronización FINAL: Activo={self.current_cargue['id_cargue'] if self.current_cargue else 'None'}, Cola={len(self.pipeline_queue)}")

        except Exception as e:
            logger.error(f"Error en sincronizacion absoluta: {e}")

    def detect_pc3_hysteresis(self, current_pc3: float) -> bool:
        """Detecta entrega a curvado (Bajada de 450C a < 420C)."""
        triggered = False
        if self.last_pc3_value >= self.pc3_upper_reference and current_pc3 < self.pc3_hysteresis_threshold:
            triggered = True
            logger.info(f"HISTERESIS PC3 DETECTADA ({current_pc3}C): Movimiento en la lista.")
        self.last_pc3_value = current_pc3
        return triggered

    def get_active_cargue(self) -> Optional[Dict]:
        return self.current_cargue

    def run_tracking_cycle(self):
        """
        Ciclo unico: Al detectar salida fisica (PC3), movemos el puntero del FIFO SAP
        y notificamos al validador de geometria.
        """
        telemetry = self.query_telemetry()
        pc3 = telemetry["pc3"]
        
        if self.detect_pc3_hysteresis(pc3):
            if self.pipeline_queue:
                # 1. Sacar el siguiente cargue de la cola
                self.current_cargue = self.pipeline_queue.popleft()
                id_principal = self.current_cargue["id_cargue"]
                
                logger.info(f"MOVIMIENTO DETECTADO: Cargue {id_principal} entrando a Curvado.")
                
                # 2. Sincronizar el sistema de Vision (Metadata)
                # Pasamos la lista de todas las sub-ordenes agrupadas en este cargue
                ordenes_agrupadas = [p['orden'] for p in self.current_cargue['items']]
                
                validator.update_piece_metadata(
                    id_powerapp=id_principal,
                    tipo_cargue=self.current_cargue.get("tipo", "TRIPLE"),
                    ordenes_batch=ordenes_agrupadas,
                    x_percentages=[25, 50, 75] 
                )
            else:
                logger.warning("SIN RASTREO: Histeresis PC3 detectada pero la cola SAP esta vacia.")
                self.current_cargue = None

    def sync_log_entry(self, log_entry: Dict) -> Dict:
        """Inserta el snapshot del cargue actual y la cola para trazabilidad total."""
        if self.current_cargue:
            log_entry["id_cargue"] = self.current_cargue["id_cargue"]
            log_entry["cargue_items"] = self.current_cargue["items"]
        else:
            log_entry["id_cargue"] = "DESCONOCIDO"
            
        log_entry["pipeline_snapshot"] = [c["id_cargue"] for c in self.pipeline_queue]
        return log_entry

if __name__ == "__main__":
    print("--- DIAGNOSTICO DE RASTREO CON RECONSTRUCCION (15 HORAS) ---")
    correlator = ProcessCorrelator()
    
    # 1. Prueba de Sincronización Histórica
    print("\n[STEP 1] Sincronizando con historial de PC3...")
    correlator.reconstruct_pipeline_from_history(hours=15)
    
    # 2. Mostrar Estado Actual del Sistema
    print("\n" + "="*50)
    print("ESTADO ACTUAL DEL RASTREO")
    print("="*50)
    
    # 2a. Lo que esta en Curvado (frente a camara)
    activo = correlator.get_active_cargue()
    if activo:
        ordenes_act = [f"{p['pos']}:{p['orden']}" for p in activo['items']]
        print(f">>> ACTIVO EN CURVADO: {activo['id_cargue']} | Cargado a las: {activo.get('ts')} | Órdenes: {ordenes_act}")
    else:
        print(">>> ACTIVO EN CURVADO: Ninguno (Oven Empty or Startup)")

    # 2b. Los que le siguen dentro del horno (Próximos 3)
    if correlator.pipeline_queue:
        total_cola = len(correlator.pipeline_queue)
        print(f"\nPROXIMOS EN ENTRAR A CURVADO (Horno - Faltan {total_cola} piezas):")
        # Mostramos los siguientes 3
        for i, c in enumerate(list(correlator.pipeline_queue)[:3]):
            ordenes = [f"{p['pos']}:{p['orden']}" for p in c['items']]
            print(f"  [{i+1}] Orden(es): {ordenes} | Fue cargado a las: {c.get('ts')}")
        if total_cola > 3:
            print(f"  ... (+{total_cola - 3} cargues más en el horno)")
    else:
        print("\nEN COLA: No hay más piezas registradas.")
    print("="*50)
    
    # 3. Ver que hay en la base de datos (Telemetría)
    print("\n[STEP 2] Consultando telemetría real de sensores...")
    telemetria = correlator.query_telemetry()
    print(f"Lectura Actual: PC1={telemetria['pc1']}°C, PC3={telemetria['pc3']}°C")

    print("\n--- DIAGNOSTICO FINALIZADO ---")
