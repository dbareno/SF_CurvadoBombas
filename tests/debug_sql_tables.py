import pyodbc
import os
import json
from dotenv import load_dotenv

def test_conn(prefix, env_filename=None):
    # Ajuste de ruta para el script en tests/
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env_name = env_filename if env_filename else f"{prefix.lower()}.env"
    env_path = os.path.join(root, "data_loader", env_name)
    
    load_dotenv(env_path, override=True)
    
    server = os.getenv(f"{prefix}_SERVER")
    db = os.getenv(f"{prefix}_DB")
    user = os.getenv(f"{prefix}_USER")
    pwd = os.getenv(f"{prefix}_PASSWORD")
    driver = os.getenv(f"{prefix}_DRIVER", "{SQL Server}")

    if not server:
        print(f"Error: No se cargaron variables para {prefix} desde {env_path}")
        return

    conn_str = f"DRIVER={driver};SERVER={server};DATABASE={db};UID={user};PWD={pwd}"
    print(f"\n>>> PROBANDO CONEXION {prefix} ({server} / {db})")
    
    try:
        conn = pyodbc.connect(conn_str, timeout=5)
        cursor = conn.cursor()
        
        print(f"--- TABLAS EN {db} ---")
        tables = [f"{row.table_schem}.{row.table_name}" for row in cursor.tables() if row.table_type == 'TABLE']
        for t in tables[:15]: print(f"- {t}")
        
        # Buscar tablas que suenen a "Sensores" o "Data"
        if prefix == "MTTO":
            print("\nBuscando tablas relacionadas con 'Sensores' o 'Hornos':")
            for t in tables:
                if "sensores" in t.lower() or "horno" in t.lower() or "data" in t.lower():
                    print(f"  [!] ENCONTRADA: {t}")
                    # Listar columnas de esta tabla
                    print(f"      Columnas de {t}:")
                    for col in cursor.columns(table=t.split('.')[-1]):
                        print(f"        * {col.column_name}")
                        
        if prefix == "SF":
            # Si no hay Dimensiones_JSON, quizas hay otra tabla de parametros
            print("\nBuscando tablas de parametros en SmartFactory:")
            for t in tables:
                if "param" in t.lower() or "geometria" in t.lower():
                    print(f"  [?] POSIBLE TABLA DE DIMENSIONES: {t}")

    except Exception as e:
        print(f"ERROR en {prefix}: {e}")

if __name__ == "__main__":
    test_conn("MTTO", "mantenimiento.env")
    test_conn("SF", "sf.env")
