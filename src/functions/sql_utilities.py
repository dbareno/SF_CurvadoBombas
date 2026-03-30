from src.functions.log_manager import LogManager
from sqlalchemy import create_engine, URL
from dotenv import load_dotenv
import pandas as pd
import sqlalchemy
import pyodbc
import os


"""
Clase SqlUtilities

Proporciona métodos estáticos para establecer conexiones seguras a distintas bases de datos SQL Server 
(utilizando variables de entorno), ejecutar consultas SELECT y ejecutar comandos de inserción o actualización. 
Cada método get_database_* utiliza un prefijo para leer las credenciales (SERVER, DB, DRIVER, USER, PASSWORD) 
desde las variables de entorno correspondientes, simplificando y centralizando el manejo de conexiones.
"""


log_manager = LogManager()

class SqlUtilities:     
    _ENV_PATHS = {
        "COM":   os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data_loader", "comercial.env")),
        "CAL":   os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data_loader", "calendario.env")),
        "SF":    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data_loader", "sf.env")),
        "SAP":   os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data_loader", "sap.env")),
        "MTTO":  os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data_loader", "mantenimiento.env")),
        "SFPRV": os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data_loader", "sf_prv.env")),
        "COL":  os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data_loader", "col.env")),
    }

    @log_manager.log_errors(sector='Utilidades SQL')
    def connect_sql(prefijo: str):
        ruta_env = SqlUtilities._ENV_PATHS.get(prefijo.upper())
        if ruta_env and os.path.isfile(ruta_env):
            load_dotenv(ruta_env, override=True)
        else:
            raise RuntimeError(f"No se encontró .env para '{prefijo}'. Buscado en: {ruta_env}")

        server_c   = os.getenv(f"{prefijo}_SERVER")
        db_c       = os.getenv(f"{prefijo}_DB")
        driver_c   = os.getenv(f"{prefijo}_DRIVER")
        user_c     = os.getenv(f"{prefijo}_USER")
        password_c = os.getenv(f"{prefijo}_PASSWORD")

        if not all([server_c, db_c, driver_c, user_c, password_c]):
            raise RuntimeError(f"Faltan variables de entorno para la conexión '{prefijo}'")

        conn_string = (
            f"Driver={driver_c};"
            f"Server={server_c};"
            f"Database={db_c};"
            f"UID={user_c};"
            f"PWD={password_c};"
            "Trusted_Connections=yes;"
        )
        return pyodbc.connect(conn_string)

    @log_manager.log_errors(sector='Utilidades SQL')
    def get_database_com(query: str):
        conn = SqlUtilities.connect_sql("COM")
        df = pd.read_sql(sql=query, con=conn)
        conn.close()
        return df

    @log_manager.log_errors(sector='Utilidades SQL')
    def get_database_cal(query: str):
        conn = SqlUtilities.connect_sql("CAL")
        df = pd.read_sql(sql=query, con=conn)
        conn.close()
        return df

    @log_manager.log_errors(sector='Utilidades SQL')
    def get_database_sf(query: str):
        conn = SqlUtilities.connect_sql("SF")
        df = pd.read_sql(sql=query, con=conn)
        conn.close()
        return df

    @log_manager.log_errors(sector='Utilidades SQL')
    def get_database_sap(query: str):
        conn = SqlUtilities.connect_sql("SAP")
        df = pd.read_sql(sql=query, con=conn)
        conn.close()
        return df

    @log_manager.log_errors(sector='Utilidades SQL')
    def get_database_mtto(query: str):
        conn = SqlUtilities.connect_sql("MTTO")
        df = pd.read_sql(sql=query, con=conn)
        conn.close()
        return df
    
    @log_manager.log_errors(sector='Utilidades SQL')
    def get_database_col(query: str):
        conn = SqlUtilities.connect_sql("COL")
        df = pd.read_sql(sql=query, con=conn)
        conn.close()
        return df

    @log_manager.log_errors(sector='Utilidades SQL')
    def insert_database_sf(query: str):
        conn = SqlUtilities.connect_sql("SFPRV")
        cursor = conn.cursor()
        cursor.execute(query)
        conn.commit()
        cursor.close()
        conn.close()