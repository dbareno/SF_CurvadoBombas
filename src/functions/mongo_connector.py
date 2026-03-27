"""
Conector de Persistencia MongoDB:
Este módulo gestiona la conexión y las operaciones CRUD con la base de datos NoSQL.
Se utiliza principalmente para la trazabilidad de las decisiones de la IA y el registro de eventos.

Configuración:
- Requiere un archivo 'data_loader/mongo.env' con las variables MONGO_HOST, MONGO_DATABASE, MONGO_COLLECTION.
"""
from dotenv import load_dotenv
from pymongo import MongoClient, collection, database, DESCENDING
import os
import logging

class MongoConnector:
    """
    Conecta a MongoDB usando valores definidos en un archivo .env.
    Las variables esperadas en .env son:
      - MONGO_HOST       (por ejemplo: 111.111.1.111:11111)
      - MONGO_DATABASE   (por ejemplo: SmartFactory)
      - MONGO_COLLECTION (por ejemplo: Errores1111)
    """

    def __init__(self):
        # 1) Cargar el .env donde definiste MONGO_HOST, MONGO_DATABASE y MONGO_COLLECTION.
        #    Ajusta la ruta relativa según la ubicación de este archivo.
        # En SF_CurvadoBombas, mongo.env está en data_loader/ a nivel de raíz.
        # Este archivo está en src/functions/. 
        # ../.. -> raíz.
        ruta_env = os.path.join(
            os.path.dirname(__file__),
            "..",               
            "..",               
            "data_loader",      
            "mongo.env"         
        )
        if os.path.isfile(ruta_env):
            load_dotenv(ruta_env, override=True)
        else:
            # Fallback a buscar en la raíz directamente (por si se ejecuta desde el repo root)
            ruta_env_fallback = os.path.join("data_loader", "mongo.env")
            if os.path.isfile(ruta_env_fallback):
                load_dotenv(ruta_env_fallback, override=True)
            else:
                logging.warning(f"No se encontró el archivo .env de Mongo en: {ruta_env}")

        # 2) Leer variables de entorno
        host           = os.getenv("MONGO_HOST")
        database_name  = os.getenv("MONGO_DATABASE")
        collection_name = os.getenv("MONGO_COLLECTION")

        # 3) Verificar que todas las variables existan
        if not all([host, database_name, collection_name]):
            logging.error(
                "Faltan variables en .env para la conexión Mongo. "
                "Verifica MONGO_HOST, MONGO_DATABASE y MONGO_COLLECTION."
            )
            # No lanzamos RuntimeError para no romper la ejecución si Mongo no está disponible, 
            # pero self.client será None
            self.client = None
            return

        # 4) Crear cliente y apuntar a la base y colección
        try:
            self.client = MongoClient(host, serverSelectionTimeoutMS=2000)
            # Verificar conexión
            self.client.server_info()
            self.db = self.client[database_name]
            self.coll = self.db[collection_name]
            logging.info(f"Conexión exitosa a MongoDB: {host}")
        except Exception as e:
            logging.error(f"Error al conectar a MongoDB: {e}")
            self.client = None

    def get_database(self, db_name: str) -> database.Database:
        if self.client:
            return self.client[db_name]
        return None

    def get_collection(
        self,
        collection_name: str,
        db: database.Database = None
    ) -> collection.Collection:
        if db is None:
            if hasattr(self, 'db'):
                db = self.db
            else:
                return None
        return db[collection_name]

    def get_document(
        self,
        doc_filter: dict,
        collection: collection.Collection = None
    ):
        if collection is None:
            if hasattr(self, 'coll'):
                collection = self.coll
            else:
                return None
        return collection.find_one(doc_filter)

    def insert_single_document(
        self,
        post: dict,
        collection: collection.Collection = None
    ) -> bool:
        if not self.client:
            return False
        if collection is None:
            collection = self.coll
        try:
            collection.insert_one(post)
            return True
        except Exception as e:
            logging.error(
                f"Problema al insertar en MongoDB: {e}", exc_info=True
            )
            return False

    def update_document(
        self,
        doc_filter: dict,
        update: dict,
        collection: collection.Collection = None
    ) -> bool:
        if not self.client:
            return False
        if collection is None:
            collection = self.coll
        try:
            collection.update_one(doc_filter, {"$set": update})
            return True
        except Exception as e:
            logging.error(
                f"Problema al actualizar en MongoDB: {e}", exc_info=True
            )
            return False

    def get_last_document(
        self,
        doc_filter: dict,
        collection: collection.Collection = None
    ):
        if collection is None:
            if hasattr(self, 'coll'):
                collection = self.coll
            else:
                return None
        return collection.find_one(doc_filter, sort=[("_id", DESCENDING)])
