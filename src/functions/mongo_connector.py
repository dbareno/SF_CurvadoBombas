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
        ruta_env = os.path.join(
            os.path.dirname(__file__),
            "..",  # si este módulo está en functions/, sube un nivel
            "data_loader",  # carpeta donde guardas tu .env
            "mongo.env",  # nombre de tu archivo .env para Mongo
        )
        if os.path.isfile(ruta_env):
            load_dotenv(ruta_env, override=True)
        else:
            raise RuntimeError(
                f"No se encontró el archivo .env de Mongo en: {ruta_env}"
            )

        # 2) Leer variables de entorno
        host = os.getenv("MONGO_HOST")
        database_name = os.getenv("MONGO_DATABASE")
        collection_name = os.getenv("MONGO_COLLECTION")

        # 3) Verificar que todas las variables existan
        if not all([host, database_name, collection_name]):
            raise RuntimeError(
                "Faltan variables en .env para la conexión Mongo. "
                "Verifica MONGO_HOST, MONGO_DATABASE y MONGO_COLLECTION."
            )

        # 4) Crear cliente y apuntar a la base y colección
        self.client = MongoClient(host)
        self.db = self.client[database_name]
        self.coll = self.db[collection_name]

    def get_database(self, db_name: str) -> database.Database:
        return self.client[db_name]

    def get_collection(
        self, collection_name: str, db: database.Database = None
    ) -> collection.Collection:
        if db is None:
            db = self.db
        return db[collection_name]

    def get_document(self, doc_filter: dict, collection: collection.Collection = None):
        if collection is None:
            collection = self.coll
        return collection.find_one(doc_filter)

    def insert_single_document(
        self, post: dict, collection: collection.Collection = None
    ) -> bool:
        if collection is None:
            collection = self.coll
        try:
            collection.insert_one(post)
            return True
        except Exception as e:
            logging.error(f"Problema al insertar en MongoDB: {e}", exc_info=True)
            return False

    def update_document(
        self, doc_filter: dict, update: dict, collection: collection.Collection = None
    ) -> bool:
        if collection is None:
            collection = self.coll
        try:
            collection.update_one(doc_filter, {"$set": update})
            return True
        except Exception as e:
            logging.error(f"Problema al actualizar en MongoDB: {e}", exc_info=True)
            return False

    def get_last_document(
        self, doc_filter: dict, collection: collection.Collection = None
    ):
        if collection is None:
            collection = self.coll
        return collection.find_one(doc_filter, sort=[("_id", DESCENDING)])
