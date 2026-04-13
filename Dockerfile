# Base image con Python 3.10
FROM python:3.10-slim

# Directorio de trabajo
WORKDIR /app

# Instalar dependencias del sistema requeridas para OpenCV, compilación (gcc) y Microsoft ODBC (pyodbc)
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    curl \
    gnupg \
    unixodbc-dev \
    gcc \
    g++ \
    && curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /usr/share/keyrings/microsoft-prod.gpg \
    && curl -fsSL https://packages.microsoft.com/config/debian/12/prod.list | tee /etc/apt/sources.list.d/mssql-release.list \
    && apt-get update \
    && ACCEPT_EULA=Y apt-get install -y msodbcsql17 msodbcsql18 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copiamos solo requirements primero para aprovechar la cache de Docker
COPY requirements.txt .

# Instalamos las dependencias, asegurando la ruta de descarga para las versiones de Torch (+cu121) específicas
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121

# Copiamos el resto de los archivos del proyecto
COPY . .

# Exponer el puerto
EXPOSE 8310

# Comando para iniciar la API
CMD ["python", "api_bridge.py"]
