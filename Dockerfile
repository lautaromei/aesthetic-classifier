# Usamos una imagen base de Python ligera pero completa
FROM python:3.10-slim

# Evita que Python genere archivos .pyc y permite ver logs en tiempo real
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Configuramos la carpeta donde transformers guardará los modelos
    HF_HOME="/app/model_cache"

WORKDIR /app

# 1. Instalar dependencias del sistema
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2. Copiar requirements e instalar librerías de Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3. PRE-CARGA DE AMBOS MODELOS (Actualizado)
RUN python -c "from transformers import pipeline; \
    import torch.hub; \
    \
    CLASSIFIER_MODEL = 'google/siglip-so400m-patch14-384'; \
    AESTHETIC_HEAD_URL = 'https://github.com/discus0434/aesthetic-predictor-v2-5/raw/main/models/aesthetic_predictor_v2_5.pth'; \
    \
    print('--- Descargando Modelo 1: Classifier (Base SigLIP) ---'); \
    pipeline(task='zero-shot-image-classification', model=CLASSIFIER_MODEL); \
    \
    print('--- Descargando Modelo 2: Aesthetic Head (.pth) ---'); \
    torch.hub.load_state_dict_from_url(AESTHETIC_HEAD_URL, map_location='cpu'); \
    \
    print('Todos los modelos descargados exitosamente en', '/app/model_cache')"

# 4. Copiar el código de la aplicación
COPY app/ ./app/

# 5. Exponer el puerto
EXPOSE 8000

# 6. Comando para ejecutar la API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
