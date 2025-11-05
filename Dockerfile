# Usamos una imagen base de Python ligera pero completa
FROM python:3.9-slim

# Evita que Python genere archivos .pyc y permite ver logs en tiempo real
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # Configuramos la carpeta donde transformers guardará los modelos
    HF_HOME="/app/model_cache"

WORKDIR /app

# 1. Instalar dependencias del sistema necesarias para Pillow y Torch si fuera necesario
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 2. Copiar requirements e instalar librerías de Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3. PRE-CARGA DEL MODELO (Paso crucial para embeberlo)
# Creamos un script temporal que solo carga el modelo para forzar su descarga
RUN python -c "from transformers import AutoProcessor, AutoConfig; \
    from transformers.dynamic_module_utils import get_class_from_dynamic_module; \
    MODEL_ID = 'shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE'; \
    print('Descargando modelo para embeber en la imagen Docker...'); \
    AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True); \
    config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True); \
    ModelClass = get_class_from_dynamic_module('modeling_v2.AestheticsPredictorV2Linear', MODEL_ID, trust_remote_code=True); \
    ModelClass.from_pretrained(MODEL_ID, config=config, trust_remote_code=True); \
    print('Modelo descargado exitosamente en', '/app/model_cache')"

# 4. Copiar el código de la aplicación
COPY app/ ./app/

# 5. Exponer el puerto
EXPOSE 8000

# 6. Comando para ejecutar la API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]