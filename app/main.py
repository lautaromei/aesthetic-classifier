from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError
import io
import torch
from transformers import AutoConfig, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module

# --- Configuración Global ---
MODEL_ID = "shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Para Macs con Apple Silicon en Docker a veces es mejor forzar CPU si hay problemas,
# pero intentaremos detectar automáticamente.

app = FastAPI(title="Aesthetics Scorer API", version="1.0")

# Variables globales para el modelo
model = None
processor = None

def load_model():
    """Carga el modelo y el procesador en memoria."""
    global model, processor
    print(f"Cargando modelo en {DEVICE}...")
    try:
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
        config = AutoConfig.from_pretrained(MODEL_ID, trust_remote_code=True)
        ModelClass = get_class_from_dynamic_module(
            "modeling_v2.AestheticsPredictorV2Linear", MODEL_ID, trust_remote_code=True
        )
        model = ModelClass.from_pretrained(MODEL_ID, config=config, trust_remote_code=True)
        model.to(DEVICE)
        model.eval()
        print("Modelo cargado exitosamente.")
    except Exception as e:
        print(f"ERROR FATAL cargando el modelo: {e}")
        raise RuntimeError("No se pudo cargar el modelo de IA.")

# Evento de inicio: Cargar modelo cuando arranca la API
@app.on_event("startup")
async def startup_event():
    load_model()

@app.get("/")
async def root():
    return {"status": "online", "model": MODEL_ID, "device": DEVICE}

@app.post("/predict/")
async def predict_aesthetics(file: UploadFile = File(...)):
    """
    Recibe una imagen y devuelve su aesthetic score.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen.")

    try:
        # Leer la imagen subida
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        # Convertir a RGB si es necesario (ej. PNGs con transparencia)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Preprocesar e inferir
        inputs = processor(images=image, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model(**inputs)

        # Extraer score
        if hasattr(outputs, 'logits'):
            score = outputs.logits.item()
        else:
            score = outputs.item() if isinstance(outputs, torch.Tensor) else outputs[0].item()

        return {
            "filename": file.filename,
            "aesthetic_score": round(score, 4)
        }

    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Archivo de imagen corrupto o no válido.")
    except Exception as e:
        print(f"Error durante la predicción: {e}")
        raise HTTPException(status_code=500, detail=str(e))