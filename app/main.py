from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from PIL import Image, UnidentifiedImageError
import io
import torch
from typing import List

# Importaciones de Transformers
from transformers import AutoConfig, AutoProcessor, pipeline
from transformers.dynamic_module_utils import get_class_from_dynamic_module

# --- Configuración Global ---
AESTHETICS_MODEL_ID = "shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE"
CLASSIFIER_MODEL_ID = "google/siglip-so400m-patch14-384"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps"

app = FastAPI(title="Multi-Model Vision API", version="1.1")

# Variables globales para los modelos
aesthetics_model = None
aesthetics_processor = None
classifier_pipe = None

def load_models():
    """Carga ambos modelos y procesadores en memoria."""
    global aesthetics_model, aesthetics_processor, classifier_pipe
    
    # --- Cargar Modelo 1: Aesthetics ---
    print(f"Cargando modelo Aesthetics ({AESTHETICS_MODEL_ID}) en {DEVICE}...")
    try:
        aesthetics_processor = AutoProcessor.from_pretrained(AESTHETICS_MODEL_ID, trust_remote_code=True)
        config = AutoConfig.from_pretrained(AESTHETICS_MODEL_ID, trust_remote_code=True)
        ModelClass = get_class_from_dynamic_module(
            "modeling_v2.AestheticsPredictorV2Linear", AESTHETICS_MODEL_ID, trust_remote_code=True
        )
        aesthetics_model = ModelClass.from_pretrained(AESTHETICS_MODEL_ID, config=config, trust_remote_code=True)
        aesthetics_model.to(DEVICE)
        aesthetics_model.eval()
        print("Modelo Aesthetics cargado exitosamente.")
    except Exception as e:
        print(f"ERROR FATAL cargando el modelo Aesthetics: {e}")
        # Podríamos decidir si fallar el inicio o continuar sin este modelo
        # Por ahora, lanzamos la excepción para detener el inicio.
        raise RuntimeError(f"No se pudo cargar el modelo Aesthetics: {e}")

    # --- Cargar Modelo 2: Classifier (SigLIP) ---
    print(f"Cargando modelo Classifier ({CLASSIFIER_MODEL_ID}) en {DEVICE}...")
    try:
        classifier_pipe = pipeline(
            task="zero-shot-image-classification", 
            model=CLASSIFIER_MODEL_ID, 
            device=DEVICE
        )
        print("Modelo Classifier cargado exitosamente.")
    except Exception as e:
        print(f"ERROR FATAL cargando el modelo Classifier: {e}")
        raise RuntimeError(f"No se pudo cargar el modelo Classifier: {e}")


# Evento de inicio: Cargar modelos cuando arranca la API
@app.on_event("startup")
async def startup_event():
    load_models()

@app.get("/")
async def root():
    return {
        "status": "online", 
        "device": DEVICE,
        "models_loaded": {
            "aesthetics_scorer": AESTHETICS_MODEL_ID,
            "zero_shot_classifier": CLASSIFIER_MODEL_ID
        }
    }

# --- Endpoint 1: Aesthetics Scorer ---
@app.post("/predict/")
async def predict_aesthetics(file: UploadFile = File(...)):
    """
    Recibe una imagen y devuelve su aesthetic score.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = aesthetics_processor(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = aesthetics_model(**inputs)

        if hasattr(outputs, 'logits'):
            score = outputs.logits.item()
        else:
            score = outputs.item() if isinstance(outputs, torch.Tensor) else outputs[0].item()

        return {
            "filename": file.filename,
            "endpoint": "aesthetics_scorer",
            "aesthetic_score": round(score, 4)
        }
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Archivo de imagen corrupto o no válido.")
    except Exception as e:
        print(f"Error en /predict/: {e}")
        raise HTTPException(status_code=500, detail=f"Error interno: {e}")

# --- Endpoint 2: Zero-Shot Classifier ---
@app.post("/classify/")
async def classify_image(
    file: UploadFile = File(...), 
    candidate_labels: str = Form(..., description="Una lista de etiquetas separadas por comas, ej: 'gato, perro, avión'")
):
    """
    Recibe una imagen y una lista de etiquetas candidatas,
    y devuelve la puntuación para cada etiqueta.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen.")

    try:
        # Procesar etiquetas
        labels_list = [label.strip() for label in candidate_labels.split(",")]
        if not labels_list or (len(labels_list) == 1 and not labels_list[0]):
             raise HTTPException(status_code=400, detail="El campo 'candidate_labels' no puede estar vacío.")

        # Procesar imagen
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        # El clasificador SigLIP maneja internamente la conversión a RGB si es necesario
        
        # Inferencia
        outputs = classifier_pipe(image, candidate_labels=labels_list)
        
        # Formatear salida
        formatted_outputs = [{"score": round(output["score"], 4), "label": output["label"]} for output in outputs]

        return {
            "filename": file.filename,
            "endpoint": "zero_shot_classifier",
            "candidate_labels": labels_list,
            "results": formatted_outputs
        }
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Archivo de imagen corrupto o no válido.")
    except Exception as e:
        print(f"Error en /classify/: {e}")
        raise HTTPException(status_code=500, detail=f"Error interno: {e}")