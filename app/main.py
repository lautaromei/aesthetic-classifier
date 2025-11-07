# --- Imports estándar y de FastAPI ---
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from PIL import Image, UnidentifiedImageError
import io
import torch
from typing import List

# --- Import del módulo de scoring técnico ---
from app.technical_score import evaluate_image_quality

# --- Imports de Transformers (solo los que necesitamos) ---
from transformers import (
    pipeline,
    SiglipImageProcessor,
    SiglipVisionConfig,
    SiglipVisionModel,
    logging,
)
from transformers.image_processing_utils import BatchFeature
from transformers.modeling_outputs import ImageClassifierOutputWithNoAttention
import torch.nn as nn
import os
from collections import OrderedDict
from os import PathLike
from typing import Final


# ##########################################################################
# #--- INICIO: CÓDIGO DEL NUEVO MODELO AESTHETIC V2.5 (Tu código) ---
# ##########################################################################

logging.set_verbosity_error()

URL: Final[str] = (
    "https://github.com/discus0434/aesthetic-predictor-v2-5/raw/main/models/aesthetic_predictor_v2_5.pth"
)


class AestheticPredictorV2_5Head(nn.Module):
    def __init__(self, config: SiglipVisionConfig) -> None:
        super().__init__()
        self.scoring_head = nn.Sequential(
            nn.Linear(config.hidden_size, 1024),
            nn.Dropout(0.5),
            nn.Linear(1024, 128),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.Dropout(0.5),
            nn.Linear(64, 16),
            nn.Dropout(0.2),
            nn.Linear(16, 1),
        )

    def forward(self, image_embeds: torch.Tensor) -> torch.Tensor:
        return self.scoring_head(image_embeds)


class AestheticPredictorV2_5Model(SiglipVisionModel):
    PATCH_SIZE = 14

    def __init__(self, config: SiglipVisionConfig, *args, **kwargs) -> None:
        super().__init__(config, *args, **kwargs)
        self.layers = AestheticPredictorV2_5Head(config)
        self.post_init()

    def forward(
        self,
        pixel_values: torch.FloatTensor | None = None,
        labels: torch.Tensor | None = None,
        return_dict: bool | None = None,
    ) -> tuple | ImageClassifierOutputWithNoAttention:
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        outputs = super().forward(
            pixel_values=pixel_values,
            return_dict=return_dict,
        )
        image_embeds = outputs.pooler_output
        image_embeds_norm = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        prediction = self.layers(image_embeds_norm)

        loss = None
        if labels is not None:
            # Simple MSELoss
            loss_fct = nn.MSELoss()
            loss = loss_fct(prediction.squeeze(), labels.squeeze()) # Corregido para que calcule el loss

        if not return_dict:
            return (loss, prediction, image_embeds)

        return ImageClassifierOutputWithNoAttention(
            loss=loss,
            logits=prediction,
            hidden_states=image_embeds,
        )


class AestheticPredictorV2_5Processor(SiglipImageProcessor):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

    def __call__(self, *args, **kwargs) -> BatchFeature:
        return super().__call__(*args, **kwargs)

    @classmethod
    def from_pretrained(
        self,
        pretrained_model_name_or_path: str
        | PathLike = "google/siglip-so400m-patch14-384",
        *args,
        **kwargs,
    ) -> "AestheticPredictorV2_5Processor":
        return super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)


def convert_v2_5_from_siglip(
    predictor_name_or_path: str | PathLike | None = None,
    encoder_model_name: str = "google/siglip-so400m-patch14-384",
    *args,
    **kwargs,
) -> tuple[AestheticPredictorV2_5Model, AestheticPredictorV2_5Processor]:
    
    # kwargs para asegurar que usamos el torch_dtype correcto y evitamos errores
    kwargs.setdefault("torch_dtype", "auto")

    model = AestheticPredictorV2_5Model.from_pretrained(
        encoder_model_name, *args, **kwargs
    )

    processor = AestheticPredictorV2_5Processor.from_pretrained(
        encoder_model_name, *args, **kwargs
    )

    if predictor_name_or_path is None or not os.path.exists(predictor_name_or_path):
        state_dict = torch.hub.load_state_dict_from_url(URL, map_location="cpu")
    else:
        state_dict = torch.load(predictor_name_or_path, map_location="cpu")

    assert isinstance(state_dict, OrderedDict)

    model.layers.load_state_dict(state_dict)
    model.eval()

    return model, processor

# ##########################################################################
# #--- FIN: CÓDIGO DEL NUEVO MODELO AESTHETIC V2.5 ---
# ##########################################################################


# --- Configuración Global de la API ---
CLASSIFIER_MODEL_ID = "google/siglip-so400m-patch14-384"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps"

app = FastAPI(title="Multi-Model Vision API", version="2.0")

# Variables globales para los modelos
aesthetics_model = None
aesthetics_processor = None
classifier_pipe = None

def load_models():
    """Carga ambos modelos y procesadores en memoria."""
    global aesthetics_model, aesthetics_processor, classifier_pipe
    
    # --- Cargar Modelo 1: Aesthetics (Nuevo v2.5) ---
    print(f"Cargando modelo Aesthetics (v2.5) en {DEVICE}...")
    try:
        # Esta función viene de tu código
        model, processor = convert_v2_5_from_siglip(device_map=DEVICE)
        
        aesthetics_model = model.to(DEVICE)
        aesthetics_model.eval()
        aesthetics_processor = processor
        print("Modelo Aesthetics v2.5 cargado exitosamente.")
    except Exception as e:
        print(f"ERROR FATAL cargando el modelo Aesthetics v2.5: {e}")
        raise RuntimeError(f"No se pudo cargar el modelo Aesthetics v2.5: {e}")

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


@app.on_event("startup")
async def startup_event():
    load_models()

@app.get("/")
async def root():
    return {
        "status": "online",
        "device": DEVICE,
        "version": "v0.3",
        "models_loaded": {
            "aesthetics_scorer": "AestheticPredictorV2_5 (base: SigLIP)  .",
            "zero_shot_classifier": CLASSIFIER_MODEL_ID
        }
    }

# --- Endpoint 1: Aesthetics Scorer (La lógica no cambia) ---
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
        
        # El procesador y modelo son los nuevos, pero la llamada es idéntica
        inputs = aesthetics_processor(images=image, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            outputs = aesthetics_model(**inputs)

        # La salida sigue teniendo .logits, así que esto funciona igual
        if hasattr(outputs, 'logits'):
            score = outputs.logits.item()
        else:
            score = outputs.item() if isinstance(outputs, torch.Tensor) else outputs[0].item()

        # Calcular el technical score
        technical_metrics = evaluate_image_quality(image)

        return {
            "filename": file.filename,
            "endpoint": "aesthetics_scorer",
            "aesthetic_score": round(score, 4),
            "technical_score": technical_metrics["technical_score"],
            "technical_details": {
                "sharpness_score": technical_metrics["sharpness_score"],
                "brightness_score": technical_metrics["brightness_score"],
                "noise_score": technical_metrics["noise_score"],
                "color_balance_score": technical_metrics["color_balance_score"]
            },
            "raw_values": technical_metrics["raw_values"]
        }
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Archivo de imagen corrupto o no válido.")
    except Exception as e:
        print(f"Error en /predict/: {e}")
        raise HTTPException(status_code=500, detail=f"Error interno: {e}")

# --- Endpoint 2: Zero-Shot Classifier (Sin cambios) ---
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
        labels_list = [label.strip() for label in candidate_labels.split(",")]
        if not labels_list or (len(labels_list) == 1 and not labels_list[0]):
             raise HTTPException(status_code=400, detail="El campo 'candidate_labels' no puede estar vacío.")

        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        
        outputs = classifier_pipe(image, candidate_labels=labels_list)
        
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