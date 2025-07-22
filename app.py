from __future__ import annotations
import os
import time
import tempfile
from typing import Dict, Any
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import torch
import torchaudio
import nemo.collections.asr as nemo_asr
import uvicorn

LANGUAGE_NAME_TO_CODE = {
    "Assamese": "as",
    "Bengali": "bn",
    "Bodo": "br",
    "Dogri": "doi",
    "Gujarati": "gu",
    "Hindi": "hi",
    "Kannada": "kn",
    "Kashmiri": "ks",
    "Konkani": "kok",
    "Maithili": "mai",
    "Malayalam": "ml",
    "Manipuri": "mni",
    "Marathi": "mr",
    "Nepali": "ne",
    "Odia": "or",
    "Punjabi": "pa",
    "Sanskrit": "sa",
    "Santali": "sat",
    "Sindhi": "sd",
    "Tamil": "ta",
    "Telugu": "te",
    "Urdu": "ur"
}

# Initialize FastAPI app
app = FastAPI(title="Multilingual STT API", description="Speech-to-Text API using RNNT")

# Create templates directory if it doesn't exist
os.makedirs("templates", exist_ok=True)

# Templates for HTML rendering
templates = Jinja2Templates(directory="templates")

# Model initialization
device = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
torch_dtype = torch.bfloat16 if device != "cpu" else torch.float32
model_path = "model/weight.nemo"
model = nemo_asr.models.EncDecCTCModel.restore_from(model_path).to(device)
model.eval()

AUDIO_SAMPLE_RATE = 16000
MAX_INPUT_AUDIO_LENGTH = 60  # in seconds
DEFAULT_TARGET_LANGUAGE = "Hindi"

def process_audio(audio_path: str, target_language: str) -> tuple[str, float]:
    """Process audio and return transcription with latency"""
    start_time = time.time()

    lang_id = LANGUAGE_NAME_TO_CODE[target_language]

    # Load and preprocess audio
    audio_tensor, orig_freq = torchaudio.load(audio_path)

    # Convert to mono if not already
    if audio_tensor.shape[0] > 1:
        audio_tensor = torch.mean(audio_tensor, dim=0, keepdim=True)

    # Ensure shape [B x T]
    if len(audio_tensor.shape) == 1:
        audio_tensor = audio_tensor.unsqueeze(0)  # Add batch dimension if missing

    if audio_tensor.ndim > 1:
        audio_tensor = audio_tensor.squeeze(0)

    # Resample to 16kHz
    audio_tensor = torchaudio.functional.resample(audio_tensor, orig_freq=orig_freq, new_freq=16000)

    model.cur_decoder = "rnnt"
    result = model.transcribe([audio_tensor.numpy()], batch_size=1, logprobs=False, language_id=lang_id)[0]

    end_time = time.time()
    latency_ms = (end_time - start_time) * 1000

    return result[0], latency_ms

@app.get("/", response_class=HTMLResponse)
async def get_home(request: Request):
    """Serve the main page"""
    return templates.TemplateResponse("index.html", {
        "request": request,
        "languages": list(LANGUAGE_NAME_TO_CODE.keys()),
        "default_language": DEFAULT_TARGET_LANGUAGE
    })

@app.post("/transcribe")
async def transcribe_audio(
    audio: UploadFile = File(...),
    language: str = Form(...)
) -> JSONResponse:
    """Transcribe uploaded audio file"""
    try:
        if language not in LANGUAGE_NAME_TO_CODE:
            return JSONResponse(
                status_code=400,
                content={"error": f"Unsupported language: {language}"}
            )

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_file:
            content = await audio.read()
            tmp_file.write(content)
            tmp_file_path = tmp_file.name

        try:
            # Process audio
            transcription, latency_ms = process_audio(tmp_file_path, language)

            return JSONResponse(content={
                "transcription": transcription,
                "latency_ms": round(latency_ms, 2),
                "language": language,
                "status": "success"
            })

        finally:
            # Clean up temp file
            os.unlink(tmp_file_path)

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Transcription failed: {str(e)}"}
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "device": device}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)