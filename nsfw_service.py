from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from transformers import pipeline
from PIL import Image
import io

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:3000"] for stricter
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "NSFW check API is running!"}

# Load NSFW classifier model once at startup
classifier = pipeline("image-classification", model="giacomoarienti/nsfw-classifier")

@app.post("/check")
async def check_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        result = classifier(image)

        # Get highest label
        top = max(result, key=lambda x: x['score'])

        # Return decision
        return JSONResponse(content={"label": top['label'], "score": top['score']})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
