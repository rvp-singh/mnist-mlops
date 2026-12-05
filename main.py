
import io
from pathlib import Path

import torch
import torchvision.transforms as transforms
from fastapi import FastAPI, File, UploadFile, HTTPException
from PIL import Image, UnidentifiedImageError

from train import LogisticRegression


# 1. Initialize FastAPI
app = FastAPI(
    title="MNIST Digit Classification API",
    description="Handwritten digit prediction using a trained PyTorch model",
    version="1.0.2"
)


# 2. Configure the inference device
device = torch.device("cpu")

MODEL_PATH = Path(__file__).resolve().parent / "model.pt"


# 3. Initialize the trained model architecture
model = LogisticRegression(
    input_dim=784,
    output_dim=10,
    hidden_layers=[256, 128],
    dropout_rate=0.3
)


# 4. Load trained model weights
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.to(device)
model.eval()


# 5. Image preprocessing
transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# 6. Root endpoint
@app.get("/")
def home():
    return {
        "message": "MNIST Digit Classification API",
        "status": "running",
        "documentation": "/docs"
    }


# 7. Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(device)
    }


# 8. Prediction endpoint
@app.post("/predict/")
async def predict(file: UploadFile = File(...)):

    # Validate file type
    allowed_types = [
        "image/png",
        "image/jpeg",
        "image/bmp"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload PNG, JPEG or BMP."
        )

    # Read and validate uploaded file
    contents = await file.read(5 * 1024 * 1024 + 1)

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(contents) > 5 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 5 MB limit."
        )

    # Convert image to grayscale
    try:
        with Image.open(io.BytesIO(contents)) as img:
            image = img.convert("L")

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError
    ):
        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image."
        )

    # Preprocess the image
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Perform model inference
    with torch.inference_mode():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(
            probabilities, dim=1
        )

    # Return prediction as JSON
    return {
        "filename": file.filename,
        "prediction": prediction.item(),
        "confidence": round(confidence.item(), 4),
        "probabilities": {
            str(i): round(probabilities[0][i].item(), 4)
            for i in range(10)
        }
    }


# 9. Start the FastAPI server
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )
