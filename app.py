
import io
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from fastapi import FastAPI, UploadFile, File, HTTPException

app = FastAPI()

# CPU device
device = torch.device("cpu")

# Model path
MODEL_PATH = Path(__file__).resolve().parent / "ResNet18.pth"

# Classes
classes = [
    "MI",
    "History_MI",
    "Abnormal",
    "Normal"
]

# Create ResNet18 model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 4)

# Load trained model weights
state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)

model = model.to(device)
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# FastAPI application
@app.get("/")
def home():
    return {
        "message": "CardioWeb ECG API is running"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        image_data = await file.read()

        image = Image.open(
            io.BytesIO(image_data)
        ).convert("RGB")

        image = transform(image)
        image = image.unsqueeze(0)
        image = image.to(device)

        with torch.no_grad():
            outputs = model(image)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        predicted_index = predicted.item()
        predicted_class = classes[predicted_index]

        all_probabilities = {
            classes[i]: round(
                probabilities[0][i].item() * 100,
                2
            )
            for i in range(len(classes))
        }

        return {
            "predicted_index": predicted_index,
            "prediction": predicted_class,
            "confidence": round(
                confidence.item() * 100,
                2
            ),
            "all_probabilities": all_probabilities
        }

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    finally:
        await file.close()
