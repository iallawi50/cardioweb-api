import io
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()


origins = [
    "http://127.0.0.1:5500",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



# الجهاز
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# إنشاء نفس بنية النموذج
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 4)

# تحميل المودل
model.load_state_dict(
    torch.load("ResNet18.pth", map_location=device)
)

model = model.to(device)
model.eval()

# مهم: يجب أن يكون ترتيب الفئات مطابقاً للتدريب
# classes = [
#     "Abnormal",
#     "History_MI",
#     "MI",
#     "Normal"
# ]

classes = [
    "MI",
    "History_MI",
    "Abnormal",
    "Normal"
]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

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
