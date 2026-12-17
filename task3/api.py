from PIL import Image
from task2.model import CNN
import io
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from torchvision.transforms import v2
import torch
import traceback
'''
    FastAPI Application
'''
app = FastAPI(
    title="Fashion MNIST Classifier",
    description="A simple API for classifying fashion items using a pre-trained CNN model.",
)

'''
    Load the pre-trained CNN model
'''
checkpoint_path = Path("task3") / "checkpoint.pt"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")

'''
    Class Labels
'''
CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

model = CNN().to(device)

checkpoint = torch.load(
    checkpoint_path, 
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)
model.eval()

print(f"Model loaded successfully " f"{checkpoint['epoch']}")
print(f"Validation Accuracy: "  
      f"{checkpoint['val_accuracy']:.4f}")

transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(
        torch.float32,
        scale=True
    ),
    v2.Resize((28, 28))
])

'''
    API Endpoints
'''

@app.get("/")
def root():
    return {
        "message": "Welcome to the Fashion MNIST Classifier API!"
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)
):
    if (
        file.content_type is None
        or not file.content_type.startswith("image/")
    ):
        return JSONResponse(
            status_code=400,
            content={
                "error": "Invalid file type. Please upload a PNG or JPEG image."
            }
        )

    try:
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("L")
        image = transform(image).unsqueeze(0).to(device)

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
        label = CLASS_NAMES[predicted_index]
        confidence_score = confidence.item()

        return {
            "label": label,
            "confidence": round(confidence_score, 4)
        }
       
    except Exception as e:
        traceback.print_exc()

        return JSONResponse(
            status_code=400,
            content={
                "error": f"Invalid image: {str(e)}"
            }
        )
