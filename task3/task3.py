from PIL import Image
from task2.model import CNN
import io
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from torchvision.transforms import v2
import torch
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



