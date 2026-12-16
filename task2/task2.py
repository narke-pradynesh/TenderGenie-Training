'''
Task 2: Train a small classifier
•	Train a CNN on MNIST or FashionMNIST with your own training loop (no high-level trainer).
•	Log train/validation loss per epoch, keep the best checkpoint, reload it and report test accuracy.
'''
import torch
import torch.nn as nn
from torch.utils.data import Dataset, random_split, DataLoader
from torchvision import datasets
from torchvision.transforms import v2
import matplotlib.pyplot as plt
from pathlib import Path


BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

DATASET_PATH = Path("task2") / "data"
CHECKPOINT_PATH = Path("task2") / "checkpoint.pt"
SEED = 42


torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")    

'''
    Dataset Handling
'''

transform = v2.Compose([
    v2.ToTensor(),
    v2.Normalize((0.5,), (0.5,))
])
training_data = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

train_size = 50_000
val_size = 10_000

train_dataset, val_dataset = random_split(
    training_data,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)


print(f"Training samples:   {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")
print(f"Test samples:       {len(test_data)}")

'''
   DataLoader Definition
'''

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)
'''
   CNN Model Definition
'''

class CNN(torch.nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2, stride=2),

            torch.nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(64 * 7 * 7, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


'''
    Model Initialization
'''

model = CNN().to(device)
print(f"\n Model: {model}")

'''
    Loss Function and Optimizer
'''

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(), lr=LEARNING_RATE
)


'''
    Training Function
'''

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss

'''
    Validation Function
'''

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / len(dataloader.dataset)
    accuracy = correct / total
    return epoch_loss, accuracy


''''
    Testing Function
'''

def test(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    return accuracy


''''
    Training Loop
'''

best_val_loss = float('inf')
best_epoch = 0
train_losses = []
val_losses = []
val_accuracies = []

print("Starting training...")

for epoch in range(1, EPOCHS+1):
    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_accuracy = validate(model, val_loader, criterion, device)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accuracies.append(val_accuracy)

    print(f"Epoch [{epoch}/{EPOCHS}] - "
          f"Train Loss: {train_loss:.4f}, "
          f"Val Loss: {val_loss:.4f}, "
          f"Val Accuracy: {val_accuracy:.4f}")

    # Save the best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }, CHECKPOINT_PATH)
        print(f"Best model saved at epoch {best_epoch} with validation loss {best_val_loss:.4f}")

print("\n" + "=" * 60)
print("Training Complete")
print("=" * 60)

print(f"Best epoch:       {best_epoch}")
print(f"Best val loss:    {best_val_loss:.4f}")
print(f"Checkpoint:       {CHECKPOINT_PATH}")


'''
    Reload Best Checkpoint
'''
print("\nReloading best checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

print(
    f"Loaded checkpoint from epoch "
    f"{checkpoint['epoch']}"
)

''''
    Test Best Model
'''
test_accuracy = test(
    model,
    test_loader,
    device
)


'''
    Final Results
'''
print("Final Results")

print(f"Best validation loss : {best_val_loss:.4f}")
print(f"Best epoch           : {best_epoch}")
print(f"Test accuracy        : {test_accuracy * 100:.2f}%")

