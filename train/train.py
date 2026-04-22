import torch
import torchvision
import torchvision.transforms as transforms
from ..models.cnn import CNN

# Step 1: Define transformations
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

# Step 2: Load dataset
train_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

# Step 3: Create DataLoader
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

# Step 4: Get one batch
dataiter = iter(train_loader)
images, labels = next(dataiter)

print("Input shape:", images.shape)

# Step 5: Load model
model = CNN()

# Step 6: Forward pass
outputs = model(images)

print("Output shape:", outputs.shape)