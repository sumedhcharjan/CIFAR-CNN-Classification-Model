import torch
import torchvision
import torchvision.transforms as transforms
from models.cnn import CNN
import torch.nn as nn
import torch.optim as optim

# Step 1: Define transformations
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

# Step 2: Load datasets


full_train_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size

train_dataset, val_dataset = torch.utils.data.random_split(
    full_train_dataset, [train_size, val_size]
)

# Step 3: Create DataLoader
train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)


# Step 4: Get one batch
dataiter = iter(train_loader)
images, labels = next(dataiter)

print("Input shape:", images.shape)

# Step 5: Load model
model = CNN()

# Load weights if file exists
# import os
# if os.path.exists("model.pth"):
#     model.load_state_dict(torch.load("model.pth"))
#     print("Model loaded!")

# Loss function
criterion = nn.CrossEntropyLoss()

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

# learning rate shedular
scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=5,   # every 5 epochs
    gamma=0.5      # reduce lr by half
)
# Training loop (just 1 epoch for now)
for epoch in range(25):
    model.train()

    train_correct = 0   # renamed
    train_total = 0     # renamed

    for images, labels in train_loader:

        # Forward pass
        outputs = model(images)

        # Compute loss
        loss = criterion(outputs, labels)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Train accuracy calculation
        _, predicted = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (predicted == labels).sum().item()

    # Compute accuracy after epoch
    train_accuracy = 100 * train_correct / train_total
    
    print(f"Epoch {epoch+1}, Train Accuracy: {train_accuracy:.2f}%")  
    # learning rate decay schedular
    scheduler.step()
    
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images_val, labels in val_loader:
            outputs = model(images_val)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    val_accuracy = 100 * correct / total
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    model.train()

    print(f"Epoch [{epoch+1}], Loss: {loss.item():.4f}")
    
torch.save(model.state_dict(), "model.pth")
print("Model saved!")


test_dataset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,   # IMPORTANT: test data
    download=True,
    transform=transform
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# Step 2: Evaluation mode
model.eval()

correct = 0
total = 0

# Step 3: Disable gradients
with torch.no_grad():
    for images, labels in test_loader:

        # Forward pass
        outputs = model(images)

        # Get predictions
        _, predicted = torch.max(outputs, 1)

        # Count correct predictions
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# Step 4: Print accuracy
accuracy = 100 * correct / total
print(f"Accuracy on test data: {accuracy:.2f}%")