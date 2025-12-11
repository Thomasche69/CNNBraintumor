from model import CNN
from utils import load_datasets, save_model
import torch
import torch.nn as nn
import torch.optim as optim
import os


def train_and_evaluate(model, train_loader, test_loader, device, num_epochs=10, learning_rate=1e-3):
    """
    Train a PyTorch model and display train and test accuracy at each epoch.

    Args:
        model: PyTorch model to be trained.
        train_loader: DataLoader for training data.
        test_loader: DataLoader for testing data.
        device: Device to run the model ("cpu" or "cuda").
        num_epochs: Number of epochs for training.
        learning_rate: Learning rate for the optimizer.
    """
    # Move the model to the specified device
    model = model.to(device)

    # Define the loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_train_loss = running_loss/len(train_loader)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)

                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(test_loader)
        print(f"Epoch{epoch+1}/{num_epochs}"
              f"- Training Loss {avg_train_loss}"
              f"- Val Loss {avg_val_loss}")

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_path = os.path.abspath(os.path.join(os.pardir, "fullpipeline", "data", "Training"))
    test_path = os.path.abspath(os.path.join(os.pardir, "fullpipeline", "data", "Testing"))
    dataloader_train, dataloader_test = load_datasets(train_path, test_path)
    model = CNN(num_classes=4)
    train_and_evaluate(
        model,
        dataloader_train,
        dataloader_test,
        device,
        num_epochs=40,
        learning_rate=0.0002
    )
    save_model(model, "CNN_model.pth")
    print("Model saved as CNN_model.pth")
if __name__ == "__main__":
    main()
