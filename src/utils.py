import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import torch
import os
from PIL import Image
import json


class MIRDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images = []
        self.labels = []

        for label, folder in enumerate(["glioma", "meningioma", "notumor", "pituitary"]):
            folder_path = os.path.join(root_dir, folder)
            for file_name in os.listdir(folder_path):
                self.images.append(os.path.join(folder_path, file_name))
                self.labels.append(label) 

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label

def get_transforms(image_size=224):
    train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(10),
    transforms.Resize((image_size,image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
    test_transforms = transforms.Compose([
    transforms.Resize((image_size,image_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
    return train_transforms, test_transforms

def load_datasets(train_path, test_path):
    train_transform, test_transform = get_transforms(image_size=224)
    dataset_train = MIRDataset(root_dir=train_path, transform=train_transform)
    dataset_test = MIRDataset(root_dir=test_path, transform = test_transform)

    dataloader_train = DataLoader(
    dataset_train, shuffle=True, batch_size=32
    )
    dataloader_test = DataLoader(dataset_test,shuffle = True, batch_size = 32)
    return dataloader_train, dataloader_test

def save_model(model, path, meta=None):
    """Save model weights and optional metadata."""
    torch.save(model.state_dict(), path)

def preprocess_image(img_path, img_size = 224):
    """preprocesses Images for model"""
    _,transforms = get_transforms(image_size=img_size)
    image = Image.open(img_path).convert("RGB")
    image = transforms(image)
    image = torch.unsqueeze(image, 0)
    return image

def predict_single(model, img_tensor, device):
    """model response"""
    img_tensor = img_tensor.to(device)
    output = model(img_tensor)
    _, preds = torch.max(output, 1)
    return preds, output

            




