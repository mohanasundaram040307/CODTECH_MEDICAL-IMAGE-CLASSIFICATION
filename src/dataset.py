from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

DATASET_ROOT = Path(
    r"C:\Users\prime\.cache\kagglehub\datasets\iamtanmayshukla\pneumonia-radiography-dataset\versions\1\Radiography"
)


class XRayDataset(Dataset):
    def __init__(self, split: str, transform=None, root_dir: Path = DATASET_ROOT):
        self.transform = transform
        self.samples = []
        split_dir = root_dir / split

        for label, folder_name in enumerate(["NORMAL", "PNEUMONIA"]):
            folder = split_dir / folder_name
            for img_path in sorted(folder.iterdir()):
                if img_path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    self.samples.append((img_path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, float(label)

    def class_counts(self):
        neg = sum(1 for _, label in self.samples if label == 0)
        pos = sum(1 for _, label in self.samples if label == 1)
        return neg, pos


train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(degrees=7),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])