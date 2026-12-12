from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
from dataset import DATASET_ROOT, val_transform


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out
        if out.requires_grad:
            out.retain_grad()

    def generate(self, input_tensor: torch.Tensor) -> np.ndarray:
        self.model.zero_grad()
        logit = self.model(input_tensor).squeeze()
        logit.backward()

        grads = self.activations.grad
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().detach().cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam
def find_sample_images(test_dir: Path, class_name: str, count: int = 2):
    folder = test_dir / class_name
    files = sorted(
        f for f in folder.iterdir() if f.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    return files[:count]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root_dir = Path(__file__).resolve().parent.parent
    ckpt_path = root_dir / "outputs" / "best_densenet121.pt"
    out_dir = root_dir / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, 1)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model = model.to(device)
    model.eval()

    grad_cam = GradCAM(model, model.features[-1])

    samples = [
        ("PNEUMONIA", p) for p in find_sample_images(DATASET_ROOT / "test", "PNEUMONIA", 2)
    ] + [
        ("NORMAL", p) for p in find_sample_images(DATASET_ROOT / "test", "NORMAL", 2)
    ]

    display_tf = transforms.Resize((224, 224))
    fig, axes = plt.subplots(len(samples), 3, figsize=(10, 3.2 * len(samples)))

    for row, (true_label, img_path) in enumerate(samples):
        with Image.open(img_path) as raw_img:
            rgb_img = raw_img.convert("RGB")

        resized_img = display_tf(rgb_img)
        orig_np = np.array(resized_img)

        input_tensor = val_transform(rgb_img).unsqueeze(0).to(device)
        cam = grad_cam.generate(input_tensor)

        with torch.no_grad():
            prob = torch.sigmoid(model(input_tensor).squeeze()).item()
        pred_label = "PNEUMONIA" if prob >= 0.5 else "NORMAL"

        heatmap_resized = cv2.resize(cam, (224, 224))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        overlay = np.uint8(0.6 * orig_np + 0.4 * heatmap_rgb)

        axes[row, 0].imshow(orig_np)
        axes[row, 0].set_title(f"True: {true_label}")
        axes[row, 1].imshow(heatmap_resized, cmap="jet")
        axes[row, 1].set_title("Grad-CAM Heatmap")
        axes[row, 2].imshow(overlay)
        axes[row, 2].set_title(f"Pred: {pred_label} ({prob:.2f})")

        for col in range(3):
            axes[row, col].axis("off")

    fig.tight_layout()
    out_path = out_dir / "gradcam_samples.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved Grad-CAM visualizations to {out_path}")


if __name__ == "__main__":
    main()