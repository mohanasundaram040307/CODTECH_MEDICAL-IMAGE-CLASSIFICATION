from pathlib import Path
from PIL import Image

data_dir = Path(r"C:\Users\prime\.cache\kagglehub\datasets\iamtanmayshukla\pneumonia-radiography-dataset\versions\1")
exts = {".png", ".jpg", ".jpeg"}
corrupted = []
sizes = set()

for folder in sorted(data_dir.rglob("*")):
    if folder.is_dir() and any(f.suffix.lower() in exts for f in folder.iterdir()):
        files = [f for f in sorted(folder.iterdir()) if f.suffix.lower() in exts]
        print(f"{folder}: {len(files)} images")
        for f in files[:20]:
            try:
                with Image.open(f) as img:
                    sizes.add((img.size, img.mode))
            except Exception as e:
                corrupted.append((f, str(e)))

print("Sample (width, height), mode:", list(sizes)[:5])
print("Corrupted count:", len(corrupted))