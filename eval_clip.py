import os
import torch
import clip
from PIL import Image
import pillow_avif
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-L/14", device=device) # Try largest CLIP
model.eval()

img_folder = r"d:\Projects\CMCGlobal\data\devices-20260319T021454Z-3-001\devices\camera\canon_D90"
images = sorted(os.listdir(img_folder))

vectors = []
for file in images:
    filepath = os.path.join(img_folder, file)
    img = Image.open(filepath).convert('RGB')
    input_tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model.encode_image(input_tensor)
    vec = output.squeeze().cpu().numpy()
    vec = vec / np.linalg.norm(vec)
    vectors.append((file, vec))

print("Cosine Similarity to image 01 (Front View):")
query_vec = vectors[0][1]
for name, vec in vectors:
    sim = np.dot(query_vec, vec)
    print(f" - {name}: {sim:.4f}")
