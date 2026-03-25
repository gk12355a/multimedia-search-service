import torch
import clip
from PIL import Image
import numpy as np

class FeatureExtractor:
    def __init__(self):
        # Determine device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load OpenAI CLIP
        print("Loading OpenAI CLIP (ViT-B/32) model. This might take a few seconds on first run...")
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self.model.eval()

    def extract_feature(self, img: Image.Image):
        """
        Extract a deep semantic feature vector from a PIL Image using OpenAI CLIP.
        Returns a normalized 1D numpy array.
        """
        # Ensure image is in RGB format
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        input_tensor = self.preprocess(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.model.encode_image(input_tensor)
            
        # The output of ViT-B/32 is [1, 512]
        feature_vector = output.squeeze().cpu().numpy()
        
        # Normalize the feature vector (L2 normalization for cosine similarity search later)
        norm = np.linalg.norm(feature_vector)
        if norm > 0:
            feature_vector = feature_vector / norm
            
        return feature_vector.tolist()

