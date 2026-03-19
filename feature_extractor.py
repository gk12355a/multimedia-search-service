import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn

class FeatureExtractor:
    def __init__(self):
        # Determine device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load pre-trained ResNet50
        weights = models.ResNet50_Weights.DEFAULT
        basemodel = models.resnet50(weights=weights)
        
        # Extract features from the layer before the final fully connected classification layer
        # Modules list gives us all the layers up to the adaptive average pool
        self.model = nn.Sequential(*list(basemodel.children())[:-1])
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Define image preprocessing steps as required by ResNet50
        self.preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def extract_feature(self, img: Image.Image):
        """
        Extract a deep feature vector from a PIL Image.
        Returns a normalized 1D numpy array.
        """
        # Ensure image is in RGB format
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        input_tensor = self.preprocess(img)
        input_batch = input_tensor.unsqueeze(0).to(self.device) # Create a mini-batch as expected by the model
        
        with torch.no_grad():
            output = self.model(input_batch)
            
        # The output is [1, 2048, 1, 1], so we flatten it
        feature_vector = output.squeeze().cpu().numpy()
        
        # Normalize the feature vector (L2 normalization for cosine similarity search later)
        import numpy as np
        norm = np.linalg.norm(feature_vector)
        if norm > 0:
            feature_vector = feature_vector / norm
            
        return feature_vector.tolist()
