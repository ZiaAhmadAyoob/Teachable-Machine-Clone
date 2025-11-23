import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

# Configuration
MODELS_DIR = 'models'
IMG_SIZE = (64, 64)

class InferenceEngine:
    def __init__(self):
        """Loads all trained models and class mappings."""
        print("Loading models for inference...")
        
        # 1. Load Class Indices
        try:
            with open(os.path.join(MODELS_DIR, 'class_indices.pkl'), 'rb') as f:
                self.class_map = pickle.load(f)
                # Invert map to get class name from index: {0: 'cat', 1: 'dog'}
                self.idx_to_class = {v: k for k, v in self.class_map.items()}
        except FileNotFoundError:
            print("Error: Class indices not found. Train the model first.")
            self.idx_to_class = {}

        # 2. Load Models
        try:
            with open(os.path.join(MODELS_DIR, 'logistic_regression.pkl'), 'rb') as f:
                self.lr_model = pickle.load(f)
            
            with open(os.path.join(MODELS_DIR, 'random_forest.pkl'), 'rb') as f:
                self.rf_model = pickle.load(f)
                
            self.cnn_model = load_model(os.path.join(MODELS_DIR, 'cnn_model.h5'))
            print("All models loaded successfully.")
        except Exception as e:
            print(f"Error loading models: {e}")
            self.lr_model = None
            self.rf_model = None
            self.cnn_model = None

    def preprocess_image(self, image_path):
        """Preprocesses an image file for the models."""
        img = Image.open(image_path).convert('RGB')
        img = img.resize(IMG_SIZE)
        img_array = np.array(img) / 255.0
        
        # Prepare inputs for different model types
        # CNN expects (1, 64, 64, 3)
        cnn_input = np.expand_dims(img_array, axis=0)
        
        # Classic models expect flattened input (1, 12288)
        flat_input = cnn_input.reshape(1, -1)
        
        return cnn_input, flat_input

    def predict(self, image_path):
        """Runs the image through all 3 models and returns results side-by-side."""
        if not self.lr_model or not self.idx_to_class:
            return {"error": "Models not loaded. Train first."}

        cnn_in, flat_in = self.preprocess_image(image_path)
        
        results = {}

        # 1. Logistic Regression Prediction
        lr_idx = self.lr_model.predict(flat_in)[0]
        results['Logistic Regression'] = self.idx_to_class[lr_idx]

        # 2. Random Forest Prediction
        rf_idx = self.rf_model.predict(flat_in)[0]
        results['Random Forest'] = self.idx_to_class[rf_idx]

        # 3. CNN Prediction
        cnn_probs = self.cnn_model.predict(cnn_in, verbose=0)
        cnn_idx = np.argmax(cnn_probs)
        results['CNN'] = self.idx_to_class[cnn_idx]
        
        # Add confidence score for CNN (optional but helpful)
        results['CNN_Confidence'] = f"{float(np.max(cnn_probs)) * 100:.2f}%"

        return results

# Singleton instance for the app to use
engine = InferenceEngine()