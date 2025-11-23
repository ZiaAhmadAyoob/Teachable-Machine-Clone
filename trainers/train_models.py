import os
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from PIL import Image

# Configuration
DATA_DIR = 'data'
MODELS_DIR = 'models'
IMG_SIZE = (64, 64)

if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

def load_data():
    """Loads images and returns arrays plus class count."""
    images = []
    labels = []
    class_names = sorted(os.listdir(DATA_DIR))
    class_map = {name: i for i, name in enumerate(class_names)}

    # Validation Check: Minimum Class Size happens in UI, but we check emptiness here
    if not class_names:
        return None, None, 0

    for class_name in class_names:
        class_path = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(class_path): continue
        
        for img_file in os.listdir(class_path):
            try:
                img_path = os.path.join(class_path, img_file)
                with Image.open(img_path) as img:
                    img = img.resize(IMG_SIZE).convert('RGB')
                    img_array = np.array(img) / 255.0
                    images.append(img_array)
                    labels.append(class_map[class_name])
            except:
                continue
    
    # Save class mapping
    with open(os.path.join(MODELS_DIR, 'class_indices.pkl'), 'wb') as f:
        pickle.dump(class_map, f)
        
    return np.array(images), np.array(labels), len(class_names)

def train_classic_models(X_train, X_test, y_train, y_test):
    """Trains models and returns metrics for UI display."""
    metrics = {}
    
    # Flatten data
    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    # 1. Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_flat, y_train)
    lr_preds = lr.predict(X_test_flat)
    
    metrics['Logistic Regression'] = {
        'accuracy': accuracy_score(y_test, lr_preds),
        'matrix': confusion_matrix(y_test, lr_preds)
    }
    
    with open(os.path.join(MODELS_DIR, 'logistic_regression.pkl'), 'wb') as f:
        pickle.dump(lr, f)

    # 2. Random Forest
    rf = RandomForestClassifier()
    rf.fit(X_train_flat, y_train)
    rf_preds = rf.predict(X_test_flat)
    
    metrics['Random Forest'] = {
        'accuracy': accuracy_score(y_test, rf_preds),
        'matrix': confusion_matrix(y_test, rf_preds)
    }
    
    with open(os.path.join(MODELS_DIR, 'random_forest.pkl'), 'wb') as f:
        pickle.dump(rf, f)
        
    return metrics

def train_cnn_model(X_train, X_test, y_train, y_test, num_classes):
    """Trains CNN and returns metrics."""
    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    
    # Train
    history = model.fit(X_train, y_train_cat, epochs=10, validation_data=(X_test, y_test_cat), verbose=0)
    
    # Evaluate
    loss, acc = model.evaluate(X_test, y_test_cat, verbose=0)
    
    model.save(os.path.join(MODELS_DIR, 'cnn_model.h5'))
    
    return {'accuracy': acc, 'history': history.history['accuracy']}