# System Architecture

## 1. Modular File Structure
[cite_start]The system follows a modular design to separate concerns between data, training, inference, and the user interface[cite: 20].

* **root/**: Entry point (`app.py`) and documentation.
* [cite_start]**data/**: Stores raw user-uploaded datasets organized by class folders[cite: 21].
* **trainers/**: Contains `train_models.py`. [cite_start]Handles data loading, preprocessing, model training, and evaluation[cite: 22].
* [cite_start]**models/**: specific directory where trained `.pkl` and `.h5` files are serialized and stored[cite: 23].
* **inference/**: Contains `predict.py`. [cite_start]Loads saved models and performs prediction logic on new inputs[cite: 24].
* [cite_start]**ui/**: (Integrated via Streamlit in `app.py`) Handles user interaction, webcam capture, and result visualization[cite: 25].

## 2. Data Flow Pipeline

1.  **Input Layer**:
    * User uploads images via Streamlit UI.
    * [cite_start]System validates format (JPG/PNG) and saves to `data/{class_name}/`[cite: 18].

2.  **Training Layer**:
    * Input: Raw images from `data/`.
    * Process:
        * Resize to 64x64.
        * Normalize pixel values.
        * Split into Train/Test sets.
    * Models Trained:
        * Logistic Regression (Scikit-Learn).
        * Random Forest (Scikit-Learn).
        * CNN (TensorFlow/Keras).
    * Output: Model files saved to `models/` directory.

3.  **Inference Layer**:
    * Input: Single image (from file upload or webcam).
    * Process:
        * Preprocess image to match training input (64x64, normalized).
        * Feed into all three loaded models.
    * [cite_start]Output: Dictionary of predictions and confidence scores displayed on the UI side-by-side[cite: 16].