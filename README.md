# Teachable Machine-Style Multi-Class Image Classifier

## Objective
[cite_start]A web application where users can upload images, train multiple machine learning models (Logistic Regression, Random Forest, CNN), and test predictions in real-time[cite: 3, 4].

## Core Features
* [cite_start]**Data Collection**: Users create classes and upload images[cite: 6].
* [cite_start]**Training**: Trains three models: Logistic Regression, Random Forest, and CNN (TensorFlow/Keras)[cite: 7, 8, 9, 10].
* [cite_start]**Inference**: Real-time prediction using uploaded images or webcam feed[cite: 13, 14, 15].
* [cite_start]**Comparison**: Displays predictions from all models side-by-side[cite: 16].

## Installation & Setup
1.  **Create Virtual Environment**:
    ```bash
    python -m venv venv
    source venv/bin/activate  # Windows: venv\Scripts\activate
    ```
2.  **Install Dependencies**:
    ```bash
    pip install tensorflow scikit-learn streamlit pillow numpy
    ```

## How to Run
1.  **Start the Web App**:
    ```bash
    streamlit run app.py
    ```
2.  **Workflow**:
    * **Tab 1 (Data)**: Enter a class name (e.g., "Cat") and upload images. Repeat for a second class (e.g., "Dog").
    * **Tab 2 (Training)**: Click "Start Training". Wait for the progress bar to finish.
    * **Tab 3 (Inference)**: Upload a test image or use the Webcam to see predictions.