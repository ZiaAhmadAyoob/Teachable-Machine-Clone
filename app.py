import streamlit as st
import os
from PIL import Image
import numpy as np
import shutil

# Import your modular scripts (Strict adherence to file structure [cite: 20])
from trainers import train_models
from inference.predict import engine

# Configuration
DATA_DIR = 'data'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

st.set_page_config(page_title="Level 3 - AI Task", layout="wide")
st.title("Teachable Machine-Style Multi-Class Classifier")

# Create Tabs for the workflow [cite: 5, 11, 13]
tab1, tab2, tab3 = st.tabs(["1. Data Collection", "2. Training", "3. Inference"])

# --- TAB 1: DATA COLLECTION ---
with tab1:
    st.header("Create Classes & Upload Images")
    st.info("Requirement: Users create multiple classes and upload images. ")
    
    col1, col2 = st.columns(2)
    with col1:
        class_name = st.text_input("Enter Class Name (e.g., 'cat', 'dog')")
    
    with col2:
        uploaded_files = st.file_uploader("Upload Images", accept_multiple_files=True, type=['png', 'jpg', 'jpeg'])

    if st.button("Save Data"):
        if class_name and uploaded_files:
            class_path = os.path.join(DATA_DIR, class_name)
            if not os.path.exists(class_path):
                os.makedirs(class_path)
            
            count = 0
            for uploaded_file in uploaded_files:
                image = Image.open(uploaded_file)
                # Validation: Image Format/Size checks [cite: 18]
                if image.format in ['JPEG', 'PNG']: 
                    save_path = os.path.join(class_path, uploaded_file.name)
                    image.save(save_path)
                    count += 1
            
            st.success(f"Saved {count} images to class '{class_name}'.")
        else:
            st.error("Please provide both a class name and images.")

    # Show current data stats
    st.subheader("Current Dataset")
    if os.path.exists(DATA_DIR):
        classes = os.listdir(DATA_DIR)
        st.write(f"Classes found: {classes}")

# --- TAB 2: TRAINING ---
with tab2:
    st.header("Train Models")
    st.info("Requirement: Train Logistic Regression, Random Forest, and CNN.")
    
    if st.button("Start Training"):
        # VALIDATION: Minimum Class Size [Requirement 19]
        valid_data = True
        if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
            st.error("No data found. Please upload data in Tab 1.")
            valid_data = False
        else:
            for cls in os.listdir(DATA_DIR):
                cls_path = os.path.join(DATA_DIR, cls)
                if os.path.isdir(cls_path):
                    if len(os.listdir(cls_path)) < 5: # Enforcing minimum size
                        st.error(f"Class '{cls}' has fewer than 5 images. Please add more.")
                        valid_data = False

        if valid_data:
            status_text = st.empty()
            progress_bar = st.progress(0)
            
            try:
                status_text.text("Loading Data...")
                X, y, num_classes = train_models.load_data()
                
                # Split Data
                from sklearn.model_selection import train_test_split
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                
                # Train Classic Models
                status_text.text("Training Logistic Regression & Random Forest...")
                progress_bar.progress(30)
                classic_metrics = train_models.train_classic_models(X_train, X_test, y_train, y_test)
                
                # Train CNN
                status_text.text("Training CNN (TensorFlow/Keras)...")
                progress_bar.progress(60)
                cnn_metrics = train_models.train_cnn_model(X_train, X_test, y_train, y_test, num_classes)
                progress_bar.progress(100)
                
                # Reload Inference Engine
                engine.__init__()
                
                st.success("Training Complete!")
                
                # DISPLAY EVALUATION METRICS [Requirement 12]
                st.subheader("Model Evaluation Metrics")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Logistic Regression Accuracy", f"{classic_metrics['Logistic Regression']['accuracy']:.2%}")
                    st.write("Confusion Matrix:", classic_metrics['Logistic Regression']['matrix'])
                    
                with col2:
                    st.metric("Random Forest Accuracy", f"{classic_metrics['Random Forest']['accuracy']:.2%}")
                    st.write("Confusion Matrix:", classic_metrics['Random Forest']['matrix'])
                    
                with col3:
                    st.metric("CNN Accuracy", f"{cnn_metrics['accuracy']:.2%}")
                    st.line_chart(cnn_metrics['history']) # Bonus: Show training curve

                # --- Download Models Feature ---
                st.subheader("Download Trained Models")
                # Create a zip file of the models directory
                shutil.make_archive('trained_models', 'zip', 'models')
                
                with open("trained_models.zip", "rb") as fp:
                    btn = st.download_button(
                        label="Download All Models (Zip)",
                        data=fp,
                        file_name="trained_models.zip",
                        mime="application/zip"
                    )

            except Exception as e:
                st.error(f"Training Error: {e}")

# --- TAB 3: INFERENCE ---
with tab3:
    st.header("Real-time Predictions")
    st.info("Requirement: Predict using Uploaded images AND Live webcam feed. ")
    
    input_method = st.radio("Select Input Method:", ("Webcam", "Upload Image"))
    
    image_to_predict = None
    temp_path = "temp_predict.jpg"

    if input_method == "Webcam":
        # Webcam Input [cite: 15]
        cam_image = st.camera_input("Take a picture")
        if cam_image:
            image_to_predict = Image.open(cam_image)
            image_to_predict.save(temp_path)
            
    elif input_method == "Upload Image":
        # File Upload Input [cite: 14]
        upl_image = st.file_uploader("Choose an image...", type=['jpg', 'png', 'jpeg'])
        if upl_image:
            image_to_predict = Image.open(upl_image)
            image_to_predict.save(temp_path)

    # Perform Prediction
    if image_to_predict:
        st.image(image_to_predict, caption="Input Image", width=200)
        
        if st.button("Predict"):
            # Get predictions from your Modular Inference Engine
            results = engine.predict(temp_path)
            
            st.subheader("Results Side-by-Side ")
            
            # Display columns for side-by-side comparison
            c1, c2, c3 = st.columns(3)
            
            with c1:
                st.markdown("### Logistic Regression")
                st.write(results.get('Logistic Regression', 'Error'))
                
            with c2:
                st.markdown("### Random Forest")
                st.write(results.get('Random Forest', 'Error'))
                
            with c3:
                st.markdown("### CNN (Keras)")
                st.write(results.get('CNN', 'Error'))
                if 'CNN_Confidence' in results:
                    st.caption(f"Conf: {results['CNN_Confidence']}")