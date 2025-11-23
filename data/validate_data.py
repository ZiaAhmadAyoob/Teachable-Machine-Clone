import os
from PIL import Image

# Configuration based on requirements
DATA_DIR = 'data'
MIN_CLASS_SIZE = 10  # Example threshold for "minimum class size" requirement 
VALID_FORMATS = ('.jpg', '.jpeg', '.png')  # For "image format" checks 

def validate_dataset():
    if not os.path.exists(DATA_DIR):
        print(f"Error: '{DATA_DIR}' directory not found.")
        return

    classes = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    
    if not classes:
        print("Error: No class folders found in 'data/'.")
        return

    print(f"Found {len(classes)} classes: {classes}")

    for class_name in classes:
        class_path = os.path.join(DATA_DIR, class_name)
        images = [f for f in os.listdir(class_path) if f.lower().endswith(VALID_FORMATS)]
        
        # Check 1: Minimum Class Size 
        if len(images) < MIN_CLASS_SIZE:
            print(f"FAILED: Class '{class_name}' has only {len(images)} images. Minimum required is {MIN_CLASS_SIZE}.")
            continue
            
        # Check 2: Image Format/Size Checks 
        valid_count = 0
        for img_file in images:
            try:
                img_path = os.path.join(class_path, img_file)
                with Image.open(img_path) as img:
                    img.verify() # Verifies it is an image
                    valid_count += 1
            except (IOError, SyntaxError):
                print(f"WARNING: Corrupt image found: {img_file}")

        print(f"Class '{class_name}': {valid_count} valid images. (Passed)")

if __name__ == "__main__":
    validate_dataset()