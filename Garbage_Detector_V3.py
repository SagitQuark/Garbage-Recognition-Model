import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# -------------------------------
# 1️⃣ Load the trained model
# -------------------------------
MODEL_PATH = "garbage_mobilenet_V3_finetuned.h5"  # your trained model
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully")

# -------------------------------
# 2️⃣ Define class names
# -------------------------------
class_names = ["Bio","metal","paper","plastic" ]

# -------------------------------
# 3️⃣ Folder containing images to test
# -------------------------------
TEST_FOLDER = r"C:\Users\manas\Downloads\GarbageTestImages"

# -------------------------------
# 4️⃣ Loop through all images in folder
# -------------------------------
for img_file in os.listdir(TEST_FOLDER):
    if img_file.lower().endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(TEST_FOLDER, img_file)
        
        # Load and preprocess image (⚠️ size = 224x224 for MobileNetV2)
        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        pred = model.predict(img_array, verbose=0)
        pred_class = class_names[np.argmax(pred)]
        confidence = np.max(pred) * 100

        print(f"🖼️ {img_file} → {pred_class} ({confidence:.2f}% confidence)")
