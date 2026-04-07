import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load model
model = tf.keras.models.load_model("models/flower_model.keras")

# Class names
class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

# Load image
img_path = input("Enter image path: ")
 # you can change later
img = image.load_img(img_path, target_size=(224, 224))

# Convert image to array
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Predict
predictions = model.predict(img_array)
predicted_class = class_names[np.argmax(predictions)]

print("Prediction:", predicted_class)