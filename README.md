# 🌸 Flower Classification using Deep Learning

This project is a deep learning-based image classification system that identifies different types of flowers using transfer learning. It uses a pretrained MobileNetV2 model to achieve high accuracy with efficient training and prediction.

The model classifies images into five categories: Daisy, Dandelion, Roses, Sunflowers, and Tulips. It is built using TensorFlow/Keras with Adam optimizer and sparse categorical crossentropy loss. The system includes both training and real-time prediction functionality.

Project structure:
flower-classification/
│── data/ (dataset with flower  images)
│── models/ (saved trained models: flower_model.h5, flower_model.keras)
│── src/
│   ├── data_loader.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│── README.md

To run this project, first install dependencies using:
pip install tensorflow numpy pillow

Then train the model using:
python src/train.py

For prediction on a custom image:
python src/predict.py
Then enter an image path like:
data/daisy/sample.jpg

The model achieves around 97–98% training accuracy and 90–91% validation accuracy. It uses transfer learning with MobileNetV2 for efficient and accurate image classification.

Key features include deep learning-based image classification, pretrained model usage, custom image prediction, efficient data pipelines, and model saving/loading support.

Through this project, concepts like transfer learning, image preprocessing, model training, and prediction pipelines are implemented in a practical way.

Future improvements can include adding more classes, deploying as a web app (Streamlit), improving accuracy with fine-tuning, and adding evaluation metrics like confusion matrix.

Author: Azmat Rafeeq




