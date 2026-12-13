AI-Based Early Mastitis Detection in Dairy Cows Using YOLOv8

Project Overview

This project uses YOLOv8 object detection to identify mastitis-related abnormalities and different activities in dairy cows through image analysis.

Objectives

- Detect mastitis-infected udders.
- Identify healthy udders.
- Detect lumpy-infected cows.
- Identify cow activities.

Technologies Used

- Python
- YOLOv8
- Ultralytics
- OpenCV
- Flask
- Roboflow

Detection Classes

1. Cow Drinking Water
2. Cow Feeding
3. Cow Lying
4. Cow Standing
5. Healthy Udder
6. Lumpy Infected Cow
7. Mastitis Infected Udder

Dataset

Roboflow Dataset:
https://universe.roboflow.com/sridharan/cow-and-mastitis-detection-2wkm5

Project Structure

- train.py – Model training
- predict.py – Prediction script
- prediction.py – Flask dashboard
- data.yaml – Dataset configuration
- requirements.txt – Dependencies
- training_results/ – Training results, graphs and model weights

Installation

pip install -r requirements.txt

Model Training

python train.py

Applications

The project provides an AI-based screening interface for identifying potential abnormalities in dairy cows.

Disclaimer

AI predictions are screening results and should not replace professional veterinary diagnosis.
