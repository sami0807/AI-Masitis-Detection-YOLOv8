YOLOv8 COMPLETE TRAINING PROJECT

Contents:
- training_results/: trained weights, training metrics and plots
- train.py: example training script
- predict.py: inference script
- data.yaml: dataset configuration, if available
- requirements.txt: Python dependency

IMPORTANT:
The dataset images and label files are not automatically included.
The data.yaml may contain Colab-specific paths that need editing.

Install:
    pip install -r requirements.txt

Predict using the trained model:
    python predict.py path/to/image.jpg

Best checkpoint:
    training_results/weights/best.pt

Training:
Edit DATA_YAML in train.py to point to your dataset configuration.
