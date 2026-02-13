## Pixel Coordinate Regression with Deep Learning
# Assignment Objective

Build a supervised deep learning model that, given a 50×50 grayscale image with exactly one white pixel, predicts the (x, y) coordinates of that pixel. This is a regression task — not classification — where the target is a pair of continuous values.

## Project Overview
Component	Description
Data	Synthetic grayscale images with one active pixel per sample
Goal	Predict pixel's (x, y) coordinate from image input
Model	Two variants: Multi-Layer Perceptron (MLP) and Convolutional Neural Network (CNN)
Loss Function	Mean Squared Error (MSE)
Evaluation Metrics	MAE, Euclidean distance, and visual plots
Visualization	Training curves and prediction overlays
Framework	TensorFlow / Keras, NumPy, Matplotlib

## Problem Breakdown
#Input:

A 50x50 grayscale image with all zeros except one pixel set to 255

Pixel intensity is normalized to [0, 1] for stability

Image shape: (50, 50, 1)

#Output:

Two continuous values representing the x and y coordinates of the white pixel

## Dataset Generation
#Why Synthetic?

There’s no real-world dataset for this exact problem.

A synthetic approach allows control, scalability, and noise-free labels.

Generation Logic:

For each sample:

Randomly pick coordinates (x, y) ∈ [0, 49]

Create an image of zeros, set pixel at (x, y) to 255

Store (x, y) as the regression label

X[i, y, x, 0] = 255.0  # Only one white pixel
y[i] = [x, y]          # Label = pixel coordinate

#Preprocessing:

Input images are normalized by dividing by 255.

Labels are not normalized, as output is in pixel coordinates directly.
## Model Architectures
# MLP (Baseline)

Input: Flattened vector (50×50 = 2500 features)

Hidden Layers: Dense layers with ReLU activation

Output Layer: 2 neurons (x and y) with linear activation

Pros: Direct mapping, high capacity

Cons: Ignores spatial structure, more parameters

# CNN (Advanced Baseline)

Input: 50×50×1 image

Layers:

Conv2D + ReLU

MaxPooling2D

Conv2D + ReLU

MaxPooling2D

Flatten + Dense → 2 outputs

Pros: Leverages local patterns, smaller model

Cons: CNNs are translation-equivariant, not great at absolute position unless trained carefully

## Loss Function & Optimization
# Loss:

Mean Squared Error (MSE):

Ideal for coordinate regression

Penalizes larger errors more

# Metric:

Mean Absolute Error (MAE) (interpretable in pixels)

Optionally compute Euclidean distance at test time

# Optimizer:

Adam with learning rate 0.001 for stable and fast convergence

## Visualization & Evaluation
# Training Monitoring:

Plotted training and validation loss curves over epochs

Tracked convergence and overfitting

# Prediction Visualizations:

Overlayed predicted and actual pixel positions on test images

Green dot = Ground truth

Red X = Model prediction

Example Output:
Sample #2 — True: (18, 41) vs Pred: (17.9, 40.8)


These visuals were key for debugging and validation.
