# Deepfake Detection System: A Layman's Guide

## What is this project?
This is a software system designed to look at an image or a video and decide if it is **Real** or **Fake (Deepfake)**.
For videos, it goes a step further: it tells you **exactly which seconds** of the video are fake. This is called "Timestamp Localization".

## How does it work? (The "Secret Sauce")

Imagine you are trying to spot a fake painting. You would look at:
1.  **Details**: Brush strokes, colors, edges.
2.  **Consistency**: Does the style change from left to right?

Our AI does the same thing, but for videos:
1.  **Spatial Analysis (The "Details")**: We use a **CNN (Convolutional Neural Network)**. Think of this as a powerful magnifying glass that looks at every single frame (image) of the video independently. It checks for weird artifacts, blurry edges around faces, or strange lighting that humans might miss.
2.  **Temporal Analysis (The "Consistency")**: We use an **LSTM (Long Short-Term Memory)** network. This is the "memory" of the system. It watches the video in order. If a person's face flickers oddy between frame 1 and frame 2, the LSTM notices the pattern over time. Single images might look okay, but the *movement* might look fake.

## The Modules (The Code Files)

### 1. `src/preprocessing.py` (The Chef)
Before the AI can taste the food, we need to chop the ingredients.
-   **What it does:** It takes a video file, breaks it down into individual pictures (frames), finds the faces in those pictures, and crops them out.
-   **Why?** The AI only cares about faces, not the background. This makes it faster and more accurate.

### 2. `src/model.py` (The Brain)
This file contains the blueprint for our AI.
-   **Feature Extractor (ResNet)**: The part that looks at the shapes and textures.
-   **Sequence Model (LSTM)**: The part that looks at time and motion.

### 3. `src/inference.py` (The Detective)
This is the script you run to actually test a video.
-   **What it does:** It takes a new video, runs it through the Chef (preprocessing) and the Brain (model), and then writes down the final verdict in a report (JSON file).
-   **Logic:** If the AI says "Fake" for 5 frames in a row, we mark that time range (e.g., 00:05 to 00:06) as manipulated.

## How to Explain This to Judges
"We built a two-stage system. First, we extract frame-level features using a standard CNN to catch visual artifacts. Then, we feed these features into a Recurrent Neural Network (LSTM) to capture temporal inconsistencies—like jittery movements or flickering—that only appear in videos. This allows us to pinpoint exactly *when* the deepfake happens, not just *if* it happens."
