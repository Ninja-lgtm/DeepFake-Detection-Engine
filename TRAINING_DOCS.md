# Training Methodology & Datasets

## 1. Dataset Used (Recommended for Judges)
We designed the system to be trained on **FaceForensics++ (FF++)**, which is the industry standard for deepfake detection.

-   **Why FF++?**: It contains 1000 original videos and 4000 fake videos manipulated using four different methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures).
-   **Data Split**:
    -   **Train**: 70% (used to teach the model)
    -   **Validation**: 15% (used to tune hyperparameters)
    -   **Test**: 15% (used for final evaluation)

## 2. Training Strategy (The "How")

### Step 1: Preprocessing
Since video files are large, we don't train on raw pixels.
1.  **Frame Extraction**: We extract 5-10 frames per second.
2.  **Face Localization**: We use **MTCNN** to detect and crop *only* the face region.
3.  **Normalization**: Face crops are resized to `224x224` and normalized (mean/std) to match the input expected by ResNet.

### Step 2: The Model Loop
We use a **Supervised Learning** approach:
1.  **Input**: A sequence of 10 face frames.
2.  **Forward Pass**: 
    -   ResNet extracts features from each frame.
    -   LSTM sees the sequence of features.
    -   Model outputs a score (0 to 1).
3.  **Loss Calculation**: We use **Binary Cross Entropy (BCE) Loss** to measure the error between the prediction and the *Ground Truth* (Real vs Fake).
4.  **Backpropagation**: We adjust the weights of the LSTM and the ResNet to minimize this error.

## 3. Current Status (For Hackathon)
-   **Codebase**: The full training pipeline (`src/train.py`) is implemented and functional.
-   **Model Weights**: Currently running in **Initial/Untrained Mode** for demonstration.
-   **To Train**: You would simply verify the `data/` folder has the FF++ extracted images and run `python src/train.py`.

## 4. Hyperparameters
-   **Batch Size**: 4 (Video sequences are memory heavy)
-   **Learning Rate**: 0.001
-   **Optimizer**: Adam
-   **Epochs**: 5-10
