# WasteSense AI - Implementation Plan

## Goal
Build an explainable AI system for waste classification, material inference, and disposal recommendation.

## Goal
Build an explainable AI system for waste classification, material inference, and disposal recommendation.

## Problem Definition & Differentiators
### The Problem
Waste sorting is complex. People often don't know if an item is recyclable or compostable just by looking at it. Contaminated recycling bins lead to more landfill waste.

### Why Standard Classification Fails
Standard AI just says "This is a cup". It doesn't answer:
- Is it plastic or paper?
- Is it clean or dirty?
- Which bin does it go in?

### The WasteSense AI Adavntage
1.  **Understand**: Recognizes the object (e.g., "Plastic Water Bottle").
2.  **Reason**: Attributes material properties (e.g., "PET Plastic").
3.  **Explain**: Visualizes *why* it made the decision (e.g., highlighting the bottle shape) and explains the disposal logic (e.g., "Recycle because it is clean PET plastic").

## System Architecture Design

### ASCII Architecture Diagram
```
+----------------+      +------------------+
| 1. Image Input |----->| 2. Classification|-----> [Label: "Water Bottle"]
+----------------+      |    (CNN Model)   |           |
        |               +------------------+           |
        |                                              v
        |               +------------------+     +------------------+
        +-------------->| 3. Text Detection|---->| 4. Material      | 
                        |    (OCR Module)  |     |    Reasoning     |
                        +------------------+     +------------------+
                                                       |
                                                       v
+----------------+      +------------------+     +------------------+
| 6. Explainable |<-----| 7. Final Output  |<----| 5. Disposal      |
|    AI (XAI)    |      |    Module        |     |    Recommendation|
+----------------+      +------------------+     +------------------+
        |                       ^
        |                       |
        +-----------------------+
        [Visual Heatmap]
```

### Module Breakdown

#### 1. Image Input Module
*   **Role**: Accepts and pre-processes the raw image.
*   **Input**: Raw Image (Path or Stream).
*   **Output**: Normalized Tensor (for CNN) + Raw Image (for OCR/Display).
*   **Flow**: Feeds into Module 2 (CNN) and Module 3 (OCR).

#### 2. Image Classification Module (CNN)
*   **Role**: Identifies the primary object in the image using Deep Learning.
*   **Input**: Normalized Tensor.
*   **Output**: Predicted Class Label (e.g., "Plastic Bottle") & Confidence Score.
*   **Flow**: Label goes to Module 4.

#### 3. Text Detection Module (OCR)
*   **Role**: Detects text on packaging to find clues (e.g., "PET", "Recycle", "Compostable").
*   **Input**: Raw Image.
*   **Output**: Extracted Text List.
*   **Flow**: Text keywords feed into Module 4.

#### 4. Material Reasoning Module
*   **Role**: The "Brain". Combines the Object Label and OCR text to infer material properties.
*   **Input**: Class Label + Extracted Text.
*   **Output**: Material attributes (e.g., Material="Plastic", Type="PET").
*   **Flow**: Attributes go to Module 5.

#### 5. Disposal Recommendation Module
*   **Role**: Applies rule-based logic to determine the correct bin.
*   **Input**: Material attributes.
*   **Output**: Action (e.g., "Recycle Bin") + Instruction (e.g., "Rinse first").
*   **Flow**: Decision goes to Module 7.

#### 6. Explainable AI Module (XAI)
*   **Role**: Visualizes model attention to build trust.
*   **Input**: CNN Feature Maps + Prediction.
*   **Output**: Grad-CAM Heatmap overlay.
*   **Flow**: Visuals go to Module 7.

#### 7. Final Output Module
*   **Role**: Aggregates everything into a user-friendly response.
*   **Input**: Label, Action, Explanation, Heatmap.
*   **Output**: JSON response or UI display.

## Technology Stack
-   **Language**: Python 3.9+
-   **DL Framework**: PyTorch (Best for research/modularity)
-   **Image Proc**: PIL / OpenCV
-   **XAI**: `pytorch-gradcam` or custom implementation
-   **Data Analysis**: Pandas/Numpy

## Proposed Changes (Step-by-Step)

### Step 1: Project Initialization
-   Create folder structure: `src/`, `notebooks/`, `tests/`.
-   Setup `requirements.txt`.
-   Create `main.py` entry point.

### Step 2: Data Pipeline
-   Implement `WasteDataset` class.
-   Download/Setup sample data (TrashNet subset).

### Step 3: Model Design
-   Use Pre-trained ResNet50 as feature extractor.
-   Add custom Classification Head.

### Step 4: XAI & Logic
-   Integrate Grad-CAM to visualize "Why is this plastic?".
-   Map classes to disposal rules (e.g., Plastic -> Recycle).

## Dataset Strategy (Step 3)

### 1. The Dataset
We will use the **TrashNet** dataset.
*   **Why?**: It is the gold standard for student research. Small enough to train on a laptop, large enough to be valid.
*   **Content**: ~2,500 images of garbage on a white background.

### 2. Classes (6 Total)
The core classes we will train on:
1.  **Glass**
2.  **Paper**
3.  **Cardboard**
4.  **Plastic**
5.  **Metal**
6.  **Trash** (Catch-all for non-recyclables)

### 3. Data Preprocessing
*   **Resizing**: Images will be resized to `224x224` (Standard for ResNet).
*   **Normalization**: Pixel values scaled to `[0, 1]` or ImageNet statistics.
*   **Augmentation**: To prevent overfitting on small data, we will apply:
    *   Random Rotation
    *   Horizontal Flip
    *   Lighting/Brightness Jitter

### 4. OCR Strategy (Text Extraction)
    *   **Tool**: `pytesseract` (Tesseract-OCR wrapper).
    *   **Method**:
        1.  Convert image to Grayscale.
        2.  Apply Thresholding to isolate text.
        3.  Run Tesseract to get raw strings.
        4.  Filter for keywords (e.g., "PET", "Recycle", "Bio").

## Model Design (Step 4)

### 1. Architecture: ResNet18 (Transfer Learning)
We will use **ResNet18**, a Convolutional Neural Network (CNN).
*   **Simple Terms**: Imagine a student who has already learned to recognize shapes and textures from millions of photos (ImageNet). We just teach them the specific names of our trash items.
*   **Why CNN?**: CNNs are like eyes. They scan the image using "filters" to find patterns.
    *   *Layer 1* sees edges (lines, curves).
    *   *Layer 2* sees textures (smooth, metallic crinkle).
    *   *Layer 10* sees objects (bottle cap, box corner).
    *   This hierarchy makes them perfect for vision.

### 2. Training Pipeline
1.  **Training**: The model looks at images, guesses, and gets corrected (Backpropagation). We repeat this passing over the dataset (Epochs).
2.  **Validation**: After every epoch, we test on a "hold-out" set it hasn't practiced on. This tells us if it's actually learning or just memorizing.
3.  **Evaluation**: A final test on completely new images to measure real-world performance.

### 3. Implementation
We use **PyTorch**.
*   **Backbone**: `resnet18(pretrained=True)`
*   **Head**: A single Linear layer mapping features -> 6 Classes.

## OCR Module (Step 5)

### 1. Purpose
To act as the "Reading Eye" of the system. While the CNN looks at shapes, the OCR looks for specific manufacturing codes that dictate disposal rules (e.g., "PET" plastic is recyclable, "PVC" might not be).

### 2. Tools
*   **Engine**: `Tesseract-OCR` (Google's open-source OCR engine).
*   **Wrapper**: `pytesseract` (Python bindings).
*   **Image Lib**: `OpenCV` (for high-contrast preprocessing).

### 3. Pipeline
1.  **Input**: RGB Image.
2.  **Preprocessing**: 
    *   `Grayscale`: Remove color noise.
    *   `Otsu's Thresholding`: Force everything to black/white. This makes text stand out against dirty backgrounds.
3.  **Extraction**: Run Tesseract with Page Segmentation Mode 11 (Sparse Text).
### 4. Keyword Matching
    *   Compare found text against a `Recycling Dictionary` (e.g., `["PET", "ALU", "PAP"]`).
    *   Output: List of valid material codes.

## Material Reasoner (Step 6)

### 1. The Logic Engine
This module is the bridge between *Vision* and *Action*.
*   **Input**: `Predicted Class` (from CNN) + `Keywords` (from OCR).
*   **Output**: `Disposal Action` + `Reasoning`.

### 2. Logic Rules (Examples)
*   **IF** Class is "Plastic" **AND** Text contains "PET":
    *   -> Material: "PET Plastic"
    *   -> Action: "Recycle"
*   **IF** Class is "Plastic" **AND** Text contains "PVC":
    *   -> Material: "PVC Plastic"
    *   -> Action: "Check Local Guidelines" (Hard to recycle)
*   **IF** Class is "Paper" **AND** Text contains "COMPOST":
    *   -> Action: "Compost Bin"

### 3. Implementation
*   A Python class `MaterialReasoner` with a dictionary-based Knowledge Base.
*   Returns a structured dictionary: `{action, bin, reasoning}`.

## Disposal Decision Module (Step 7)

### 1. Categories
We classify into 4 buckets:
1.  **Dry Waste**: Clean paper, plastic, metal, glass.
2.  **Wet Waste**: Food, organic matter, soiled paper.
3.  **E-Waste**: Batteries, circuits, wires.
4.  **Hazardous**: Chemicals, medical waste.

### 2. Confidence-Aware Logic
The system must not guess blindly.
*   **Threshold**: If `Model Confidence < 0.60` (60%), the system outputs **"Uncertain / Manual Check"**.
*   This prevents "confident errors" (e.g., confidently calling a bomb a bottle).

### 3. Logic Flow
1.  **Check Confidence**: Is it high enough?
2.  **Check Context (OCR)**: Are there "Hazardous" or "Bio" keywords? -> **Override Everything**.
3.  **Check Material**: Is it Organic? -> Wet Waste.
### 4. Default: Map Class to Dry Waste.

## Explainable AI Module (Step 8)

### 1. The "Why"
Trust is built on understanding. We provide two layers of explanation:
1.  **Visual (Grad-CAM)**: "I looked *here* (at the bottle cap) to decide it's a bottle."
2.  **Logic (Text)**: "I read 'PET' on the label, so it must be recycled."

### 2. Implementation
*   **Module**: `WasteExplainer`
*   **Visuals**: Uses `FlashGradient` or `Grad-CAM` libraries to highlight active pixels in the CNN.
*   **Text Integration**: Merges the confidence score, the detected text events, and the final logic rule into a simple sentence.

### 3. Output Example
> **Decision**: Recycle
> **Confidence**: 98%
> **Reason**: Visually identified as 'Plastic Bottle'. Text 'PET' confirms it is recyclable type 1.
> **Heatmap**: [Image highlighting the bottle shape]

## Final Output Format (Step 9)

### 1. JSON Structure
The system returns a structured JSON object for API integration:
```json
{
  "summary": {
    "waste_type": "Plastic",
    "disposal_category": "Dry Waste (Recyclable)",
    "recommended_action": "Recycle (Rinse First)",
    "confidence_score": "98.0%"
  },
  "explanation": {
    "visual_reasoning": "Model focused on bottle cap.",
    "logic_reasoning": "OCR detected 'PET' symbol.",
    "human_readable": "Confidently identified as Plastic Bottle..."
  },
  "environmental_impact": "Saving ~1.5kg CO2 vs virgin plastic."
}
```

### 2. User-Facing Display (CLI/Web)
*   **Header**: Waste Type & Action (Green/Red color coding).
*   **Body**: Explanation of *why*.
*   **Footer**: "Did you know?" style environmental impact fact to encourage the user.

## Final Assembly (Step 10)

### 1. The `main.py` Pipeline
This script integrates all 5 modules into a cohesive system:
1.  **Input**: Loads image from path (`--image`).
2.  **Vision**: Runs `WasteClassifier` to get "Visual Label".
3.  **Reading**: Runs `OCRScanner` to get "Text Context".
4.  **Reasoning**: `DisposalReasoner` merges Vision + Reading = Decision.
5.  **Explanation**: `WasteExplainer` generates the trust report.
6.  **Formatting**: `OutputFormatter` prints the clean JSON/CLI output.

### 2. Usage
```bash
python main.py --image data/sample.jpg
``` 

### 3. Conclusion
We have moved from a simple "Image Classifier" to a **"Neuro-Symbolic Intelligent System"**.
*   It sees.
*   It reads.
*   It thinks.
*   It explains.
This architecture is research-grade and solves the real-world problem of ambiguous waste.
