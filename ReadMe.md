# 🐶🐱 Building and Analyzing CNNs: Oxford-IIIT Pets

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white) ![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) ![Jupyter Notebook](https://img.shields.io/badge/jupyter-%23FA0F00.svg?style=for-the-badge&logo=jupyter&logoColor=white)

This repository contains a step-by-step deep learning project exploring **Convolutional Neural Networks (CNNs)** using **PyTorch**. 

The project moves from the mathematical foundations of convolution (implemented manually in NumPy) to building, training, evaluating, and comparing different CNN architectures on the **Oxford-IIIT Pets dataset**. It focuses heavily on understanding *why* specific architectures work, diagnosing failure modes, and analyzing the trade-offs between model depth and generalization.

![alt text](image_resized.png)
![alt text](horizontal_edge_detect.png)
![alt text](vertical_edge_detect.png)
![alt text](sharp_kernel.png)
![alt text](pooled_image.png)
---

## 📚 Project Structure & Notebook Overview

The project is divided into four sequential notebooks, each building upon the previous one.

### **1. Foundations of CNNs (`NB01.ipynb`)**
**Goal:** Understand the limitations of MLPs for image data and the mathematical mechanics of CNNs.
- **Key Concepts:** Local connectivity, Parameter Sharing, Hierarchical Feature Learning.
- **Implementation:**
  - Manual implementation of **2D Convolution** and **Pooling** using `NumPy`.
  - Visualization of edge detection filters (Vertical, Horizontal, Laplacian).
  - Comparison between manual implementation and `torch.nn.Conv2d`.
  - Introduction to the Oxford-IIIT Pets dataset (resizing to 64x64 for visualization).

### **2. First CNN in PyTorch (`NB02.ipynb`)**
**Goal:** Implement a baseline CNN architecture and train it end-to-end.
- **Data Prep:** Scaling images to **128x128**, Normalization, and creating Train/Val/Test splits.
- **Architecture:** A standard "Baseline" CNN:
  - 2 Convolutional Layers + ReLU + MaxPool.
  - 2 Fully Connected Layers.
  - ~4M parameters.
- **Training:** Implemented a custom training loop with CrossEntropyLoss and Adam optimizer.
- **Result:** Achieved ~13-15% accuracy, significantly better than random guessing (2.7%) but showing clear signs of overfitting.

### **3. Evaluation & Error Analysis (`NB03.ipynb`)**
**Goal:** Go beyond accuracy metrics to understand *why* the model is failing.
- **Metrics:** Precision, Recall, F1-Score (Macro vs Weighted), and Confusion Matrix analysis.
- **Visual Analysis:** plotted misclassified images to detect patterns.
- **Key Findings:**
  - **Color Bias:** The model relies heavily on global color (e.g., black animals $\to$ "Bombay", white animals $\to$ "Samoyed").
  - **Morphology Confusion:** Struggles to distinguish small dog breeds (Chihuahua vs. Miniature Pinscher).
  - **Species Confusion:** Fluffy cats are often misclassified as small dogs.

### **4. From Baseline to Deep Architectures (`NB04.ipynb`)**
**Goal:** Investigate the impact of model depth on performance.
- **Architectures Compared:**
  1. **Baseline:** 2 Conv layers (Shallow).
  2. **LeNet-like:** 3 Conv layers (Moderate).
  3. **AlexNet-mini:** 5 Conv layers (Deep).
- **Comparison:** Analyzed parameter efficiency vs. accuracy.
- **Conclusion:** "Deeper is not always better." Without data augmentation or regularization, the deeper AlexNet-mini model overfitted faster than the shallower models, highlighting the need for sufficient data when scaling model complexity.

---

## 🐾 The Dataset: Oxford-IIIT Pets

We utilize the **Oxford-IIIT Pet Dataset**, a fine-grained image classification dataset.

*   **Classes:** 37 breeds (Cats and Dogs).
*   **Total Images:** ~7,400.
*   **Challenge:** Large variations in scale, pose, lighting, and background.
*   **Preprocessing:**
    *   Resized to `128x128` (for training notebooks).
    *   Normalized to `[-1, 1]` range.

---

## 📊 Key Results

| Architecture | Conv Layers | Parameters | Test Accuracy | Observation |
|:---:|:---:|:---:|:---:|:---|
| **Baseline** | 2 | ~4.2M | ~13.5% | Initial benchmark. Struggles with fine details. |
| **LeNet-like** | 3 | ~4.2M | ~14.0% | Slight improvement due to better feature hierarchy. |
| **AlexNet-mini**| 5 | ~2.6M | ~12.5% | **Overfitting.** Deeper hierarchy failed to generalize without augmentation. |

**Insight:** The Baseline and LeNet models performed similarly. The AlexNet-mini, despite having fewer fully connected parameters, struggled to generalize, proving that architecture depth must be paired with techniques like **Data Augmentation** and **Transfer Learning** (planned for future work) to be effective on small datasets.

---

## 🛠️ Installation & Usage

To run these notebooks locally, you need Python and the following libraries:

```bash
pip install torch torchvision numpy matplotlib scikit-learn pandas
```

**Running the project:**
1. Clone the repository.
2. Navigate to the project folder.
3. Start Jupyter Lab or Notebook:
   ```bash
   jupyter lab
   ```
4. Run the notebooks in order (NB01 $\to$ NB04).
   *Note: The notebooks include code to automatically download the dataset into a `./data` folder.*

---

## 🧠 Theory Highlights

The notebooks explain several core Deep Learning concepts visually:

*   **Convolution:** Sliding a filter over an input to detect features.
    $$ S(i,j) = \sum_m \sum_n I(i+m, j+n) \cdot K(m,n) $$
*   **Pooling:** Downsampling to reduce dimensions and gain translation invariance.
*   **Feature Hierarchies:** How early layers see edges, middle layers see textures (fur), and deep layers see object parts (ears/snouts).

---

## 🔮 Future Work

Based on the error analysis in `NB03` and architecture comparison in `NB04`, the next logical steps for this project would be:

1.  **Data Augmentation:** Implementing rotation, flips, and color jitter to reduce overfitting and color bias.
2.  **Regularization:** Adding Dropout and Batch Normalization.
3.  **Transfer Learning:** Utilizing a pre-trained ResNet or VGG backbone to leverage features learned from ImageNet.

