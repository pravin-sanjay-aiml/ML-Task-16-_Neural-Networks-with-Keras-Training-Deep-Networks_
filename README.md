# ML-Task-16-_Neural-Networks-with-Keras-Training-Deep-Networks_
# Deep Learning & Neural Networks Fundamentals

##  Overview
This repository contains a comprehensive, 8-phase practical guide to understanding and building Neural Networks. It covers everything from the fundamental building blocks like Perceptrons and manual Backpropagation, up to advanced Deep Learning techniques including Batch Normalization, MC Dropout, Custom Optimizers, and Hyperparameter Tuning using TensorFlow and Keras.

##  Project Phases

*   **Phase 1: Biological Neurons to the Perceptron**[cite: 12]
    *   Implementation of Threshold Logic Units (TLU) and Perceptron learning rules[cite: 12].
    *   Comparison between Scikit-Learn's `Perceptron` and `SGDClassifier`[cite: 12].
    *   Solving the XOR problem using a two-layer network to prove non-linear capabilities[cite: 12].
*   **Phase 2: The Multilayer Perceptron & Backpropagation**[cite: 13]
    *   Writing Backpropagation from scratch using NumPy and verifying gradients against TensorFlow Autodiff[cite: 13].
    *   Exploring Activation Functions (Sigmoid, Tanh, ReLU, Softplus) and demonstrating Symmetry Breaking[cite: 13].
*   **Phase 3: Regression & Classification MLPs**[cite: 14]
    *   Handling regression tasks comparing MSE, MAE, and Huber losses with outliers[cite: 14]. 
    *   Designing output layers for Binary, Multilabel, and Multiclass classification scenarios[cite: 14].
*   **Phase 4: Building MLPs with the Keras Sequential API**[cite: 15]
    *   Training Keras Sequential models on the Fashion MNIST dataset[cite: 15].
    *   Evaluating sparse vs categorical vs binary cross-entropy losses[cite: 15].
*   **Phase 5: Functional API, Callbacks & Hyperparameter Tuning**[cite: 16]
    *   Building Wide & Deep architectures with Multiple Inputs and Multiple Outputs using the Keras Functional API[cite: 16].
    *   Implementing custom and built-in Callbacks (`ModelCheckpoint`, `EarlyStopping`, `TensorBoard`)[cite: 16].
    *   Hyperparameter search using `SciKeras` and `RandomizedSearchCV`[cite: 16].
*   **Phase 6: Unstable Gradients, Normalization & Transfer Learning**[cite: 17]
    *   Analyzing Vanishing and Exploding gradients and the Dying-ReLU problem[cite: 17].
    *   Implementing Batch Normalization, Gradient Clipping, and testing Transfer Learning on scarce labeled data[cite: 17].
*   **Phase 7: Faster Optimizers & Learning-Rate Scheduling**[cite: 18]
    *   Building and comparing optimizers (SGD, Momentum, Nesterov, AdaGrad, RMSProp, Adam) from scratch[cite: 18].
    *   Evaluating learning rate schedules (Power decay, Exponential decay, 1cycle)[cite: 18].
*   **Phase 8: Regularization, MC Dropout & Capstone**[cite: 19]
    *   Implementing L1/L2 regularization, Max-norm, and AlphaDropout[cite: 19].
    *   Measuring prediction uncertainty using MC Dropout[cite: 19].
    *   Final Capstone project combining He Initialization, ELU, Batch Norm, Nadam, and ReduceLROnPlateau on Fashion MNIST[cite: 19].

##  Technologies & Libraries Used
*   **Language:** Python 3
*   **Core Libraries:** NumPy, Pandas, Matplotlib[cite: 12, 13, 14, 15, 16, 17, 18, 19]
*   **Machine Learning:** Scikit-Learn (`SGDClassifier`, `RandomizedSearchCV`, etc.)[cite: 12, 16]
*   **Deep Learning:** TensorFlow, Keras (`Sequential`, `Functional API`, `SciKeras`)[cite: 13, 15, 16]

## Datasets Handled
*   Iris Dataset[cite: 12]
*   Scikit-Learn Generated Moons[cite: 13]
*   Fashion MNIST[cite: 15]
*   California Housing Dataset[cite: 15]
