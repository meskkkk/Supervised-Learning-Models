# Machine Learning Project - Comprehensive Analysis

## Project Overview

This project implements a comprehensive machine learning pipeline covering multiple supervised and unsupervised learning techniques. The project includes exploratory data analysis (EDA), data preprocessing, model training, evaluation, and visualization of results across various datasets and algorithms.

## Objective

The primary objective is to build, train, and evaluate multiple machine learning models across different domains:

- **Regression Analysis**: Predicting student performance using linear and polynomial models
- **Binary Classification**: Predicting diabetes using logistic regression and KNN
- **Multi-class Classification**: Classifying iris flowers using SVM and Neural Networks

The project demonstrates the complete workflow of machine learning projects, from data collection to model evaluation and interpretation.

## Project Structure

```
Machine Learning Project/
├── Final Project.ipynb       # Main Jupyter notebook containing the entire analysis
└── README.md                 # This file
```

## Key Components

### 1. **Exploratory Data Analysis (EDA)**

- Data loading and inspection
- Statistical summary of datasets
- Missing value detection and handling
- Duplicate record identification and removal
- Outlier detection using boxplots and IQR method
- Data type inspection and visualization
- Correlation analysis and heatmaps

### 2. **Data Preprocessing**

- Handling missing values
- Data normalization and standardization using StandardScaler
- Label encoding for categorical variables
- Feature selection techniques (SelectKBest)
- Train-test-validation split for model validation
- Outlier removal and data cleaning

### 3. **Regression Models**

- **Simple Linear Regression**: Univariate regression with highest correlation feature
- **Multiple Linear Regression**: Multivariate regression using all features
- **Polynomial Regression**: Degrees 2, 3, and 4 with feature transformation
- Model comparison and performance analysis

### 4. **Classification Models**

- **Logistic Regression**: Binary classification with GridSearchCV hyperparameter tuning
- **K-Nearest Neighbors (KNN)**: Binary classification with optimal k-value selection
- **Support Vector Machines (SVM)**: Multi-class classification with multiple kernel types (Linear, RBF, Polynomial)
- **Neural Networks**: Deep learning approach with Keras/TensorFlow for multi-class classification

### 5. **Model Evaluation**

- **Regression Metrics**: R-squared, Mean Squared Error (MSE), Mean Absolute Error (MAE)
- **Classification Metrics**: Accuracy, Precision, Recall, F1-Score
- **Confusion Matrices**: Detailed analysis with visualization
- **Cross-validation**: K-Fold cross-validation for robust evaluation
- **ROC Curves**: Performance comparison for multi-class classification

### 6. **Visualization**

- Distribution plots and histograms
- Correlation heatmaps
- Scatter plots and regression lines
- Box plots for outlier detection
- Confusion matrices with heatmaps
- PCA 2D and 3D visualization
- Model performance comparison plots
- Accuracy and loss curves for neural networks

## Datasets

### 1. **Student Performance Dataset**

- **File**: `Student_Performance.csv`
- **Purpose**: Linear and polynomial regression
- **Description**: Contains student performance metrics and features for predicting performance outcomes
- **Location**: `E:\mesk\projects\machine learning project\project 1\Student_Performance.csv`

### 2. **Diabetes Prediction Dataset**

- **File**: `diabetes_prediction_dataset.csv`
- **Purpose**: Logistic regression and KNN classification
- **Description**: Medical data for diabetes prediction with features like age, BMI, blood pressure, etc.
- **Location**: `E:\mesk\projects\machine learning project\project 1\diabetes_prediction_dataset.csv`

### 3. **Iris Dataset**

- **Source**: Built-in scikit-learn dataset
- **Purpose**: SVM and Neural Network multi-class classification
- **Description**: Classic dataset with measurements of iris flowers for species classification
- **Classes**: 3 (setosa, versicolor, virginica)
- **Features**: 4 (sepal length, sepal width, petal length, petal width)

## Requirements

### Python Libraries

- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computing
- `matplotlib` - Data visualization
- `seaborn` - Statistical data visualization
- `scikit-learn` - Machine learning algorithms and preprocessing
- `tensorflow/keras` - Deep learning framework for neural networks
- `jupyter` - Interactive notebook environment

## Installation

1. Install Python 3.7 or higher
2. Install required packages:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn tensorflow jupyter
   ```
   Or use conda:
   ```bash
   conda install pandas numpy matplotlib seaborn scikit-learn tensorflow jupyter
   ```

## Usage

1. Open the Jupyter notebook:

   ```bash
   jupyter notebook "Final Project.ipynb"
   ```

2. Run the cells sequentially to:
   - **Linear Regression Section**: Load and explore student performance dataset, build and compare regression models
   - **Logistic Regression Section**: Load diabetes dataset, perform binary classification with logistic regression
   - **KNN Section**: Implement KNN classifier with hyperparameter tuning and cross-validation
   - **SVM Section**: Load iris dataset, implement SVM with multiple kernels
   - **Neural Networks Section**: Build and train deep learning model for iris classification
   - **Comparison**: Evaluate and compare model performances

3. Each section includes detailed markdown explanations and code comments

## Key Features

- **Multiple Machine Learning Algorithms**: Linear Regression, Polynomial Regression, Logistic Regression, KNN, SVM, and Neural Networks
- **Comprehensive EDA**: Detailed exploration of data characteristics across multiple datasets
- **Robust Preprocessing**: Proper handling of data quality issues, outliers, and feature scaling
- **Model Evaluation**: Multiple metrics, visualization techniques, and cross-validation
- **Hyperparameter Tuning**: GridSearchCV for optimal model configuration
- **Interpretability**: Clear visualization of model predictions, relationships, and performance
- **Documentation**: Well-commented code with markdown explanations for each step
- **Multiple Datasets**: Demonstrates models on different data types and problem domains

## Results & Insights

### Regression Analysis (Linear and Polynomial)

The notebook includes:

- Comparison of simple linear, multiple linear, and polynomial regression models (degrees 2, 3, 4)
- Performance metrics showing that the data is highly linear
- Visualization of regression lines and model predictions
- Analysis showing polynomial regression provides minimal improvement for linear data

### Binary Classification (Diabetes Prediction)

- Logistic Regression with GridSearchCV optimization achieving 95%+ accuracy
- KNN with optimal k-value selection achieving similar performance
- K-Fold cross-validation validation confirming model stability
- Detailed confusion matrix analysis highlighting false negatives and false positives
- Feature selection using SelectKBest reducing dimensionality
- 2D and 3D PCA visualization for data exploration

### Multi-class Classification (Iris Species)

- SVM models with multiple kernels (Linear, RBF, Polynomial)
- GridSearchCV for hyperparameter tuning
- Neural Network with early stopping and validation splitting
- Comparison of model performances across different metrics
- ROC curves for multi-class classification evaluation
- Comprehensive confusion matrix analysis for each model

## Technologies Used

- **Python 3.x** - Programming language
- **Jupyter Notebook** - Interactive development environment
- **Scikit-learn** - Machine learning library for classical algorithms
- **TensorFlow/Keras** - Deep learning framework for neural networks
- **Pandas** - Data analysis and manipulation library
- **NumPy** - Numerical computing library
- **Matplotlib & Seaborn** - Visualization libraries
- **Scikit-image** - Image processing (for PCA visualization)

## Future Enhancements

### Regression Analysis

- Feature engineering and polynomial feature expansion
- Ridge and Lasso regression with cross-validation
- Gradient boosting models (XGBoost, LightGBM)
- Time series regression if temporal data is available

### Classification Analysis

- Ensemble methods (Random Forest, Gradient Boosting)
- Feature importance analysis
- SHAP values for model interpretability
- Imbalanced dataset handling (SMOTE, class weights)

### Deep Learning

- Convolutional Neural Networks (CNN) for image data
- Recurrent Neural Networks (RNN) for sequential data
- Transfer learning using pre-trained models
- Model deployment using Flask or FastAPI

### General Improvements

- Automated hyperparameter optimization (Optuna, Ray Tune)
- Cross-validation strategies (Stratified K-Fold, StratifiedShuffleSplit)
- Model persistence and serialization
- A/B testing framework for model comparison

## License

This project is provided as-is for educational and research purposes.

## Project Sections Summary

### Section 1: Linear Regression

- Dataset: Student Performance
- Models: Simple Linear, Multiple Linear, Polynomial (degrees 2-4)
- Focus: Continuous value prediction
- Key Metrics: R², MSE, MAE

### Section 2: Logistic Regression

- Dataset: Diabetes Prediction
- Model: Logistic Regression with GridSearchCV
- Focus: Binary classification
- Key Metrics: Accuracy, Confusion Matrix, Precision, Recall

### Section 3: K-Nearest Neighbors

- Dataset: Diabetes Prediction
- Model: KNN with k-value optimization
- Focus: Instance-based learning, cross-validation
- Key Metrics: Accuracy, Cross-validation Score, Performance Comparison

### Section 4: Support Vector Machines

- Dataset: Iris Flowers
- Models: SVM with Linear, RBF, and Polynomial kernels
- Focus: Multi-class classification, kernel methods
- Key Metrics: Accuracy, Classification Report, Confusion Matrices

### Section 5: Neural Networks

- Dataset: Iris Flowers
- Model: Sequential Deep Learning Model
- Focus: Deep learning, optimization, early stopping
- Key Metrics: Accuracy, Loss, Classification Report, ROC Curves

## Important Notes

- **Dataset Paths**: Ensure the dataset file paths are correctly configured before running the notebook:
  - Student_Performance.csv
  - diabetes_prediction_dataset.csv
  - (Iris dataset is loaded from scikit-learn)

- **Execution Order**: The notebook is designed to be run sequentially from top to bottom. Each section builds upon previous data transformations.

- **Output Display**: Generated plots and outputs are displayed inline in the notebook using matplotlib.

- **Performance Notes**:
  - Student Performance dataset is highly linear - polynomial models don't provide significant improvement
  - Diabetes Prediction achieves ~96% accuracy with both Logistic Regression and KNN
  - Iris Flowers classification achieves high accuracy with both SVM and Neural Networks

- **Hyperparameter Tuning**: GridSearchCV is used to find optimal parameters for each model. This may take some time to execute.

- **Memory Considerations**:
  - The neural network uses early stopping to prevent overfitting
  - Large datasets may require batch processing
  - PCA visualization reduces computation for large feature sets
