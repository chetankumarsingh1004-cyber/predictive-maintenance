# Predictive Maintenance Using Machine Learning

# Project Overview
This project focuses on predicting potential machine failures using machine learning techniques. It analyzes industrial equipment data to identify possible failures in advance, helping reduce unexpected breakdowns, maintenance costs, and production downtime.

# Problem Statement
Unexpected machine failures can cause production delays, financial losses, and increased maintenance costs. Traditional maintenance approaches may not identify potential failures early enough.

The goal of this project is to use machine learning to analyze machine operating conditions and predict possible failures before they occur.

# Proposed Solution
A machine learning model is developed using historical machine data to identify patterns associated with different types of equipment failures.

The model uses operational parameters such as temperature, rotational speed, torque, and tool wear to make predictions.

# Live demo
link to try demo -  https://predictive-maintenance-yvm1.onrender.com

# Key Features
- Predictive analysis of industrial machine failures.
- Data preprocessing and exploratory data analysis.
- Feature-based machine failure prediction.
- Machine learning model training and evaluation.
- Analysis of different machine failure types.
- Use of SHAP for model interpretability.

# Technologies Used
- Programming Language:Python
- Libraries: Pandas, NumPy
- Data Visualization: Matplotlib, Seaborn
- Machine Learning:Scikit-learn
- Model Interpretability: SHAP
- Development Environment:Jupyter Notebook

# Dataset Information
The dataset contains industrial machine operating parameters and failure-related information.

# Input Features
- Temperature
- Rotational Speed (RPM)
- Torque
- Tool Wear

# Failure Types
- TWF – Tool Wear Failure
- HDF – Heat Dissipation Failure
- PWF – Power Failure
- OSF – Overstrain Failure
- RNF – Random Failure

# Project Workflow
1. Data Collection: Load the industrial machine dataset.
2. Data Preprocessing: Handle missing values, encode categorical variables, and prepare the dataset.
3. Exploratory Data Analysis: Analyze feature distributions and relationships.
4. Feature Selection: Identify relevant machine operating parameters.
5. Model Training: Train a machine learning model using the prepared dataset.
6. Model Evaluation: Evaluate model performance using suitable metrics.
7. Model Interpretation: Apply SHAP to understand feature contributions and model predictions.

# Model Interpretability
SHAP (SHapley Additive exPlanations) is used to understand how different input features influence model predictions and identify important factors associated with machine failures.

# Project Objectives
- Predict potential machine failures.
- Reduce unexpected equipment breakdowns.
- Support proactive maintenance planning.
- Understand the relationship between operating conditions and machine failures.
- Explore explainable machine learning for industrial applications.

# Future Improvements
- Deploy the trained model through a web application.
- Integrate real-time machine sensor data.
- Explore advanced machine learning and deep learning models.
- Develop a real-time predictive maintenance monitoring system.

# Author
Chetan Kumar Singh

[GitHub Profile]https://github.com/chetankumarsingh1004-cyber/predictive-maintenance
