# Customer Churn Prediction using Machine Learning

## Project Objective
This project aims to predict customer churn for a fictional telecom company using a real-world dataset from Kaggle. The goal is to build and evaluate several classification models to identify the best performer for predicting which customers are likely to leave the service.

## Dataset
The dataset used is the "Telco Customer Churn" dataset, which contains customer information, services they've signed up for, and churn status.

## Key Steps & Workflow
1.  **Data Loading & Cleaning:** Loaded the data using Pandas, identified and handled a hidden data quality issue in the `TotalCharges` column.
2.  **Data Pre-processing:** Converted categorical data to a numerical format using one-hot encoding and scaled all numerical features using `StandardScaler`.
3.  **Model Training:** Trained and compared three different classification models: Logistic Regression, Decision Tree, and Random Forest.
4.  **Evaluation:** Evaluated the models based on accuracy and a confusion matrix to determine the best performer.

## Key Findings
* The **Random Forest Classifier** was the champion model, achieving an accuracy of **~79.1%** on the unseen test data.
* A detailed analysis of the model's confusion matrix showed it was strong at identifying loyal customers but had challenges in identifying all churning customers (197 False Negatives).

## Technologies Used
* Python
* Pandas
* Scikit-learn
* Matplotlib