# 🤖 Customer Churn Prediction Engine

This project is a complete backend and data analysis pipeline to predict customer churn for a telecom company. The system takes raw customer data, cleans it, trains multiple machine learning models, and identifies the best performer for predicting which customers are likely to leave.

---

### ✨ Key Features

* **Data Cleaning:** Handles incorrect data types and missing values in the raw dataset.
* **Feature Engineering:** Creates new numerical features from categorical data using one-hot encoding.
* **Model Gauntlet:** Trains and compares 3 different classification models (Logistic Regression, Decision Tree, Random Forest) to find the champion.
* **Performance Evaluation:** Provides a detailed analysis of the champion model's accuracy (~79.1%) and a confusion matrix to identify specific error types.
* **Model Persistence:** The final trained model is saved to a `churn_model.joblib` file, ready for deployment.

---

### 🛠️ Technologies Used

* **Language:** `Python`
* **Libraries:**
    * `Pandas` for data manipulation and cleaning.
    * `Scikit-learn` for model training and evaluation.
    * `Joblib` for model persistence.

---

### 📊 Key Finding

The analysis concluded that a **Random Forest Classifier** was the most effective model. Its primary challenge, identified by the confusion matrix, was in predicting "False Negatives" — correctly identifying customers who were about to churn. This insight is critical for the business to develop targeted retention strategies.

---

### 🚀 Future Development: Frontend Interface

The next phase of this project is to build a simple web interface (using Flask or Streamlit) that allows a user to input a customer's data and receive a real-time churn prediction from the saved model.
