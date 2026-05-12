# 💰 Customer Estimated Salary Prediction using ANN

A Deep Learning based regression project that predicts a customer’s estimated salary using an Artificial Neural Network (ANN).

Built using:

- TensorFlow / Keras
- Streamlit
- Scikit-learn
- Pandas
- NumPy

---

# 🚀 Live Demo

## 🌐 Streamlit Deployment

https://customerestimatedsalarypredictionann-jgthcw2dxwsdpoukz3q325.streamlit.app/

---

# 📂 GitHub Repository

## 🔗 Repository Link

https://github.com/Naman0911/Customer_Estimated_Salary_Prediction_ANN

---

# 📌 Problem Statement

The goal of this project is to predict the Estimated Salary of a bank customer using customer-related information such as:

- Credit Score
- Geography
- Gender
- Age
- Balance
- Number of Products
- Customer Activity
- Churn Status

This is a Regression Problem because the target value is continuous numerical data.

---

# 🧠 About ANN

The project uses an Artificial Neural Network (ANN) to learn patterns and relationships between customer attributes and estimated salary.

ANN architecture:

Input Layer
↓
Hidden Layer(s)
↓
Output Layer

---

# 📊 Dataset Features

| Feature | Description |
|---|---|
| CreditScore | Customer credit score |
| Geography | Customer location |
| Gender | Male / Female |
| Age | Customer age |
| Tenure | Years with bank |
| Balance | Bank balance |
| NumOfProducts | Number of products |
| HasCrCard | Credit card availability |
| IsActiveMember | Active customer status |
| Exited | Customer churn status |
| EstimatedSalary | Target column |

---

# ⚙️ Data Preprocessing

## Label Encoding

Male → 1  
Female → 0

## One Hot Encoding

France → [1,0,0]  
Germany → [0,1,0]  
Spain → [0,0,1]

## Feature Scaling

The project uses StandardScaler() to normalize input features before training and prediction.

---

# 🧠 Model Training

The ANN model is trained using TensorFlow/Keras.

Components Used:

- Dense Layers
- ReLU Activation
- Adam Optimizer
- Mean Squared Error Loss Function
- EarlyStopping Callback
- TensorBoard Callback

---

# 📈 Model Workflow

1. Data Collection
2. Data Cleaning
3. Feature Engineering
4. Encoding
5. Feature Scaling
6. ANN Model Training
7. Model Saving
8. Streamlit Deployment

---

# 🖥️ Streamlit Application Features

- Interactive sidebar inputs
- Real-time salary prediction
- Responsive UI
- ANN model integration
- Modern dashboard design

---

# 📂 Project Structure

```bash
├── app.py
├── reg_model.h5
├── Input_Scaler.pkl
├── Label_Gender.pkl
├── OHE_Geography.pkl
├── ann1.ipynb
├── ann1_pred.ipynb
├── requirements.txt
└── README.md
```

---

# ▶️ Run Locally

## Clone Repository

```bash
git clone https://github.com/Naman0911/Customer_Estimated_Salary_Prediction_ANN.git
```

## Move into Project Folder

```bash
cd Customer_Estimated_Salary_Prediction_ANN
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Run Streamlit App

```bash
streamlit run app.py
```

---

# 📦 Requirements

```txt
streamlit
tensorflow
pandas
numpy
scikit-learn
```

---

# 🔮 Future Improvements

- Better regression accuracy
- Hyperparameter tuning
- More visualization dashboards
- Cloud database integration
- Explainable AI visualizations

---

# 👨‍💻 Author

Developed using TensorFlow + Streamlit 🚀

“From hidden layers to hidden patterns —
ANN learning the salary game one neuron at a time.” 💀
