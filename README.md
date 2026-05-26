# Vendor Invoice Intelligence Portal

Machine Learning-based analytics platform for:

- Freight Cost Prediction
- Invoice Risk Classification
- Vendor Invoice Intelligence

Built using Python, SQL, Scikit-learn, and Streamlit.

Repository: https://github.com/dadhichmohak/vendor-invoice-intelligence

---

# Overview

This project automates finance and procurement workflows using machine learning and analytics.

The platform performs:

1. Freight cost prediction using historical invoice data
2. Invoice risk detection for manual approval workflows

The system integrates:

- SQL-based data engineering
- Machine learning pipelines
- Model evaluation and tuning
- Streamlit web application deployment

---

# Real-World Scenario

Large organizations receive thousands of invoices from vendors and suppliers every month.

These invoices contain information such as:

- Quantity purchased
- Invoice amount
- Freight charges
- Vendor information
- Purchase order details
- Delivery timelines

Finance and procurement teams manually verify these invoices before payment approval.

This process is often:

- Slow
- Expensive
- Difficult to scale
- Prone to manual errors

Additionally, companies face problems such as:

- Incorrect freight charges
- Delayed deliveries
- Mismatched invoice values
- Abnormal purchasing patterns
- Risky invoices requiring manual verification

This project helps automate these workflows using machine learning.

---

# Problem Statement

The project solves two major business problems.

---

## 1. Freight Cost Prediction

Estimate expected freight charges using invoice information.

### Why is this important?

Freight costs directly impact procurement and supply-chain expenses.

Incorrect freight estimates can lead to:

- Increased operational costs
- Poor budgeting
- Vendor disputes
- Inefficient procurement planning

The model predicts freight cost automatically using historical invoice data.

---

## 2. Invoice Risk Detection

Automatically identify invoices that may require manual approval.

### Examples of risky invoices

- Invoice amount significantly differs from purchase value
- Freight charges look abnormal
- Receiving delays are unusually high
- Purchasing patterns appear suspicious

Instead of manually checking every invoice, finance teams can focus only on risky invoices flagged by the model.

---

# Important Terms Explained

## Freight

Freight refers to the transportation or shipping cost charged for moving goods from supplier to company.

### Example

- Product Cost = $10,000
- Shipping Cost = $1,200

Here:
- $10,000 → Invoice Amount
- $1,200 → Freight Cost

---

## Invoice

An invoice is a bill sent by a vendor requesting payment for supplied goods.

It usually contains:

- Product quantity
- Cost
- Freight charges
- Taxes
- Payment details

---

## Purchase Order (PO)

A Purchase Order is an official order generated before purchasing products.

It defines:

- Product details
- Quantity
- Agreed price
- Vendor information

---

## Invoice Flagging

Invoice flagging means identifying suspicious or risky invoices for manual review.

Examples:

- Extremely high freight cost
- Wrong invoice amount
- Delayed delivery
- Unusual vendor activity

---

## Receiving Delay

Difference between:

- PO Date
- Receiving Date

It measures how long goods took to arrive after ordering.

---

# Features

## Freight Cost Prediction

Predicts freight cost using invoice-level transactional data.

### Input Features

- Quantity
- Invoice Dollars

### Models Used

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Evaluation Metrics

- MAE
- RMSE
- R² Score

---

## Invoice Risk Prediction

Classifies invoices into:

- Safe for Auto Approval
- Requires Manual Review

### Risk Factors

- Invoice amount mismatch
- Receiving delays
- Purchase inconsistencies
- Freight anomalies

### Models Used

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Tuned Random Forest Classifier

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score

---

# Tech Stack

## Languages

- Python
- SQL

---

## Libraries

- Pandas
- NumPy
- Scikit-learn
- SciPy
- Joblib
- Streamlit
- Plotly

---

## Database

- SQLite

---

## Deployment

- Streamlit

---

# Project Structure

```bash
vendor-invoice-intelligence/
│
├── app.py
├── inventory.db
├── README.md
├── requirements.txt
│
├── freight_cost_prediction/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   ├── train.py
│   └── __pycache__/
│
├── invoice_flagging/
│   ├── data_preprocessing.py
│   ├── model_evaluation.py
│   ├── train.py
│   └── __pycache__/
│
├── inference/
│   ├── predict_freight.py
│   ├── predict_invoice_flag.py
│   └── __pycache__/
│
├── models/
│   ├── predict_freight_model.pkl
│   ├── invoice_risk_model.pkl
│   └── scaler.pkl
│
└── .vscode/
    └── settings.json
```

---

# Dataset Information

The project uses vendor invoice and purchase-order data stored inside a SQLite database.

### Main Tables

- vendor_invoice
- purchases

### Features Extracted

- Invoice Quantity
- Invoice Dollars
- Freight
- Total Brands
- Total Item Quantity
- Total Item Dollars
- Receiving Delay
- PO-to-Invoice Delay

---

# Data Pipeline

## Freight Prediction Pipeline

1. Load invoice data from SQLite
2. Perform preprocessing and cleaning
3. Split train-test datasets
4. Train regression models
5. Evaluate model performance
6. Save best model
7. Perform inference through Streamlit app

---

## Invoice Risk Pipeline

1. Aggregate purchase-order level data
2. Create invoice risk labels
3. Engineer features
4. Scale classification features
5. Train classification models
6. Perform hyperparameter tuning
7. Save best-performing classifier
8. Deploy inference pipeline using Streamlit

---

# Machine Learning Workflow

## Freight Prediction

### Models Trained

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Best Model

- Random Forest Regressor

---

## Invoice Risk Classification

### Models Trained

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

---

## Hyperparameter Tuning

GridSearchCV was used for:

- n_estimators
- max_depth
- min_samples_split
- min_samples_leaf
- criterion

---

## Best Model

- Tuned Random Forest Classifier

---

# Streamlit Application

The application contains two modules.

---

## Freight Cost Prediction

Predict estimated freight cost from invoice details.

### Inputs

- Quantity
- Invoice Dollars

### Output

- Predicted Freight Cost

---

## Invoice Risk Prediction

Predict whether an invoice should be:

- Auto Approved
- Manually Reviewed

### Inputs

- Invoice Quantity
- Invoice Dollars
- Freight
- Total Brands
- Total Item Quantity
- Days PO to Invoice
- Total Item Dollars

### Outputs

- Risk Classification
- Risk Probability
- Approval Recommendation

---

# Challenges Faced

## Data Challenges

- Handling inconsistent relational data
- Managing NULL values
- SQL feature aggregation complexity
- Feature consistency between training and inference

---

## Model Challenges

- Class imbalance in invoice risk classification
- Low recall performance in baseline Logistic Regression
- Hyperparameter tuning for improved F1 score

---

## Deployment Challenges

- Relative path issues during Streamlit deployment
- Model loading inconsistencies
- Maintaining feature ordering during inference

---

# Key Learnings

- End-to-end machine learning workflow development
- SQL-based feature engineering
- Regression vs classification model workflows
- Model evaluation and performance analysis
- Feature scaling and preprocessing pipelines
- Hyperparameter tuning using GridSearchCV
- Building reusable inference systems
- Streamlit-based ML deployment
- Production-style project structuring

---

# Results

## Freight Prediction

- Successfully predicted freight costs using regression models
- Random Forest Regressor achieved best regression performance

---

## Invoice Risk Prediction

- Tuned Random Forest achieved best classification accuracy and F1 score
- Successfully identified invoices requiring manual approval

---

# Future Improvements

- Real-time invoice ingestion
- REST API integration
- Explainable AI for invoice reasoning
- Vendor-level anomaly dashboards
- Cloud deployment
- Role-based approval systems
- Automated reporting pipelines

---

# Installation and Usage

## 1. Clone Repository

```bash
git clone https://github.com/dadhichmohak/vendor-invoice-intelligence.git
```

---

## 2. Move into Project Folder

```bash
cd vendor-invoice-intelligence
```

---

## 3. Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

# requirements.txt

```txt
pandas
numpy
scikit-learn
scipy
streamlit
plotly
joblib
```

---

## 5. Train Freight Prediction Model

```bash
cd freight_cost_prediction
python train.py
```

---

## 6. Train Invoice Risk Model

```bash
cd ../invoice_flagging
python train.py
```

---

## 7. Return to Root Folder

```bash
cd ..
```

---

## 8. Launch Streamlit Application

```bash
streamlit run app.py
```

---

## 9. Open in Browser

Streamlit automatically launches:

```txt
http://localhost:8501
```

---

# Large Database Handling using Git LFS

The SQLite database used in this project (`inventory.db`) is large in size (~400MB+).

GitHub blocks normal Git pushes for files larger than 100MB.

To manage large database files efficiently, Git LFS (Large File Storage) was used.

---

## Setup Git LFS

Install Git LFS:

```bash
git lfs install
```

---

## Track Database Files

```bash
git lfs track "*.db"
```

This creates a `.gitattributes` file.

---

## Remove Existing DB from Git Cache

```bash
git rm --cached inventory.db
```

---

## Re-Add Database

```bash
git add inventory.db
git add .gitattributes
```

---

## Commit Changes

```bash
git commit -m "Track database with Git LFS"
```

---

## Push Repository

```bash
git push origin main
```

---

## Why Git LFS Was Required

The SQLite database contains large historical invoice and procurement data.

Since GitHub restricts normal uploads larger than 100MB, Git LFS was used to:

- Store large database files efficiently
- Reduce repository issues during push
- Manage versioning of large binary files
- Keep repository maintainable

---

# Author

Mohak Dadhich

B.Tech Chemical Engineering  
Indian Institute of Technology Indore

GitHub: https://github.com/dadhichmohak

LinkedIn: https://linkedin.com/in/dadhichmohak