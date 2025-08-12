# Customer Churn Prediction using Gradient Boosting & Flask

## Overview

This project predicts whether a customer will **churn** (stop using a service) or **stay** using the **Gradient Boosting Classifier**. The model is trained on historical customer data and deployed as a **Flask web application** with HTML & CSS.

-----

## Features

  - **Gradient Boosting Classifier** for high accuracy predictions.
  - **Flask backend** to handle model predictions.
  - **Interactive HTML form** for user input.
  - **CSS styling** for a clean interface.
  - **CSV dataset** with customer records for training.

-----

## Project Structure

```
gradient_boosting_churn_app/
│
├── model.py             # Trains and saves the Gradient Boosting model
├── app.py               # Flask application for predictions
├── templates/
│   ├── index.html       # Main input form
│   └── result.html      # Prediction display
├── static/
│   └── style.css        # CSS for styling
├── dataset.csv          # Dataset for training
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

-----

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

The `requirements.txt` file contains:

```
Flask==3.0.0
pandas==2.1.4
scikit-learn==1.3.2
numpy==1.26.2
```

-----

## Dataset

The dataset (`dataset.csv`) contains customer attributes with churn labels.

Example:

```
age,gender,tenure,monthly_charges,total_charges,churn
34,Male,12,50.5,606.0,No
45,Female,24,70.0,1680.0,Yes
```

Columns:

  - `age`: Customer age.
  - `gender`: Male/Female.
  - `tenure`: Number of months as a customer.
  - `monthly_charges`: Monthly payment.
  - `total_charges`: Total payment.
  - `churn`: `Yes` (customer left) or `No` (customer stayed).

-----

## How It Works

### Model Training (`model.py`)

  - Loads dataset from `dataset.csv`.
  - Encodes categorical variables.
  - Trains a Gradient Boosting Classifier.
  - Saves model as `model.pkl`.

### Web Application (`app.py`)

  - Loads `model.pkl`.
  - Accepts customer details from the HTML form.
  - Predicts churn (`Yes` or `No`).
  - Displays the result.

-----

## Running the Project

1.  **Train the Model**
    ```bash
    python model.py
    ```
2.  **Run Flask App**
    ```bash
    python app.py
    ```
3.  **Open in Browser**
    Go to: `http://127.0.0.1:5000/`

-----

## Screenshots
---
Home Page

<img width="914" height="564" alt="Screenshot 2025-08-12 115907" src="https://github.com/user-attachments/assets/464b5b1a-33f0-40f6-b9c3-066799a69d88" />

---
Prediction Result 

<img width="867" height="588" alt="Screenshot 2025-08-12 115917" src="https://github.com/user-attachments/assets/655dc9ee-a7da-4154-8546-fbf45db07eee" />
