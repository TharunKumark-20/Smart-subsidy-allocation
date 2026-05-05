# Smart Subsidy Allocation Portal

## Overview

The Smart Subsidy Allocation Portal is an AI-based web application designed to assist in identifying and estimating government subsidies for farmers. The system uses a machine learning model to analyze agricultural data such as land size, soil type, irrigation method, location, and crop type. Based on these inputs, the application predicts an estimated subsidy amount and suggests suitable agricultural schemes.

This project demonstrates how data science, machine learning, and web technologies can be combined to create a decision-support system for agriculture.

---

## Key Features

* Aadhaar-based farmer verification
* Machine learning model for subsidy prediction
* Crop and income based eligibility evaluation
* Web interface for application submission
* Secure storage of applications using SQLite database
* Tracking system to view application status
* Data preprocessing and model training pipeline

---

## Technologies Used

* **Python** – backend logic and machine learning
* **Flask** – web server for handling API requests
* **LightGBM** – regression model for subsidy prediction
* **Pandas & NumPy** – data processing
* **Scikit-learn** – model training and evaluation
* **SQLite** – lightweight database for storing applications
* **HTML, CSS, JavaScript** – frontend interface

---

## Project Structure

```
subsidy-mini-2
│
├── backend
│   ├── app.py
│   ├── model_train.py
│   ├── farmers_dataset.csv
│   ├── subsidy_model_v1.pkl
│   ├── model_metadata.json
│   ├── applications.db
│
├── frontend
│   └── index.html
│
├── requirements.txt
└── README.md
```

---

## Dataset

The dataset contains sample farmer records including:

* Aadhaar number
* Farmer name
* Land holding (acres)
* Location (state)
* Soil type
* Irrigation method

This data is used to train the machine learning model that predicts subsidy amounts.

---

## Machine Learning Model

A **LightGBM regression model** is used to estimate the subsidy amount.
The model considers multiple features such as:

* Land size
* Soil characteristics
* Irrigation system
* Farmer income
* Crop type

The training pipeline includes preprocessing steps such as scaling numerical values and encoding categorical variables.

---

## Installation

### 1. Clone the repository

```
git clone https://github.com/yourusername/subsidy-mini-2.git
cd subsidy-mini-2
```

### 2. Create virtual environment

```
python -m venv venv
```

Activate the environment:

Windows

```
venv\Scripts\activate
```

### 3. Install dependencies

```
pip install -r requirements.txt
```

---

## Running the Application

### Train the model

```
cd backend
python model_train.py
```

### Start the backend server

```
python app.py
```

### Open the frontend

Open the file below in your browser:

```
frontend/index.html
```

---

## Expected Workflow

1. User enters Aadhaar number.
2. The system retrieves the farmer record.
3. Farmer fills application details.
4. The machine learning model predicts the subsidy amount.
5. Eligible schemes are displayed.
6. The application is stored in the database.

---

## Future Improvements

* Integration with real government agriculture datasets
* Aadhaar verification through secure APIs
* Deployment on cloud platforms
* Mobile-friendly user interface
* Advanced fraud detection using AI

---

## Author

Akash Gaddi
B.Tech Artificial Intelligence & Machine Learning

---

## Disclaimer

This project is an academic prototype created for educational purposes. The subsidy calculations and datasets are simulated and do not represent real government systems.
