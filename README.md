# 🚢 Titanic Survival Prediction

A Machine Learning project that predicts the survival probability of Titanic passengers using passenger information and Logistic Regression. The project includes data analysis, preprocessing, model training, evaluation, and an interactive Streamlit web application.

## 1. Project Overview

The Titanic Survival Prediction project uses Machine Learning to estimate whether a passenger would have survived the Titanic disaster.

The model considers passenger details such as age, gender, passenger class, ticket fare, family members, and port of embarkation to generate predictions.

The main objective is to understand the complete Machine Learning workflow, from data exploration to model deployment.

## 2. Project Objectives

- Perform Exploratory Data Analysis (EDA).
- Identify and handle missing values.
- Analyze relationships between passenger features and survival.
- Select relevant features for model training.
- Apply appropriate data preprocessing techniques.
- Train a Logistic Regression classification model.
- Evaluate the model using multiple performance metrics.
- Build an interactive web application using Streamlit.

## 3. Dataset

The project uses the Titanic dataset containing passenger information and survival status.

**Selected Features:**

| Feature | Description |
|---|---|
| Pclass | Passenger ticket class |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings/spouses aboard |
| Parch | Number of parents/children aboard |
| Fare | Passenger ticket fare |
| Embarked | Port of embarkation |

**Target Variable:**
- `Survived`: 0 = Did not survive, 1 = Survived.

## 4. Technologies Used

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn
- **Model Serialization:** Joblib
- **Web Application:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code
- **Version Control:** Git and GitHub

## 5. Project Workflow

1. Dataset loading and inspection.
2. Exploratory Data Analysis (EDA).
3. Feature selection.
4. Handling missing numerical and categorical values.
5. Numerical feature scaling using StandardScaler.
6. Categorical feature encoding using OneHotEncoder.
7. Building a Machine Learning pipeline.
8. Splitting the dataset into training and testing sets (80:20).
9. Training the Logistic Regression model.
10. Evaluating model performance.
11. Saving the trained model using Joblib.
12. Building an interactive Streamlit application.

## 6. Machine Learning Model

**Algorithm:** Logistic Regression

A Logistic Regression classifier is used to predict the survival of Titanic passengers.

The preprocessing and classification steps are combined into a Scikit-learn Pipeline.

**Preprocessing techniques:**

- Missing numerical values are handled using median imputation.
- Missing categorical values are handled using most frequent imputation.
- Numerical features are standardized using StandardScaler.
- Categorical features are transformed using OneHotEncoder.

**Dataset Split:**
- Training Data: 80%
- Testing Data: 20%
- Random State: 42
- Stratification: Enabled

## 7. Model Performance

The model was evaluated on the test dataset using Accuracy, Precision, Recall, F1-score, and Confusion Matrix.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 80.45% |
| Precision | 79.31% |
| Recall | 66.67% |
| F1-score | 72.44% |

**Confusion Matrix:**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 98 | 12 |
| Actual 1 | 23 | 46 |

The results indicate that the model correctly classifies a substantial proportion of passengers in the test dataset.

## 8. Streamlit Web Application

An interactive web application was developed using Streamlit.

**Application Features:**

- Passenger information input form.
- Passenger class selection.
- Gender and age input.
- Family information input.
- Ticket fare and embarkation selection.
- Survival prediction.
- Survival and non-survival probability display.
- Passenger information summary.

The application loads the previously trained Logistic Regression model and generates predictions based on user-provided information.

**Live Application:** [Titanic Survival Prediction](streamlit run app.py)
## 9. Project Screenshots

### Application Homepage
![Home Page](screenshots/home.jpeg)

### Passenger Input Form
![Input Form](screenshots/input_form.jpeg)

### Survival Prediction
![Prediction Result](screenshots/prediction.jpeg)

### Model Evaluation
![Model Evaluation](screenshots/train_model.jpeg)

## 10. Project Structure

```text
Titanic-Survival-Prediction/
│
├── data/
│   └── titanic.csv
│
├── models/
│   └── titanic_model.pkl
│
├── notebooks/
│   └── 01_titanic_eda.ipynb
│
├── app.py
├── train_model.py
├── test.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 11. How to Run the Project

**Step 1: Clone the repository**

```bash
git clone https://github.com/supriyadas01/Titanic-Survival-Prediction.git
```

**Step 2: Navigate to the project directory**

```bash
cd Titanic-Survival-Prediction
```

**Step 3: Create and activate a virtual environment**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Step 4: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 5: Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your browser.

## 12. Future Improvements

- ## 12. Future Improvements

- Perform hyperparameter tuning to improve model performance.
- Explore additional feature engineering techniques.
- Add more model performance visualizations.
- Deploy the Streamlit application using Streamlit Community Cloud.
- Improve the user interface and prediction experience.

## 13. Author

**Supriya Das**

GitHub: [supriyadas01](https://github.com/supriyadas01)



