# User Churn Prediction System

## Overview

This project predicts which users are likely to leave a Learning Management System (LMS) platform by analyzing engagement and activity data. The system helps identify at-risk users and supports personalized retention strategies.

## Objective

* Analyze user behavior and engagement patterns.
* Predict potential user churn.
* Compare Random Forest and Gradient Boosting models.
* Select the best-performing model.

## Dataset

**Dataset:** xAPI-Edu-Data

The dataset contains educational and engagement-related information collected from an LMS environment.

### Features

* Raised Hands
* Visited Resources
* Announcements Viewed
* Discussion Participation
* Student Absence Days
* Demographic and academic attributes

## Churn Definition

Since the original dataset does not contain a churn column, a custom churn label was created.

A user is marked as likely to churn when:

* Resource visits are low
* Discussion participation is low
* Absence days are high

Target values:

* 0 = Active User
* 1 = Likely to Churn

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib

## Machine Learning Models

### Random Forest

Used to:

* Predict churn
* Analyze feature importance

### Gradient Boosting

Used to:

* Improve prediction accuracy
* Compare performance with Random Forest

## Workflow

1. Load xAPI-Edu-Data dataset
2. Create churn labels
3. Encode categorical features
4. Split data into training and testing sets
5. Train Random Forest model
6. Train Gradient Boosting model
7. Compare model performance
8. Analyze feature importance
9. Save the best model as `churn_model.pkl`

## Results

The project evaluates:

* Accuracy
* Precision
* Recall
* F1 Score

The model with the best performance is selected for churn prediction.

## Output

The system can:

* Predict users at risk of leaving the platform
* Identify key engagement factors affecting churn
* Support proactive intervention strategies

## Project Structure

USER-CHURN-PREDICTION/

├── xAPI-Edu-Data.csv

├── churn_prediction.py

├── churn_model.pkl

├── requirements.txt

└── README.md


