# Bank Customer Churn Prediction (ANN + Streamlit)
Predict whether a bank customer is likely to leave using a deep learning model built with TensorFlow/Keras and deployed with Streamlit.

## Project Overview
This project builds an end-to-end machine learning pipeline to predict customer churn using an Artificial Neural Network (ANN).
It includes:

Data preprocessing & feature engineering

Model training using TensorFlow/Keras

Saving preprocessing artifacts (encoders, scaler)

Real-time prediction pipeline

A Streamlit web app for user interaction

Deployment to Streamlit Cloud

## Dataset
Churn_Modelling.csv
Contains customer attributes such as:

Geography

Gender

Age

Tenure

CreditScore

Balance

Products owned

Salary

Target column: Exited (0 = stays, 1 = leaves)

## Tech Stack

Python

TensorFlow / Keras

pandas, numpy, scikit-learn

Streamlit

Pickle (saving encoders & scaler)

TensorBoard (model monitoring)

## Data Preprocessing

### Steps performed:

Dropped irrelevant fields

Label-Encoded Gender

One-hot encoded Geography

Scaled numerical features using StandardScaler

Saved encoders + scaler for deployment

# Artifacts saved:
label_encoder_gender.pkl  
onehot_encoder_geo.pkl  
scaler.pkl  
model.h5  

# Model Architecture
A simple but effective ANN:

Input Layer: Dense(64, ReLU)
Hidden Layer: Dense(32, ReLU)
Output Layer: Dense(1, Sigmoid)

Compiled with:

Adam optimizer (lr=0.01)

Binary Crossentropy loss

Accuracy metric

Training uses:

EarlyStopping

TensorBoard callback

## Training the Model
python train.py

or inside notebook:

model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    callbacks=[tensorboard_callback, early_stopping_callback]
)

After training, the model is saved as:

model.h5

## Running Predictions
To test the model manually:
prediction = model.predict(input_scaled)


Output → churn probability

0.5 = likely to churn
≤ 0.5 = unlikely to churn

## Streamlit Web App
The app takes user input and returns real-time churn prediction.

Run locally:
streamlit run app.py

The browser UI will open automatically.

## TensorBoard (Optional)

### Monitor training:

%load_ext tensorboard
%tensorboard --logdir logs/fit

## Future Enhancements

Replace ANN with XGBoost / Random Forest comparison

Add SHAP explainability

Add Dockerfile for container deployment

Deploy to AWS/GCP

Add CI/CD for automated redeployments
