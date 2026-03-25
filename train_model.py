import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load data
car = pd.read_csv('Cleaned_Car_data.csv')

# Features & target
X = car[['name', 'company', 'year', 'kms_driven', 'fuel_type']]
y = car['Price']

# Column transformer
ohe = OneHotEncoder(handle_unknown='ignore')

column_trans = ColumnTransformer([
    ('ohe', ohe, ['name', 'company', 'fuel_type'])
], remainder='passthrough')

# Pipeline
model = Pipeline([
    ('preprocessor', column_trans),
    ('regressor', LinearRegression())
])

# Train
model.fit(X, y)

# Save model
pickle.dump(model, open('LinearRegressionModel.pkl', 'wb'))

print("Model trained and saved successfully!")