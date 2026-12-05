# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score
from src.models import create_default_model, get_parameter_distributions
from src.preprocessing import create_preprocessor, prepare_training_data, transform_data


# Функция сохранения данных для обучения и оценки
def save_training_data(X_train, y_train, X_test, y_test, data_dir):
    os.makedirs(data_dir, exist_ok=True)

    train_data = X_train.copy()
    train_data["Price"] = y_train

    test_data = X_test.copy()
    test_data["Price"] = y_test

    train_file_path = os.path.join(data_dir, 'train.csv')
    test_file_path = os.path.join(data_dir, 'test.csv')

    train_data.to_csv(train_file_path, index=False)
    test_data.to_csv(test_file_path, index=False)


# Функция возвращающая MAE, RMSE и R² на исходной шкале цены
def evaluate_model(model, X_test, y_test):
    raw_prediction = model.predict(X_test)
    prediction = np.asarray(raw_prediction).reshape(-1)

    mae = mean_absolute_error(y_test, prediction)

    mse = mean_squared_error(y_test, prediction)
    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, prediction)

    return prediction, mae, rmse, r2

