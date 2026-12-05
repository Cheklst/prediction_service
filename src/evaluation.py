# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.models import model_display_name
from src.preprocessing import prepare_new_data, transform_data
from src.prediction import get_valid_model_registry

# Функция оценки модели
def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    metrics = {"MAE": mae, "RMSE": rmse, "R2": r2}

    return metrics


# Функция возвращает путь к директории файлов с данными результатов модели
def get_model_result_dir(model_file, results_dir="results"):
    model_file_without_extension = os.path.splitext(model_file)[0]
    model_name = model_file_without_extension.replace(' ', '_')
    models_dir = os.path.join(results_dir, 'models')
    result_dir = os.path.join(models_dir, model_name)

    return result_dir


# Функция возвращает путь к файлу с метриками модели
def get_model_metrics_path(model_file, results_dir="results"):
    result_dir = get_model_result_dir(model_file, results_dir)
    metrics_file_name = 'metrics.csv'
    metrics_path = os.path.join(result_dir, metrics_file_name)

    return metrics_path


# Функция возвращает путь к файлу с предсказаниями модели
def get_model_predictions_path(model_file, results_dir="results"):
    result_dir = get_model_result_dir(model_file, results_dir)
    predictions_file_name = 'predictions.csv'
    predictions_path = os.path.join(result_dir, predictions_file_name)

    return predictions_path


# Функция сохранения результатов модели и формирования метрик
def save_model_result(model_file, model_type, variant, y_true, y_pred, metrics, results_dir="results"):
    model_result_dir = get_model_result_dir(model_file, results_dir)
    os.makedirs(model_result_dir, exist_ok=True)

    display_name = model_display_name(model_type, variant, model_file)

    metrics_data = {"Model": display_name, "Model type": model_type, "Variant": variant, "Model file": model_file, "MAE": float(metrics['MAE']), "RMSE": float(metrics['RMSE']), "R2": float(metrics['R2'])}
    metrics_path = get_model_metrics_path(model_file, results_dir)

    # Сохраняем показатели обучения, если они уже были записаны приложением.
    if os.path.exists(metrics_path):
        previous_metrics = pd.read_csv(metrics_path)
        if not previous_metrics.empty:
            previous_row = previous_metrics.iloc[0]
            for column in ('Training time', 'Train Time', 'CV MAE', 'CV Std'):
                if column in previous_metrics.columns:
                    metrics_data[column] = previous_row[column]

    metrics_dataframe = pd.DataFrame([metrics_data])
    metrics_dataframe.to_csv(metrics_path, index=False)

    actual_prices = np.asarray(y_true)
    predictions = np.asarray(y_pred)

    predictions_data = {'Actual price': actual_prices, 'Prediction': predictions}

    predictions_dataframe = pd.DataFrame(predictions_data)
    predictions_path = get_model_predictions_path(model_file, results_dir)
    predictions_dataframe.to_csv(predictions_path, index=False)

    return metrics_data


# Функция оценки сохраненных моделей
def evaluate_saved_models(model_dir="models", data_dir="data", results_dir="results"):
    test_file_name = 'test.csv'
    preprocessing_file_name = 'preprocessing.joblib'

    test_path = os.path.join(data_dir, test_file_name)
    preprocessing_path = os.path.join(model_dir, preprocessing_file_name)

    test_file_exists = os.path.exists(test_path)
    preprocessing_file_exists = os.path.exists(preprocessing_path)

    if not test_file_exists:
        raise FileNotFoundError('Файл data/test.csv не найден.')

    if not preprocessing_file_exists:
        raise FileNotFoundError('Файл models/preprocessing.joblib не найден.')

    test_data = pd.read_csv(test_path)

    price_column_exists = "Price" in test_data.columns

    if not price_column_exists:
        raise ValueError('В data/test.csv отсутствует целевая переменная Price.')

    y_true = test_data['Price'].copy()
    X_test = test_data.drop(columns=['Price'])

    preprocessing_objects = joblib.load(preprocessing_path)

    prepared_data = prepare_new_data(X_test)
    X_test_final = transform_data(prepared_data, preprocessing_objects)

    all_metrics = []
    registry = get_valid_model_registry(model_dir)

    for item in registry:
        model = item['model']
        prediction_data = model.predict(X_test_final)
        prediction = np.asarray(prediction_data).reshape(-1)

        metrics = calculate_metrics(y_true, prediction)

        model_file = item['file_name']
        model_type = item['model_type']
        variant = item['variant']

        metrics_data = save_model_result(model_file, model_type, variant, y_true, prediction, metrics, results_dir)

        all_metrics.append(metrics_data)

    if not all_metrics:
        raise ValueError('В каталоге models нет поддерживаемых моделей.')

    metrics_dataframe = pd.DataFrame(all_metrics)
    sorted_metrics = metrics_dataframe.sort_values('MAE')

    return sorted_metrics