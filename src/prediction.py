# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import os
import joblib
import numpy as np
import pandas as pd
from src.models import detect_model_type, detect_model_variant, model_display_name
from src.preprocessing import prepare_new_data, transform_data


# Функция поиска моделей в директории
def scan_model_files(model_dir="models"):
    os.makedirs(model_dir, exist_ok=True)
    registry = []

    for file_name in sorted(os.listdir(model_dir)):
        if not file_name.lower().endswith('.joblib'):
            continue

        if file_name.lower() == "preprocessing.joblib":
            continue

        file_path = os.path.join(model_dir, file_name)

        try:
            model = joblib.load(file_path)
            model_type = detect_model_type(model)
        except Exception as error:
            registry.append({'file_name': file_name, 'file_path': file_path, 'valid': False, 'error': str(error)})
            continue

        variant = detect_model_variant(file_name)
        display_name = model_display_name(model_type, variant, file_name)

        registry.append({'file_name': file_name, 'file_path': file_path, 'valid': True, 'model': model, 'model_type': model_type, 'variant': variant, 'display_name': display_name})

    return registry


# Функция фильтрации успешно загруженных моделей
def get_valid_model_registry(model_dir="models"):
    valid_models = []

    for item in scan_model_files(model_dir):
        if item.get('valid'):
            valid_models.append(item)
        else:
            print("Ошибка загрузки:", item["file_name"])
            print(item["error"])

    return valid_models


# Функция загрузки модели и предобработки
def load_models(model_dir="models", selected_models=None):
    preprocessing_path = os.path.join(model_dir, 'preprocessing.joblib')

    if not os.path.exists(preprocessing_path):
        raise FileNotFoundError("Файл preprocessing.joblib не найден.")

    preprocessing_objects = joblib.load(preprocessing_path)
    registry = get_valid_model_registry(model_dir)

    if selected_models is None:
        selected_models = []

        for item in registry:
            selected_models.append(item["file_name"])

    models = {}

    for item in registry:
        if item["file_name"] in selected_models:
            models[item["file_name"]] = item["model"]

    return models, preprocessing_objects


# Функция применения моделей и новых данных
def predict_prices(data, model_dir="models", selected_models=None):
    models, preprocessing_objects = load_models(model_dir=model_dir, selected_models=selected_models)

    prepared_data = prepare_new_data(data)
    X = transform_data(prepared_data, preprocessing_objects)

    predictions = {}
    for model_name, model in models.items():
        prediction = np.asarray(model.predict(X)).reshape(-1)
        predictions[model_name] = prediction

    results = pd.DataFrame(predictions)
    results["Prediction"] = results.mean(axis=1)

    return results
