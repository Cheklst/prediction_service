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

MODEL_FILES = {
    "RF": "model1.joblib",
    "GB": "model2.joblib",
    "XGBoost": "model3.joblib",
    "RF_improved": "model4.joblib",
    "GB_improved": "model5.joblib",
    "XGBoost_improved": "model6.joblib",
}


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


# Функция обучающая выбранные модели. Если selected_models=None, то обучаются все модели
def train_models(data, selected_models=None, model_dir="models", results_dir="results", data_dir="data"):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    if selected_models is None:
        selected_models = list(MODEL_FILES.keys())

    # Разделение данных
    prepared_data = prepare_training_data(data)
    X_train, X_test, y_train, y_test = prepared_data

    save_training_data(X_train, y_train, X_test, y_test, data_dir)

    X_train_final, preprocessing_objects = create_preprocessor(X_train, y_train)
    X_test_final = transform_data(X_test, preprocessing_objects)

    # Предобработка сохраняется для прогнозирования.
    preprocessing_file = os.path.join(model_dir, 'preprocessing.joblib')
    joblib.dump(preprocessing_objects, preprocessing_file)

    results = []

    # Обучение моделей
    for model_name in selected_models:
        improved = model_name.endswith('_improved')
        base_name = model_name.replace('_improved', '')

        print(f'\nОбучение модели: {model_name}')

        start_time = time.time()

        if improved:
            estimator = create_default_model(base_name)

            parameter_distributions = get_parameter_distributions(base_name)

            random_search = RandomizedSearchCV(estimator=estimator, param_distributions=parameter_distributions, n_iter=30, cv=3, scoring='neg_mean_absolute_error', verbose=0, n_jobs=-1, random_state=42)

            random_search.fit(X_train_final, y_train)

            model = random_search.best_estimator_

            best_score = random_search.best_score_
            cv_mae = -best_score

            best_index = random_search.best_index_
            cv_results = random_search.cv_results_
            cv_std = cv_results["std_test_score"][best_index]

            best_params = random_search.best_params_
            print(f'Лучшие параметры: {best_params}')

        else:
            model = create_default_model(base_name)

            model.fit(X_train_final, y_train)

            scores = cross_val_score(model, X_train_final, y_train, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1)

            mean_score = scores.mean()
            cv_mae = -mean_score

            cv_std = scores.std()

        end_time = time.time()
        training_time = end_time - start_time

        # Оценка и сохранение модели
        prediction, mae, rmse, r2 = evaluate_model(model, X_test_final, y_test)

        model_file = MODEL_FILES[model_name]
        model_path = os.path.join(model_dir, model_file)
        joblib.dump(model, model_path)

        results.append({'Model': model_name, 'MAE': mae, 'RMSE': rmse, 'R2': r2, 'Training time': training_time, 'CV MAE': cv_mae, 'CV Std': cv_std, 'Model file': model_file})

        # Сохранение результатов обучения модели
        model_name_without_extension = os.path.splitext(model_file)[0]
        result_dir = os.path.join(results_dir, 'models', model_name_without_extension)

        os.makedirs(result_dir, exist_ok=True)
        metrics_data = {'Model': model_name, 'Model file': model_file, 'MAE': float(mae), 'RMSE': float(rmse), 'R2': float(r2), 'Training time': float(training_time), 'CV MAE': float(cv_mae), 'CV Std': float(cv_std)}
        metrics = pd.DataFrame([metrics_data])
        metrics_file_path = os.path.join(result_dir, 'metrics.csv')
        metrics.to_csv(metrics_file_path, index=False)

        actual_prices = y_test.to_numpy()

        predictions_data = {
            'Actual price': actual_prices,
            'Prediction': prediction
        }

        predictions_df = pd.DataFrame(predictions_data)

        predictions_file_path = os.path.join(result_dir, 'predictions.csv')
        predictions_df.to_csv(predictions_file_path, index=False)

        print(f'MAE: {mae:.2f}')
        print(f'RMSE: {rmse:.2f}')
        print(f'R2: {r2:.4f}')
        print(f'CV MAE: {cv_mae:.2f}')
        print(f'Время обучения: {training_time:.2f} сек.')

    results_df = pd.DataFrame(results)

    return results_df, preprocessing_objects