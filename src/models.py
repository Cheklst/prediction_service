# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

MODEL_DESCRIPTIONS = {
    "RF": "Random Forest",
    "GB": "Gradient Boosting",
    "XGBoost": "XGBoost",
}

#Функция создания базовой модели по имени
def create_default_model(model_name):
    requested_model = model_name

    if requested_model == "RF":
        random_state = 42
        number_of_jobs = -1
        return RandomForestRegressor(random_state=random_state, n_jobs=number_of_jobs)

    if requested_model == "GB":
        random_state = 42
        return GradientBoostingRegressor(random_state=random_state)

    if requested_model == "XGBoost":
        random_state = 42
        number_of_jobs = -1
        return xgb.XGBRegressor(random_state=random_state, n_jobs=number_of_jobs)

    error_text = f'Неизвестная модель: {model_name}'
    raise ValueError(error_text)

#Функция возвращающая параметры для RandomSearch
def get_parameter_distributions(model_name):
    requested_model = model_name

    if requested_model == "RF":
        n_estimators = [100, 200, 300, 400, 500, 600]
        max_depth = [10, 20, 30, None]
        min_samples_split = [2, 5, 10]
        min_samples_leaf = [1, 2, 4]
        max_features = ["sqrt", "log2", 0.3, 0.5, 0.7]
        bootstrap = [True, False]
        parameters = {"n_estimators": n_estimators, "max_depth": max_depth, "min_samples_split": min_samples_split, "min_samples_leaf": min_samples_leaf, "max_features": max_features, "bootstrap": bootstrap}
        return parameters

    if requested_model == "XGBoost":
        n_estimators = [100, 200, 300, 400, 500, 600]
        max_depth = [3, 4, 5, 6, 7]
        learning_rate = [0.01, 0.05, 0.1, 0.3]
        subsample = [0.8, 0.9, 1.0]
        colsample_bytree = [0.8, 1.0]
        reg_alpha = [0, 0.5, 1]
        reg_lambda = [1, 1.5, 2]
        min_child_weight = [1, 3, 5, 7, 9]
        gamma = [0, 0.1, 0.3, 0.5]
        parameters = {"n_estimators": n_estimators, "max_depth": max_depth, "learning_rate": learning_rate, "subsample": subsample, "colsample_bytree": colsample_bytree, "reg_alpha": reg_alpha, "reg_lambda": reg_lambda, "min_child_weight": min_child_weight, "gamma": gamma}
        return parameters

    if requested_model == "GB":
        n_estimators = [100, 200, 300, 400, 500, 600]
        max_depth = [3, 4, 5, 6, 7]
        learning_rate = [0.01, 0.05, 0.1, 0.3]
        max_features = ["sqrt", "log2", 0.3, 0.5, 0.7]
        subsample = [0.8, 0.9, 1.0]
        min_samples_split = [2, 5, 10, 15]
        min_samples_leaf = [1, 2, 4, 6, 8]
        loss = ["squared_error", "absolute_error", "huber", "quantile"]
        alpha = [0.4, 0.6, 0.8, 0.9]
        parameters = {"n_estimators": n_estimators, "max_depth": max_depth, "learning_rate": learning_rate, "max_features": max_features, "subsample": subsample, "min_samples_split": min_samples_split, "min_samples_leaf": min_samples_leaf, "loss": loss, "alpha": alpha}
        return parameters

    error_text = f'Неизвестная модель: {model_name}'
    raise ValueError(error_text)


# Функция определения модели 
def detect_model_type(model):
    if isinstance(model, RandomForestRegressor):
        detected_type = "RF"
        return detected_type

    if isinstance(model, GradientBoostingRegressor):
        detected_type = "GB"
        return detected_type

    if isinstance(model, xgb.XGBRegressor):
        detected_type = "XGBoost"
        return detected_type

    error_text = 'Неизвестная модель.'
    raise ValueError(error_text)


# Функция определения варианта модели
def detect_model_variant(file_name):
    base_model_files = ["model1.joblib", "model2.joblib", "model3.joblib"]
    improved_model_files = ["model4.joblib", "model5.joblib", "model6.joblib"]

    if file_name in base_model_files:
        variant_name = "базовая"
        return variant_name

    elif file_name in improved_model_files:
        variant_name = "улучшенная"
        return variant_name

    else:
        variant_name = "сохранённая"
        return variant_name


# Функция возвращающая название для GUI
def model_display_name(model_type, variant, file_name):
    descriptions = MODEL_DESCRIPTIONS
    model_description = descriptions[model_type]
    variant_description = variant
    file_description = file_name
    display_name = f"{model_description} ({variant_description}) — {file_description}"
    return display_name