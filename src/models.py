# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import xgboost as xgb
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor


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
