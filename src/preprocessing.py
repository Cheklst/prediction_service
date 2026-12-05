# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from sklearn.model_selection import train_test_split

CATEGORICAL_FEATURES = [
    "Metro station",
    "Region",
    "Renovation",
    "Apartment type",
]


# Функция очистки датасета. Удаляет дубликаты и очищает значения категориальных признаков
def clean_data(data):
    copied_data = data.copy()
    cleaned_data = copied_data.drop_duplicates()
    data = cleaned_data

    for column in CATEGORICAL_FEATURES:
        column_data = data[column]
        string_data = column_data.astype('string')
        stripped_data = string_data.str.strip()
        cleaned_values = stripped_data.str.strip('"')
        data[column] = cleaned_values

    return data


# Функция создания дополнительных параметров
def add_features(data):
    copied_data = data.copy()
    data = copied_data

    living_area = data["Living area"]
    total_area = data["Area"]
    living_ratio = (living_area / total_area)
    data["living_ratio"] = living_ratio

    kitchen_area = data["Kitchen area"]
    kitchen_ratio = (kitchen_area / total_area)
    data["kitchen_ratio"] = kitchen_ratio

    floor = data['Floor']
    first_floor_condition = (floor == 1)
    first_floor_value = first_floor_condition.astype(int)
    data["is_first_floor"] = first_floor_value

    number_of_floors = data['Number of floors']
    last_floor_condition = (floor == number_of_floors)
    last_floor_value = last_floor_condition.astype(int)
    data["is_last_floor"] = last_floor_value

    return data


# Функция разделения данных на train и test
def prepare_training_data(data):
    cleaned_data = clean_data(data)
    prepared_data = add_features(cleaned_data)
    data = prepared_data

    y = data["Price"]
    X = data.drop(['Price'], axis=1)

    split_data = train_test_split(X, y, test_size=0.2, random_state=42)

    return split_data

