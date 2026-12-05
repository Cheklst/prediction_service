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

