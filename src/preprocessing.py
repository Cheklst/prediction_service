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


# Функция обучения scaler`а и encoder`ов
def create_preprocessor(X_train, y_train):
    train_dtypes = X_train.dtypes
    integer_mask = train_dtypes == "int64"
    float_mask = train_dtypes == "float64"
    numeric_mask = (integer_mask | float_mask)

    numeric_columns = X_train.columns[numeric_mask]
    numeric_features = numeric_columns.tolist()

    categorical_columns = X_train.columns[~numeric_mask]
    categorical_features = categorical_columns.tolist()

    X_train_num = X_train[numeric_features].copy()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_num)

    target_encode_features = []
    onehot_features = []

    for column in categorical_features:
        column_data = X_train[column]
        unique_values = column_data.nunique()
        use_target_encoding = unique_values > 15

        if use_target_encoding:
            target_encode_features.append(column)
        else:
            onehot_features.append(column)

    onehot_encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')

    if onehot_features:
        X_train_onehot = onehot_encoder.fit_transform(X_train[onehot_features])
        generated_names = onehot_encoder.get_feature_names_out(onehot_features)
        onehot_feature_names = generated_names
    else:
        train_rows_count = len(X_train)
        empty_columns_count = 0
        X_train_onehot = np.empty((train_rows_count, empty_columns_count))
        onehot_feature_names = []

    target_encoder = TargetEncoder(target_type='continuous', smooth=10.0, random_state=42)

    if target_encode_features:
        target_columns = X_train[target_encode_features]
        X_train_target = target_encoder.fit_transform(target_columns, y_train)
    else:
        train_rows_count = len(X_train)
        empty_columns_count = 0
        X_train_target = np.empty((train_rows_count, empty_columns_count))

    scaled_column_names = [f'{column}_scaled' for column in numeric_features]
    X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=scaled_column_names, index=X_train.index)

    target_column_names = target_encode_features
    X_train_target_df = pd.DataFrame(X_train_target, columns=target_column_names, index=X_train.index)

    onehot_column_names = onehot_feature_names
    X_train_onehot_df = pd.DataFrame(X_train_onehot, columns=onehot_column_names, index=X_train.index)

    X_train_final = pd.concat([X_train_scaled_df, X_train_target_df, X_train_onehot_df], axis=1)

    preprocessing_objects = {
        "scaler": scaler,
        "target_encoder": target_encoder,
        "onehot_encoder": onehot_encoder,
        "numeric_features": numeric_features,
        "target_encode_features": target_encode_features,
        "onehot_features": onehot_features,
        "onehot_feature_names": list(onehot_feature_names),
    }

    return X_train_final, preprocessing_objects

# Функция кодирования и нормализации
def transform_data(X, preprocessing_objects):
    scaler = preprocessing_objects["scaler"]
    target_encoder = preprocessing_objects["target_encoder"]
    onehot_encoder = preprocessing_objects["onehot_encoder"]
    numeric_features = preprocessing_objects["numeric_features"]
    target_encode_features = preprocessing_objects["target_encode_features"]
    onehot_features = preprocessing_objects["onehot_features"]
    onehot_feature_names = preprocessing_objects.get('onehot_feature_names')

    missing_feature_names = onehot_feature_names is None
    has_onehot_features = bool(onehot_features)

    if missing_feature_names and has_onehot_features:
        generated_names = onehot_encoder.get_feature_names_out(onehot_features)
        onehot_feature_names = generated_names.tolist()

    if onehot_feature_names is None:
        onehot_feature_names = []

    numeric_data = X[numeric_features]
    X_num = scaler.transform(numeric_data)

    if target_encode_features:
        target_data = X[target_encode_features]
        X_target = target_encoder.transform(target_data)
    else:
        rows_count = len(X)
        empty_columns_count = 0
        X_target = np.empty((rows_count, empty_columns_count))

    if onehot_features:
        onehot_data = X[onehot_features]
        X_onehot = onehot_encoder.transform(onehot_data)
    else:
        rows_count = len(X)
        empty_columns_count = 0
        X_onehot = np.empty((rows_count, empty_columns_count))

    numeric_column_names = [f'{column}_scaled' for column in numeric_features]
    X_num_df = pd.DataFrame(X_num, columns=numeric_column_names, index=X.index)

    X_target_df = pd.DataFrame(X_target, columns=target_encode_features, index=X.index)
    X_onehot_df = pd.DataFrame(X_onehot, columns=onehot_feature_names, index=X.index)

    result_data = pd.concat([X_num_df, X_target_df, X_onehot_df], axis=1)

    return result_data


# Функция подготовки новых данных
def prepare_new_data(data):
    required_columns = [
        "Minutes to metro",
        "Number of rooms",
        "Area",
        "Living area",
        "Kitchen area",
        "Floor",
        "Number of floors",
        *CATEGORICAL_FEATURES,
    ]

    missing_columns = []

    for column in required_columns:
        column_exists = column in data.columns

        if not column_exists:
            missing_columns.append(column)

    if missing_columns:
        error_message = f'Отсутствуют обязательные столбцы: {missing_columns}'
        raise ValueError(error_message)

    data = data.copy()

    numeric_columns = required_columns[:7]

    for column in numeric_columns:
        numeric_values = pd.to_numeric(data[column], errors='coerce')
        data[column] = numeric_values

    for column in CATEGORICAL_FEATURES:
        column_data = data[column]
        string_data = column_data.astype('string')
        stripped_data = string_data.str.strip()
        cleaned_values = stripped_data.str.strip('"')
        data[column] = cleaned_values

    data = add_features(data)

    null_mask = data.isnull()
    has_nulls = null_mask.any().any()

    if has_nulls:
        columns_with_nulls = data.columns[null_mask.any()]
        missing = columns_with_nulls.tolist()
        error_message = f'В новых данных обнаружены пропуски в столбцах: {missing}.'
        raise ValueError(error_message)

    return data