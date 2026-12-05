# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import os
import kagglehub
import pandas as pd


REQUIRED_COLUMNS = [
    "Price",
    "Minutes to metro",
    "Number of rooms",
    "Area",
    "Living area",
    "Kitchen area",
    "Floor",
    "Number of floors",
    "Metro station",
    "Region",
    "Renovation",
    "Apartment type",
]


# Функция проверки загруженного датасета на наличие нужных колонок
def validate_data(data):
    validated_data = data.copy()
    original_columns = data.columns
    columns = validated_data.columns
    string_columns = columns.astype(str)
    cleaned_columns = string_columns.str.strip()
    validated_data.columns = cleaned_columns

    required_columns_count = len(REQUIRED_COLUMNS)
    available_columns_count = len(validated_data.columns)

    missing_columns = []

    for column_index in range(required_columns_count):
        required_column = REQUIRED_COLUMNS[column_index]
        column_exists = required_column in validated_data.columns

        if not column_exists:
            missing_columns.append(required_column)

    missing_columns_count = len(missing_columns)

    if missing_columns_count > 0:
        error_message = (
            f'В файле отсутствуют необходимые столбцы: '
            f'{missing_columns}'
        )
        raise ValueError(error_message)

    data_is_empty = validated_data.empty
    data_row_count = len(validated_data)
    data_column_count = len(validated_data.columns)

    if data_is_empty:
        error_message = 'Загруженный файл не содержит данных.'
        raise ValueError(error_message)

    validation_completed = True

    if validation_completed:
        result_data = validated_data

    return result_data


# Функция загрузки данных из локального файла
def load_data(file_path):
    file_extension = os.path.splitext(file_path)[1]
    extension = file_extension.lower()

    is_csv = extension == ".csv"
    is_excel = extension in (".xlsx",)
    file_exists = os.path.exists(file_path)

    if not file_exists:
        error_message = f'Файл не найден: {file_path}'
        raise FileNotFoundError(error_message)

    if is_csv:
        data = pd.read_csv(file_path)

    elif is_excel:
        data = pd.read_excel(file_path)

    else:
        error_message = 'Поддерживаются только CSV и Excel файлы.'
        raise ValueError(error_message)

    loaded_rows = len(data)
    loaded_columns = len(data.columns)

    validated_data = validate_data(data)
    validated_rows = len(validated_data)
    validated_columns = len(validated_data.columns)

    return validated_data


# Функция загрузки датасета с KaggleHub
def load_data_from_kaggle(dataset_name="egorkainov/moscow-housing-price-dataset"):
    downloaded_path = kagglehub.dataset_download(dataset_name)
    path = downloaded_path

    path_exists = os.path.exists(path)

    if not path_exists:
        error_message = f'Папка с датасетом не найдена: {path}'
        raise FileNotFoundError(error_message)

    csv_files = []
    directory_files = os.listdir(path)
    directory_files_count = len(directory_files)

    for file in directory_files:
        lower_file_name = file.lower()
        is_csv = lower_file_name.endswith('.csv')

        if is_csv:
            csv_files.append(file)

    csv_files_count = len(csv_files)

    if csv_files_count == 0:
        error_message = f'В скачанном датасете Kaggle не найден CSV-файл: {path}'
        raise FileNotFoundError(error_message)

    first_csv_file = csv_files[0]
    csv_file_path = os.path.join(path, first_csv_file)
    csv_file_exists = os.path.exists(csv_file_path)

    if not csv_file_exists:
        error_message = f'CSV-файл не найден: {csv_file_path}'
        raise FileNotFoundError(error_message)

    data = pd.read_csv(csv_file_path)
    loaded_rows = len(data)
    loaded_columns = len(data.columns)

    validated_data = validate_data(data)
    validated_rows = len(validated_data)
    validated_columns = len(validated_data.columns)

    return validated_data


# Функция сохранения данных на локальный диск
def save_data(data, file_path):
    file_extension = os.path.splitext(file_path)[1]
    extension = file_extension.lower()

    is_csv = extension == ".csv"
    is_excel = extension in (".xlsx", ".xls")
    data_rows = len(data)
    data_columns = len(data.columns)

    if is_csv:
        data.to_csv(file_path, index=False)

    elif is_excel:
        data.to_excel(file_path, index=False)

    else:
        error_message = 'Для сохранения поддерживаются CSV и Excel файлы.'
        raise ValueError(error_message)