# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Оформление графиков для отображения в интерфейсе приложения
def compact_layout(figure, pad=1.8, w_pad=1.6, h_pad=2.0):
    for axis in figure.axes:
        axis.title.set_fontsize(10)
        axis.xaxis.label.set_size(8)
        axis.yaxis.label.set_size(8)
        axis.tick_params(axis='both', labelsize=7)

    figure.tight_layout(pad=pad, w_pad=w_pad, h_pad=h_pad)
    return figure


# График распределения цен квартир
def plot_price_distribution(data):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    price_data = data['Price'].dropna()
    ax.hist(price_data, bins=40)
    ax.set_title('Распределение цен квартир')
    ax.set_xlabel('Цена')
    ax.set_ylabel('Количество объектов')
    ax.grid(True, alpha=0.25)
    compact_layout(fig)
    return fig


# График зависимости цен квартир от площади
def plot_area_price(data):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sample = data[['Area', 'Price']].dropna()

    sample_size = len(sample)
    maximum_sample_size = 5000

    if sample_size > maximum_sample_size:
        sample = sample.sample(maximum_sample_size, random_state=42)

    area_values = sample['Area']
    price_values = sample['Price']

    ax.scatter(area_values, price_values, alpha=0.45)
    ax.set_title('Зависимость цены от площади')
    ax.set_xlabel('Общая площадь')
    ax.set_ylabel('Цена')
    ax.grid(True, alpha=0.25)
    compact_layout(fig)
    return fig


# График зависимости средней цены от количества комнат
def plot_rooms_price(data):
    grouped_data = data.groupby('Number of rooms')['Price']
    average_prices = grouped_data.mean()
    group_data = average_prices.sort_index()

    fig, ax = plt.subplots(figsize=(7.5, 4.2))

    room_values = group_data.index.astype(str)
    price_values = group_data.values

    ax.bar(room_values, price_values)
    ax.set_title('Средняя цена в зависимости от количества комнат')
    ax.set_xlabel('Количество комнат')
    ax.set_ylabel('Средняя цена')
    ax.grid(True, axis='y', alpha=0.25)
    compact_layout(fig)
    return fig


# Тепловая карта корреляции числовых признаков
def plot_correlation(data):
    numeric_features = data.select_dtypes(include='number').columns.tolist()
    numeric_data = data[numeric_features]
    correlation_matrix = numeric_data.corr()

    figure_width = 9
    figure_height = 6
    fig, ax = plt.subplots(figsize=(figure_width, figure_height))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=ax,
                annot_kws={'size': 7}, cbar_kws={'shrink': 0.8})
    ax.set_title('Корреляционная матрица', fontsize=10, pad=12)
    ax.tick_params(axis='both', labelsize=7)
    fig.tight_layout(pad=2.0)
    return fig


# Гистограммы всех числовых признаков
def plot_numeric_histograms(data):
    numeric_features = data.select_dtypes(include='number').columns.tolist()
    figure_width = 11
    figure_height = 8
    fig = plt.figure(figsize=(figure_width, figure_height))

    for i, column in enumerate(numeric_features, 1):
        subplot_rows = 4
        subplot_columns = 3
        ax = fig.add_subplot(subplot_rows, subplot_columns, i)
        column_data = data[column]
        sns.histplot(column_data, bins=40, kde=True, ax=ax, color=plt.rcParams['axes.prop_cycle'].by_key()['color'][0])
        ax.set_title(column, fontsize=9, pad=8)
        ax.set_xlabel(column, fontsize=8, labelpad=5)
        ax.set_ylabel('Количество', fontsize=8, labelpad=5)
        ax.tick_params(axis='both', labelsize=7)

    fig.tight_layout(pad=2.0, w_pad=2.2, h_pad=2.8)
    return fig


# Boxplot всех числовых признаков
def plot_numeric_boxplots(data):
    numeric_features = data.select_dtypes(include='number').columns.tolist()
    figure_width = 11
    figure_height = 8
    fig = plt.figure(figsize=(figure_width, figure_height))

    for i, column in enumerate(numeric_features, 1):
        subplot_rows = 4
        subplot_columns = 3
        ax = fig.add_subplot(subplot_rows, subplot_columns, i)
        column_data = data[column]
        sns.boxplot(x=column_data, ax=ax)
        ax.set_title(column, fontsize=9, pad=8)
        ax.set_xlabel(column, fontsize=8, labelpad=5)
        ax.tick_params(axis='both', labelsize=7)

    fig.tight_layout(pad=2.0, w_pad=2.2, h_pad=2.8)
    return fig


# Два диагностических графика модели, как в функции plot_create ноутбука
def plot_model_diagnostics(predictions, selected_model=''):
    required_columns = {'Actual price', 'Prediction'}
    if not required_columns.issubset(predictions.columns):
        raise ValueError('В CSV модели должны быть столбцы Actual price и Prediction')

    actual_values = predictions['Actual price']
    predicted_values = predictions['Prediction']
    residuals = actual_values - predicted_values

    figure_width = 10
    figure_height = 4.5
    fig, axes = plt.subplots(1, 2, figsize=(figure_width, figure_height))

    residual_bins = 80
    sns.histplot(residuals, bins=residual_bins, kde=True, ax=axes[0], color=plt.rcParams['axes.prop_cycle'].by_key()['color'][0])
    axes[0].set_xlabel('Остатки')
    axes[0].set_title(f'Распределение остатков {selected_model}')
    axes[0].axvline(x=0, color='r', linestyle='--')

    sns.kdeplot(actual_values, label='Факт', fill=True, alpha=0.3, ax=axes[1])
    sns.kdeplot(predicted_values, label='Предсказание', fill=True, alpha=0.3, ax=axes[1])
    axes[1].set_xlabel('Цена')
    axes[1].set_ylabel('Плотность')
    axes[1].set_title(f'Сравнение распределений цен {selected_model}')
    axes[1].legend()

    for ax in axes:
        ax.title.set_fontsize(9)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.tick_params(axis='both', labelsize=7)
    fig.tight_layout(pad=2.0, w_pad=2.8, h_pad=2.0)
    return fig


# Загрузка метрик всех моделей для графиков сравнения
def load_model_metrics(model_registry, results_dir='results'):
    rows = []

    for item in model_registry:
        model_file = item['file_name']
        model_name = os.path.splitext(model_file)[0].replace(' ', '_')
        metrics_path = os.path.join(results_dir, 'models', model_name, 'metrics.csv')

        if not os.path.exists(metrics_path):
            continue

        metrics_data = pd.read_csv(metrics_path)
        if metrics_data.empty:
            continue

        metric_row = metrics_data.iloc[0]
        training_time = metric_row.get('Training time', metric_row.get('Train Time', float('nan')))
        cv_mae = metric_row.get('CV MAE', float('nan'))

        rows.append({ 'Model': item['model_type'], 'Variant': item['variant'], 'MAE': metric_row.get('MAE', float('nan')), 
        'RMSE': metric_row.get('RMSE', float('nan')),'R2': metric_row.get('R2', float('nan')), 'Train Time': training_time, 'CV MAE': cv_mae})

    return pd.DataFrame(rows)


# Пять графиков сравнения моделей
def plot_model_comparison(metrics, variant='базовая'):
    variant_metrics = metrics[metrics['Variant'] == variant].copy()
    if variant_metrics.empty:
        raise ValueError(f'Нет результатов для моделей: {variant}')

    results_sorted = variant_metrics.sort_values('MAE')
    figure_width = 11
    figure_height = 9
    fig = plt.figure(figsize=(figure_width, figure_height))

    mae = plt.subplot(3, 2, 1)
    mae.bar(results_sorted['Model'], results_sorted['MAE'])
    mae.set_xlabel('Модель')
    mae.set_ylabel('MAE')
    mae.set_title('Сравнение моделей по MAE' + (' (tuned)' if variant == 'улучшенная' else ''))
    mae.tick_params(axis='x', rotation=45)

    rmse = plt.subplot(3, 2, 2)
    rmse.bar(results_sorted['Model'], results_sorted['RMSE'])
    rmse.set_xlabel('Модель')
    rmse.set_ylabel('RMSE')
    rmse.set_title('Сравнение моделей по RMSE' + (' (tuned)' if variant == 'улучшенная' else ''))
    rmse.tick_params(axis='x', rotation=45)

    r2 = plt.subplot(3, 2, 3)
    r2.bar(results_sorted['Model'], results_sorted['R2'])
    r2.set_xlabel('Модель')
    r2.set_ylabel('R²')
    r2.set_title('Сравнение моделей по R²' + (' (tuned)' if variant == 'улучшенная' else ''))
    r2.tick_params(axis='x', rotation=45)
    r2.axhline(y=0, **({'linestyle': '--'} if variant == 'улучшенная' else {}))

    fit_time = plt.subplot(3, 2, 4)
    fit_time.barh(results_sorted['Model'], results_sorted['Train Time'])
    fit_time.set_xlabel('Время обучения (сек)')
    fit_time.set_title('Время обучения моделей')
    fit_time.tick_params(axis='y', labelsize=9)

    test_to_cv_mae = plt.subplot2grid((3, 2), (2, 0), colspan=2)
    model_count = len(results_sorted)
    x = np.arange(model_count)
    width = 0.35
    test_to_cv_mae.bar(x - width / 2, results_sorted['MAE'], width, label='Test MAE', capsize=3, color='blue')
    test_to_cv_mae.bar(x + width / 2, results_sorted['CV MAE'], width, label='CV MAE', capsize=3, color='red')
    test_to_cv_mae.set_xlabel('Модель')
    test_to_cv_mae.set_ylabel('MAE')
    test_to_cv_mae.set_title('Сравнение тестовой и кросс-валидационной MAE' + (' (tuned)' if variant == 'улучшенная' else ''))
    test_to_cv_mae.set_xticks(x)
    test_to_cv_mae.set_xticklabels(results_sorted['Model'], rotation=45, ha='right')
    test_to_cv_mae.legend()

    for ax in fig.axes:
        ax.title.set_fontsize(9)
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
        ax.tick_params(axis='both', labelsize=7)
    fig.tight_layout(pad=2.2, w_pad=2.8, h_pad=3.0)
    return fig


# Функция загрузки прогнозов модели из её .csv
def load_model_predictions(selected_model, results_dir="results"):
    model_name_without_extension = os.path.splitext(selected_model)[0]
    model_name = model_name_without_extension.replace(' ', '_')

    models_dir = os.path.join(results_dir, 'models')
    model_dir = os.path.join(models_dir, model_name)
    predictions_path = os.path.join(model_dir, 'predictions.csv')

    predictions_file_exists = os.path.exists(predictions_path)

    if not predictions_file_exists:
        raise FileNotFoundError(f"Файл прогнозов для модели '{selected_model}' не найден: {predictions_path}")

    predictions = pd.read_csv(predictions_path)

    required_columns = {"Actual price", "Prediction"}
    prediction_columns = set(predictions.columns)
    has_required_columns = required_columns.issubset(prediction_columns)

    if not has_required_columns:
        raise ValueError('В CSV модели должны быть столбцы Actual price и Prediction')

    return predictions


# График реальных и предсказанных значений
def plot_actual_pred(predictions, selected_model=""):
    has_actual_price = "Actual price" in predictions.columns
    has_prediction = "Prediction" in predictions.columns

    if not has_actual_price or not has_prediction:
        raise ValueError('В CSV модели должны быть столбцы Actual price и Prediction')

    sample = predictions[['Actual price', 'Prediction']].dropna()

    sample_size = len(sample)
    maximum_sample_size = 3000

    if sample_size > maximum_sample_size:
        sample = sample.sample(3000, random_state=42)

    actual_values = sample['Actual price']
    prediction_values = sample['Prediction']

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(actual_values, prediction_values, alpha=0.35, s=16)

    actual_minimum = actual_values.min()
    prediction_minimum = prediction_values.min()
    minimum = min(actual_minimum, prediction_minimum)

    actual_maximum = actual_values.max()
    prediction_maximum = prediction_values.max()
    maximum = max(actual_maximum, prediction_maximum)

    ax.plot([minimum, maximum], [minimum, maximum], linestyle='--', label='Идеальный прогноз')

    ax.set_title(f'Реальные и предсказанные цены: {selected_model}')
    ax.set_xlabel('Реальная цена')
    ax.set_ylabel('Предсказанная цена')
    ax.legend()
    ax.grid(True, alpha=0.25)
    compact_layout(fig)
    return fig


# График остатков
def plot_residuals(predictions, selected_model=""):
    has_actual_price = "Actual price" in predictions.columns
    has_prediction = "Prediction" in predictions.columns

    if not has_actual_price or not has_prediction:
        raise ValueError('В CSV модели должны быть столбцы Actual price и Prediction')

    sample = predictions[['Actual price', 'Prediction']].dropna()

    sample_size = len(sample)
    maximum_sample_size = 3000

    if sample_size > maximum_sample_size:
        sample = sample.sample(3000, random_state=42)

    actual_values = sample["Actual price"]
    prediction_values = sample["Prediction"]
    residuals = actual_values - prediction_values

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.scatter(prediction_values, residuals, alpha=0.35, s=16)
    ax.axhline(0, linestyle='--')
    ax.set_title(f'Анализ остатков: {selected_model}')
    ax.set_xlabel('Предсказанная цена')
    ax.set_ylabel('Ошибка: реальная цена − прогноз')
    ax.grid(True, alpha=0.25)
    compact_layout(fig)
    return fig


# График распределения ошибок
def plot_error_distribution(predictions, selected_model=""):
    has_actual_price = "Actual price" in predictions.columns
    has_prediction = "Prediction" in predictions.columns

    if not has_actual_price or not has_prediction:
        raise ValueError('В CSV модели должны быть столбцы Actual price и Prediction')

    actual_values = predictions['Actual price']
    prediction_values = predictions['Prediction']
    errors = (actual_values - prediction_values).dropna()

    error_count = len(errors)
    maximum_error_sample = 5000

    if error_count > maximum_error_sample:
        errors = errors.sample(5000, random_state=42)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.hist(errors, bins=40, alpha=0.7)
    ax.axvline(0, linestyle='--')
    ax.set_title(f'Распределение ошибок: {selected_model}')
    ax.set_xlabel('Ошибка: реальная цена − прогноз')
    ax.set_ylabel('Количество')
    ax.grid(True, alpha=0.25)
    compact_layout(fig)
    return fig