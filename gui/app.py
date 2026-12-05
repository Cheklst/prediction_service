# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import os
import shutil
import threading
import tkinter as tk
import numpy as np
import pandas as pd
from tkinter import filedialog, messagebox, simpledialog, ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from src.data_loader import load_data, load_data_from_kaggle, save_data
from src.prediction import  get_valid_model_registry, predict_prices
from src.evaluation import evaluate_saved_models
from src.training import MODEL_FILES, train_models
from src.visualization import plot_actual_pred, plot_area_price, plot_correlation, plot_error_distribution, plot_model_comparison, plot_model_diagnostics, plot_numeric_boxplots, plot_numeric_histograms, plot_price_distribution, plot_residuals, plot_rooms_price, load_model_metrics, load_model_predictions


MODEL_LABELS = {
    "RF": "Random Forest (базовая)",
    "GB": "Gradient Boosting (базовая)",
    "XGBoost": "XGBoost (базовая)",
    "RF_improved": "Random Forest (улучшенная)",
    "GB_improved": "Gradient Boosting (улучшенная)",
    "XGBoost_improved": "XGBoost (улучшенная)",
}

COLUMN_LABELS = {
    "Minutes to metro": "Время до метро, мин.",
    "Number of rooms": "Количество комнат",
    "Area": "Общая площадь, м²",
    "Living area": "Жилая площадь, м²",
    "Kitchen area": "Площадь кухни, м²",
    "Floor": "Этаж",
    "Number of floors": "Количество этажей",
    "Metro station": "Станция метро",
    "Region": "Регион",
    "Renovation": "Ремонт",
    "Apartment type": "Тип квартиры",
    "Price": "Цена, руб.",
}

# Главное окно приложения
class RealEstateApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Интеллектуальная система прогнозирования цен на недвижимость")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)

        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        base_dir = self.base_dir
        self.model_dir = os.path.join(base_dir, "models")
        self.results_dir = os.path.join(base_dir, "results")
        self.data_dir = os.path.join(base_dir, "data")

        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)

        self.data = None
        self.models_loaded = set()
        self.last_prediction = None
        self.plot_canvas = None

        notebook_padding_x = 10
        notebook_padding_y = 10
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=notebook_padding_x, pady=notebook_padding_y)

        self.data_tab = ttk.Frame(self.notebook)
        self.training_tab = ttk.Frame(self.notebook)
        self.prediction_tab = ttk.Frame(self.notebook)
        self.visualization_tab = ttk.Frame(self.notebook)

        data_tab_title = "Данные"
        training_tab_title = "Обучение моделей"
        prediction_tab_title = "Прогноз"
        visualization_tab_title = "Графики"
        self.notebook.add(self.data_tab, text=data_tab_title)
        self.notebook.add(self.training_tab, text=training_tab_title)
        self.notebook.add(self.prediction_tab, text=prediction_tab_title)
        self.notebook.add(self.visualization_tab, text=visualization_tab_title)

        self.create_data_tab()
        self.create_training_tab()
        self.create_prediction_tab()
        self.create_visualization_tab()

        self.model_registry = []
        self.refresh_models(show_message=False)

    # Функция создания вкладки загрузки и сохранения данных
    def create_data_tab(self):
        frame = ttk.Frame(self.data_tab, padding=15)
        frame.pack(fill="both", expand=True)

        title_font = ("Arial", 15, "bold")
        ttk.Label(frame, text="Загрузка обучающих данных", font=title_font).pack(anchor="w", pady=5)

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=10)
        ttk.Button(buttons, text="Загрузить CSV/Excel", command=self.load_dataset).pack(side="left", padx=5)
        ttk.Button(buttons, text="Загрузить с Kaggle", command=self.load_dataset_from_kaggle).pack(side="left", padx=5)
        ttk.Button(buttons, text="Сохранить данные", command=self.save_dataset).pack(side="left", padx=5)

        self.data_label = ttk.Label(frame, text="Данные отсутствуют")
        self.data_label.pack(anchor="w", pady=5)

        preview_font = ("Arial", 11, "bold")
        ttk.Label(frame, text="Предпросмотр данных", font=preview_font).pack(anchor="w", pady=5)
        table_frame = ttk.Frame(frame)
        table_frame.pack(fill="both", expand=True)

        self.data_table = ttk.Treeview(table_frame, show="headings")
        scrollbar_y = ttk.Scrollbar(table_frame, orient="vertical", command=self.data_table.yview)
        scrollbar_x = ttk.Scrollbar(table_frame, orient="horizontal", command=self.data_table.xview)
        self.data_table.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)

        table_frame.grid_rowconfigure(0, weight=1)
        table_frame.grid_columnconfigure(0, weight=1)
        self.data_table.grid(row=0, column=0, sticky="nsew")
        scrollbar_y.grid(row=0, column=1, sticky="ns")
        scrollbar_x.grid(row=1, column=0, sticky="ew")
        self.status_label = ttk.Label(frame, text="Ожидание действий пользователя")
        self.status_label.pack(anchor="w", pady=5)


    # Функция создания вкладки выбора и обучения моделей
    def create_training_tab(self):
        frame = ttk.Frame(self.training_tab, padding=15)
        frame.pack(fill="both", expand=True)
        title_font = ("Arial", 15, "bold")
        ttk.Label(frame, text="Обучение моделей", font=title_font).pack(anchor="w", pady=5)
        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=10)
        ttk.Label(controls, text="Модель:").pack(side="left", padx=5)

        self.training_model_var = tk.StringVar(value="Все модели")
        model_options = ["Все модели", *MODEL_LABELS.values()]
        self.training_model_combo = ttk.Combobox(controls, textvariable=self.training_model_var, state="readonly", width=38, values=model_options)
        self.training_model_combo.pack(side="left", padx=5)

        self.train_button = ttk.Button(controls, text="Начать обучение", command=self.start_training)
        self.train_button.pack(side="left", padx=5)

        self.training_status = ttk.Label(frame, text="Ожидание обучения")
        self.training_status.pack(anchor="w", pady=5)

        results_font = ("Arial", 11, "bold")
        ttk.Label(frame, text="Результаты обучения", font=results_font).pack(anchor="w", pady=5)

        table_frame = ttk.Frame(frame)
        table_frame.pack(fill="both", expand=True)

        columns = ("Model", "MAE", "RMSE", "R2", "CV MAE", "Time")
        self.metrics_table = ttk.Treeview(table_frame, columns=columns, show="headings")

        headings = {"Model": "Модель", "MAE": "MAE", "RMSE": "RMSE", "R2": "R²", "CV MAE": "CV MAE", "Time": "Время, сек."}

        widths = {"Model": 230, "MAE": 140, "RMSE": 140, "R2": 100, "CV MAE": 140, "Time": 120}

        for column in columns:
            self.metrics_table.heading(column, text=headings[column])
            self.metrics_table.column(column, width=widths[column])

        self.metrics_table.pack(fill="both", expand=True)

    # Функция создания вкладки предсказания
    def create_prediction_tab(self):
        frame = ttk.Frame(self.prediction_tab, padding=15)
        frame.pack(fill="both", expand=True)

        title_font = ("Arial", 15, "bold")
        ttk.Label(frame, text="Прогнозирование стоимости", font=title_font).pack(anchor="w", pady=5)

        model_frame = ttk.Frame(frame)
        model_frame.pack(anchor="w", pady=5)
        ttk.Label(model_frame, text="Модель:").pack(side="left", padx=5)

        self.prediction_model_var = tk.StringVar()
        prediction_model_values = []
        self.prediction_model_combo = ttk.Combobox(model_frame, textvariable=self.prediction_model_var, state="readonly", width=62, values=prediction_model_values)
        self.prediction_model_combo.pack(side="left", padx=5)

        ttk.Button(model_frame, text="Обновить список", command=self.refresh_models).pack(side="left", padx=5)
        ttk.Button(model_frame, text="Добавить .joblib", command=self.import_model).pack(side="left", padx=5)

        registry_label = ttk.Label(frame, text="Реестр сохранённых моделей", font=("Arial", 11, "bold"))
        registry_label.pack(anchor="w", pady=(10, 5))

        registry_frame = ttk.Frame(frame)
        registry_frame.pack(fill="x", pady=5)

        registry_columns = ("File", "Type", "Variant", "MAE", "RMSE", "R2")
        registry_height = 5
        self.model_registry_table = ttk.Treeview(registry_frame, columns=registry_columns, show="headings", height=registry_height)

        registry_headings = {"File": "Файл", "Type": "Тип модели", "Variant": "Вариант", "MAE": "MAE", "RMSE": "RMSE", "R2": "R²"}
        registry_widths = {"File": 250, "Type": 150, "Variant": 110, "MAE": 120, "RMSE": 120, "R2": 90}

        for column in registry_columns:
            self.model_registry_table.heading(column, text=registry_headings[column])
            self.model_registry_table.column(column, width=registry_widths[column])

        registry_scroll = ttk.Scrollbar(registry_frame, orient="vertical", command=self.model_registry_table.yview)
        self.model_registry_table.configure(yscrollcommand=registry_scroll.set)
        self.model_registry_table.pack(side="left", fill="x", expand=True)
        registry_scroll.pack(side="right", fill="y")

        fields = [("Minutes to metro", "Время до метро, мин."), ("Number of rooms", "Количество комнат"),
            ("Area", "Общая площадь"), ("Living area", "Жилая площадь"), ("Kitchen area", "Площадь кухни"),
            ("Floor", "Этаж"), ("Number of floors", "Количество этажей"), ("Metro station", "Станция метро"),
            ("Region", "Регион"), ("Renovation", "Ремонт"), ("Apartment type", "Тип квартиры")]

        self.fields = {}

        fields_frame = ttk.Frame(frame)
        fields_frame.pack(fill="x", pady=10)

        for index, (column, label) in enumerate(fields):
            row = index // 2
            column_position = index % 2

            field_frame = ttk.Frame(fields_frame)
            field_frame.grid(row=row, column=column_position, padx=10, pady=5, sticky="w")

            ttk.Label(field_frame, text=label).pack(anchor="w")

            if column == "Apartment type":
                values = ["Новостройка", "Вторичное жильё"]
                entry = ttk.Combobox(field_frame, width=33, state="readonly", values=values)

            elif column == "Region":
                values = ["Москва", "Московская область"]
                entry = ttk.Combobox(field_frame, width=33, state="readonly", values=values)

            elif column == "Renovation":
                values = ["Косметический", "Дизайнерский", "Евроремонт", "Без ремонта"]
                entry = ttk.Combobox(field_frame, width=33, state="readonly", values=values)

            else:
                entry = ttk.Entry(field_frame, width=35)

            entry.pack(anchor="w")
            self.fields[column] = entry

        buttons = ttk.Frame(frame)
        buttons.pack(anchor="w", pady=10)
        ttk.Button(buttons, text="Получить прогноз", command=self.make_prediction).pack(side="left", padx=5)
        ttk.Button(buttons, text="Сохранить результат", command=self.save_prediction).pack(side="left", padx=5)

        self.prediction_result = ttk.Label(frame, text="Поле результата предсказания", font=("Arial", 12, "bold"))
        self.prediction_result.pack(anchor="w", pady=10)
        self.prediction_table = ttk.Treeview(frame, columns=("Model", "Price"), show="headings", height=8)
        self.prediction_table.heading("Model", text="Модель")
        self.prediction_table.heading("Price", text="Прогнозируемая цена")
        self.prediction_table.column("Model", width=500)
        self.prediction_table.column("Price", width=300)
        self.prediction_table.pack(anchor="w", pady=10)

    # Функция создания вкладки с графиками
    def create_visualization_tab(self):
        frame = ttk.Frame(self.visualization_tab, padding=15)
        frame.pack(fill="both", expand=True)

        title_font = ("Arial", 15, "bold")
        ttk.Label(frame, text="Визуальный анализ", font=title_font).pack(anchor="w", pady=5)

        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=10)

        self.plot_type_var = tk.StringVar(value="Распределение цен")

        plot_names = [
            "Гистограммы числовых признаков",
            "Boxplot числовых признаков",
            "Корреляционная матрица",
            "Распределение остатков и сравнение цен",
            "Сравнение базовых моделей",
            "Сравнение улучшенных моделей",
            "Распределение цен",
            "Цена и площадь",
            "Цена и количество комнат",
            "Реальные и предсказанные цены",
            "Остатки прогнозирования",
            "Распределение ошибок",
        ]

        ttk.Label(controls, text="График:").pack(side="left", padx=5)

        self.plot_type_combo = ttk.Combobox(controls, textvariable=self.plot_type_var, state="readonly", width=34, values=plot_names)
        self.plot_type_combo.pack(side="left", padx=5)
        ttk.Label(controls, text="Модель:").pack(side="left", padx=(15, 5))
        self.plot_model_var = tk.StringVar()
        plot_model_values = []
        self.plot_model_combo = ttk.Combobox(controls, textvariable=self.plot_model_var, state="readonly", width=58, values=plot_model_values)
        self.plot_model_combo.pack(side="left", padx=5)

        ttk.Button(controls, text="Обновить результаты", command=self.refresh_visualization_models).pack(side="left", padx=5)
        ttk.Button(controls, text="Построить график", command=self.build_plot).pack(side="left", padx=5)

        self.plot_frame = ttk.Frame(frame)
        plot_frame_fill = "both"
        plot_frame_expand = True
        self.plot_frame.pack(fill=plot_frame_fill, expand=plot_frame_expand)

    #Функция загрузки датасета из локального файла
    def load_dataset(self):
        file_path = filedialog.askopenfilename(title="Выберите файл с данными", filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx")])

        if not file_path:
            return

        try:
            loaded_data = load_data(file_path)
            self.data = loaded_data
            self.show_data(self.data)

            self.data_label.config(text=f"Загружено строк: {len(self.data)}")
            self.status_label.config(text="Данные успешно загружены")

        except Exception as error:
            messagebox.showerror("Ошибка загрузки", str(error))

    def load_dataset_from_kaggle(self):
        dataset_name = "egorkainov/moscow-housing-price-dataset"
        dataset_url = "https://www.kaggle.com/datasets/egorkainov/moscow-housing-price-dataset"

        dialog = tk.Toplevel(self.root)
        dialog.title("Загрузка данных с Kaggle")
        dialog.geometry("580x700")
        dialog.resizable(False, False)
        dialog.transient(self.root)
        dialog.grab_set()

        result = {"confirmed": False}

        ttk.Label(dialog, text="Загрузка датасета с Kaggle", font=("Arial", 15, "bold")).pack(pady=(20, 10))
        ttk.Label(dialog, text="Загружаемый датасет:", font=("Arial", 10, "bold")).pack(anchor="w", padx=30, pady=(15, 5))
        dataset_frame = ttk.Frame(dialog, padding=10)
        dataset_frame.pack(fill="x", padx=30)
        ttk.Label(dataset_frame, text=dataset_name, font=("Arial", 10)).pack(anchor="w")

        ttk.Label(dialog, text="Страница датасета на сайте:", font=("Arial", 10, "bold")).pack(anchor="w", padx=30, pady=(10, 3))
        ttk.Label(dialog, text=dataset_url, foreground="blue", wraplength=520).pack(anchor="w", padx=30)

        info_frame = ttk.LabelFrame(dialog, text="Описание набора данных", padding=12)
        info_frame.pack(fill="x", padx=30, pady=15)
        ttk.Label(info_frame, text="Датасет содержит сведения о квартирах Москвы и Московской области.", wraplength=490).pack(anchor="w", pady=4)

        features = """Основные характеристики:
        • Цена недвижимости
        • Тип квартиры и регион
        • Станция и время до метро
        • Количество комнат
        • Общая, жилая площадь и площадь кухни
        • Этаж и количество этажей в доме
        • Тип ремонта"""
        
        ttk.Label(info_frame, text=features, justify="left", wraplength=490).pack(anchor="w", pady=5)
        loading_frame = ttk.LabelFrame(dialog, text="Информация о загрузке", padding=12)
        loading_frame.pack(fill="x", padx=30, pady=5)
        ttk.Label(loading_frame, text="Источник: Kaggle").pack(anchor="w", pady=2)
        ttk.Label(loading_frame, text="Библиотека загрузки: KaggleHub").pack(anchor="w", pady=2)
        ttk.Label(loading_frame, text="Формат данных: CSV").pack(anchor="w", pady=2)

        button_frame = ttk.Frame(dialog)
        button_frame.pack(side="bottom", fill="x", padx=30, pady=15)

        def confirm_loading():
            result["confirmed"] = True
            dialog.destroy()

        def cancel_loading():
            dialog.destroy()

        ttk.Button(button_frame, text="Отмена", command=cancel_loading).pack(side="right", padx=5)
        ttk.Button(button_frame, text="Загрузить", command=confirm_loading).pack(side="right")

        dialog.bind("<Return>", lambda event: confirm_loading())
        dialog.bind("<Escape>", lambda event: cancel_loading())
        self.root.wait_window(dialog)

        if not result["confirmed"]:
            return

        try:
            self.status_label.config(text="Загрузка датасета с Kaggle...")
            self.root.update_idletasks()

            self.data = load_data_from_kaggle(dataset_name)
            self.show_data(self.data)

            self.data_label.config(text=f"Загружено строк: {len(self.data)} (Kaggle)")
            self.status_label.config(text="Данные с Kaggle успешно загружены")

        except Exception as error:
            messagebox.showerror("Ошибка загрузки с Kaggle", str(error))
            self.status_label.config(text="Ошибка загрузки данных")

    #Функция сохранения загруженного датасета в локальный файл
    def save_dataset(self):
        if self.data is None:
            messagebox.showwarning("Предупреждение", "Сначала загрузите данные.")
            return

        file_path = filedialog.asksaveasfilename(title="Сохранить обучающие данные", defaultextension=".csv", filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx")])

        if not file_path:
            return

        try:
            save_data(self.data, file_path)
            messagebox.showinfo("Сохранение", "Данные успешно сохранены.")
        except Exception as error:
            messagebox.showerror("Ошибка сохранения", str(error))

    #Функция показа 100 строк загруженного датасета
    def show_data(self, data):
        self.data_table.delete(*self.data_table.get_children())

        columns = list(data.columns)
        column_count = len(columns)
        self.data_table["columns"] = columns

        column_width = 130
        for column in columns:
            column_label = COLUMN_LABELS.get(column, column)
            self.data_table.heading(column, text=column_label)
            self.data_table.column(column, width=column_width)

        preview_data = data.head(100)
        for _, row in preview_data.iterrows():
            values = []

            for value in row:
                if pd.isna(value):
                    values.append("")
                else:
                    values.append(str(value))

            self.data_table.insert("", "end", values=values)

    #Функция возврата имен выбранных моделей
    def selected_training_models(self):
        selected = self.training_model_var.get()
        all_models_label = "Все модели"

        if selected == all_models_label:
            return list(MODEL_FILES.keys())

        for name, label in MODEL_LABELS.items():
            model_label = label
            if model_label == selected:
                return [name]

        return []

    #Функция запуска обучения в отдельном потоке
    def start_training(self):
        if self.data is None:
            messagebox.showwarning("Предупреждение", "Сначала загрузите данные.")
            return

        selected_models = self.selected_training_models()

        if not selected_models:
            messagebox.showwarning("Предупреждение", "Выберите модель для обучения.")
            return

        self.train_button.config(state="disabled")
        self.training_status.config(text="Выполнение обучения моделей.")

        training_thread = threading.Thread(target=self.training_process, args=(selected_models,), daemon=True)
        training_thread.start()

    #Функция входа в обучение моделей
    def training_process(self, selected_models):
        try:
            metrics, _ = train_models(self.data, selected_models=selected_models, model_dir=self.model_dir, results_dir=self.results_dir, data_dir=self.data_dir)

            self.root.after(0, lambda: self.training_finished(metrics))

        except Exception as error:
            self.root.after(0, lambda error=error: self.training_error(error))

    #Функция завершения обучения моделей
    def training_finished(self, metrics):
        self.train_button.config(state="normal")
        self.training_status.config(text="Обучение успешно завершено.")

        self.update_metrics_table(metrics)
        self.refresh_models()

        messagebox.showinfo("Обучение завершено", "Выбранные модели обучены и сохранены.")

    #Функция вывода окна ошибки, если обучение завершилось некорректно
    def training_error(self, error):
        self.train_button.config(state="normal")
        self.training_status.config(text="Во время обучения произошла ошибка.")

        messagebox.showerror("Ошибка обучения", str(error))

    #Функция заполнение таблицы метрик
    def update_metrics_table(self, metrics):
        self.metrics_table.delete(*self.metrics_table.get_children())

        for _, row in metrics.iterrows():
            model_name = row["Model"]
            mae = f"{row["MAE"]:,.2f}"
            rmse = f"{row["RMSE"]:,.2f}"
            r2 = f"{row["R2"]:.4f}"
            cv_mae = f"{row["CV MAE"]:,.2f}"
            training_time = f"{row["Training time"]:.2f}"
            values = (model_name, mae, rmse, r2, cv_mae, training_time)
            self.metrics_table.insert("", "end", values=values)

    #Функция импорта модели в приложение
    def import_model(self):
        file_path = filedialog.askopenfilename(title="Выберите файл модели", filetypes=[("Joblib files", "*.joblib")])

        if not file_path:
            return

        file_name = os.path.basename(file_path)
        model_directory = self.model_dir
        destination = os.path.join(model_directory, file_name)

        try:
            if os.path.abspath(file_path) == os.path.abspath(destination):
                messagebox.showinfo("Модель", "Эта модель уже находится в каталоге models.")
                return

            shutil.copy2(file_path, destination)

            # Копирование preprocessing.joblib если он есть в директории модели
            source_directory = os.path.dirname(file_path)
            preprocessing_file_name = "preprocessing.joblib"
            source_preprocessing = os.path.join(source_directory, preprocessing_file_name)
            destination_preprocessing = os.path.join(self.model_dir, preprocessing_file_name)

            if os.path.exists(source_preprocessing) and not os.path.exists(destination_preprocessing):
                shutil.copy2(source_preprocessing, destination_preprocessing)

            self.refresh_models(show_message=True)
            messagebox.showinfo("Модель", f"Модель добавлена: {file_name}\nТип определён автоматически по объекту модели.")

        except Exception as error:
            messagebox.showerror("Ошибка добавления модели", str(error))

    # Функция сбора метрик из .csv
    def read_metrics_for_model(self, file_name):
        model_name = os.path.splitext(file_name)[0].replace(" ", "_")
        path = os.path.join(self.results_dir, "models", model_name, "metrics.csv")

        if not os.path.exists(path):
            return None

        try:
            metrics_file = path
            metrics = pd.read_csv(metrics_file)
            if metrics.empty:
                return None
            first_row = metrics.iloc[0]
            return first_row.to_dict()
        except Exception:
            return None

    # Функция проверки директории models на наличие моделей
    def refresh_models(self, show_message=False):
        model_directory = self.model_dir
        registry = get_valid_model_registry(model_directory)
        self.model_registry = registry

        self.models_loaded = set()
        for item in registry:
            self.models_loaded.add(item["file_name"])

        labels = []
        for item in registry:
            display_name = item["display_name"]
            labels.append(display_name)

        self.prediction_model_combo["values"] = labels

        if labels:
            if self.prediction_model_var.get() not in labels:
                self.prediction_model_var.set(labels[0])
        else:
            self.prediction_model_var.set("")

        self.model_registry_table.delete(*self.model_registry_table.get_children())

        for item in registry:
            model_file_name = item["file_name"]
            metrics = self.read_metrics_for_model(model_file_name)

            if metrics is None:
                mae = "отсутствует"
                rmse = "отсутствует"
                r2 = "отсутствует"
            else:
                mae = f"{metrics["MAE"]:,.2f}"
                rmse = f"{metrics["RMSE"]:,.2f}"
                r2 = f"{metrics["R2"]:.4f}"

            model_file = item["file_name"]
            model_type = item["model_type"]
            model_variant = item["variant"]
            values = (model_file, model_type, model_variant, mae, rmse, r2)
            self.model_registry_table.insert("", "end", values=values)

        self.refresh_visualization_models()

        if show_message:
            if registry:
                messagebox.showinfo("Модели", f"Найдено моделей: {len(registry)}")
            else:
                messagebox.showwarning("Модели", "В каталоге models нет поддерживаемых моделей.")

    # Функия обновления списка моделей для графиков
    def refresh_visualization_models(self):
        values = []
        for item in getattr(self, "model_registry", []):
            values.append(item["file_name"])

        self.plot_model_combo["values"] = values

        if values:
            if self.plot_model_var.get() not in values:
                self.plot_model_var.set(values[0])
        else:
            self.plot_model_var.set("")

    # Функция возвращения имени выбранной модели 
    def selected_prediction_model(self):
        selected = self.prediction_model_var.get()

        for item in getattr(self, "model_registry", []):
            if item["display_name"] == selected:
                return item["file_name"]

        return None

    # Функция предсказания
    def make_prediction(self):
        model_file = self.selected_prediction_model()

        if model_file is None:
            messagebox.showwarning("Предупреждение", "Выберите загруженную модель.")
            return

        apartment = {}
        numeric_fields = ["Minutes to metro", "Number of rooms", "Area", "Living area", "Kitchen area", "Floor", "Number of floors"]
        try:
            for column, entry in self.fields.items():

                value = entry.get().strip()

                if not value:
                    raise ValueError(f"Не заполнено поле: {column}")

                if column in numeric_fields:
                    apartment[column] = float(value)
                else:
                    translations = {
                        "Apartment type": {"Новостройка": "New building", "Вторичное жильё": "Secondary"},
                        "Region": {"Москва": "Moscow", "Московская область": "Moscow region"},
                        "Renovation": { "Косметический": "Cosmetic", "Дизайнерский": "Designer", "Евроремонт": "Europian-style renovation", "Без ремонта": "Without renovation"}
                    }

                    apartment[column] = translations.get(column, {}).get(value, value)


            prediction_data = [apartment]
            data = pd.DataFrame(prediction_data)
            selected_models = [model_file]
            model_directory = self.model_dir
            result = predict_prices(data, model_dir=model_directory, selected_models=selected_models)
            self.last_prediction = result
            self.prediction_table.delete(*self.prediction_table.get_children())

            model_result = result[model_file]
            price = model_result.iloc[0]
            model_label = model_file

            for item in self.model_registry:
                if item["file_name"] == model_file:
                    model_label = item["display_name"]
                    break

            prediction_text = f"{price:,.2f} руб."
            prediction_values = (model_label, prediction_text)
            self.prediction_table.insert("", "end", values=prediction_values)

            result_text = f"Предсказание стоимости: {price:,.2f} руб."
            self.prediction_result.config(text=result_text)

        except Exception as error:
            messagebox.showerror("Ошибка предсказания", str(error))

    # Функция сохранения предсказания в локальный файл
    def save_prediction(self):
        if self.last_prediction is None:
            messagebox.showwarning("Предупреждение", "Сначала выполните прогнозирование.")
            return

        save_title = "Сохранить результат предсказания"
        save_extension = ".csv"
        save_types = [("CSV files", "*.csv"), ("Excel files", "*.xlsx")]
        file_path = filedialog.asksaveasfilename(title=save_title, defaultextension=save_extension, filetypes=save_types)

        if not file_path:
            return

        try:
            save_data(self.last_prediction, file_path)
            messagebox.showinfo("Сохранение", "Результат предсказания сохранён.")
        except Exception as error:
            messagebox.showerror("Ошибка сохранения", str(error))

    # Функция поиска файлов с метриками и прогнозами
    def ensure_evaluation_results(self):
        registry = getattr(self, "model_registry", [])
        if not registry:
            self.refresh_models(show_message=False)
            registry = getattr(self, "model_registry", [])

        missing_results = []
        for item in registry:
            model_file_name = item["file_name"]
            model_name = os.path.splitext(model_file_name)[0].replace(" ", "_")
            models_results_dir = os.path.join(self.results_dir, "models")
            model_result_dir = os.path.join(models_results_dir, model_name)
            metrics_path = os.path.join(model_result_dir, "metrics.csv")
            predictions_path = os.path.join(model_result_dir, "predictions.csv")
            metrics_exists = os.path.exists(metrics_path)
            predictions_exists = os.path.exists(predictions_path)
            if not (metrics_exists and predictions_exists):
                missing_results.append(item["file_name"])

        if missing_results:
            evaluate_saved_models(model_dir=self.model_dir, data_dir=self.data_dir, results_dir=self.results_dir)

        self.refresh_models(show_message=False)

    # Функция вывода выбранного графика
    def build_plot(self):
        plot_name = self.plot_type_var.get()
        selected_model = self.plot_model_var.get()

        try:
            if plot_name in ("Гистограммы числовых признаков", "Boxplot числовых признаков", "Корреляционная матрица",
                             "Распределение цен", "Цена и площадь", "Цена и количество комнат"):
                if self.data is None:
                    raise ValueError("Сначала загрузите данные.")

                if plot_name == "Гистограммы числовых признаков":
                    figure = plot_numeric_histograms(self.data)
                elif plot_name == "Boxplot числовых признаков":
                    figure = plot_numeric_boxplots(self.data)
                elif plot_name == "Корреляционная матрица":
                    figure = plot_correlation(self.data)
                elif plot_name == "Распределение цен":
                    figure = plot_price_distribution(self.data)
                elif plot_name == "Цена и площадь":
                    figure = plot_area_price(self.data)
                elif plot_name == "Цена и количество комнат":
                    figure = plot_rooms_price(self.data)

            elif plot_name == "Распределение остатков и сравнение цен":
                if not selected_model:
                    raise ValueError("Выберите модель для построения графика.")

                self.ensure_evaluation_results()
                predictions = load_model_predictions(selected_model, self.results_dir)
                figure = plot_model_diagnostics(predictions, selected_model=selected_model)

            elif plot_name in ("Сравнение базовых моделей", "Сравнение улучшенных моделей"):
                self.ensure_evaluation_results()
                metrics = load_model_metrics(self.model_registry, self.results_dir)
                variant = "базовая" if plot_name == "Сравнение базовых моделей" else "улучшенная"
                figure = plot_model_comparison(metrics, variant=variant)

            elif plot_name in ("Реальные и предсказанные цены", "Остатки прогнозирования", "Распределение ошибок"):
                if not selected_model:
                    raise ValueError("Выберите модель для построения графика.")

                self.ensure_evaluation_results()

                results_directory = self.results_dir
                predictions = load_model_predictions(selected_model, results_directory)

                if plot_name == "Реальные и предсказанные цены":
                    figure = plot_actual_pred(predictions, selected_model=selected_model)
                elif plot_name == "Остатки прогнозирования":
                    figure = plot_residuals(predictions, selected_model=selected_model)
                else:
                    figure = plot_error_distribution(predictions, selected_model=selected_model)

            else:
                return

            if self.plot_canvas is not None:
                self.plot_canvas.get_tk_widget().destroy()

            canvas_master = self.plot_frame
            self.plot_canvas = FigureCanvasTkAgg(figure, master=canvas_master)
            self.plot_canvas.draw()
            self.plot_canvas.get_tk_widget().pack(fill="both", expand=True)

        except Exception as error:
            messagebox.showerror("Ошибка визуализации", str(error))

# Функция запуска главного окна
def run_app():
    root = tk.Tk()
    RealEstateApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_app()
