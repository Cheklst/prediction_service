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

        data_tab_title = "Данные"
        self.notebook.add(self.data_tab, text=data_tab_title)

        self.create_data_tab()

        self.model_registry = []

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

# Функция запуска главного окна
def run_app():
    root = tk.Tk()
    RealEstateApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_app()
