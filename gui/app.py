# ФИО: Ларичкин Вадим Николаевич
# Тема: Разработка интеллектуальной системы прогнозирования цен на недвижимость

import os
import tkinter as tk
import numpy as np
import pandas as pd
from tkinter import filedialog, messagebox, simpledialog, ttk


# Главное окно приложения
class RealEstateApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Интеллектуальная система прогнозирования цен на недвижимость")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)


# Функция запуска главного окна
def run_app():
    root = tk.Tk()
    RealEstateApp(root)
    root.mainloop()


if __name__ == "__main__":
    run_app()
