# # БЛОК 1: Импорт библиотек и настройка шрифтов
# import matplotlib.pyplot as plt  # импорт библиотеки pyplot из matplotlib
# import matplotlib  # импорт модуля matplotlib для настройки backend
# matplotlib.use("Agg")  # установка backend Agg для сохранения графиков без открытия окна
# import numpy as np  # импорт библиотеки numpy для работы с числовыми массивами
# import pandas as pd  # импорт библиотеки pandas для работы с таблицами
# import seaborn as sns  # импорт библиотеки seaborn для статистической визуализации
# from collections import Counter  # импорт класса Counter для подсчёта объектов по группам
# from sklearn.datasets import make_blobs  # импорт функции make_blobs для генерации синтетических данных
# from sklearn.cluster import KMeans  # импорт алгоритма KMeans для кластеризации методом K-средних
# from yellowbrick.cluster import KElbowVisualizer  # импорт визуализатора KElbowVisualizer для метода локтя

# plt.rcParams["font.family"] = "sans-serif"  # задание семейства шрифтов sans-serif для графиков
# plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]  # указание шрифта DejaVu Sans для корректного отображения текста


# # # БЛОК 2: Пример построения простого графика
# # fig, ax = plt.subplots()  # создание объекта fig и объекта ax
# # ax.plot([1, 2, 3, 4], [1, 4, 2, 5])  # построение графика с произвольными значениями
# # plt.ylabel('some numbers')  # подпись оси y
# # plt.savefig('example.png')  # сохранение графика в файл example.png
# # plt.close()  # закрытие окна графика


# # БЛОК 3: Генерация датасета и создание DataFrame
# # Генерация датасета:
# # n_samples=200 — количество точек
# # n_features=2 — количество признаков
# # centers=4 — количество кластеров
# # cluster_std=0.5 — стандартное отклонение кластеров
# # random_state=0 — фиксируем генерацию для воспроизводимости
# dataset, classes = make_blobs(n_samples=200, n_features=2, centers=4, cluster_std=0.5, random_state=0)  # генерация синтетических данных для кластеризации

# # Создание DataFrame из сгенерированных данных:
# # dataset — данные
# # columns — названия столбцов
# df = pd.DataFrame(dataset, columns=['var1', 'var2'])  # создание таблицы DataFrame из массива dataset с названиями столбцов var1 и var2
# print(df.head(2))  # вывод первых двух строк таблицы для проверки


# # БЛОК 4: Метод локтя для подбора числа кластеров 
# model = KMeans()  # создание базовой модели KMeans без указания числа кластеров
# visualizer = KElbowVisualizer(model, k=(1, 12))  # создание визуализатора метода локтя для поиска k от 1 до 12
# visualizer.fit(df)  # обучение визуализатора на данных и построение зависимости качества от числа кластеров

# plt.savefig("elbow_method.png", dpi=150, bbox_inches="tight")  # сохранение графика метода локтя в файл elbow_method.png
# plt.close()  # закрытие фигуры для освобождения памяти


# # БЛОК 5: Кластеризация KMeans
# kmeans = KMeans(n_clusters=4, init='k-means++', random_state=0).fit(df)  # обучение модели KMeans с 4 кластерами и инициализацией k-means++
# print(kmeans.labels_)  # вывод меток кластеров для каждого объекта
# print(kmeans.cluster_centers_)  # вывод координат центров кластеров
# print(kmeans.inertia_)  # вывод суммы квадратов расстояний до ближайших центров
# print(kmeans.n_iter_)  # вывод количества итераций до сходимости


# # БЛОК 6: Подсчёт объектов в кластерах
# from collections import Counter  # импорт класса Counter (повторный импорт для наглядности)
# Counter(kmeans.labels_)  # подсчёт количества объектов в каждом кластере
# print(Counter(kmeans.labels_))  # вывод числа объектов по кластерам


# # БЛОК 7: Визуализация кластеров
# import seaborn as sns  # импорт библиотеки seaborn (повторный импорт для наглядности)

# # График кластеров
# sns.scatterplot(data=df, x='var1', y='var2', hue=kmeans.labels_)  # построение диаграммы рассеяния с раскраской по кластерам
# plt.savefig('kmeans.png', dpi=150, bbox_inches="tight")  # сохранение графика кластеров в файл kmeans.png
# plt.close()  # закрытие фигуры для освобождения памяти

# # График кластеров с центроидами
# sns.scatterplot(data=df, x="var1", y="var2", hue=kmeans.labels_)  # повторное построение диаграммы рассеяния по двум признакам
# plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], marker="X", c="r", s=80, label="centroids")  # отображение центров кластеров на графике маркером X красного цвета
# plt.legend()  # добавление легенды для центроидов
# plt.savefig('kmeans_with_centroids.png', dpi=150, bbox_inches="tight")  # сохранение графика кластеров с центроидами в файл
# plt.close()  # закрытие фигуры для освобождения памяти





# БЛОК 1: Импорт библиотек и настройка шрифтов
import numpy as np  # импорт библиотеки numpy для генерации случайных чисел
import pandas as pd  # импорт библиотеки pandas для работы с таблицами
import matplotlib.pyplot as plt  # импорт matplotlib для построения и сохранения графиков
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # импорт модуля Axes3D для построения графиков в трёхмерном пространстве
from collections import Counter  # импорт Counter для подсчёта размеров кластеров
from sklearn.cluster import KMeans  # импорт алгоритма кластеризации KMeans
from yellowbrick.cluster import KElbowVisualizer  # импорт визуализатора метода локтя

plt.rcParams["font.family"] = "sans-serif"  # задание шрифта без засечек
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]  # задание шрифта DejaVu Sans для корректного отображения кириллицы

# БЛОК 2: Генерация исходных данных по заданию
np.random.seed(67)  # фиксация начального значения генератора случайных чисел для воспроизводимости результата
n_samples = 200  # задание количества записей
param1 = np.random.uniform(0.1, 5.0, n_samples)  # генерация первого параметра в диапазоне [0.1; 5.0]
param2 = np.random.uniform(0.1, 3.0, n_samples)  # генерация второго параметра в диапазоне [0.1; 3.0]
percentages = ["10%", "20%", "80%", "90%"]  # задание возможных значений третьего параметра
param3 = np.random.choice(percentages, n_samples)  # случайный выбор значения третьего параметра для каждой записи

df = pd.DataFrame({
    "param1": param1,
    "param2": param2,
    "percentage": param3
})  # формирование таблицы DataFrame из трёх параметров

print("Первые 10 строк исходного набора данных:")  # вывод сообщения
print(df.head(10))  # вывод первых 10 строк исходного набора данных

# БЛОК 3: Преобразование данных
percentage_map = {"10%": 0, "20%": 1, "80%": 2, "90%": 3}  # явная кодировка процентных значений в правильном порядке
df["percentage_encoded"] = df["percentage"].map(percentage_map)  # преобразование процентов в числовые коды

print("\nКодировка категориального признака percentage:")  # вывод сообщения
for key, value in percentage_map.items():  # перебор кодировки процентов
    print(f"{key} -> {value}")  # вывод соответствия

X = df[["param1", "param2", "percentage_encoded"]]  # выделение признаков для кластеризации

# БЛОК 4: Проверка корректности данных по заданию
print("\nПроверка диапазонов данных:")  # вывод сообщения
print(f"param1: min = {df['param1'].min():.3f}, max = {df['param1'].max():.3f}")  # вывод диапазона первого параметра
print(f"param2: min = {df['param2'].min():.3f}, max = {df['param2'].max():.3f}")  # вывод диапазона второго параметра
print(f"percentage: {sorted(df['percentage'].unique())}")  # вывод уникальных значений третьего параметра

# БЛОК 5: Поиск оптимального числа кластеров
model = KMeans(random_state=67)  # создание базовой модели KMeans
visualizer = KElbowVisualizer(model, k=(1, 10))  # создание визуализатора метода локтя для количества кластеров от 1 до 10
visualizer.fit(X)  # обучение визуализатора на данных
visualizer.show(outpath="elbow_method_variant1_3d.png")  # сохранение графика метода локтя в файл
plt.close()  # закрытие текущей фигуры

# БЛОК 6: Обучение модели KMeans
kmeans = KMeans(n_clusters=4, init="k-means++", random_state=67)  # создание модели KMeans с четырьмя кластерами
kmeans.fit(X)  # обучение модели на данных
labels = kmeans.labels_  # получение меток кластеров
df["cluster"] = labels  # добавление найденных кластеров в исходную таблицу

# БЛОК 7: Вывод результатов в консоль
print("\nМетки кластеров для каждой записи:")  # вывод сообщения
print(labels)  # вывод меток кластеров для каждой записи

print("\nКоординаты центроидов кластеров:")  # вывод сообщения
print(kmeans.cluster_centers_)  # вывод координат центроидов

print("\nВнутрикластерная сумма квадратов (inertia):")  # вывод сообщения
print(kmeans.inertia_)  # вывод внутрикластерной суммы квадратов

print("\nКоличество итераций KMeans:")  # вывод сообщения
print(kmeans.n_iter_)  # вывод числа итераций алгоритма до сходимости

cluster_sizes = Counter(labels)  # подсчёт числа объектов в каждом кластере
print("\nРазмер каждого кластера:")  # вывод сообщения
print(cluster_sizes)  # вывод размеров кластеров

print("\nПервые 20 строк итоговой таблицы:")  # вывод сообщения
print(df.head(20))  # вывод первых 20 строк итоговой таблицы

# БЛОК 8: Построение 3D-графика кластеров без центроидов
fig = plt.figure(figsize=(11, 8))  # создание новой фигуры
ax = fig.add_subplot(111, projection="3d")  # добавление трёхмерной системы координат

cluster_colors = ["blue", "green", "orange", "purple"]  # задание цветов для кластеров

for cluster_id in range(4):  # перебор кластеров
    cluster_data = df[df["cluster"] == cluster_id]  # выборка данных текущего кластера
    ax.scatter(
        cluster_data["param1"],
        cluster_data["param2"],
        cluster_data["percentage_encoded"],
        c=cluster_colors[cluster_id],
        s=50,
        label=f"Кластер {cluster_id}"
    )  # построение точек текущего кластера

ax.set_title("3D кластеризация данных (k=4)")  # задание заголовка графика
ax.set_xlabel("Параметр 1 (0.1-5)")  # подпись оси X
ax.set_ylabel("Параметр 2 (0.1-3)")  # подпись оси Y
ax.set_zlabel("Проценты")  # подпись оси Z
ax.set_zticks([0, 1, 2, 3])  # задание делений оси Z
ax.set_zticklabels(["10%", "20%", "80%", "90%"])  # задание подписей делений оси Z
ax.legend(loc="upper right")  # добавление легенды в правый верхний угол

plt.savefig("clusters_3d_variant1.png", dpi=150, bbox_inches="tight")  # сохранение 3D-графика кластеров без центроидов
plt.close()  # закрытие фигуры

# БЛОК 9: Построение 3D-графика кластеров с центроидами
fig = plt.figure(figsize=(11, 8))  # создание новой фигуры
ax = fig.add_subplot(111, projection="3d")  # добавление трёхмерной системы координат

for cluster_id in range(4):  # перебор кластеров
    cluster_data = df[df["cluster"] == cluster_id]  # выборка данных текущего кластера
    ax.scatter(
        cluster_data["param1"],
        cluster_data["param2"],
        cluster_data["percentage_encoded"],
        c=cluster_colors[cluster_id],
        s=50,
        label=f"Кластер {cluster_id}"
    )  # построение точек текущего кластера

ax.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    kmeans.cluster_centers_[:, 2],
    c="red",
    marker="X",
    s=220,
    label="Центроиды"
)  # построение центроидов на графике

ax.set_title("3D кластеризация данных (k=4)")  # задание заголовка графика
ax.set_xlabel("Параметр 1 (0.1-5)")  # подпись оси X
ax.set_ylabel("Параметр 2 (0.1-3)")  # подпись оси Y
ax.set_zlabel("Проценты")  # подпись оси Z
ax.set_zticks([0, 1, 2, 3])  # задание делений оси Z
ax.set_zticklabels(["10%", "20%", "80%", "90%"])  # задание подписей делений оси Z
ax.legend(loc="upper right")  # добавление легенды в правый верхний угол

plt.savefig("clusters_3d_centroids_variant1.png", dpi=150, bbox_inches="tight")  # сохранение 3D-графика кластеров с центроидами
plt.close()  # закрытие фигуры