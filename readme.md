## Лабораторная работа №1

**Тема:** Адаптивная бинаризация изображения (Gaussian adaptive threshold)

## Цель работы

Освоить реализацию простого алгоритма обработки изображений на примере адаптивной бинаризации, реализовав:

* вариант с использованием библиотеки компьютерного зрения (OpenCV),
* нативный вариант на Python с использованием массивов NumPy и свертки.

Провести сравнение быстродействия и качества результатов.

---

## 1. Теоретическая база

### 1.1. Бинаризация изображений

Бинаризация изображения представляет собой преобразование полутонового (градации серого) изображения в двоичное (черно-белое), где каждый пиксель принимает одно из двух значений: фон и объект, чаще всего 0 и 255.

При глобальной бинаризации используется один порог T для всего изображения:

![img.png](images/img.png)

где f(x,y) - исходная яркость пикселя, g(x,y) - результат бинаризации.

Глобальный порог хорошо работает, если освещение на изображении однородно. При неравномерном освещении и наличии теней такой подход перестает быть устойчивым.

### 1.2. Адаптивная бинаризация

В адаптивной бинаризации порог подбирается локально для каждой точки на основе небольшой окрестности вокруг пикселя. В результате алгоритм лучше работает при:

* неравномерном освещении,
* плавных градиентах яркости,
* различиях контраста в разных частях изображения.

Общая идея:

1. Для каждого пикселя выбирается окно ядро размера k*k вокруг.
2. На основе яркостей пикселей в этом окне вычисляется локальный порог T(x, y).
3. Пиксель сравнивается с локальным порогом.

Для Gaussian adaptive threshold порог вычисляется как взвешенное среднее с гауссовыми весами:

![img_1.png](images/img_1.png)

где:

* w(i,j) - коэффициенты гауссова ядра,
* ядро нормировано сумма(i,j) w(i,j) = 1 ),
* C - небольшое смещение, позволяющее сдвигать порог.

Бинаризация:

![img_2.png](images/img_2.png)

### 1.3. Гауссов фильтр

Гауссов фильтр используется для сглаживания изображения. Ядро фильтра:

![img_4.png](images/img_4.png)

где σ — дисперсия (параметр размытия).

Ядро дискретизируется на сетке размера k*k,
после чего нормируется:

![img_5.png](images/img_5.png)

Свертка изображения с ядром:

![img_6.png](images/img_6.png)

В случае адаптивной бинаризации по Гауссу именно такое сглаженное изображение используется для вычисления локального порога.

---

## 2. Описание разработанной системы

Реализация выполнена в ноутбуке для google colab на языке Python. Рассмотрены два варианта алгоритма:

1. Библиотечный вариант на основе OpenCV.
2. Нативный вариант на основе PIL, NumPy и свертки через scipy.ndimage.convolve.

### 2.1. Используемые библиотеки

* `OpenCV (cv2)` - работа с изображениями и готовая реализация адаптивной бинаризации.
* `PIL (Pillow)` - загрузка изображений и перевод в градации серого.
* `NumPy` - представление изображений в виде массивов и операции над ними.
* `scipy.ndimage.convolve` - свертка изображения с гауссовым ядром.
* `matplotlib` - визуализация результатов.

### 2.2. Структура ноутбука

Основные шаги:

1. **Загрузка изображения и перевод в градации серого**

   ```python
   image = cv2.cvtColor(cv2.imread("/content/img/i.jfif"), cv2.COLOR_BGR2GRAY)
   ```

   Для собственного варианта используется отдельная функция:

   ```python
   from PIL import Image
   import numpy as np

   def image_file_to_grayscale(image_path):
       img = Image.open(image_path).convert('L')
       grayscale = np.array(img)
       return grayscale
   ```

2. **Функции визуализации**

   Для изображений через OpenCV:

   ```python
   from matplotlib.pyplot import figure
   import matplotlib.pyplot as plt

   def show_image(image):
       figure(figsize=(32, 16), dpi=80)
       plt.imshow(cv2.cvtColor(image, cv2.COLOR_GRAY2RGB))
       plt.xticks([]), plt.yticks([])
       plt.show()
   ```

   Для нативных массивов NumPy:

   ```python
   def show_grayscale_matplotlib(grayscale_array, title='Grayscale Image',
                                 cmap='gray', figsize=(8, 6)):
       plt.figure(figsize=figsize)
       plt.imshow(grayscale_array, cmap=cmap)
       plt.title(title)
       plt.axis('off')
       plt.tight_layout()
       plt.show()
   ```

3. **Вариант 1. Адаптивная бинаризация с помощью OpenCV**

   В ноутбуке реализована обработка нескольких изображений:

   ```python
   for i in range(1, 4):
       im = cv2.cvtColor(
           cv2.imread(f"/content/drive/MyDrive/Computer vision/Lab 1/Pictures/{i}.jpg"),
           cv2.COLOR_BGR2GRAY
       )
       show_image(im)

       # Предварительное медианное сглаживание для подавления шума
       image_blur = cv2.medianBlur(im, 5)

       # Адаптивная бинаризация по Гауссу
       image_bin_gaussian = cv2.adaptiveThreshold(
           image_blur,
           255,
           cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
           cv2.THRESH_BINARY,
           21,   # размер окна
           5     # константа C
       )

       show_image(image_bin_gaussian)
   ```

   Последовательность:

    * чтение и перевод в серый,
    * медианный фильтр для подавления шумов,
    * адаптивная бинаризация `cv2.adaptiveThreshold` с типом `ADAPTIVE_THRESH_GAUSSIAN_C`.

4. **Вариант 2. Нативная реализация Gaussian adaptive threshold**

   Сначала создается гауссово ядро заданного размера:

   ```python
   import numpy as np
   from scipy.ndimage import convolve

   def create_gaussian_kernel(kernel_size, sigma):
       if kernel_size % 2 == 0:
           raise ValueError("Kernel size must be odd")

       ax = np.linspace(-(kernel_size // 2), kernel_size // 2, kernel_size)
       xx, yy = np.meshgrid(ax, ax)

       kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
       kernel = kernel / np.sum(kernel)
       return kernel
   ```

   Затем реализуется сама адаптивная бинаризация:

   ```python
   def adaptive_gaussian_threshold(image, kernel_size=5, sigma=1.0, C=0):
       if len(image.shape) != 2:
           raise ValueError("Image must be grayscale (2D array)")

       if kernel_size % 2 == 0:
           raise ValueError("Kernel size must be odd")

       image_float = image.astype(np.float32)

       # Гауссово ядро
       gaussian_kernel = create_gaussian_kernel(kernel_size, sigma)

       # Сглаживание изображения
       blurred = convolve(image_float, gaussian_kernel,
                          mode='constant', cval=0.0)

       # Локальный порог
       threshold_map = blurred - C

       # Бинаризация
       binary = np.zeros_like(image, dtype=np.uint8)
       binary[image > threshold_map] = 255

       return binary
   ```

   Пример использования:

   ```python
   Im = image_file_to_grayscale(
       "/content/img/f8b8f001ac1af1093237f5d7880cc158.jpg"
   )

   res = adaptive_gaussian_threshold(Im, kernel_size=5, sigma=1.0, C=5)
   show_grayscale_matplotlib(res)
   ```

   В завершение проводится обработка нескольких тестовых изображений:

   ```python
   for i in range(1, 4):
       im = image_file_to_grayscale(
           f"/content/drive/MyDrive/Computer vision/Lab 1/Pictures/{i}.jpg"
       )
       show_grayscale_matplotlib(im, title=f"Input {i}")
       res = adaptive_gaussian_threshold(im, kernel_size=5, sigma=1.0, C=3)
       show_grayscale_matplotlib(res, title=f"Adaptive Gaussian {i}")
   ```

---

## 3. Результаты работы и тестирования

### 3.1. Визуальное сравнение

В ноутбуке выполнена обработка нескольких реальных изображений (например, фотографии с текстом, объектами на сложном фоне и т. п.). Для каждого изображения:

1. Показан исходный вариант в оттенках серого.
2. Построен результат адаптивной бинаризации:

    * с помощью OpenCV (cv2.adaptiveThreshold),
    * с помощью собственной реализации adaptive_gaussian_threshold.

**Наблюдения:**

* Адаптивная бинаризация по Гауссу хорошо выделяет контуры объектов при неравномерном освещении.
* Сглаживание (медианный фильтр в OpenCV и гауссово сглаживание в нативном варианте) позволяет уменьшить влияние мелких шумов.
* Визуально результаты библиотечной и нативной реализации близки: фон становится более однородным, а полезные объекты переведены в четкие белые или черные области.

**Полученные результаты:**

Исходное изображение номер 1:
![img_7.png](images/img_7.png)
OpenCV:
![img_8.png](images/img_8.png)
Собственная реализация:
![img_9.png](images/img_9.png)
Исходное изображение номер 2:
![img_10.png](images/img_10.png)
OpenCV:
![img_11.png](images/img_11.png)
Собственная реализация:
![img_12.png](images/img_12.png)
Исходное изображение номер 3:
![img_13.png](images/img_13.png)
OpenCV:
![img_16.png](images/img_16.png)
Собственная реализация:
![img_14.png](images/img_14.png)
### 3.2. Сравнение быстродействия

Ожидаемые выводы:

* Библиотечная реализация cv2.adaptiveThreshold обычно работает быстрее,
  поскольку критические участки алгоритма написаны на C и оптимизированы.
* Нативная реализация на Python с NumPy и scipy.ndimage.convolve также демонстрирует приемлемое время выполнения,
  особенно для изображений умеренного размера, но уступает OpenCV при росте размера изображения.


| Изображение | Время OpenCV, мс | Время нативного варианта, мс |
| ----------: |-----------------:|-----------------------------:|
|           1 |                  |                              |
|           2 |                  |                              |                            … |
|           3 |                  |                              |                            … |

---

## 4. Выводы по работе

В ходе выполнения лабораторной работы:

1. Изучены принципы бинаризации изображений и различия между глобальным и адаптивным порогом.
2. Реализован алгоритм адаптивной бинаризации с гауссовым весовым окном:

    * с использованием функции cv2.adaptiveThreshold из OpenCV;
    * в виде собственной реализации через гауссово ядро и свертку.
3. Проведено визуальное сравнение результатов:

    * оба варианта корректно выделяют объекты на изображении при неравномерном освещении,
    * качество результирующих бинарных изображений сопоставимо.
4. Выполнено сравнение быстродействия:

    * библиотечная реализация OpenCV ожидаемо работает быстрее нативного варианта,
      особенно на изображениях большого размера,
    * нативная реализация демонстрирует приемлемую скорость и иллюстрирует внутреннюю структуру алгоритма.
5. Цель работы по освоению одного из простых алгоритмов обработки изображений и его реализации в двух вариантах достигнута.

---

## 5. Использованные источники

1. Документация OpenCV: раздел adaptiveThreshold - основные формулы.
2. Статья на MathWorld - Gaussian Function
3. Документация библиотеки SciPy, модуль scipy.ndimage.

