# Airflow + MLFlow + Jupyter

![Apache Airflow](https://img.shields.io/badge/Apache%20Airflow-017CEE?style=for-the-badge&logo=Apache%20Airflow&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-%23d9ead3?style=for-the-badge&logo=mlflow&logoColor=blue)
![AWS S3](https://img.shields.io/badge/Amazon%20S3-569A31?style=for-the-badge&logo=amazon-s3&logoColor=white)
![Static Badge](https://img.shields.io/badge/MiniO?style=for-the-badge&logo=minio&logoColor=red)




Здесь показан способ разворачивания MLops инструментов

Сначала надо запустить скрипт

```
start.sh
```

Создастя .env с вашим юзером, после чего вам нужно его заполнить как в .env.example
своими данными

После можно стартовать контейнер

```
docker compose up
```

В файле .env.example лежат необходимые переменные окружения, 
в качестве примера, которые вам предстоит заполнить самостоятельно


# Airflow example ✈️

Этот ML пайплайн выполняет полный цикл машинного обучения - от сбора данных до оценки модели и мониторинга метрик. Пайплайн оркестрируется с помощью Apache Airflow и использует хранилище Minio для хранения данных и артефактов.

## Workflow DAG 🔄


```init → data_collect → split_preproc → train_model → metrics_collect → pipe_metrics → clean```


### ✅ Инициализация пайплайна
- **Задача**: `init_pipe`
- **Функция**: Запуск и логирование времени начала выполнения DAG

### 📥 Сбор данных
- **Задача**: `data_collect`
- **Функция**: Загрузка датасета Wine из scikit-learn
- **Экспорт**: Сохранение сырых данных в S3 как `raw_data.csv`

### 🔄 Предобработка данных
- **Задача**: `split_preproc`
- **Функции**:
  - Разделение данных на train/test (85/15)
  - Стандартизация признаков с помощью StandardScaler
  - Сохранение обработанных данных в S3

### 🤖 Обучение модели
- **Задача**: `train_model`
- **Модель**: Logistic Regression
- **Функции**:
  - Загрузка подготовленных данных из S3
  - Обучение модели с фиксацией времени выполнения
  - Сериализация модели в pickle и сохранение в S3

### 📈 Оценка модели
- **Задача**: `metrics_collect`
- **Метрики**: Accuracy, F1-Score (weighted)
- **Экспорт**: Сохранение метрик модели в JSON формате в S3

### 📊 Мониторинг пайплайна
- **Задача**: `pipe_metrics`
- **Метрики**: Время выполнения обучения модели
- **Экспорт**: Сохранение метрик пайплайна в S3

## Особенности реализации 🎯 

### 🔄 Механизм XCom
- Передача данных между задачами через Airflow XCom
- Сериализация pandas DataFrame в JSON для межзадачного обмена

### ☁️ Интеграция с S3
- Использование S3Hook для взаимодействия с AWS S3
- Буферизация данных в памяти через io.BytesIO
- Поддержка форматов CSV, JSON и pickle

### 📊 Мониторинг качества
- Комплексные метрики модели (Accuracy, F1-Score)
- Метрики производительности пайплайна
- Детальное логирование всех этапов


# MLFlow example 🗃️

Пример демонстрирует полный цикл MLOps-эксперимента: от подготовки данных до регистрации модели в реестре. Система автоматически тестирует несколько алгоритмов, логирует все параметры и метрики, а затем регистрирует лучшую модель в MLflow Model Registry.

## 🔄 Workflow Pipeline


```data_preparation → model_training → metrics_evaluation → model_registration```

### 📊 Основные задачи
- Логируемые артефакты (параметры модели, метрики качества, сигнатуру, input-example)
- Оценочные метрики (accuracy, f1, ...)
- Регистрация моделей в MLflow Model Registry