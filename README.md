# E-commerce ML Retraining Pipeline


## Описание проекта

Учебный end-to-end MLOps-проект для прогнозирования покупательского
намерения пользователей интернет-магазина.

Цель проекта — автоматизация мониторинга данных, переобучения моделей,
оценки качества, контроля регистрации, обслуживания предсказаний
и экспериментального A/B Testing.

## Архитектура

```mermaid
flowchart TD
    A[Data Drift Monitoring] --> B{Drift Decision}
    B -->|Stable| C[Skip Retraining]
    B -->|Significant Drift| D[PyCaret AutoML]
    D --> E[Model Evaluation]
    E --> F{Quality Gate}
    F --> G[Registration Guard]
    G --> H[Registration Report]
    C --> I[Finish]
    H --> I
    J[Isolated Demo MLflow Registry] --> K[Flask A/B API]
    K --> L[Prediction Logging]
    L --> M[Experimental Reports]
    J --> N[Offline Statistical Evaluation]
```

## Технологический стек

| Компонент | Технология |
|---|---|
| Язык | Python 3.11 |
| Обработка данных | Pandas, NumPy |
| AutoML | PyCaret 3.3.2 |
| Machine Learning | Scikit-learn |
| Experiment Tracking | MLflow 2.16.0 |
| Model Registry | MLflow |
| Оркестрация | Apache Airflow 2.10.5 |
| REST API | Flask 3.1.3 |
| Контейнеризация | Docker, Docker Compose |
| База данных Airflow | PostgreSQL 16 |
| Статистический анализ | SciPy |
| Версионирование | Git |

## Датасет

Online Shoppers Purchasing Intention Dataset.

Источник:
https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset

- Исходных наблюдений: 12 330.
- Столбцов: 18.
- Входных признаков: 17.
- Целевая переменная: Revenue.
- Тип задачи: бинарная классификация.
- Удалено дубликатов: 125.
- После очистки: 12 205 наблюдений.
- Доля положительного класса: около 15.6%.

### Разбиение данных

| Выборка | Наблюдения |
|---|---:|
| Train | 7323 |
| Validation | 2441 |
| Test | 2441 |
| Всего | 12205 |

## Структура проекта

```text
ml-retraining-pipeline/
├── dags/
│   ├── ml_environment_dag.py
│   ├── ml_retraining_dag.py
│   └── test_drift_branch_dag.py
├── src/
│   ├── eda.py
│   ├── prepare_data.py
│   ├── prepare_data_v2.py
│   ├── monitoring/
│   ├── training/
│   └── serving/
├── reports/
├── Dockerfile
├── docker-compose.yaml
├── requirements-airflow.txt
├── requirements-ml-reference.txt
├── .env.example
├── .gitignore
└── README.md
```

Данные, модели, логи, локальные MLflow Registry и рабочие
артефакты Airflow не включаются в Git.

## Data Drift Monitoring

Для мониторинга используется Population Stability Index (PSI).

| PSI | Интерпретация |
|---|---|
| Менее 0.1 | Stable |
| От 0.1 до 0.2 | Moderate Drift |
| От 0.2 | Significant Drift |

На исходных выборках максимальный PSI составил около 0.0063.
Значимого дрейфа не обнаружено.

Отдельно проверена ветка значимого дрейфа на синтетическом отчете.

## Model Retraining

Автоматизированное обучение реализовано с помощью PyCaret.

Сравниваются четыре алгоритма:

- Logistic Regression.
- Decision Tree.
- Random Forest.
- Gradient Boosting.

Используется 5-fold Cross Validation.
Основная метрика выбора модели — ROC-AUC.

Эксперименты отслеживаются через MLflow.
Кандидаты сохраняются в изолированных каталогах с уникальным Run ID.

## Quality Gate

Кандидат проходит Quality Gate, если:

- ROC-AUC не ниже текущей модели.
- F1-score не ниже текущей модели.
- Хотя бы одна из этих метрик улучшилась.

Дополнительно проверяется целостность артефактов через SHA256.

Регистрация блокируется при отсутствии независимой оценки
или при отрицательном решении Quality Gate.

## Airflow

Основной DAG: ml_retraining_pipeline.

Содержит девять задач:

1. start
2. check_data_drift
3. drift_decision
4. skip_retraining
5. retraining_required
6. model_evaluation
7. quality_gate
8. model_registration
9. finish

Проверены обычная ветка без переобучения и демонстрационная
ветка полного переобучения.

Результат финального сквозного теста:

- 8 задач успешно выполнены.
- 1 задача корректно пропущена.
- 0 ошибок.
- Время выполнения: около 49 секунд.
- Регистрация неподходящего кандидата заблокирована.
- Исходная Production-модель не изменена.

## MLflow Model Registry

Основная модель:

- ecommerce_purchase_classifier
- Version 1
- Production

Изолированный учебный Registry:

- ecommerce_demo_classifier
- Version 1: Logistic Regression, Production.
- Version 2: Gradient Boosting, Staging.

Успешная регистрация кандидата после Quality Gate
продемонстрирована в отдельном учебном Registry.

## Flask API

Основной API работает на порту 5000.

Учебный A/B API работает внутри контейнера Airflow
на порту 5001.

Доступные endpoints учебного API:

| Method | Endpoint | Назначение |
|---|---|---|
| GET | /health | Проверка состояния |
| GET | /ab/status | Конфигурация A/B |
| POST | /ab/config | Изменение распределения |
| POST | /predict | Получение предсказания |

Реализованы:

- Валидация входных данных.
- Детерминированная маршрутизация по Visitor ID.
- Динамическое изменение долей трафика.
- Логирование версии модели и входных признаков.
- Логирование предсказаний, вероятностей и задержки.

## Результаты A/B Testing

Функциональное тестирование API:

| Конфигурация | Group A | Group B |
|---|---:|---:|
| 90/10 | 89% | 11% |
| 50/50 | 44% | 56% |
| A/B disabled | 100% | 0% |

Всего успешно обработано 215 тестовых HTTP-запросов.

### Offline Model Evaluation

Обе учебные модели оценены на 2441 размеченном наблюдении.

| Metric | Logistic Regression | Gradient Boosting |
|---|---:|---:|
| Accuracy | 0.8533 | 0.8947 |
| Precision | 0.5214 | 0.6551 |
| Recall | 0.7644 | 0.6911 |
| F1-score | 0.6200 | 0.6726 |
| ROC-AUC | 0.9043 | 0.9330 |

Exact McNemar Test:

- Alpha: 0.05.
- P-value: 7.476116657e-12.
- Только модель A классифицировала правильно: 60.
- Только модель B классифицировала правильно: 161.
- Различие Accuracy статистически значимо на данной выборке.

Решение: RECOMMEND_FURTHER_AB_TESTING.

### Business Metrics

| Показатель | Значение |
|---|---:|
| Фактическая доля покупок в датасете | 15.65% |
| Доля положительных предсказаний A | 22.94% |
| Доля положительных предсказаний B | 16.51% |

Фактический прирост конверсии и выручки не измерялся.

## Запуск Docker и Airflow

Необходимые инструменты:

- Python 3.11.
- Docker Desktop.
- Docker Compose.
- Git.

Создать локальный файл конфигурации:

```powershell
Copy-Item .env.example .env
```

Указать собственные пароли в файле .env.

Собрать Docker-образ:

```powershell
docker build -t ecommerce-airflow:1.0 .
```

Инициализировать Airflow:

```powershell
docker compose up airflow-init
docker compose up -d
```

Airflow UI:

http://localhost:8080

Проверка ML-окружения:

```powershell
docker compose exec airflow-scheduler /opt/ml-venv/bin/python /opt/airflow/project/src/test_ml_environment.py
```

После подготовки данных и исходной Production-модели
основной DAG можно активировать и запустить вручную.

```powershell
docker compose exec airflow-scheduler airflow dags unpause ml_retraining_pipeline
docker compose exec airflow-scheduler airflow dags trigger ml_retraining_pipeline
```

Для полного воспроизведения проекта необходимо отдельно
подготовить датасет, модели и локальные Registry.

## Тестирование

- 77 успешно пройденных unit-тестов.
- 215 успешных тестовых HTTP-запросов.
- Проверка двух веток Airflow.
- Проверка целостности моделей.
- Проверка блокировки регистрации.
- Проверка динамического A/B Testing.

## Ограничения

Проект является учебной демонстрацией MLOps.

- Используется исторический статический датасет.
- Основной DAG запускается по требованию.
- Полное переобучение проверено с явным demo override.
- Независимые новые размеченные данные отсутствуют.
- Основной DAG реализует безопасную блокировку регистрации.
- Успешная регистрация проверена в отдельном учебном Registry.
- Offline-сравнение не является реальным онлайн-экспериментом.
- Тестовая выборка ранее использовалась в проекте.
- Реальный прирост конверсии и выручки не установлен.
- Автоматическое продвижение в Production отключено.
- Flask API предназначен для локальной демонстрации.

## Вывод

Реализованы основные компоненты MLOps-пайплайна:
мониторинг данных, автоматизированное переобучение,
оценка качества, Quality Gate, контроль регистрации,
Flask API, динамическое A/B Testing и статистический анализ.

Полученные результаты демонстрируют воспроизводимость
обучения и возможность безопасного контроля жизненного
цикла моделей машинного обучения.

## Подготовка данных и воспроизведение результатов

### 1. Подготовка датасета

Скачать Online Shoppers Purchasing Intention Dataset
из указанного выше источника UCI.

Поместить CSV-файл в каталог:

`data/raw/online_shoppers_intention.csv`

Создать виртуальное окружение Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ml-reference.txt
```

Подготовить выборки:

```powershell
.\.venv\Scripts\python.exe src/prepare_data.py
.\.venv\Scripts\python.exe src/prepare_data_v2.py
```

### 2. Подготовка рабочего пространства Airflow

```powershell
New-Item -ItemType Directory -Force airflow_workspace/models
New-Item -ItemType Directory -Force airflow_workspace/reports
New-Item -ItemType Directory -Force airflow_workspace/mlruns
```

Настроить .env на основании .env.example и запустить
Docker Compose согласно инструкциям выше.

### 3. Учебный MLflow Registry

В новом рабочем пространстве выполнить:

```powershell
docker compose exec airflow-scheduler /opt/ml-venv/bin/python /opt/airflow/project/src/training/demo_registry.py
```

Скрипт создаёт изолированный учебный Registry,
обучает модели и проверяет Quality Gate.

Повторный запуск при существующем учебном Registry
преднамеренно блокируется для защиты артефактов.

### 4. Запуск учебного A/B API

В отдельном терминале:

```powershell
docker compose exec airflow-scheduler /opt/ml-venv/bin/python /opt/airflow/project/src/serving/demo_app.py
```

Проверка состояния:

```powershell
docker compose exec airflow-scheduler curl -s http://127.0.0.1:5001/health
```

Функциональное тестирование:

```powershell
docker compose exec airflow-scheduler /opt/ml-venv/bin/python /opt/airflow/project/src/serving/test_demo_api.py
```

Offline-оценка моделей:

```powershell
docker compose exec airflow-scheduler /opt/ml-venv/bin/python /opt/airflow/project/src/serving/demo_ab_evaluation.py
```

### 5. Итоговый аналитический отчёт

[Отчёт по A/B Testing](reports/final/AB_REPORT.md)

![Model performance](reports/final/ab_metrics.png)

![Metric changes](reports/final/ab_metric_changes.png)

Для построения графиков по опубликованным результатам:

```powershell
.\.venv\Scripts\python.exe src/serving/plot_ab_results.py
```

Повторное обучение для построения опубликованных
графиков не требуется.

### 6. Ограничения восстановления основного Registry

Исходные обученные модели и локальный основной MLflow Registry
не включены в публичный репозиторий.

Для запуска основного Production API и полного сценария
переобучения с контролем регистрации необходимы исходные
артефакты Production Version 1.

Учебный Registry создаётся отдельно и не заменяет
основную Production-модель.

Файл requirements-ml-reference.txt фиксирует использованное
локальное окружение. Для контейнерного обучения применяется
отдельный файл requirements-airflow.txt.
