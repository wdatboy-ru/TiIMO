# IT_Salary_PCA

Использование метода главных компонент (PCA) для определения основных
параметров, определяющих заработок ИТ-специалиста.

Данные: Stack Overflow Developer Survey 2025 (лицензия ODbL),
data/raw/so_survey_2025.csv, версионируется через DVC.

Окружение:
    uv venv --python 3.12 .venv
    uv pip install -r requirements.txt
    dvc pull

Запуск всего пайплайна (разбиение, EDA, проверка качества, признаки, обучение, оценка):
    dvc repro
Тесты:
    python -m pytest tests
Эксперименты в MLflow (база mlflow.db создается при обучении):
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Оценка итоговой модели (ПР4): пороги приемки записаны в params.yaml (evaluate),
результаты в reports/evaluation (metrics.json, csv, figures). Отдельно:
    dvc repro evaluate
Проверки качества порции (Q1-Q8) лежат в src/quality.py, испорченный файл для
проверки создается в data/demo/corrupted_batch.csv.
