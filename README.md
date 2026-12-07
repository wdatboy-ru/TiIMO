# IT_Salary_PCA

Использование метода главных компонент (PCA) для определения основных
параметров, определяющих заработок ИТ-специалиста.

Данные: Stack Overflow Developer Survey 2025 (лицензия ODbL),
data/raw/so_survey_2025.csv, версионируется через DVC.

Окружение одной командой (uv, зависимости, данные из DVC, тесты):
    ./setup.sh
или по шагам:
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

Система (ПР5). Хранилище SQLite в data/system/system.db, версии моделей в models/,
указатель действующей версии models/current.json.
    python src/process_batch.py init                         # хранилище, исходная часть, модель v1
    python src/process_batch.py data/incoming/batch_01.csv   # обработка порции одной командой
    python src/process_batch.py data/demo/corrupted_batch.csv  # пример отклоненной порции (код 2)
    python src/registry.py show | rollback | use v2          # версия модели и откат
    streamlit run src/dashboard.py                           # панель, http://localhost:8501
    uvicorn api:app --app-dir src --port 8000                # API, документация /docs
    python src/bench_api.py 300                              # время ответа API (сервер запущен)
    python src/system_summary.py                             # сводка прогона в reports/system
Переобучение запускается само после порции, если сработал сигнал мониторинга или
накопилось 4 000 новых размеченных анкет (params.yaml, раздел system).

Порции в порядке поступления анкет (ПР4, ПР5): дат в опросе нет, сквозной номер ResponseId
принят за порядок поступления; стадия time_batches делит анкеты порций на четыре части
data/incoming_time/batch_t1…t4.csv (сводка в data/manifest_time.csv, reports/time/id_trend.json).
Система обрабатывает именно их:
    python src/process_batch.py data/incoming_time/batch_t1.csv
Объяснение прогноза дает линейная модель PCA + регрессия (src/interpret.py, models/pcr_vN.joblib).
