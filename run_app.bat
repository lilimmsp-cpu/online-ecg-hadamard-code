@echo off
rem Запуск дашборду. Якщо кешу немає — спочатку проганяємо експеримент.
cd /d %~dp0
if not exist results\summary.json venv\Scripts\python -m src.run_experiment
venv\Scripts\streamlit run dashboard.py
