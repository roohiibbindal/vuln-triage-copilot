@echo off
REM Full data + training + evaluation pipeline. Run from the project root after setup.bat.
call .venv\Scripts\activate.bat
python scripts\download_data.py || goto :error
python scripts\preprocess.py || goto :error
python scripts\train_classical.py || goto :error
python scripts\train_transformer.py --variant frozen || goto :error
python scripts\train_transformer.py --variant finetune || goto :error
python scripts\compare_models.py || goto :error
python scripts\train_cwe_classifier.py || goto :error
python scripts\build_index.py || goto :error
python scripts\tune_fusion.py || goto :error
python scripts\evaluate_retrieval.py || goto :error
python scripts\monitor_drift.py || goto :error
python scripts\evaluate_llm.py --n 25 || goto :error
python scripts\make_figures.py || goto :error
echo Pipeline finished.
goto :eof
:error
echo Step failed with error %errorlevel%.
exit /b %errorlevel%
