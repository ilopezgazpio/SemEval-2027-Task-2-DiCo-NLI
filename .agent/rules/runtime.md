# Project Runtime & Execution Rules

- **OS & Terminal:** Windows 11 with PowerShell. Never use Linux syntax (`source`, `python3`, `export`, or `/` in Windows executable paths).
- **Python Interpreter:** ALWAYS invoke `.\starter_kit\dicoNLI\Scripts\python.exe` directly from the repository root. Never run bare `python` or `python3`, and never create a new virtual environment.
- **Module Execution:** Always run project scripts as modules using `-m` from the repository root (`SemEval-2027-Task-2-DiCo-NLI`) so `common/` resolves on `sys.path`:
  - Correct: `.\starter_kit\dicoNLI\Scripts\python.exe -m baselines.run_baselines --track 1 --seed 42`
  - Wrong: `python baselines\run_baselines.py`
- **Data Rule:** Never download or reference external PhrasIS files; use only `final_data/`.
