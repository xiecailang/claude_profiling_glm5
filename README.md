# Claude Code Gateway for SWE-bench

A gateway that captures communication traces between Claude Code and the LLM, with a main orchestrator script for running SWE-bench tasks.

## Project Structure

```
scripts/
  main.py          # Orchestrator for SWE-bench tasks
  gateway.py       # API gateway server
config/
  settings.example.json  # Example Claude Code settings (copy to settings.json)
tasks/             # SWE-bench task files (downloaded)
repos/             # Cloned repositories (downloaded)
output/            # Task outputs and logs
```

## Setup

1. Copy config/settings.example.json to config/settings.json and configure
2. Install dependencies: `pip install -r requirements.txt`
3. Run: `python scripts/main.py --mode lite --all --limit 50`

## Usage

```bash
# Run all tasks in SWE-bench lite
python scripts/main.py --mode lite --all

# Run specific task
python scripts/main.py --mode lite --task-id django__django-11001

# Run with timeout and limit
python scripts/main.py --mode lite --all --timeout 3600 --limit 50 --skip 10
```