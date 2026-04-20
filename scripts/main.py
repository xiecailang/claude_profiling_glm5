import argparse
import json
import os
import subprocess
import signal
import sys
import time
import shutil
from datetime import datetime
from pathlib import Path
import re

BASE_DIR = Path(__file__).parent.parent

TASKS_DIR = BASE_DIR / "tasks"
REPOS_DIR = BASE_DIR / "repos"
OUTPUT_DIR = BASE_DIR / "output"
CONFIG_DIR = BASE_DIR / "config"
SCRIPTS_DIR = BASE_DIR / "scripts"

def download_swe_bench_tasks(mode: str):
    if mode == "lite":
        dataset_name = "princeton-nlp/SWE-bench_Lite"
        output_file = TASKS_DIR / "swe_bench_lite_tasks.jsonl"
    else:
        dataset_name = "princeton-nlp/SWE-bench"
        output_file = TASKS_DIR / "swe_bench_pro_tasks.jsonl"

    if output_file.exists():
        print(f"Tasks already downloaded: {output_file}")
        return output_file

    TASKS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {dataset_name}...")
    try:
        from datasets import load_dataset
        dataset = load_dataset(dataset_name, split="test")
        with open(output_file, "w") as f:
            for item in dataset:
                f.write(json.dumps(item) + "\n")
        print(f"Saved {len(dataset)} tasks to {output_file}")
    except ImportError:
        print("ERROR: 'datasets' library not installed. Run: pip install datasets")
        sys.exit(1)

    return output_file

def load_tasks(mode: str):
    tasks_file = TASKS_DIR / f"swe_bench_{mode}_tasks.jsonl"
    if not tasks_file.exists():
        tasks_file = download_swe_bench_tasks(mode)

    tasks = []
    with open(tasks_file) as f:
        for line in f:
            tasks.append(json.loads(line))
    return tasks

def get_required_repos(tasks: list):
    repos = set()
    for task in tasks:
        repo = task.get("repo", "")
        if repo:
            repos.add(repo)
    return repos

def clone_repo(repo: str, mode: str):
    repo_name = repo.split("/")[-1] if "/" in repo else repo
    repo_path = REPOS_DIR / mode / repo_name

    if repo_path.exists():
        print(f"Repo already cloned: {repo_path}")
        return repo_path

    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    (REPOS_DIR / mode).mkdir(parents=True, exist_ok=True)

    print(f"Cloning {repo}...")
    try:
        subprocess.run(
            ["git", "clone", f"https://github.com/{repo}.git", str(repo_path)],
            check=True,
            capture_output=True
        )
        print(f"Cloned to {repo_path}")
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Failed to clone {repo}: {e.stderr.decode()}")
        return None

    return repo_path

def find_port_process(port: int):
    try:
        result = subprocess.run(
            ["netstat", "-ano"],
            capture_output=True,
            text=True
        )
        for line in result.stdout.split("\n"):
            if f":{port}" in line and "LISTENING" in line:
                parts = line.split()
                if len(parts) >= 5:
                    pid = parts[-1]
                    return pid
    except Exception as e:
        print(f"Error finding process: {e}")
    return None

def kill_process(pid: str):
    try:
        subprocess.run(["taskkill", "//F", "//PID", pid], capture_output=True)
        print(f"Killed process {pid}")
    except Exception as e:
        print(f"Error killing process: {e}")

def start_gateway():
    gateway_script = SCRIPTS_DIR / "gateway.py"

    existing_pid = find_port_process(8080)
    if existing_pid:
        print(f"Found existing process on port 8080 (PID: {existing_pid})")
        kill_process(existing_pid)
        time.sleep(1)

    print("Starting gateway...")
    subprocess.Popen(
        [sys.executable, str(gateway_script)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    time.sleep(2)

    if find_port_process(8080):
        print("Gateway started on port 8080")
        return True
    else:
        print("ERROR: Gateway failed to start")
        return False

def stop_gateway():
    pid = find_port_process(8080)
    if pid:
        kill_process(pid)
        print("Gateway stopped")

def create_config_settings():
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    settings_file = CONFIG_DIR / "settings.json"

    # Always update the settings to ensure correct config
    settings = {
        "env": {
            "ANTHROPIC_BASE_URL": "http://127.0.0.1:8080",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "glm-5",
            "ANTHROPIC_DEFAULT_SONNET_MODEL": "glm-5",
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "glm-5"
        },
        "model": "glm-5",
        "permissions": {
            "allow": []
        }
    }

    with open(settings_file, "w") as f:
        json.dump(settings, f, indent=2)

    print(f"Created config: {settings_file}")
    return settings_file

def run_task(task: dict, mode: str, settings_file: Path, timeout_seconds: int = 3600):
    task_id = task.get("instance_id", "unknown")
    output_dir = OUTPUT_DIR / mode / task_id
    output_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / "cc_stdout.jsonl"
    gateway_log_file = output_dir / "gateway_org_log.jsonl"

    # Clear gateway log before task
    gateway_main_log = OUTPUT_DIR / "gateway_org_log.jsonl"
    if gateway_main_log.exists():
        gateway_main_log.unlink()

    problem_statement = task.get("problem_statement", "")
    repo = task.get("repo", "")
    repo_name = repo.split("/")[-1] if "/" in repo else repo
    repo_path = REPOS_DIR / mode / repo_name

    prompt = f"""
Please solve the following issue in the repository at {repo_path}:

{problem_statement}

Make the necessary changes to fix this issue.
"""

    print(f"Running task: {task_id} (timeout: {timeout_seconds}s)")

    # Find claude executable
    claude_path = "claude"
    if sys.platform == "win32":
        claude_paths = [
            "C:/Users/xieca/AppData/Roaming/npm/claude.cmd",
            "C:/Users/xieca/AppData/Roaming/npm/claude",
            "claude",
        ]
        for path in claude_paths:
            if os.path.exists(path):
                claude_path = path
                break

    claude_cmd = [
        claude_path,
        "--print",
        "--dangerously-skip-permissions",
        "--settings", str(settings_file),
    ]

    process = subprocess.Popen(
        claude_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding='utf-8',
        errors='replace',
        cwd=str(repo_path) if repo_path.exists() else str(BASE_DIR),
    )

    process.stdin.write(prompt)
    process.stdin.close()

    # Read stdout with timeout
    start_time = time.time()
    timed_out = False

    with open(log_file, "w") as f:
        while True:
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                print(f"Timeout reached ({timeout_seconds}s), terminating task...")
                timed_out = True
                break

            line = process.stdout.readline()
            if not line and process.poll() is not None:
                break
            if line:
                entry = {
                    "timestamp": datetime.now().isoformat(),
                    "content": line.rstrip()
                }
                f.write(json.dumps(entry) + "\n")
                try:
                    print(line.rstrip())
                except UnicodeEncodeError:
                    print(line.rstrip().encode('utf-8', errors='replace').decode('utf-8', errors='replace'))

    # Terminate if timed out
    if timed_out:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

        # Log timeout
        with open(log_file, "a") as f:
            entry = {
                "timestamp": datetime.now().isoformat(),
                "content": f"[TIMEOUT] Task terminated after {timeout_seconds} seconds"
            }
            f.write(json.dumps(entry) + "\n")

    process.wait()

    # Copy gateway log to task output directory
    if gateway_main_log.exists():
        shutil.copy(str(gateway_main_log), str(gateway_log_file))
        print(f"Gateway log saved to {gateway_log_file}")

    return process.returncode, timed_out

def main():
    parser = argparse.ArgumentParser(description="SWE-bench task runner with Claude Code gateway")
    parser.add_argument("--mode", choices=["lite", "pro"], required=True, help="SWE-bench mode")
    parser.add_argument("--task-id", help="Run specific task ID")
    parser.add_argument("--all", action="store_true", help="Run all tasks")
    parser.add_argument("--timeout", type=int, default=3600, help="Timeout per task in seconds (default: 3600 = 1 hour)")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of tasks (0 = no limit)")
    parser.add_argument("--skip", type=int, default=0, help="Skip first N tasks")

    args = parser.parse_args()

    tasks = load_tasks(args.mode)

    if args.all:
        selected_tasks = tasks
    elif args.task_id:
        selected_tasks = [t for t in tasks if t.get("instance_id") == args.task_id]
        if not selected_tasks:
            print(f"ERROR: Task ID '{args.task_id}' not found")
            sys.exit(1)
    else:
        print("ERROR: Must specify --all or --task-id")
        sys.exit(1)

    # Apply limit if specified
    if args.limit > 0:
        selected_tasks = selected_tasks[:args.limit]

    # Apply skip if specified
    if args.skip > 0:
        selected_tasks = selected_tasks[args.skip:]

    print(f"Selected {len(selected_tasks)} tasks (timeout: {args.timeout}s per task)")

    required_repos = get_required_repos(selected_tasks)
    for repo in required_repos:
        clone_repo(repo, args.mode)

    settings_file = create_config_settings()

    if not start_gateway():
        sys.exit(1)

    completed = 0
    timed_out_count = 0
    failed = 0

    try:
        for i, task in enumerate(selected_tasks):
            task_id = task.get("instance_id", "unknown")
            print(f"\n=== Task {i+1}/{len(selected_tasks)}: {task_id} ===")

            returncode, was_timeout = run_task(task, args.mode, settings_file, args.timeout)

            if was_timeout:
                timed_out_count += 1
                print(f"Task timed out")
            elif returncode == 0:
                completed += 1
                print(f"Task completed successfully")
            else:
                failed += 1
                print(f"Task failed with return code {returncode}")

            print(f"Progress: {completed} completed, {timed_out_count} timed out, {failed} failed")
    finally:
        stop_gateway()

    print(f"\n=== Summary ===")
    print(f"Total tasks: {len(selected_tasks)}")
    print(f"Completed: {completed}")
    print(f"Timed out: {timed_out_count}")
    print(f"Failed: {failed}")

if __name__ == "__main__":
    main()