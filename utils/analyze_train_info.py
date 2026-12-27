import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple

def load_acc_matrix(train_info_path: str) -> Tuple[List[List[float]], List[str]]:

    with open(train_info_path, 'r', encoding='utf-8') as f:
        train_info = json.load(f)

    acc_matrix = train_info.get('acc_matrix', [])
    task_names = train_info.get('tasks', [])

    return acc_matrix, task_names

def compute_last(acc_matrix: List[List[float]]) -> float:

    if not acc_matrix:
        return 0.0

    T = len(acc_matrix)
    last_row = acc_matrix[T - 1]

    valid_values = [v for v in last_row[:T] if v is not None]

    if not valid_values:
        return 0.0

    return float(np.mean(valid_values))

def compute_transfer(acc_matrix: List[List[float]]) -> float:

    if not acc_matrix or len(acc_matrix) < 2:
        return 0.0

    T = len(acc_matrix)
    column_means = []

    for j in range(1, T):

        column_values = []
        for i in range(j):
            if i < len(acc_matrix) and j < len(acc_matrix[i]):
                val = acc_matrix[i][j]
                if val is not None:
                    column_values.append(val)

        if column_values:
            column_means.append(np.mean(column_values))

    if not column_means:
        return 0.0

    return float(np.mean(column_means))

def compute_average(acc_matrix: List[List[float]]) -> float:

    if not acc_matrix:
        return 0.0

    T = len(acc_matrix)
    column_means = []

    for j in range(T):

        column_values = []
        for i in range(T):
            if i < len(acc_matrix) and j < len(acc_matrix[i]):
                val = acc_matrix[i][j]
                if val is not None:
                    column_values.append(val)

        if column_values:
            column_means.append(np.mean(column_values))

    if not column_means:
        return 0.0

    return float(np.mean(column_means))

def analyze_train_info(train_info_path: str, verbose: bool = True) -> Dict[str, float]:

    acc_matrix, task_names = load_acc_matrix(train_info_path)

    if not acc_matrix:
        print(f"⚠️ acc_matrix is empty: {train_info_path}")
        return {"Last": 0.0, "Transfer": 0.0, "Average": 0.0}

    T = len(acc_matrix)

    last_val = compute_last(acc_matrix)
    transfer_val = compute_transfer(acc_matrix)
    average_val = compute_average(acc_matrix)

    if verbose:
        print("=" * 60)
        print(f"📊 Analysis of Continual Learning Metrics: {Path(train_info_path).name}")
        print("=" * 60)
        print(f"Number of tasks: {T}")
        print(f"Task list: {task_names}")
        print()

        print("Acc Matrix (%):")
        print("-" * 40)
        header = "      " + "".join([f"Task{j:<6}" for j in range(T)])
        print(header)
        for i, row in enumerate(acc_matrix):
            row_str = f"T{i}:   "
            for j in range(T):
                if j < len(row) and row[j] is not None:
                    row_str += f"{row[j]:>12.6f} "
                else:
                    row_str += "       -     "
            print(row_str)
        print("-" * 40)
        print()

        print("📈 Calculation results:")
        print(f"  • Last     = {last_val:.10f}  (Average of the last row)")
        print(f"  • Transfer = {transfer_val:.10f}  (Average of the mean of the upper triangle columns)")
        print(f"  • Average  = {average_val:.10f}  (Average of the mean of the columns)")
        print("=" * 60)

    return {
        "Last": last_val,
        "Transfer": transfer_val,
        "Average": average_val,
        "num_tasks": T,
        "task_names": task_names
    }

def compare_experiments(train_info_paths: List[str], exp_names: Optional[List[str]] = None) -> None:

    if exp_names is None:
        exp_names = [Path(p).parent.name for p in train_info_paths]

    results = []
    for path, name in zip(train_info_paths, exp_names):
        metrics = analyze_train_info(path, verbose=False)
        metrics["name"] = name
        results.append(metrics)

    print("\n" + "=" * 70)
    print("📊 Experiment comparison")
    print("=" * 70)
    print(f"{'Experiment name':<30} {'Last':<18} {'Transfer':<18} {'Average':<18}")
    print("-" * 90)

    for r in results:
        print(f"{r['name']:<30} {r['Last']:>16.10f} {r['Transfer']:>17.10f} {r['Average']:>17.10f}")

    print("=" * 90)

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python analyze_train_info.py <train_info.json path> [train_info2.json ...]")
        print()
        print("Example:")
        print("  python analyze_train_info.py baseline/none/train_info.json")
        print("  python analyze_train_info.py exp1/train_info.json exp2/train_info.json")
        sys.exit(1)

    if len(sys.argv) == 2:

        analyze_train_info(sys.argv[1], verbose=True)
    else:

        compare_experiments(sys.argv[1:])
