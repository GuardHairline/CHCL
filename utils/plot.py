import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def plot_acc_matrix(acc_matrix, sessions, base_name, metric_suffix=''):

    n = len(acc_matrix)
    matrix = np.full((n, n), np.nan)
    for i, row in enumerate(acc_matrix):

        matrix[i, :len(row)] = [v if v is not None else np.nan for v in row]

    plt.figure(figsize=(6, 5))
    im = plt.imshow(matrix, cmap='viridis', interpolation='nearest')
    plt.title('Accuracy Matrix')

    session_names = [s["session_name"] for s in sessions][:n]
    plt.xticks(ticks=np.arange(n), labels=session_names, rotation=45)
    plt.yticks(ticks=np.arange(n), labels=session_names)
    plt.xlabel('Test Task Index')
    plt.ylabel('Train Task Index')
    plt.colorbar(im, label='Accuracy (%)')

    for i in range(n):
        for j in range(n):
            if not np.isnan(matrix[i, j]):

                replay_sessions = sessions[i].get("details", {}).get("replay_sessions", [])

                test_session_name = sessions[j].get("session_name", "")

                if test_session_name in replay_sessions:
                    text_str = f"{matrix[i, j]:.1f}*"
                else:
                    text_str = f"{matrix[i, j]:.1f}"
                plt.text(j, i, text_str, ha="center", va="center", color="white", fontsize=10)
    plt.tight_layout()

    os.makedirs("checkpoints/figures", exist_ok=True)

    image_name = f"{base_name}_acc_matrix{metric_suffix}.png"
    image_path = os.path.join("checkpoints/figures", image_name)

    plt.savefig(image_path)

    plt.show()

def plot_final_metrics(sessions, base_name):

    task_indices = []
    AA = []
    AIA = []
    FM = []
    BWT = []

    for idx, session in enumerate(sessions):
        final_metrics = session.get("final_metrics", {})

        if final_metrics:
            task_indices.append(idx + 1)
            AA.append(final_metrics.get("AA", np.nan))
            AIA.append(final_metrics.get("AIA", np.nan))
            FM.append(final_metrics.get("FM", np.nan))
            BWT.append(final_metrics.get("BWT", np.nan))

    if not task_indices:
        print("No valid final_metrics data found.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(task_indices, AA, marker='o', label='AA')
    plt.plot(task_indices, AIA, marker='o', label='AIA')
    plt.plot(task_indices, FM, marker='o', label='FM')
    plt.plot(task_indices, BWT, marker='o', label='BWT')
    plt.title('Continual Learning Metrics over Tasks')
    plt.xlabel('Task Index')
    plt.ylabel('Metric Value')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    image_name = f"{base_name}_continual_learning_metrics.png"
    image_path = os.path.join("checkpoints/figures", image_name)

    plt.savefig(image_path)
    plt.show()

def plot_acc_matrix_from_config(config_file_path, train_info_file_path, save_dir="checkpoints/acc_matrix",
                               plot_all_metrics=True):

    print("\n" + "="*60)
    print("📊 Start plotting accuracy matrix...")
    print("="*60)

    try:

        if not os.path.exists(train_info_file_path):
            print(f"⚠️  Warning: Training info file not found: {train_info_file_path}")
            return None

        with open(train_info_file_path, 'r', encoding='utf-8') as f:
            train_info = json.load(f)

        acc_matrix = train_info.get("acc_matrix", [])
        chunk_f1_matrix = train_info.get("chunk_f1_matrix", [])
        token_micro_f1_no_o_matrix = train_info.get("token_micro_f1_no_o_matrix", [])
        sessions = train_info.get("sessions", [])

        if not acc_matrix or not sessions:
            print("⚠️  Warning: train_info does not contain acc_matrix or sessions data")
            return None

        config_name = Path(config_file_path).stem

        os.makedirs(save_dir, exist_ok=True)

        output_files = []

        matrices_to_plot = [
            ("acc", acc_matrix, "Default (Acc)"),
        ]

        if plot_all_metrics:
            if chunk_f1_matrix:
                matrices_to_plot.append(("chunk_f1", chunk_f1_matrix, "Chunk-level F1"))
            if token_micro_f1_no_o_matrix:
                matrices_to_plot.append(("token_micro_f1_no_o", token_micro_f1_no_o_matrix, "Token Micro F1 (no O)"))

        for metric_key, matrix_data, metric_name in matrices_to_plot:
            print(f"\n📈 Plotting {metric_name} heatmap...")

            suffix = "" if metric_key == "acc" else f"_{metric_key}"
            output_file = os.path.join(save_dir, f"{config_name}_acc_matrix{suffix}.png")

            n = len(matrix_data)
            matrix = np.full((n, n), np.nan)
            for i, row in enumerate(matrix_data):

                matrix[i, :len(row)] = [v if v is not None else np.nan for v in row]

            plt.figure(figsize=(8, 7))
            im = plt.imshow(matrix, cmap='viridis', interpolation='nearest', vmin=0, vmax=100)
            plt.title(f'{metric_name} Matrix\n{config_name}', fontsize=14, fontweight='bold')

            session_names = [s["session_name"] for s in sessions][:n]
            plt.xticks(ticks=np.arange(n), labels=session_names, rotation=45, ha='right')
            plt.yticks(ticks=np.arange(n), labels=session_names)
            plt.xlabel('Test Task', fontsize=12)
            plt.ylabel('Train Task', fontsize=12)

            cbar = plt.colorbar(im, label=f'{metric_name} (%)')

            for i in range(n):
                for j in range(n):
                    if not np.isnan(matrix[i, j]):

                        replay_sessions = sessions[i].get("details", {}).get("replay_sessions", [])
                        test_session_name = sessions[j].get("session_name", "")

                        if test_session_name in replay_sessions:
                            text_str = f"{matrix[i, j]:.1f}*"
                        else:
                            text_str = f"{matrix[i, j]:.1f}"

                        text_color = "white" if matrix[i, j] < 50 else "black"
                        plt.text(j, i, text_str, ha="center", va="center",
                                color=text_color, fontsize=10, fontweight='bold')

            plt.tight_layout()
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            plt.close()

            output_files.append(output_file)

            print(f"✅ {metric_name} heatmap saved: {output_file}")
            print(f"   Number of tasks: {n}")
            print(f"   Average accuracy: {np.nanmean(matrix):.2f}%")

        print(f"\n📈 Final continual learning metrics summary:")
        print(f"   Configuration file: {config_file_path}")

        if sessions and "final_metrics" in sessions[-1]:
            fm = sessions[-1]["final_metrics"]

            if "continual_metrics" in fm:
                cm = fm["continual_metrics"]
                print(f"\n  📊 Default metrics (acc):")
                print(f"     AA: {cm.get('AA', 0):.2f}%, FM: {cm.get('FM', 0):.2f}%, BWT: {cm.get('BWT', 0):.2f}%")

            if "continual_metrics_chunk_f1" in fm:
                cm_chunk = fm["continual_metrics_chunk_f1"]
                print(f"\n  📊 Chunk-level F1:")
                print(f"     AA: {cm_chunk.get('AA', 0):.2f}%, FM: {cm_chunk.get('FM', 0):.2f}%, BWT: {cm_chunk.get('BWT', 0):.2f}%")

            if "continual_metrics_token_micro_f1_no_o" in fm:
                cm_token = fm["continual_metrics_token_micro_f1_no_o"]
                print(f"\n  📊 Token Micro F1 (no O):")
                print(f"     AA: {cm_token.get('AA', 0):.2f}%, FM: {cm_token.get('FM', 0):.2f}%, BWT: {cm_token.get('BWT', 0):.2f}%")

        print("="*60)
        return output_files

    except Exception as e:
        print(f"❌ Plotting failed: {e}")
        import traceback
        traceback.print_exc()
        print("="*60)
        return None

def plot_accuracy_matrix_from_train_info(
    train_info_path: str,
    output_path: str = None,
    metric: str = "acc",
    show_values: bool = True,
    cmap: str = "viridis",
    value_range = (0, 100),
):

    metric_alias = {
        "acc": ("acc_matrix", "Accuracy"),
        "chunk_f1": ("chunk_f1_matrix", "Chunk-level F1"),
        "token_micro_f1_no_o": ("token_micro_f1_no_o_matrix", "Token Micro F1 (no O)"),
    }

    metric_key, metric_title = metric_alias.get(metric, (metric, metric))

    if not os.path.exists(train_info_path):
        raise FileNotFoundError(f"train_info file not found: {train_info_path}")

    with open(train_info_path, "r", encoding="utf-8") as f:
        train_info = json.load(f)

    matrix_data = train_info.get(metric_key)
    sessions = train_info.get("sessions", [])

    if not matrix_data:
        raise ValueError(f"Metric '{metric_key}' not found or empty in {train_info_path}")
    if not sessions:
        raise ValueError(f"No 'sessions' information found in {train_info_path}")

    n = len(matrix_data)
    matrix = np.full((n, n), np.nan)

    for i, row in enumerate(matrix_data):
        if row is None:
            continue
        numeric_row = []
        for value in row:
            if value is None:
                numeric_row.append(np.nan)
            else:
                try:
                    numeric_row.append(float(value))
                except (TypeError, ValueError):
                    numeric_row.append(np.nan)
        matrix[i, :len(numeric_row)] = numeric_row

    if value_range is None:
        valid_values = matrix[~np.isnan(matrix)]
        if valid_values.size:
            vmin, vmax = float(np.min(valid_values)), float(np.max(valid_values))
        else:
            vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = value_range

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap=cmap, interpolation="nearest", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label=f"{metric_title} (%)")

    session_names = []
    for idx in range(n):
        if idx < len(sessions):
            session_names.append(sessions[idx].get("session_name", f"T{idx+1}"))
        else:
            session_names.append(f"T{idx+1}")

    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(session_names, rotation=45, ha="right")
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(session_names)
    ax.set_xlabel("Test Task")
    ax.set_ylabel("Train Task")
    ax.set_title(f"{metric_title} Matrix", fontsize=14, fontweight="bold")

    if show_values:
        for i in range(n):
            replay_sessions = []
            if i < len(sessions):
                replay_sessions = sessions[i].get("details", {}).get("replay_sessions", [])
            for j in range(n):
                value = matrix[i, j]
                if np.isnan(value):
                    continue
                if j < len(sessions):
                    test_session_name = sessions[j].get("session_name", "")
                else:
                    test_session_name = f"T{j+1}"
                value_str = f"{value:.1f}"
                if test_session_name in replay_sessions:
                    value_str += "*"

                if vmax - vmin > 0:
                    normalized = (value - vmin) / (vmax - vmin)
                else:
                    normalized = 0.0
                text_color = "white" if normalized < 0.5 else "black"
                ax.text(j, i, value_str, ha="center", va="center",
                        color=text_color, fontsize=10, fontweight="bold")

    fig.tight_layout()

    if output_path is None:
        base = Path(train_info_path)
        default_name = f"{base.stem}_{metric_key}_heatmap.png"
        output_path = str(base.with_name(default_name))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Heatmap saved to {output_path}")
    return output_path

def main():
    os.makedirs("checkpoints", exist_ok=True)

    json_file = "checkpoints/251022/train_info_twitter2015_none_t2m_seq1.json"
    base_name = os.path.splitext(os.path.basename(json_file))[0]
    with open(json_file, "r", encoding="utf-8") as f:
        train_info = json.load(f)

    acc_matrix = train_info.get("acc_matrix", [])
    sessions = train_info.get("sessions", [])

    plot_acc_matrix(acc_matrix, sessions, base_name)

    plot_final_metrics(sessions, base_name)

if __name__ == "__main__":
    main()
