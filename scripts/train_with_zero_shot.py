import json
import argparse
import sys
import torch
import torch.multiprocessing as mp
import glob
import os
from pathlib import Path
from typing import Dict, List, Any

mp.set_sharing_strategy('file_system')

from modules.train_refactored import train
from modules.parser import create_train_parser, validate_args
from utils.logger import setup_logger
from utils.seed import set_seed

def load_task_config(config_file: str) -> Dict[str, Any]:

    with open(config_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def cleanup_experiment_files(config: Dict[str, Any], global_params: Dict[str, Any]):

    try:
        save_checkpoints = global_params.get("save_checkpoints", False)
        if save_checkpoints:
            print("="*60)
            print("🧹 Skip clean：save_checkpoints=1，save all .pt")
            print("="*60 + "\n")
            return

        print("="*60)
        print("🧹 Star clean...")
        print("="*60)

        model_path = global_params.get("output_model_path", "")
        if not model_path:
            print("⚠️  Not found model path, skip clean")
            return

        model_file = Path(model_path)
        base_name = model_file.stem
        checkpoint_dir = model_file.parent

        print(f"📝 Model name: {base_name}")
        print(f"📁 Checkpoint directory: {checkpoint_dir}")

        patterns_to_handle = [
            f"{base_name}.pt",
            f"{base_name}_*.pt",
            f"model_{base_name}*.pt",
            f"*{base_name}_task_heads.pt",
        ]

        processed_count = 0

        for pattern in patterns_to_handle:
            full_pattern = os.path.join(checkpoint_dir, pattern)
            matching_files = glob.glob(full_pattern)

            for file_path in matching_files:
                file_name = os.path.basename(file_path)

                if base_name in file_name:
                    try:
                        os.remove(file_path)
                        print(f"  ✓ Delete: {file_name}")
                        processed_count += 1
                    except Exception as del_err:
                        print(f"  ✗ Delete failed: {file_name} ({del_err})")

        print(f"\n✅ Clean completed: Delete {processed_count} files")
        print("="*60 + "\n")

    except Exception as e:
        print(f"❌ Clean error: {e}")
        import traceback
        traceback.print_exc()
        print("="*60 + "\n")

def _build_args(task_config: Dict[str, Any], global_params: Dict[str, Any], pretrained_model_path: str) -> argparse.Namespace:

    parser = create_train_parser()
    defaults = {action.dest: action.default for action in parser._actions if action.dest != "help"}
    args_dict = defaults.copy()

    def update_from(source: Dict[str, Any]):
        for k, v in source.items():
            if k in args_dict:
                args_dict[k] = v

    update_from(global_params)
    update_from(task_config)

    args_dict["task_name"] = task_config["task_name"]
    args_dict["session_name"] = task_config["session_name"]
    args_dict["head_key"] = task_config.get("head_key", task_config["session_name"])
    args_dict["task_config_file"] = global_params.get("task_config_file", "")
    args_dict["train_info_json"] = global_params["train_info_json"]
    args_dict["output_model_path"] = task_config.get("output_model_path", global_params.get("output_model_path"))
    args_dict["pretrained_model_path"] = task_config.get("pretrained_model_path", pretrained_model_path)
    args_dict["data_dir"] = global_params.get("data_dir", args_dict.get("data_dir"))
    args_dict["dataset_name"] = global_params.get("dataset_name", args_dict.get("dataset_name"))
    args_dict["num_workers"] = global_params.get("num_workers", args_dict.get("num_workers", 4))
    args_dict["image_dir"] = global_params.get("image_dir", args_dict.get("image_dir", "data/img"))

    args = argparse.Namespace(**args_dict)
    validate_args(args)
    return args

def run_single_task(task_config: Dict[str, Any], global_params: Dict[str, Any],
                   task_idx: int, total_tasks: int, pretrained_model_path: str = "", all_tasks: List[Dict[str, Any]] = []) -> str:

    print(f"Running task {task_idx + 1}/{total_tasks}: {task_config['task_name']} ({task_config['session_name']})")

    args = _build_args(task_config, global_params, pretrained_model_path)

    print(f"Task parameters:")
    print(f"  Task: {args.task_name}")
    print(f"  Session: {args.session_name}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")

    logger = setup_logger(args=args)

    try:

        best_metrics = train(args, logger, all_tasks=all_tasks)
        print(f"Task {task_idx + 1} completed successfully")
        print(f"Best metrics: {best_metrics}")
        return args.output_model_path
    except Exception as e:
        print(f"Task {task_idx + 1} failed with error: {e}")
        raise

def main():
    set_seed(42)

    parser = argparse.ArgumentParser(description="Continual Learning Training Script (Supports 0-shot detection)")
    parser.add_argument("--config", type=str, required=True, default="scripts/task_config.json",
                       help="Path to task configuration file")
    parser.add_argument("--start_task", type=int, default=0,
                       help="Start task index (0-based)")
    parser.add_argument("--end_task", type=int, default=8,
                       help="End task index (0-based, not included)")

    args = parser.parse_args()

    print(f"Loading task configuration from: {args.config}")
    config = load_task_config(args.config)

    tasks = config["tasks"]
    global_params = config["global_params"]
    global_params["task_config_file"] = args.config

    global_params["kaggle_mode"] = config.get("kaggle_mode", global_params.get("kaggle_mode", False))

    start_idx = args.start_task
    end_idx = args.end_task if args.end_task is not None else len(tasks)

    end_idx = min(end_idx, len(tasks))

    print(f"Total tasks: {len(tasks)}")
    print(f"Running tasks: {start_idx + 1} to {end_idx} (requested: {args.end_task})")

    if "env" in config:
        print(f"Environment: {config['env']}")
    if "strategy" in config:
        print(f"Strategy: {config['strategy']}")
    if "mode_suffix" in config:
        print(f"Mode: {config['mode_suffix']}")
    if "dataset" in config:
        print(f"Dataset: {config['dataset']}")

    Path(global_params["train_info_json"]).parent.mkdir(parents=True, exist_ok=True)
    Path(global_params["output_model_path"]).parent.mkdir(parents=True, exist_ok=True)

    pretrained_model_path = ""
    for i in range(start_idx, end_idx):
        task_config = tasks[i]

        model_path = run_single_task(task_config, global_params, i, len(tasks), pretrained_model_path, all_tasks=tasks)

        pretrained_model_path = model_path

        print(f"Completed task {i + 1}/{len(tasks)}: {task_config['task_name']}")
        print(f"Model saved to: {model_path}")
        print("-" * 50)

    print("\n" + "="*80)
    print("✅ All tasks training completed!")
    print("="*80)
    print(f"Final model: {pretrained_model_path}")
    print(f"Training info: {global_params['train_info_json']}")

    try:
        print("\n" + "="*80)
        print("🖼️ Image-Only Evaluation (only using image features)")
        print("="*80)

        from modules.evaluate import evaluate_image_only
        from modules.train_utils import load_train_info, save_train_info
        import torch
        import json
        import os

        train_info_path = global_params['train_info_json']
        with open(train_info_path, 'r', encoding='utf-8') as f:
            train_info = json.load(f)

        has_masc = any(
            session.get("task_name") == "masc" and
            session.get("args", {}).get("mode", "multimodal") == "multimodal"
            for session in train_info.get("sessions", [])
        )

        image_only_results = {}

        if not has_masc:
            print("⏭️ Skip Image-Only evaluation: no multimodal MASC task")
        else:

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            last_task = tasks[-1]
            last_args = _build_args(last_task, global_params, pretrained_model_path)

            from modules.train_utils import create_model
            from utils.logger import setup_logger

            temp_logger = setup_logger(args=last_args)
            full_model = create_model(last_args, str(device), logger=temp_logger)

            checkpoint = torch.load(pretrained_model_path, map_location=device)

            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                full_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            else:
                full_model.load_state_dict(checkpoint, strict=False)
            full_model.to(device)
            full_model.eval()

            if hasattr(full_model, 'load_task_heads'):
                task_heads_path = pretrained_model_path.replace('.pt', '_task_heads.pt')
                if os.path.exists(task_heads_path):
                    full_model.load_task_heads(task_heads_path, str(device), logger=temp_logger)
                    print(f"  ✓ Task heads loaded successfully")

            import logging
            logger = logging.getLogger("image_only_eval")
            if not logger.handlers:

                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter('%(message)s'))
                logger.addHandler(handler)
                logger.setLevel(logging.INFO)

            image_only_results = evaluate_image_only(
                model=full_model,
                args=last_args,
                device=device,
                train_info=train_info,
                logger=logger
            )

        if image_only_results:
            train_info["image_only_evaluation"] = image_only_results
            with open(train_info_path, 'w', encoding='utf-8') as f:
                json.dump(train_info, f, indent=2, ensure_ascii=False)
            print("✅ Image-Only evaluation completed and saved to train_info.json")
        else:
            print("⚠️ Image-Only evaluation has no results (no MASC task found)")

    except Exception as e:
        print(f"⚠️ Image-Only evaluation failed: {e}")
        import traceback
        traceback.print_exc()

    try:
        print("\n" + "="*80)
        print("📊 Generate CMoE visualization charts (expert activation heatmaps, routing state charts, etc.)")
        print("="*80)

        from CMMG.visualization import CMoEVisualizer
        import os

        train_info_path = global_params['train_info_json']
        output_dir = os.path.dirname(train_info_path)
        viz_data_path = os.path.join(output_dir, 'cmoe_viz_data.json')

        print(f"   train_info_path: {train_info_path}")
        print(f"   output_dir: {output_dir}")
        print(f"   viz_data_path: {viz_data_path}")

        if os.path.exists(viz_data_path):
            print(f"   ✓ cmoe_viz_data.json exists")

            viz = CMoEVisualizer.from_train_info_path(train_info_path)
            print(f"   ✓ CMoEVisualizer created successfully, save_dir={viz.save_dir}")

            viz.load_data(viz_data_path)
            print(f"   ✓ Data loaded successfully")

            print(f"   - Task count: {len(viz.task_names)}, list: {viz.task_names}")
            print(f"   - expert_activation_history: {len(viz.expert_activation_history)} items")
            print(f"   - router_gate_history: {len(viz.router_gate_history)} items")
            print(f"   - gate_value_history: {len(viz.gate_value_history)} items")
            print(f"   - frozen_experts_history: {len(viz.frozen_experts_history)} items")

            if not viz.task_names:
                print("   ⚠️ No task data, cannot generate charts")
            else:
                print("   Start plotting...")
                figures = viz.plot_all(save_prefix='cmoe')
                print(f"   ✓ plot_all returns {len(figures)} charts")

                for name, fig in figures.items():
                    actual_path = viz.save_dir / f'cmoe_{name}.png'
                    print(f"      {name}: {actual_path}")

                    if os.path.exists(actual_path):
                        print(f"         ✓ File exists, size: {os.path.getsize(actual_path)} bytes")
                    else:
                        print(f"         ✗ File does not exist!")

                if figures:
                    print("\n✅ CMoE visualization charts generated successfully!")
                else:
                    print("\n⚠️ figures is empty, possible reasons:")
                    print("   - expert_activation_history is empty")
                    print("   - router_gate_history is empty")
                    print("   - gate_value_history is empty")
                    print("   - frozen_experts_history is empty")
        else:
            print(f"   ⚠️ cmoe_viz_data.json does not exist")
            print(f"   Check files in directory: {os.listdir(output_dir) if os.path.exists(output_dir) else 'output_dir does not exist'}")
            print("   Possible reasons:")
            print("   1. Not enabled CMMG mode (--cmmg)")
            print("   2. CMoEVisualizer initialization failed during training")
            print("   3. save_data call exception")

    except Exception as e:
        print(f"⚠️ CMoE visualization failed: {e}")
        import traceback
        traceback.print_exc()

    try:
        print("\n" + "="*80)
        print("📊 Automatically draw continuous learning heatmaps")
        print("="*80)

        from utils.plot import plot_accuracy_matrix_from_train_info
        import json
        import os

        train_info_path = global_params['train_info_json']
        output_dir = os.path.dirname(train_info_path)

        if os.path.exists(train_info_path):

            with open(train_info_path, 'r', encoding='utf-8') as f:
                train_info = json.load(f)

            train_info_basename = os.path.basename(train_info_path)
            config_id = train_info_basename.replace('train_info_', '').replace('.json', '')

            print("\n1. Drawing Accuracy (Acc) heatmap...")
            if 'acc_matrix' in train_info and train_info['acc_matrix']:
                acc_save_path = os.path.join(output_dir, f'accuracy_heatmap_{config_id}.png')
                plot_accuracy_matrix_from_train_info(
                    train_info_path=train_info_path,
                    output_path=acc_save_path,
                    show_values=True,
                    metric='acc'
                )
                print(f"   ✓ Accuracy heatmaps: {acc_save_path}")
            else:
                print("   ⚠️ acc_matrix does not exist or is empty")

            print("\n2. Drawing Chunk F1 (Span F1) heatmaps...")
            if 'chunk_f1_matrix' in train_info and train_info['chunk_f1_matrix']:
                chunk_f1_save_path = os.path.join(output_dir, f'chunk_f1_heatmap_{config_id}.png')
                plot_accuracy_matrix_from_train_info(
                    train_info_path=train_info_path,
                    output_path=chunk_f1_save_path,
                    show_values=True,
                    metric='chunk_f1'
                )
                print(f"   ✓ Chunk F1 heatmaps: {chunk_f1_save_path}")
            else:
                print("   ⚠️ chunk_f1_matrix does not exist or is empty")

            print("\n3. Drawing Token Micro F1 (no O) heatmap...")
            if 'token_micro_f1_no_o_matrix' in train_info and train_info['token_micro_f1_no_o_matrix']:
                token_f1_save_path = os.path.join(output_dir, f'token_micro_f1_heatmap_{config_id}.png')
                plot_accuracy_matrix_from_train_info(
                    train_info_path=train_info_path,
                    output_path=token_f1_save_path,
                    show_values=True,
                    metric='token_micro_f1_no_o'
                )
                print(f"   ✓ Token Micro F1 heatmaps: {token_f1_save_path}")
            else:
                print("   ⚠️ token_micro_f1_no_o_matrix does not exist or is empty")

            print("\n✅ Heatmaps drawn successfully!")
        else:
            print(f"⚠️ train_info file does not exist: {train_info_path}")

    except Exception as e:
        print(f"⚠️ Failed to draw heatmaps: {e}")
        import traceback
        traceback.print_exc()

    try:
        print("\n" + "="*80)
        print("📈 Calculate continuous learning metrics (Last, Transfer, Average)")
        print("="*80)

        from continual.metrics import ContinualMetrics
        import json

        train_info_path = global_params['train_info_json']

        if os.path.exists(train_info_path):

            with open(train_info_path, 'r', encoding='utf-8') as f:
                train_info = json.load(f)

            cm = ContinualMetrics()
            cm.acc_matrix = train_info.get('acc_matrix', [])
            cm.chunk_f1_matrix = train_info.get('chunk_f1_matrix', [])
            cm.token_micro_f1_no_o_matrix = train_info.get('token_micro_f1_no_o_matrix', [])

            task_num_classes = []
            for task in tasks:
                task_name = task.get('task_name', '').lower()
                if 'masc' in task_name:
                    task_num_classes.append(3)
                elif 'mate' in task_name:
                    task_num_classes.append(3)
                elif 'mner' in task_name:
                    task_num_classes.append(9)
                elif 'mabsa' in task_name:
                    task_num_classes.append(7)
                else:
                    task_num_classes.append(3)

            metrics_summary = {}

            for metric_type in ['acc', 'chunk_f1', 'token_micro_f1_no_o']:
                last_val = cm.get_last(matrix_type=metric_type)
                transfer_val = cm.get_transfer(matrix_type=metric_type)
                average_val = cm.get_average(matrix_type=metric_type)

                if last_val is not None:
                    metrics_summary[f'{metric_type}_last'] = last_val
                    metrics_summary[f'{metric_type}_transfer'] = transfer_val
                    metrics_summary[f'{metric_type}_average'] = average_val

                    print(f"\n{metric_type.upper()}:")
                    print(f"  • Last     = {last_val:.4f}")
                    print(f"  • Transfer = {transfer_val:.4f}" if transfer_val else "  • Transfer = N/A")
                    print(f"  • Average  = {average_val:.4f}" if average_val else "  • Average  = N/A")

            train_info['metrics_summary'] = metrics_summary

            with open(train_info_path, 'w', encoding='utf-8') as f:
                json.dump(train_info, f, indent=2, ensure_ascii=False)

            print(f"\n✅ Metrics saved to: {train_info_path}")
        else:
            print(f"⚠️ train_info file does not exist: {train_info_path}")

    except Exception as e:
        print(f"⚠️ Failed to calculate metrics: {e}")
        import traceback
        traceback.print_exc()

    cleanup_experiment_files(config, global_params)

if __name__ == "__main__":
    main()
