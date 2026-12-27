import argparse
from typing import Any, Dict

def create_train_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(description="Multi-task Continual Learning Training")

    parser.add_argument("--task_name", type=str, required=True,
                       choices=["mabsa", "masc", "mate", "mner"],
                       help="Name of the new task to train")
    parser.add_argument("--session_name", type=str, required=True,
                       help="Name or ID for this training session")
    parser.add_argument("--head_key", type=str, default=None,
                       help="Unique key for task header; if true, it will default to session_name, which can be used for multiple sessions to share the same header.")
    parser.add_argument("--train_info_json", type=str, required=True,
                       help="Path to record train info (tasks, data, metrics, etc.)")
    parser.add_argument("--pretrained_model_path", type=str, default="",
                       help="Path to a pretrained model to continue training")
    parser.add_argument("--output_model_path", type=str, required=True,
                       help="Output model path")

    parser.add_argument("--data_dir", type=str, required=True,
                       help="Data directory")
    parser.add_argument("--dataset_name", type=str, required=True,
                       help="Dataset name")
    parser.add_argument("--train_text_file", type=str, default="",
                       help="Train text file path")
    parser.add_argument("--test_text_file", type=str, default="",
                       help="Test text file path")
    parser.add_argument("--dev_text_file", type=str, default="",
                       help="Dev text file path")
    parser.add_argument("--image_dir", type=str, default="data/img",
                       help="Image directory")

    parser.add_argument("--text_model_name", type=str, default="microsoft/deberta-v3-base",
                       help="Text model name")
    parser.add_argument("--image_model_name", type=str, default="google/vit-base-patch16-224-in21k",
                       help="Image model name")
    parser.add_argument("--fusion_strategy", type=str, default="concat",
                       choices=["concat", "multi_head_attention", "add"],
                       help="Multimodal fusion strategy")
    parser.add_argument("--num_heads", type=int, default=8,
                       help="Number of attention heads")
    parser.add_argument("--mode", type=str, default="multimodal",
                       choices=["text_only", "multimodal", "image_only"],
                       help="Model mode")
    parser.add_argument("--hidden_dim", type=int, default=768,
                       help="Hidden dimension")
    parser.add_argument("--dropout_prob", type=float, default=0.3,
                       help="Dropout probability in Full_Model")
    parser.add_argument("--num_labels", type=int, default=-1,
                       help="Number of labels (auto-detect if -1)")

    parser.add_argument("--use_crf", type=int, default=1,
                       help="Use CRF layer for sequence labeling (1=True, 0=False, default=1)")

    parser.add_argument("--epochs", type=int, default=20,
                       help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-5,
                       help="Learning rate for text encoder")
    parser.add_argument("--crf_lr", type=float, default=1e-3,
                       help="Learning rate for CRF layer")
    parser.add_argument("--adapter_lr", type=float, default=1e-3,
                       help="Learning rate for MoE adapter/experts (default: 1e-3). Used when cmmg=1 or use_cmoe_cl=1")
    parser.add_argument("--weight_decay", type=float, default=1e-5,
                       help="Weight decay (L2 regularization)")
    parser.add_argument("--step_size", type=int, default=0,
                       help="StepLR step size (<=0 to disable)")
    parser.add_argument("--gamma", type=float, default=0.5,
                       help="LR scheduler gamma for StepLR")
    parser.add_argument("--lr_scheduler", type=str, default="linear",
                       choices=["linear", "step", "none"],
                       help="Type of LR scheduler to use")
    parser.add_argument("--warmup_ratio", type=float, default=0.1,
                       help="Warmup ratio for linear scheduler (0 to disable)")
    parser.add_argument("--patience", type=int, default=5,
                       help="Patience for early stopping")
    parser.add_argument("--num_workers", type=int, default=4,
                       help="Number of workers for data loading")
    parser.add_argument("--save_checkpoints", type=int, default=0,
                       help="Set to 1 to keep checkpoint files (skip cleanup step)")
    parser.add_argument("--debug_samples", type=int, default=0,
                       help="Number of dev samples to dump gold/pred spans for debugging")

    parser.add_argument("--cmmg", type=int, default=0,
                       help="Whether to use Task-Aware PECL (Our Proposed Method)")
    parser.add_argument("--ta_moe_top_k", type=int, default=3,
                       help="Number of experts to activate in TA_MOE router (default: 3)")
    parser.add_argument("--ta_moe_num_experts", type=int, default=24,
                       help="Number of experts in TA_MoE text encoder (default: 24)")
    parser.add_argument("--rb_moe_top_k", type=int, default=3,
                       help="Number of experts to activate in CrossModalAdapter (default: 3)")
    parser.add_argument("--rb_moe_num_experts", type=int, default=15,
                       help="Number of experts in ResidualBridge/CrossModalAdapter (default: 24)")

    parser.add_argument("--ta_moe", type=int, default=1,
                       help="Use MoE adapter experts in bridge (default: 1). 0=skip adapter experts")
    parser.add_argument("--rb_moe", type=int, default=1,
                       help="Use residual connection: output = text + gate*adapter(fusion) (default: 1). 0=no residual")
    parser.add_argument("--rb_gate_init", type=float, default=0.0,
                       help="Initial value for residual gate (default: 0.0, gradually increases)")
    parser.add_argument("--use_cmoe_cl", type=int, default=1,
                       help="Use CMMG (default: 1, set to 0 to disable)")
    parser.add_argument("--disable_expert_freeze", type=int, default=0,
                       help="[DEPRECATED] Disable ALL expert freezing. Use disable_encoder_freeze/disable_bridge_freeze instead.")

    parser.add_argument("--disable_encoder_moe", type=int, default=0,
                       help="Ablation: Disable MoE-Adapter in encoder, use single LoRA instead (0=MoE, 1=LoRA)")
    parser.add_argument("--disable_encoder_freeze", type=int, default=0,
                       help="Ablation: Disable encoder expert freezing (0=freeze, 1=no freeze)")
    parser.add_argument("--disable_bridge_freeze", type=int, default=0,
                       help="Ablation: Disable bridge expert freezing (0=freeze, 1=no freeze)")
    parser.add_argument("--share_router_gate", type=int, default=0,
                       help="Ablation: Share single gate across all tasks (0=per-task gate, 1=shared gate)")
    parser.add_argument("--allow_forward_transfer", type=int, default=1,
                       help="Expert routing mode: 0=strict isolation (exclude other tasks' experts), 1=forward transfer (frozen experts can be routed but not updated)")

    parser.add_argument("--graph_smooth", type=int, default=0,
                       help="Whether to use label graph")
    parser.add_argument("--graph_tau", type=float, default=0.5,
                       help="Tau for label graph")

    parser.add_argument("--log_file", type=str, default=None,
                       help="Log file path")

    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility (default: 42)")

    parser.add_argument("--task_config_file", type=str, default=None,
                       help="Task configuration file for zero-shot evaluation")

    return parser

def validate_args(args: argparse.Namespace) -> None:

    valid_tasks = ["mabsa", "masc", "mate", "mner"]
    if args.task_name not in valid_tasks:
        raise ValueError(f"Invalid task_name: {args.task_name}. Must be one of {valid_tasks}")

    valid_fusion = ["concat", "multi_head_attention", "add"]
    if args.fusion_strategy not in valid_fusion:
        raise ValueError(f"Invalid fusion_strategy: {args.fusion_strategy}. Must be one of {valid_fusion}")

    valid_modes = ["text_only", "multimodal", "image_only"]
    if args.mode not in valid_modes:
        raise ValueError(f"Invalid mode: {args.mode}. Must be one of {valid_modes}")

    cl_methods = [
        args.cmmg,
    ]

    method_names = [
        "CMMG",
    ]

    assert len(cl_methods) == len(method_names), f"Length mismatch: methods={len(cl_methods)}, names={len(method_names)}"

    active_methods = [i for i, method in enumerate(cl_methods) if method]

    if len(active_methods) > 1:
        active_names = [method_names[i] for i in active_methods]
        print(f"Warning: Multiple continual learning methods active: {active_names}")

def get_default_args() -> Dict[str, Any]:

    parser = create_train_parser()
    args = parser.parse_args([])
    return vars(args)

def parse_train_args() -> argparse.Namespace:

    parser = create_train_parser()
    args = parser.parse_args()
    validate_args(args)
    return args
