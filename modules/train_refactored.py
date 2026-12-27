import os
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader

mp.set_sharing_strategy('file_system')

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import warnings
warnings.filterwarnings(
    "ignore",
    message=".*byte fallback option which is not implemented in the fast tokenizers.*",
    category=UserWarning,
    module="transformers.convert_slow_tokenizer"
)
warnings.filterwarnings(
    "ignore",
    message=".*TypedStorage is deprecated.*",
    category=UserWarning,
    module="torch._utils"
)

from datasets.get_dataset import get_dataset
from modules.evaluate import evaluate_single_task, evaluate_all_learned_tasks
from .train_utils import (
    load_train_info, create_model,
    create_session_info, save_train_info, create_optimizer,
    create_scheduler
)
from .training_loop import train_model
from .parser import parse_train_args
from continual.metrics import ContinualMetrics
from utils.logger import setup_logger
from utils.ensureFileExists import ensure_directory_exists
from utils.seed import set_seed
import json
import argparse

def train(args, logger, all_tasks=[]):
    seed = getattr(args, 'seed', 42)
    set_seed(seed)
    logger.info(f"✓ Random seed set to {seed} for reproducibility")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config_name = None
    if hasattr(args, 'task_config_file') and args.task_config_file:
        from pathlib import Path
        config_name = Path(args.task_config_file).stem
        logger.info(f"Configuration file name: {config_name}")

    ensure_directory_exists(args.train_info_json)
    ensure_directory_exists(args.output_model_path)

    logger.info(f"=== Start training for new task: {args.task_name} ===")

    train_info = load_train_info(args.train_info_json)
    old_sessions_count = len(train_info["sessions"])
    args.old_sessions_count = old_sessions_count
    logger.info(f"Previously learned sessions: {old_sessions_count}")

    task_config = None
    future_tasks = []
    if hasattr(args, 'task_config_file') and args.task_config_file:
        logger.info(f"Loading task configuration from: {args.task_config_file}")
        with open(args.task_config_file, 'r', encoding='utf-8') as f:
            task_config = json.load(f)

        current_task_idx = None
        for i, task in enumerate(task_config['tasks']):
            if task['task_name'] == args.task_name and task['session_name'] == args.session_name:
                current_task_idx = i
                break

        if current_task_idx is not None:

            future_tasks = task_config['tasks'][current_task_idx + 1:]
            logger.info(f"Found {len(future_tasks)} future tasks for zero-shot evaluation")
            for i, task in enumerate(future_tasks):
                logger.info(f"  Future task {i+1}: {task['task_name']} ({task['session_name']})")

    logger.info("Creating model")

    full_model = create_model(args, device, logger)

    if args.cmmg:
        try:

            use_cmoe_cl = getattr(args, 'use_cmoe_cl', 0)

            if use_cmoe_cl:
                logger.info("🌟 Enabling CMMG: Using NEW TaskAwareRouter + ResidualBridge Implementation")

                logger.info("=" * 60)
                logger.info("🔍 [DIAGNOSTIC] State BEFORE CMoEWrapper creation:")
                pre_wrapper_keys = list(full_model.state_dict().keys())
                pre_moe_keys = [k for k in pre_wrapper_keys if any(x in k for x in ['adapter', 'expert', 'router', 'patched_layers'])]
                logger.info(f"  Model has {len(pre_wrapper_keys)} total keys, {len(pre_moe_keys)} MoE-related keys")
                if pre_moe_keys:
                    logger.info(f"  ⚠️ MoE keys BEFORE wrapper (first 5): {pre_moe_keys[:5]}")
                else:
                    logger.info(f"  ✅ No MoE keys before wrapper (this is expected)")
                logger.info("=" * 60)

                from CMMG.wrapper import CMoEWrapper
                full_model.base_model = CMoEWrapper(full_model.base_model, args)
                logger.info("✅ CMMG wrapper initialized (TaskAwareRouter + ResidualBridge)")

                if args.pretrained_model_path and os.path.exists(args.pretrained_model_path):
                    logger.info("=" * 60)
                    logger.info("🔧 [FIX] Reloading MoE parameters after wrapper creation...")
                    checkpoint = torch.load(args.pretrained_model_path, map_location=device)

                    moe_params = {}
                    for key, value in checkpoint.items():

                        if any(x in key for x in ['adapter', 'expert', 'router', 'patched_layers', 'residual_bridge']):
                            moe_params[key] = value

                    if moe_params:
                        logger.info(f"  Found {len(moe_params)} MoE parameters in checkpoint")

                        pre_load_hash = None
                        try:
                            first_expert_key = [k for k in moe_params.keys() if 'expert_0' in k and 'lora_A' in k][0]
                            import hashlib
                            pre_load_hash = hashlib.sha256(
                                full_model.state_dict()[first_expert_key].cpu().numpy().tobytes()
                            ).hexdigest()[:16]
                        except:
                            pass

                        missing, unexpected = full_model.load_state_dict(moe_params, strict=False)
                        loaded_count = len(moe_params) - len(unexpected)
                        logger.info(f"  ✅ Loaded {loaded_count} MoE parameters")
                        if missing:
                            logger.debug(f"  Missing keys (expected): {len(missing)}")
                        if unexpected:
                            logger.warning(f"  ⚠️ Unexpected keys: {unexpected[:5]}")

                        try:
                            post_load_hash = hashlib.sha256(
                                full_model.state_dict()[first_expert_key].cpu().numpy().tobytes()
                            ).hexdigest()[:16]
                            checkpoint_hash = hashlib.sha256(
                                moe_params[first_expert_key].cpu().numpy().tobytes()
                            ).hexdigest()[:16]

                            if post_load_hash == checkpoint_hash:
                                logger.info(f"  ✅ Verification: expert_0 hash matches checkpoint")
                            else:
                                logger.error(f"  ❌ Verification FAILED: hash mismatch!")
                                logger.error(f"     Checkpoint: {checkpoint_hash}")
                                logger.error(f"     Loaded:     {post_load_hash}")

                            if pre_load_hash and pre_load_hash != post_load_hash:
                                logger.info(f"  📊 Hash changed: {pre_load_hash} → {post_load_hash}")
                        except Exception as e:
                            logger.debug(f"  Could not verify hash: {e}")
                    else:
                        logger.info("  ℹ️ No MoE parameters in checkpoint (first task)")
                    logger.info("=" * 60)

                logger.info("=" * 60)
                logger.info("🔍 [DIAGNOSTIC] State AFTER CMoEWrapper creation:")
                post_wrapper_keys = list(full_model.state_dict().keys())
                post_moe_keys = [k for k in post_wrapper_keys if any(x in k for x in ['adapter', 'expert', 'router', 'patched_layers'])]
                logger.info(f"  Model now has {len(post_wrapper_keys)} total keys, {len(post_moe_keys)} MoE-related keys")
                if post_moe_keys:
                    logger.info(f"  ✅ MoE keys AFTER wrapper (first 10): {post_moe_keys[:10]}")

                    try:
                        first_expert_key = [k for k in post_moe_keys if 'expert_0' in k and 'lora_A' in k][0]
                        import hashlib
                        param = full_model.state_dict()[first_expert_key]
                        param_hash = hashlib.sha256(param.cpu().numpy().tobytes()).hexdigest()[:16]
                        logger.info(f"  📊 Hash of {first_expert_key}: {param_hash}")
                    except Exception as e:
                        logger.debug(f"  Could not compute expert hash: {e}")
                logger.info("=" * 60)

            else:
                logger.info("🌟 Enabling CMMG: Using Original PureDynamicRouter Implementation")
                from continual.ta_pecl.model_wrapper import cmmg_ModelWrapper
                full_model.base_model = cmmg_ModelWrapper(full_model.base_model, args)
                logger.info("✅ CMMG wrapper initialized (PureDynamicRouter)")

            full_model.to(device)
            logger.info(f"✅ Model moved to {device}")

            if args.pretrained_model_path:
                cl_state_path = args.pretrained_model_path.replace('.pt', '_cl_state.json')
                if hasattr(full_model.base_model, 'restore_cl_state'):
                    if full_model.base_model.restore_cl_state(cl_state_path):
                        logger.info(f"✅ CL state restored from {cl_state_path}")

                        logger.info("=" * 60)
                        logger.info("🔍 [MoE-Adapters VERIFY] Checking if experts are ACTUALLY frozen after restore:")
                        if hasattr(full_model.base_model, 'task_frozen_experts'):
                            logger.info(f"  Frozen experts by task: {full_model.base_model.task_frozen_experts}")
                        if hasattr(full_model.base_model, 'patched_layers') and len(full_model.base_model.patched_layers) > 0:
                            first_adapter = full_model.base_model.patched_layers[0].adapter
                            logger.info(f"  Layer0 adapter.frozen_experts: {getattr(first_adapter, 'frozen_experts', 'N/A')}")

                            frozen_names = list(getattr(first_adapter, 'frozen_experts', set()))
                            if frozen_names and hasattr(first_adapter, 'experts'):
                                for fn in frozen_names[:3]:
                                    if fn in first_adapter.experts:
                                        expert = first_adapter.experts[fn]
                                        grad_status = [p.requires_grad for p in expert.parameters()]
                                        logger.info(f"    - {fn}: requires_grad = {grad_status}")
                        logger.info("=" * 60)

        except Exception as e:
            logger.error(f"Failed to initialize model wrapper: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            raise e

    current_head_key = getattr(args, 'head_key', args.session_name)

    if not (full_model.head_manager.has_head(args.session_name) or full_model.head_manager.has_head(current_head_key)):
        full_model.add_task_head(args.session_name, args.task_name, full_model.head, args)

    try:
        full_model.set_active_head(args.session_name, strict=False)
    except Exception:
        pass

    if all_tasks is not None:

        learned_sessions = set(s['session_name'] for s in train_info.get('sessions', []))
        logger.info(f"Loading heads for {len(learned_sessions)} previously learned sessions")

        for task in all_tasks:
            session_name = task['session_name']
            task_name = task['task_name']

            if session_name not in learned_sessions:
                continue

            if full_model.head_manager.has_head(session_name):
                logger.debug(f"Head for {session_name} already exists, skipping")
                continue

            try:
                task_args = argparse.Namespace(**task)
                if not hasattr(task_args, 'head_key'):
                    task_args.head_key = session_name

                logger.info(f"Creating head for historical task: {session_name} ({task_name})")
                head_key = getattr(task_args, 'head_key', session_name)
                head = full_model.head_manager.create_and_register_head(
                    session_name, task_name, task_args, head_key=head_key
                )

                if head is None:
                    logger.warning(f"Failed to create head for {session_name}")

            except Exception as e:
                logger.warning(f"Error creating head for {session_name}: {e}")
                continue

        logger.info(f"Historical task heads loaded: {full_model.head_manager.get_head_count()}")

    logger.info("Loading datasets")
    train_dataset = get_dataset(args.task_name, "train", args)
    val_dataset = get_dataset(args.task_name, "dev", args)
    test_dataset = get_dataset(args.task_name, "test", args)

    num_workers = min(args.num_workers, 2) if os.environ.get('SERVER_ENV') else args.num_workers

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers
    )

    optimizer = create_optimizer(full_model, args)
    total_training_steps = len(train_loader) * args.epochs if len(train_loader) > 0 else args.epochs
    scheduler = create_scheduler(optimizer, args, total_training_steps)

    if args.cmmg and hasattr(full_model, 'base_model') and hasattr(full_model.base_model, 'reapply_frozen_state'):
        fixed_count = full_model.base_model.reapply_frozen_state()

        if hasattr(full_model.base_model, 'verify_frozen_state'):
            verify_result = full_model.base_model.verify_frozen_state()
            logger.info(f"[CMMG] 🔍 Frozen state verification:")
            logger.info(f"  - Frozen experts from wrapper: {verify_result.get('wrapper_task_frozen_experts', {})}")
            if verify_result.get('sample_layer'):
                logger.info(f"  - Layer0 adapter frozen: {verify_result['sample_layer'].get('adapter_frozen_experts', [])}")
            violations = verify_result.get('requires_grad_violations', [])
            if violations:
                logger.error(f"  - ❌ requires_grad violations: {len(violations)} params still have requires_grad=True!")
            else:
                logger.info(f"  - ✓ All frozen experts' requires_grad=False verification passed")

    if hasattr(full_model, 'base_model') and hasattr(full_model.base_model, 'reset_expert_stats'):
        full_model.base_model.reset_expert_stats()

    if hasattr(full_model, 'base_model') and hasattr(full_model.base_model, 'set_task_name'):
        mode = getattr(args, 'mode', 'text_only')
        full_model.base_model.set_task_name(args.task_name, mode)
        logger.info(f"✓ Set current task: {args.task_name} (mode: {mode})")

    logger.info("Starting training")
    train_result = train_model(
        model=full_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        args=args,
        logger=logger
    )

    if hasattr(full_model, 'base_model') and hasattr(full_model.base_model, 'save_expert_stats'):
        full_model.base_model.log_expert_statistics(logger, phase="TRAIN_FINAL")
        full_model.base_model.save_expert_stats(args.session_name, phase="train_final")

    session_info = create_session_info(args)

    if hasattr(full_model, 'base_model') and hasattr(full_model.base_model, 'reset_expert_stats'):
        full_model.base_model.reset_expert_stats()

    logger.info("Evaluating model")

    if os.path.exists(args.output_model_path):
        logger.info(f"🔄 Reloading best model from {args.output_model_path} for evaluation...")
        full_model.load_state_dict(torch.load(args.output_model_path, map_location=device), strict=False)
    else:
        logger.warning("⚠️ Best model checkpoint not found! Using last epoch model instead.")

    current_dev_metrics = train_result["final_dev_metrics"]
    current_test_metrics = train_result["final_test_metrics"]
    logger.info(f"Current task DEV metrics: {current_dev_metrics['acc']:.4f}")
    logger.info(f"Current task TEST metrics (reference only): {current_test_metrics['acc']:.4f}")

    if hasattr(full_model, 'base_model') and hasattr(full_model.base_model, 'save_expert_stats'):
        full_model.base_model.log_expert_statistics(logger, phase="EVAL_FINAL")
        full_model.base_model.save_expert_stats(args.session_name, phase="eval_final")

    zero_shot_metrics = {}
    if future_tasks:
        logger.info("Performing zero-shot evaluation on future tasks (using DEV set)...")
        logger.info("⚠️  IMPORTANT: Creating temporary task heads with random weights for zero-shot evaluation")
        logger.info("   (Different tasks have different label spaces, cannot use current task's head!)")

        for future_task in future_tasks:
            session_name = future_task['session_name']
            task_name = future_task['task_name']
            logger.info(f"Zero-shot evaluation on: {session_name} (task: {task_name})")

            try:

                from modules.parser import create_train_parser
                parser = create_train_parser()
                defaults = {action.dest: action.default for action in parser._actions if action.dest != "help"}
                merged_args = defaults.copy()
                merged_args.update(future_task)
                future_args = argparse.Namespace(**merged_args)

                if not hasattr(future_args, 'head_key'):
                    future_args.head_key = session_name
                future_args.task_name = task_name
                future_args.session_name = session_name

                logger.info(f"  Step 1: Creating temporary random head for {session_name}")
                logger.info(f"          Task: {task_name}, Labels: {future_args.num_labels}")

                head_exists = full_model.head_manager.has_head(session_name)

                if not head_exists:
                    head_key = getattr(future_args, 'head_key', session_name)
                    temp_head = full_model.head_manager.create_and_register_head(
                        session_name, task_name, future_args, head_key=head_key
                    )
                    if temp_head is None:
                        logger.warning(f"  ✗ Failed to create temporary head for {session_name}")
                        zero_shot_metrics[session_name] = {"acc": 0.0, "micro_prec": 0.0, "micro_recall": 0.0, "micro_f1": 0.0}
                        continue

                    logger.info(f"  ✓ Temporary head created (random weights)")
                else:
                    logger.info(f"  ✓ Head already exists for {session_name}")

                logger.info(f"  Step 2: Setting active head to {session_name}")
                full_model.set_active_head(session_name, strict=True)

                logger.info(f"  Step 3: Evaluating with trained features + random head")
                try:
                    zero_shot_acc = evaluate_single_task(full_model, task_name, "dev", device, future_args)
                    zero_shot_metrics[session_name] = zero_shot_acc
                    logger.info(f"  ✓ Zero-shot DEV accuracy on {session_name}: {zero_shot_acc['acc']:.4f}")
                except Exception as e:
                    logger.warning(f"  ✗ Failed zero-shot evaluation on {session_name}: {e}")
                    zero_shot_metrics[session_name] = {"acc": 0.0, "micro_prec": 0.0, "micro_recall": 0.0, "micro_f1": 0.0}
                    logger.info(f"  Zero-shot DEV accuracy on {session_name}: 0.0000 (fallback)")

                if not head_exists:
                    logger.info(f"  Step 4: Removing temporary head to save memory")
                    full_model.head_manager.remove_head(session_name)
                    logger.info(f"  ✓ Temporary components removed")

            except Exception as e:
                logger.warning(f"  ✗ Error in zero-shot evaluation for {session_name}: {str(e)}")
                import traceback
                logger.debug(traceback.format_exc())
                zero_shot_metrics[session_name] = None

    session_info["details"].update({
        "epoch_losses": train_result["epoch_losses"],
        "dev_metrics_history": train_result["dev_metrics_history"],
        "dev_losses": train_result.get("dev_losses", []),
        "best_metric_summary": train_result.get("best_metric_summary", {}),
        "final_dev_metrics": train_result["final_dev_metrics"],
        "final_test_metrics": train_result["final_test_metrics"],
        "dev_used_for_decisions": True,
        "test_for_reference_only": True,
        "zero_shot_metrics": zero_shot_metrics if zero_shot_metrics else {}
    })

    if "best_metric_summary" in train_result:
        session_info["best_dev_epoch"] = train_result["best_metric_summary"].get("best_epoch", 0)
        session_info["best_dev_metric"] = train_result["best_metric_summary"].get("best_dev_metric", 0.0)
        session_info["best_dev_metric_type"] = train_result["best_metric_summary"].get("metric_type", "unknown")

    task_idx = len(train_info["tasks"])

    cm = ContinualMetrics()
    cm.acc_matrix = train_info.get("acc_matrix", [])
    cm.chunk_f1_matrix = train_info.get("chunk_f1_matrix", [])
    cm.token_micro_f1_no_o_matrix = train_info.get("token_micro_f1_no_o_matrix", [])

    performance_list = []
    chunk_f1_list = []
    token_micro_f1_no_o_list = []

    def extract_metrics_for_all_tasks(full_model, sessions, device, train_info, metric_name='acc'):
        metrics_list = []
        for session in sessions:
            session_args = argparse.Namespace(**session["args"])
            if not hasattr(session_args, 'session_name') or not session_args.session_name:
                session_args.session_name = session.get("session_name", session.get("args", {}).get("session_name"))

            if hasattr(full_model, 'head_manager'):
                hm = full_model.head_manager
                session_name = session_args.session_name
                head_key = getattr(session_args, 'head_key', session.get("task_name", session_name))

                if not hm.has_head(session_name) and hm.has_head(head_key):
                    hm._session_to_headkey[session_name] = head_key
                    logger.info(f"  📎 Created mapping: {session_name} -> {head_key}")
                elif not hm.has_head(session_name):
                    logger.warning(f"  ⚠️ Head not found for session '{session_name}' or head_key '{head_key}'")

            if args.cmmg and hasattr(full_model, 'base_model'):
                try:
                    base_model = full_model.base_model
                    frozen_experts = base_model.get_frozen_experts() if hasattr(base_model, 'get_frozen_experts') else []
                    output_dir = os.path.dirname(args.output_model_path) if hasattr(args, 'output_model_path') else None

                    logger.info("=" * 60)
                    logger.info(f"🔍 [DIAGNOSTIC] Before evaluating historical task: {session_name}")
                    logger.info(f"  Task name: {session['task_name']}")
                    logger.info(f"  Current frozen experts (all tasks): {len(frozen_experts)} experts")

                except Exception as e:
                    logger.debug(f"  [HashTracker] Verification skipped: {e}")

            task_metrics = evaluate_single_task(full_model, session["task_name"], "test", device, session_args)
            metrics_list.append(task_metrics.get(metric_name, 0.0))
        return metrics_list

    if old_sessions_count > 0:
        logger.info(f"Previous sessions: {[s.get('session_name', 'unknown') for s in train_info['sessions']]}")

        all_acc_metrics = extract_metrics_for_all_tasks(full_model, train_info["sessions"], device, train_info, 'acc')
        all_chunk_f1_metrics = extract_metrics_for_all_tasks(full_model, train_info["sessions"], device, train_info, 'chunk_f1')
        all_token_micro_f1_no_o_metrics = extract_metrics_for_all_tasks(full_model, train_info["sessions"], device, train_info, 'token_micro_f1_no_o')

        logger.info(f"All historical tasks TEST metrics (acc): {all_acc_metrics}")
        logger.info(f"All historical tasks TEST metrics (chunk_f1): {all_chunk_f1_metrics}")
        logger.info(f"All historical tasks TEST metrics (token_micro_f1_no_o): {all_token_micro_f1_no_o_metrics}")

        performance_list = all_acc_metrics + [current_test_metrics["acc"]]
        chunk_f1_list = all_chunk_f1_metrics + [current_test_metrics.get("chunk_f1", current_test_metrics["acc"])]
        token_micro_f1_no_o_list = all_token_micro_f1_no_o_metrics + [current_test_metrics.get("token_micro_f1_no_o", current_test_metrics["acc"])]

        logger.info(f"Current task TEST metrics - acc: {current_test_metrics['acc']:.4f}, "
                   f"chunk_f1: {current_test_metrics.get('chunk_f1', current_test_metrics['acc']):.4f}, "
                   f"token_micro_f1_no_o: {current_test_metrics.get('token_micro_f1_no_o', current_test_metrics['acc']):.4f}")
        logger.info(f"Final performance list (acc): {performance_list}")
        logger.info(f"Final performance list (chunk_f1): {chunk_f1_list}")
        logger.info(f"Final performance list (token_micro_f1_no_o): {token_micro_f1_no_o_list}")
    else:

        performance_list = [current_test_metrics["acc"]]
        chunk_f1_list = [current_test_metrics.get("chunk_f1", current_test_metrics["acc"])]
        token_micro_f1_no_o_list = [current_test_metrics.get("token_micro_f1_no_o", current_test_metrics["acc"])]

        logger.info(f"First task performance - acc: {performance_list[0]:.4f}, "
                   f"chunk_f1: {chunk_f1_list[0]:.4f}, "
                   f"token_micro_f1_no_o: {token_micro_f1_no_o_list[0]:.4f}")

    zero_shot_chunk_f1_metrics = {}
    zero_shot_token_micro_f1_no_o_metrics = {}
    if zero_shot_metrics:
        for session_name, metrics in zero_shot_metrics.items():
            if metrics:
                zero_shot_chunk_f1_metrics[session_name] = {'chunk_f1': metrics.get('chunk_f1', metrics.get('acc', 0.0))}
                zero_shot_token_micro_f1_no_o_metrics[session_name] = {'token_micro_f1_no_o': metrics.get('token_micro_f1_no_o', metrics.get('acc', 0.0))}

    cm.update_acc_matrix(
        task_idx,
        performance_list,
        zero_shot_metrics,
        chunk_f1_list,
        token_micro_f1_no_o_list,
        zero_shot_chunk_f1_metrics,
        zero_shot_token_micro_f1_no_o_metrics
    )
    train_info["acc_matrix"] = cm.acc_matrix
    train_info["chunk_f1_matrix"] = cm.chunk_f1_matrix
    train_info["token_micro_f1_no_o_matrix"] = cm.token_micro_f1_no_o_matrix

    train_info["sessions"].append(session_info)
    train_info["tasks"].append(args.task_name)

    if len(train_info["sessions"]) <= 1:
        logger.info("[Info] This is the first task, skip any CL metrics.")
        final_metrics = {}
        final_metrics_chunk_f1 = {}
        final_metrics_token_micro_f1_no_o = {}
    else:
        k = len(train_info["sessions"])
        from continual.metrics import compute_multimodal_transfer_metrics, analyze_task_similarity_transfer

        task_names = [session.get('task_name', 'unknown') for session in train_info["sessions"]]

        task_num_classes = []
        for t_name in task_names:
            t_lower = t_name.lower()
            if 'masc' in t_lower:
                task_num_classes.append(3)
            elif 'mate' in t_lower:
                task_num_classes.append(3)
            elif 'mner' in t_lower:
                task_num_classes.append(9)
            elif 'mabsa' in t_lower:
                task_num_classes.append(7)
            else:
                task_num_classes.append(3)

        logger.info("="*80)
        logger.info("📊 Computing Continual Learning Metrics with 3 different metrics:")
        logger.info("="*80)

        logger.info(f"📈 Metric 1: Default (acc) - micro_f1 for sentence tasks, chunk_f1 for sequence tasks")
        final_metrics = compute_multimodal_transfer_metrics(cm, k, task_names, matrix_type='acc', task_num_classes=task_num_classes)
        similarity_analysis = analyze_task_similarity_transfer(cm, task_names, matrix_type='acc')
        if similarity_analysis:
            final_metrics.update(similarity_analysis)
        logger.info(f"  AA={final_metrics.get('AA', 0):.2f}, AIA={final_metrics.get('AIA', 0):.2f}, "
                   f"FM={final_metrics.get('FM', 0):.2f}, BWT={final_metrics.get('BWT', 0):.2f}")

        logger.info(f"📈 Metric 2: Chunk-level F1 (for sequence tasks)")
        final_metrics_chunk_f1 = compute_multimodal_transfer_metrics(cm, k, task_names, matrix_type='chunk_f1', task_num_classes=task_num_classes)
        similarity_analysis_chunk = analyze_task_similarity_transfer(cm, task_names, matrix_type='chunk_f1')
        if similarity_analysis_chunk:
            final_metrics_chunk_f1.update(similarity_analysis_chunk)
        logger.info(f"  AA={final_metrics_chunk_f1.get('AA', 0):.2f}, AIA={final_metrics_chunk_f1.get('AIA', 0):.2f}, "
                   f"FM={final_metrics_chunk_f1.get('FM', 0):.2f}, BWT={final_metrics_chunk_f1.get('BWT', 0):.2f}")

        logger.info(f"📈 Metric 3: Token-level Micro F1 (no O, for sequence tasks)")
        final_metrics_token_micro_f1_no_o = compute_multimodal_transfer_metrics(cm, k, task_names, matrix_type='token_micro_f1_no_o', task_num_classes=task_num_classes)
        similarity_analysis_token = analyze_task_similarity_transfer(cm, task_names, matrix_type='token_micro_f1_no_o')
        if similarity_analysis_token:
            final_metrics_token_micro_f1_no_o.update(similarity_analysis_token)
        logger.info(f"  AA={final_metrics_token_micro_f1_no_o.get('AA', 0):.2f}, AIA={final_metrics_token_micro_f1_no_o.get('AIA', 0):.2f}, "
                   f"FM={final_metrics_token_micro_f1_no_o.get('FM', 0):.2f}, BWT={final_metrics_token_micro_f1_no_o.get('BWT', 0):.2f}")

        logger.info("="*80)

    session_info["final_metrics"] = {
        "best_metrics": train_result["best_metrics"],
        "continual_metrics": final_metrics,
        "continual_metrics_chunk_f1": final_metrics_chunk_f1,
        "continual_metrics_token_micro_f1_no_o": final_metrics_token_micro_f1_no_o
    }

    logger.info(f"Saving model to: {args.output_model_path}")
    state_dict_to_save = full_model.state_dict()
    torch.save(state_dict_to_save, args.output_model_path)
    logger.info("=" * 60)
    logger.info("🔍 [DIAGNOSTIC] Content of saved model.pt:")
    all_keys = list(state_dict_to_save.keys())
    moe_keys = [k for k in all_keys if any(x in k for x in ['adapter', 'expert', 'router', 'patched_layers'])]
    backbone_keys = [k for k in all_keys if 'text_encoder' in k or 'image_encoder' in k]
    head_keys = [k for k in all_keys if 'head' in k]
    logger.info(f"  Total keys saved: {len(all_keys)}")
    logger.info(f"  - MoE/Adapter related: {len(moe_keys)} keys")
    logger.info(f"  - Backbone (encoder): {len(backbone_keys)} keys")
    logger.info(f"  - Task head: {len(head_keys)} keys")
    if moe_keys:
        logger.info(f"  ✅ MoE keys will be saved (first 10): {moe_keys[:10]}")
    else:
        logger.info(f"  ℹ️ No MoE keys in saved model (expected for non-MoE methods)")
    logger.info("=" * 60)

    task_heads_path = args.output_model_path.replace('.pt', '_task_heads.pt')
    if hasattr(full_model, 'save_task_heads'):
        full_model.save_task_heads(task_heads_path)
        logger.info(f"Task heads saved to: {task_heads_path}")

    if args.cmmg and hasattr(full_model, 'base_model'):
        cmmg_wrapper = full_model.base_model
        if hasattr(cmmg_wrapper, 'mark_task_completed'):
            cmmg_wrapper.mark_task_completed(args.task_name)
            logger.info(f"[CMMG] Task '{args.task_name}' marked as completed for expert freezing")

            cl_state_path = args.output_model_path.replace('.pt', '_cl_state.json')
            if hasattr(cmmg_wrapper, 'save_cl_state'):
                cmmg_wrapper.save_cl_state(cl_state_path)
                logger.info(f"[CMMG] CL state saved to: {cl_state_path}")

    logger.info(f"Model saved successfully to: {args.output_model_path}")

    save_train_info(train_info, args.train_info_json, logger)

    logger.info(f"=== Training completed for task: {args.task_name} ===")
    return train_result["best_metrics"]

def main():

    args = parse_train_args()

    logger = setup_logger(args=args)

    try:
        best_metrics = train(args, logger)
        logger.info(f"Training completed successfully. Best metrics: {best_metrics}")
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise

if __name__ == "__main__":
    main()
