import os
import json
import time
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Tuple

from models.base_model import BaseMultimodalModel
from continual.metrics import ContinualMetrics
from datasets.get_dataset import get_dataset
import argparse
from transformers import get_linear_schedule_with_warmup

class Full_Model(nn.Module):
    def __init__(self, base_model, head, dropout_prob=0.1, device='cuda'):
        super().__init__()
        self.base_model = base_model
        self.head = head
        self.dropout = nn.Dropout(dropout_prob)

        from models.task_head_manager import TaskHeadManager
        self.head_manager = TaskHeadManager(base_model, device)

        self.task_heads = {}
        self.current_session = None

    def forward(self, input_ids, attention_mask, token_type_ids, image_tensor):

        from continual.label_config import get_label_manager
        current_task = self.get_current_task_name()
        is_seq_task = get_label_manager().is_token_level_task(current_task) if current_task else False

        fused_feat = self.base_model(input_ids, attention_mask, token_type_ids, image_tensor, return_sequence=is_seq_task)
        fused_feat = self.dropout(fused_feat)
        logits = self.head(fused_feat)
        return logits

    def add_task_head(self, session_name: str, task_name: str, head, args):

        head_key = getattr(args, 'head_key', session_name)
        self.head_manager.register_head(session_name, task_name, head, args, head_key=head_key)

        self.task_heads[session_name] = {
            'head': head,
            'task_name': task_name,
            'args': args
        }

    def set_active_head(self, session_name: str, strict: bool = True):

        if self.head_manager.set_active_head(session_name, strict=strict):
            self.head = self.head_manager.get_current_head()
            self.current_session = session_name
            return True

        if session_name in self.task_heads:
            new_head = self.task_heads[session_name]['head']
            if hasattr(self, 'base_model'):
                device = next(self.base_model.parameters()).device
                new_head = new_head.to(device)
            self.head = new_head
            self.current_session = session_name
            return True

        if strict:
            raise ValueError(f"Session {session_name} not found")
        return False

    def get_current_task_name(self):

        task_name = self.head_manager.get_task_name(self.current_session)
        if task_name:
            return task_name

        if self.current_session and self.current_session in self.task_heads:
            return self.task_heads[self.current_session]['task_name']
        return None

    def save_task_heads(self, save_path: str):

        return self.head_manager.save_heads(save_path)

    def load_task_heads(self, load_path: str, device: str, logger=None):

        loaded_count = self.head_manager.load_heads(load_path, strict=False)

        if logger:
            logger.info(f"Loaded {loaded_count} task heads using TaskHeadManager")

        for session_name in self.head_manager.get_all_sessions():
            head = self.head_manager.get_head(session_name)
            task_name = self.head_manager.get_task_name(session_name)

            head_key = self.head_manager._session_to_headkey.get(session_name)
            if head_key and head_key in self.head_manager._task_heads:
                head_info = self.head_manager._task_heads[head_key]
                args = head_info.args
            else:
                if logger:
                    logger.warning(f"Could not find head info for session {session_name} (key: {head_key})")
                args = None
            self.task_heads[session_name] = {
                'head': head,
                'task_name': task_name,
                'args': head_info.args
            }

def load_train_info(train_info_path: str) -> Dict[str, Any]:

    train_info = {}
    if os.path.exists(train_info_path):
        with open(train_info_path, "r", encoding="utf-8") as f:
            try:
                train_info = json.load(f)
            except:
                train_info = {}

    if "tasks" not in train_info:
        train_info["tasks"] = []
    if "acc_matrix" not in train_info:
        train_info["acc_matrix"] = []

    if "chunk_f1_matrix" not in train_info:
        train_info["chunk_f1_matrix"] = []
    if "token_micro_f1_no_o_matrix" not in train_info:
        train_info["token_micro_f1_no_o_matrix"] = []
    if "sessions" not in train_info:
        train_info["sessions"] = []

    return train_info

def is_new_task(train_info, current_session_name):
    if train_info is None:
        return True
    return False

def create_model(args, device: str, logger=None):

    from models.task_heads.get_head import get_head

    base_model = BaseMultimodalModel(
        args.text_model_name,
        args.image_model_name,
        multimodal_fusion=args.fusion_strategy,
        num_heads=args.num_heads,
        mode=args.mode
    )

    head = get_head(args.task_name, base_model, args)

    full_model = Full_Model(base_model, head, dropout_prob=args.dropout_prob,
                            device=device).to(device)

    full_model.add_task_head(args.session_name, args.task_name, head, args)

    full_model.set_active_head(args.session_name)

    if args.pretrained_model_path and os.path.exists(args.pretrained_model_path):
        if logger:
            logger.info(f"Loading pretrained model from: {args.pretrained_model_path}")
        checkpoint = torch.load(args.pretrained_model_path, map_location=device)

        logger.info("=" * 60)
        logger.info("🔍 [DIAGNOSTIC] Analyzing checkpoint content...")
        all_keys = list(checkpoint.keys())
        logger.info(f"  Total keys in checkpoint: {len(all_keys)}")

        moe_keys = [k for k in all_keys if any(x in k for x in ['adapter', 'expert', 'router', 'patched_layers'])]
        backbone_keys = [k for k in all_keys if 'text_encoder' in k or 'image_encoder' in k]
        head_keys = [k for k in all_keys if 'head' in k]
        other_keys = [k for k in all_keys if k not in moe_keys + backbone_keys + head_keys]

        logger.info(f"  📊 Key distribution:")
        logger.info(f"     - MoE/Adapter related: {len(moe_keys)} keys")
        logger.info(f"     - Backbone (encoder): {len(backbone_keys)} keys")
        logger.info(f"     - Task head: {len(head_keys)} keys")
        logger.info(f"     - Other: {len(other_keys)} keys")

        if moe_keys:
            logger.info(f"  ⚠️ MoE keys found in checkpoint (first 10):")
            for k in moe_keys[:10]:
                logger.info(f"     - {k}")
            if len(moe_keys) > 10:
                logger.info(f"     ... and {len(moe_keys) - 10} more")
        else:
            logger.info(f"  ✅ No MoE/Adapter keys in checkpoint (expected for first task or base model)")
        logger.info("=" * 60)

        base_model_params = {}
        task_head_params = {}

        for key, value in checkpoint.items():
            if key.startswith('base_model.'):
                base_model_params[key] = value
            elif key.startswith('head.'):
                task_head_params[key] = value
            elif key.startswith('task_heads.'):

                task_head_params[key] = value

        if base_model_params:
            base_model.load_state_dict(base_model_params, strict=False)

            if hasattr(base_model, 'mode'):
                base_model.mode = args.mode
                logger.info(f"Reset base_model.mode to: {args.mode}")

        if task_head_params:

            filtered_params = {}
            for key, value in task_head_params.items():
                if key.startswith('head.'):

                    current_head = full_model.head
                    param_name = key.replace('head.', '')

                    current_param = None
                    param_path = param_name.split('.')
                    current_obj = current_head

                    try:
                        for part in param_path:
                            current_obj = getattr(current_obj, part)
                        current_param = current_obj
                    except AttributeError:
                        current_param = None

                    if current_param is not None and hasattr(current_param, 'shape') and hasattr(value, 'shape') and current_param.shape == value.shape:
                        filtered_params[key] = value
                        if logger:
                            logger.info(f"Loading compatible parameter: {key} - shape {value.shape}")
                    else:
                        if current_param is not None:

                            if hasattr(current_param, 'shape') and hasattr(value, 'shape'):
                                logger.info(f"Skipping incompatible parameter {key}: checkpoint shape {value.shape}, current shape {current_param.shape}")
                            else:
                                logger.info(f"Skipping incompatible parameter {key}: checkpoint type {type(value)}, current type {type(current_param)}, value={value}")
                        else:
                            logger.info(f"Skipping parameter {key}: not found in current head")
                else:
                    filtered_params[key] = value

            if filtered_params:
                full_model.load_state_dict(filtered_params, strict=False)
                if logger:
                    logger.info(f"Loaded {len(filtered_params)} compatible parameters")

        task_heads_path = args.pretrained_model_path.replace('.pt', '_task_heads.pt')
        if hasattr(full_model, 'load_task_heads') and os.path.exists(task_heads_path):
            logger.info(f"Loading task heads from: {task_heads_path}")
            full_model.load_task_heads(task_heads_path, device, logger)

    else:
        logger.info("No pretrained model loaded.")

    return full_model

def create_session_info(args) -> Dict[str, Any]:

    session_info = {
        "session_name": args.session_name,
        "task_name": args.task_name,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "epochs": args.epochs,
        "details": {},
        "final_metrics": None,
        "args": vars(args),
    }
    return session_info

def save_train_info(train_info: Dict[str, Any], train_info_path: str, logger=None):

    with open(train_info_path, "w", encoding="utf-8") as f:
        json.dump(train_info, f, indent=2, ensure_ascii=False)
    logger.info(f"Train info saved to: {train_info_path}")

def get_class_weights(task_name: str, device: str) -> Optional[torch.Tensor]:

    from continual.label_config import get_label_manager
    return get_label_manager().get_class_weights(task_name, device)

def is_sequence_task(task_name: str) -> bool:

    from continual.label_config import get_label_manager
    return get_label_manager().is_token_level_task(task_name)

def create_optimizer(model, args):

    use_moe_optimizer = args.cmmg

    if use_moe_optimizer:

        adapter_lr = getattr(args, 'adapter_lr', 1e-3)

        param_groups = []

        adapter_params = []
        other_params = []

        gate_params_found = []
        residual_bridge_params_found = []
        frozen_expert_params_skipped = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if any(k in name for k in ['adapters', 'experts', 'router', 'w_noise', 'gate']):
                adapter_params.append(param)

                if 'gate' in name:
                    gate_params_found.append(name)
                if 'residual_bridge' in name:
                    residual_bridge_params_found.append(name)
            else:
                other_params.append(param)

        print(f"\n{'='*60}")
        print(f"🔍 [Optimizer Diagnostics] Gate Parameter Detection")
        print(f"{'='*60}")
        if gate_params_found:
            print(f"✅ Found {len(gate_params_found)} gate params in optimizer")
        else:
            print(f"❌ WARNING: No gate params found in optimizer!")
            print(f"   This means ResidualBridge.gate will NOT be trained!")

        if residual_bridge_params_found:
            print(f"✅ Found {len(residual_bridge_params_found)} residual_bridge params")
        else:
            print(f"⚠️  No residual_bridge params found (may be expected if use_adapter=0)")
        print(f"{'='*60}\n")

        if adapter_params:
            param_groups.append({
                'params': adapter_params,
                'lr': adapter_lr,
                'weight_decay': args.weight_decay
            })
            print(f"✓ Optimizer: Added {len(adapter_params)} adapter params (lr={adapter_lr})")

        if other_params:

            param_groups.append({
                'params': other_params,
                'lr': args.lr,
                'weight_decay': args.weight_decay
            })
            print(f"✓ Optimizer: Added {len(other_params)} other params (lr={args.lr})")

        optimizer = torch.optim.AdamW(param_groups)
    else:

        crf_lr = getattr(args, 'crf_lr', 1e-3)
        optim_params = model.parameters()
        optimizer = torch.optim.AdamW(optim_params, lr=args.lr, weight_decay=args.weight_decay)

    return optimizer

def create_scheduler(optimizer, args, num_training_steps: int):

    if optimizer is None:
        return None

    scheduler_type = getattr(args, "lr_scheduler", "linear")

    if scheduler_type == "linear":
        if num_training_steps <= 0:
            return None
        warmup_ratio = max(0.0, getattr(args, "warmup_ratio", 0.0))
        warmup_steps = int(num_training_steps * warmup_ratio)
        return get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
    elif scheduler_type == "step":
        step_size = getattr(args, "step_size", 0)
        if step_size and step_size > 0:
            gamma = getattr(args, "gamma", 0.5)
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        return None
    else:
        return None

def create_ddas_optimizer(model, args):

    if args.ddas and hasattr(model, 'ddas') and model.ddas is not None:
        return torch.optim.Adam(model.ddas.parameters(), lr=1e-4)
    return None
