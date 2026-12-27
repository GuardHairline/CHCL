import torch
import torch.nn as nn
import json
import os
import logging

from .config import get_text_encoder_expert_config, TASK_NAME_MAP, DEFAULT_TEXT_EXPERTS, DEFAULT_TEXT_TOP_K
from .modules import cmmg_Block

logger = logging.getLogger(__name__)

class cmmg_LayerWrapper(nn.Module):

    def __init__(self, original_layer, adapter):
        super().__init__()
        self.original_layer = original_layer
        self.adapter = adapter

    def forward(self, *args, **kwargs):

        outputs = self.original_layer(*args, **kwargs)

        if isinstance(outputs, tuple):
            hidden_states = outputs[0]
        else:
            hidden_states = outputs

        hidden_states_for_adapter = hidden_states.detach().requires_grad_(True)

        adapter_out = self.adapter(hidden_states_for_adapter)

        hidden_states = hidden_states + adapter_out

        if isinstance(outputs, tuple):
            return (hidden_states,) + outputs[1:]
        else:
            return hidden_states

class cmmg_ModelWrapper(nn.Module):

    def __init__(self, base_model, args):
        super().__init__()
        self.base_model = base_model
        self.args = args

        self.hidden_size = getattr(args, 'hidden_dim', 768)
        self.num_experts = getattr(args, 'ta_moe_num_experts', DEFAULT_TEXT_EXPERTS)
        self.top_k = getattr(args, 'ta_moe_top_k', DEFAULT_TEXT_TOP_K)
        self.cross_modal_top_k = getattr(args, 'rb_moe_top_k', 2)

        self.use_residual_adapter = getattr(args, 'rb_moe', 0)
        self.residual_gate_init = getattr(args, 'rb_gate_init', 0.0)

        self.expert_config = get_text_encoder_expert_config(
            hidden_size=self.hidden_size,
            num_experts=self.num_experts
        )

        output_dir = os.path.dirname(args.output_model_path) if hasattr(args, 'output_model_path') and args.output_model_path else "./checkpoints"
        self.stats_dir = os.path.join(output_dir, "expert_stats")
        os.makedirs(self.stats_dir, exist_ok=True)

        self.patched_layers = self._find_and_replace_layers()

        from .cross_modal_adapter import CrossModalAdapter
        self.cross_modal_adapter = CrossModalAdapter(
            hidden_size=self.hidden_size,
            top_k=self.cross_modal_top_k,
            num_flex=10,
            use_residual_adapter=bool(self.use_residual_adapter),
            residual_gate_init=self.residual_gate_init
        )
        self.base_model.cross_modal_adapter = self.cross_modal_adapter

        self.base_model.use_residual_adapter = bool(self.use_residual_adapter)
        self.base_model.use_feature_alignment = bool(self.use_feature_alignment)

        self._freeze_backbone()

        self.completed_tasks = set()
        self.task_frozen_experts = {}

        print(f"\n[CMMG] Pure Dynamic Architecture Initialized")
        print(f"          - Text Encoder: {len(self.patched_layers)} layers × {self.num_experts} experts")
        print(f"          - Cross-Modal: {len(self.cross_modal_adapter.expert_names)} experts")
        print(f"          - TopK: {self.top_k} (text) / {self.cross_modal_top_k} (cross-modal)")

    def _find_and_replace_layers(self):

        if hasattr(self.base_model, 'text_encoder'):
            encoder_module = self.base_model.text_encoder
            if hasattr(encoder_module, 'encoder'):
                 container = encoder_module.encoder
                 if hasattr(container, 'layer'):
                     return self._replace_in_container(container, 'layer')
                 elif hasattr(container, 'layers'):
                     return self._replace_in_container(container, 'layers')

        if hasattr(self.base_model, 'encoder'):
            container = self.base_model.encoder
            if hasattr(container, 'layer'):
                return self._replace_in_container(container, 'layer')

        raise ValueError("CMMG Error: Could not locate transformer layers.")

    def _replace_in_container(self, container, attribute_name):

        layers_list = getattr(container, attribute_name)
        patched_layers = []

        for i, original_layer in enumerate(layers_list):
            if isinstance(original_layer, cmmg_LayerWrapper):
                patched_layers.append(original_layer)
                continue

            adapter_block = cmmg_Block(
                hidden_size=self.hidden_size,
                expert_config=self.expert_config,
                top_k=self.top_k
            )

            wrapped_layer = cmmg_LayerWrapper(original_layer, adapter_block)

            layers_list[i] = wrapped_layer
            patched_layers.append(wrapped_layer)

        return patched_layers

    def _freeze_backbone(self):

        for param in self.base_model.parameters():
            param.requires_grad = False

        if hasattr(self.base_model, 'image_encoder'):
            for param in self.base_model.image_encoder.parameters():
                param.requires_grad = False

        if hasattr(self.base_model, 'image_proj'):
            for param in self.base_model.image_proj.parameters():
                param.requires_grad = False

        count = 0
        for layer in self.patched_layers:
            for param in layer.adapter.parameters():
                param.requires_grad = True
                count += 1

        print(f"[CMMG] Backbone frozen. {count} Adapter parameter groups unfrozen.")

    def set_task_name(self, task_name, mode):

        self.current_task_name = task_name
        self.current_mode = mode

        self._apply_frozen_experts()

    def _apply_frozen_experts(self):

        frozen_count = 0

        for layer in self.patched_layers:
            for expert_name in layer.adapter.frozen_experts:
                for p in layer.adapter.experts[expert_name].parameters():
                    p.requires_grad = False
                frozen_count += 1

        if frozen_count > 0:
            unique_frozen = set()
            for layer in self.patched_layers:
                unique_frozen.update(layer.adapter.frozen_experts)

    def freeze_topk_activated_experts(self, task_name, k=None):

        if k is None:
            k = self.top_k

        global_activation = torch.zeros(self.num_experts)

        for layer in self.patched_layers:
            global_activation += layer.adapter.router.activation_counts.cpu()

        _, topk_indices = global_activation.topk(k)
        topk_expert_names = [f"expert_flex_{i}" for i in topk_indices.tolist()]

        for layer in self.patched_layers:
            for expert_name in topk_expert_names:
                layer.adapter.freeze_expert(expert_name)

        self.task_frozen_experts[task_name] = topk_expert_names
        self.completed_tasks.add(task_name.lower())

        print(f"[CMMG] Task '{task_name}' completed. Frozen experts: {topk_expert_names}")

        return topk_expert_names

    def mark_task_completed(self, task_name):

        return self.freeze_topk_activated_experts(task_name)

    def reset_expert_stats(self):

        for layer in self.patched_layers:
            layer.adapter.router.reset_stats()

        if hasattr(self, 'cross_modal_adapter'):
            self.cross_modal_adapter.reset_stats()

    def get_trainable_expert_count(self):

        trainable = 0
        frozen = 0
        for layer in self.patched_layers:
            for name, expert in layer.adapter.experts.items():
                if any(p.requires_grad for p in expert.parameters()):
                    trainable += 1
                else:
                    frozen += 1
        return trainable, frozen

    def get_all_frozen_experts(self):

        frozen = set()
        for layer in self.patched_layers:
            frozen.update(layer.adapter.get_frozen_experts())
        return list(frozen)

    def get_expert_activation_stats(self):

        global_counts = torch.zeros(self.num_experts)
        total_samples = 0

        for layer in self.patched_layers:
            if hasattr(layer.adapter, 'router'):
                router = layer.adapter.router
                if hasattr(router, 'activation_counts'):
                    global_counts += router.activation_counts.cpu()
                if hasattr(router, 'total_samples'):
                    total_samples = max(total_samples, router.total_samples.item())

        logger.info(f"[get_expert_activation_stats] total_samples={total_samples}, num_layers={len(self.patched_layers)}")

        if total_samples == 0:
            logger.warning("⚠️ [FALLBACK] total_samples=0, returns a uniform distribution.")

            uniform_ratio = 1.0 / self.num_experts
            return {f'expert_{i}': uniform_ratio for i in range(self.num_experts)}

        total_decisions = total_samples * len(self.patched_layers) * self.top_k
        result = {}
        for idx in range(self.num_experts):
            count = int(global_counts[idx].item())
            ratio = count / total_decisions if total_decisions > 0 else 0
            result[f'expert_{idx}'] = ratio

        return result

    def get_gate_value(self):

        if hasattr(self, 'residual_bridge') and hasattr(self.residual_bridge, 'gate'):
            import torch
            return torch.sigmoid(self.residual_bridge.gate).item()

        task_count = len(self.completed_tasks)
        default_value = 0.1 + task_count * 0.08
        logger.warning(f"⚠️ [FALLBACK] get_gate_value: No ResidualBridge.gate, returns default value {default_value:.4f}")
        return default_value

    def get_frozen_experts(self):

        return self.get_all_frozen_experts()

    def get_router_gate_status(self):

        current_task = self.current_task_name.lower() if self.current_task_name else None
        logger.info(f"[get_router_gate_status] current_task_name={self.current_task_name}")

        base_type_mapping = {
            'asc': 'masc', 'masc': 'masc',
            'ate': 'mate', 'mate': 'mate',
            'ner': 'mner', 'mner': 'mner',
            'absa': 'mabsa', 'mabsa': 'mabsa',
        }

        current_base_type = base_type_mapping.get(current_task, None)

        status = {}
        for task_type in ['masc', 'mate', 'mner', 'mabsa']:
            status[task_type] = (task_type == current_base_type)

        logger.info(f"[get_router_gate_status] Returns status: {status}")
        return status

    def forward(self, *args, **kwargs):

        return self.base_model(*args, **kwargs)

    def save_completed_tasks(self, path):

        data = {
            "completed_tasks": list(self.completed_tasks),
            "task_frozen_experts": self.task_frozen_experts
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"[CMMG] Saved task info to {path}")

    def load_completed_tasks(self, path):

        if not os.path.exists(path):
            print(f"[CMMG] No task info file found at {path}")
            return

        with open(path, 'r') as f:
            data = json.load(f)

        self.completed_tasks = set(data.get("completed_tasks", []))
        self.task_frozen_experts = data.get("task_frozen_experts", {})

        for task_name, expert_names in self.task_frozen_experts.items():
            for layer in self.patched_layers:
                for expert_name in expert_names:
                    if expert_name in layer.adapter.experts:
                        layer.adapter.freeze_expert(expert_name)

        frozen_experts = self.get_all_frozen_experts()
        print(f"[CMMG] Loaded {len(self.completed_tasks)} completed tasks")
        print(f"[CMMG] Restored frozen experts: {frozen_experts}")

    def log_expert_statistics(self, logger, phase="TRAIN"):

        frozen_experts = self.get_all_frozen_experts()

        logger.info("=" * 80)
        logger.info(f"📊 CMMG Expert Status ({phase})")
        logger.info(f"Total Experts: {self.num_experts} | Frozen: {len(frozen_experts)}")
        logger.info("-" * 80)

        if frozen_experts:
            logger.info(f"Frozen Experts: {', '.join(frozen_experts)}")
        else:
            logger.info("No experts frozen yet.")

        logger.info("=" * 80)

    def log_final_expert_summary(self, logger):

        logger.info("\n" + "=" * 80)
        logger.info("📊 CMMG Final Expert Summary")
        logger.info("=" * 80)

        logger.info("\n📋 Frozen Experts by Task:")
        for task_name, experts in self.task_frozen_experts.items():
            logger.info(f"  {task_name}: {', '.join(experts)}")

        all_frozen = self.get_all_frozen_experts()
        trainable, frozen = self.get_trainable_expert_count()

        logger.info(f"\n📈 Final Statistics:")
        logger.info(f"  Total Experts per Layer: {self.num_experts}")
        logger.info(f"  Frozen Experts: {len(all_frozen)} ({frozen} across all layers)")
        logger.info(f"  Trainable Expert Slots: {trainable}")

        logger.info(f"\n📊 Expert Activation Counts (summed across layers):")
        global_activation = torch.zeros(self.num_experts)
        for layer in self.patched_layers:
            global_activation += layer.adapter.router.activation_counts.cpu()

        sorted_indices = global_activation.argsort(descending=True)
        for idx in sorted_indices[:10]:
            name = f"expert_flex_{idx}"
            count = int(global_activation[idx].item())
            frozen_str = "❄️" if name in all_frozen else "🔥"
            logger.info(f"  {name}: {count:,} activations {frozen_str}")

        logger.info("=" * 80)

    def save_expert_stats(self, session_name, phase="train", epoch=None):

        global_counts = torch.zeros(self.num_experts)
        total_samples = 0

        for layer in self.patched_layers:
            global_counts += layer.adapter.router.activation_counts.cpu()
            total_samples = max(total_samples, layer.adapter.router.total_samples.item())

        if total_samples == 0:
            return

        stats_data = {
            "session_name": session_name,
            "phase": phase,
            "epoch": epoch,
            "total_samples": total_samples,
            "top_k": self.top_k,
            "num_layers": len(self.patched_layers),
            "frozen_experts": self.get_all_frozen_experts(),
            "experts": {}
        }

        total_decisions = total_samples * len(self.patched_layers) * self.top_k

        for idx in range(self.num_experts):
            name = f"expert_flex_{idx}"
            count = int(global_counts[idx].item())
            stats_data["experts"][name] = {
                "activation_count": count,
                "active_rate": count / total_decisions if total_decisions > 0 else 0,
                "frozen": name in self.get_all_frozen_experts()
            }

        filename = f"stats_{session_name}_{phase}"
        if epoch is not None:
            filename += f"_ep{epoch}"
        filename += ".json"

        save_path = os.path.join(self.stats_dir, filename)

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(stats_data, f, indent=2)
        except Exception as e:
            print(f"[CMMG] Failed to save stats: {e}")
