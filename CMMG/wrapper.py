import torch
import torch.nn as nn
import json
import os
import logging

logger = logging.getLogger(__name__)

from .config import get_encoder_expert_config, DEFAULT_ENCODER_EXPERTS, DEFAULT_ENCODER_TOP_K
from .moe_adapter import MoEAdapter

class LayerWrapper(nn.Module):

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

class CMoEWrapper(nn.Module):

    def __init__(self, base_model, args):
        super().__init__()
        self.base_model = base_model
        self.args = args

        self.hidden_size = getattr(args, 'hidden_dim', 768)
        self.num_experts = getattr(args, 'ta_moe_num_experts', DEFAULT_ENCODER_EXPERTS)
        self.top_k = getattr(args, 'ta_moe_top_k', DEFAULT_ENCODER_TOP_K)

        self.bridge_top_k = getattr(args, 'rb_moe_top_k', 3)
        self.bridge_num_experts = getattr(args, 'rb_moe_num_experts', 15)

        self.use_adapter = getattr(args, 'ta_moe', 1)
        self.use_residual = getattr(args, 'rb_moe', 1)
        self.gate_init = getattr(args, 'rb_gate_init', 0.0)

        self.expert_config = get_encoder_expert_config(
            hidden_size=self.hidden_size,
            num_experts=self.num_experts
        )

        output_dir = os.path.dirname(args.output_model_path) if hasattr(args, 'output_model_path') and args.output_model_path else "./checkpoints"
        self.stats_dir = os.path.join(output_dir, "expert_stats")
        os.makedirs(self.stats_dir, exist_ok=True)

        self.disable_encoder_moe = getattr(args, 'disable_encoder_moe', 0) == 1

        self.patched_layers = self._find_and_replace_layers()

        from .residual_bridge import ResidualBridge
        self.residual_bridge = ResidualBridge(
            hidden_size=self.hidden_size,
            top_k=self.bridge_top_k,
            num_flex=self.bridge_num_experts,
            use_residual=bool(self.use_residual),
            use_adapter=bool(self.use_adapter),
            gate_init=self.gate_init
        )

        self.base_model.cross_modal_adapter = self.residual_bridge
        self.base_model.use_residual_adapter = bool(self.use_residual)

        self._freeze_backbone()

        self.completed_tasks = set()
        self.task_frozen_experts = {}

        legacy_freeze_disabled = getattr(args, 'disable_expert_freeze', 0) == 1

        self.disable_encoder_moe = getattr(args, 'disable_encoder_moe', 0) == 1
        self.disable_encoder_freeze = getattr(args, 'disable_encoder_freeze', 0) == 1 or legacy_freeze_disabled
        self.disable_bridge_freeze = getattr(args, 'disable_bridge_freeze', 0) == 1 or legacy_freeze_disabled
        self.share_router_gate = getattr(args, 'share_router_gate', 0) == 1
        self.allow_forward_transfer = getattr(args, 'allow_forward_transfer', 0) == 1

        if self.share_router_gate:
            for layer in self.patched_layers:
                if hasattr(layer.adapter, 'router'):
                    layer.adapter.router.enable_shared_gate()
            if hasattr(self.residual_bridge, 'router'):
                self.residual_bridge.router.enable_shared_gate()

        if self.allow_forward_transfer:
            for layer in self.patched_layers:
                layer.adapter.allow_forward_transfer = True

            if hasattr(self.residual_bridge, 'allow_forward_transfer'):
                self.residual_bridge.allow_forward_transfer = True

        print(f"\n[CMMG] Cross-Modal MoE for Continual Learning Initialized")
        print(f"          - Encoder: {len(self.patched_layers)} layers × {self.num_experts} experts (top_k={self.top_k})")
        print(f"          - ResidualBridge: {len(self.residual_bridge.expert_names)} experts (top_k={self.bridge_top_k})")
        print(f"          - Adapter={self.use_adapter}, Residual={self.use_residual}, GateInit={self.gate_init}")
        print(f"          - TopK: {self.top_k} (encoder) / {self.bridge_top_k} (bridge)")

        ablation_flags = []
        if self.disable_encoder_moe:
            ablation_flags.append("encoder_moe=OFF")
        if self.disable_encoder_freeze:
            ablation_flags.append("encoder_freeze=OFF")
        if self.disable_bridge_freeze:
            ablation_flags.append("bridge_freeze=OFF")
        if self.share_router_gate:
            ablation_flags.append("shared_gate=ON")
        if self.allow_forward_transfer:
            ablation_flags.append("forward_transfer=ON")
        if ablation_flags:
            print(f"          - ⚠️ ABLATION MODE: {', '.join(ablation_flags)}")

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
            if isinstance(original_layer, LayerWrapper):
                patched_layers.append(original_layer)
                continue

            if getattr(self, 'disable_encoder_moe', False):

                from .single_lora_adapter import SingleLoRAAdapter
                adapter_block = SingleLoRAAdapter(
                    hidden_size=self.hidden_size,
                    lora_r=8
                )
            else:

                adapter_block = MoEAdapter(
                    hidden_size=self.hidden_size,
                    expert_config=self.expert_config,
                    top_k=self.top_k
                )

            wrapped_layer = LayerWrapper(original_layer, adapter_block)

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

        bridge_count = 0
        if hasattr(self, 'residual_bridge') and self.residual_bridge is not None:
            for param in self.residual_bridge.parameters():
                param.requires_grad = True
                bridge_count += 1
            print(f"[CMMG] ResidualBridge {bridge_count} params unfrozen (including gate)")

        print(f"[CMMG] Backbone frozen. {count} Adapter parameter groups unfrozen.")

    def set_task_name(self, task_name, mode):

        from .router import TaskAwareRouter
        normalized_task = TaskAwareRouter.normalize_task_type(task_name)

        self.current_task_name = task_name
        self.current_mode = mode

        for layer in self.patched_layers:
            if hasattr(layer.adapter, 'set_active_task'):
                layer.adapter.set_active_task(task_name)

        if hasattr(self, 'residual_bridge') and hasattr(self.residual_bridge, 'set_active_task'):
            self.residual_bridge.set_active_task(task_name)

        if self.task_frozen_experts:

            all_frozen = set()
            for experts in self.task_frozen_experts.values():
                all_frozen.update(experts)

            for layer in self.patched_layers:
                layer.adapter.task_frozen_experts = {
                    k: set(v) for k, v in self.task_frozen_experts.items()
                }
                layer.adapter.frozen_experts = all_frozen.copy()

            first_adapter = self.patched_layers[0].adapter if self.patched_layers else None
            if first_adapter:
                logger.info(f"[set_task_name] Task='{normalized_task}' | "
                           f"Synced frozen: wrapper={list(self.task_frozen_experts.keys())} → "
                           f"adapter.task_frozen={list(first_adapter.task_frozen_experts.keys())}, "
                           f"adapter.frozen_experts={len(first_adapter.frozen_experts)}")
        else:
            logger.info(f"[set_task_name] Task='{normalized_task}' | No frozen experts to sync")

        if self.training:

            if normalized_task in self.task_frozen_experts:
                frozen_by_this_task = self.task_frozen_experts[normalized_task]
                logger.info(f"[set_task_name] TRAIN mode: Unfreezing {len(frozen_by_this_task)} experts for '{normalized_task}'")
                for layer in self.patched_layers:
                    for expert_name in frozen_by_this_task:
                        layer.adapter.unfreeze_expert(expert_name)

            self._apply_frozen_experts_except(normalized_task)

    def _apply_frozen_experts(self):

        for layer in self.patched_layers:
            for expert_name in layer.adapter.frozen_experts:
                for p in layer.adapter.experts[expert_name].parameters():
                    p.requires_grad = False

    def _apply_frozen_experts_except(self, except_task: str):

        from .router import TaskAwareRouter
        normalized_except = TaskAwareRouter.normalize_task_type(except_task)

        experts_to_freeze = set()
        for task_type, expert_names in self.task_frozen_experts.items():
            if task_type != normalized_except:
                experts_to_freeze.update(expert_names)

        if not experts_to_freeze:
            return

        for layer in self.patched_layers:

            if not hasattr(layer.adapter, 'experts'):
                continue

            layer.adapter.task_frozen_experts = {
                k: set(v) for k, v in self.task_frozen_experts.items()
                if k != normalized_except
            }

            layer.adapter.frozen_experts = experts_to_freeze.copy()

            for expert_name in experts_to_freeze:
                if expert_name in layer.adapter.experts:
                    for p in layer.adapter.experts[expert_name].parameters():
                        p.requires_grad = False

        logger.info(f"[_apply_frozen_experts_except] Synced {len(experts_to_freeze)} frozen experts to adapters (except task: {normalized_except})")

    def _get_global_activation_counts(self, task_type: str = None):

        global_counts = torch.zeros(self.num_experts)
        total_samples = 0
        used_fallback = False

        from .router import TaskAwareRouter
        query_task_type = TaskAwareRouter.normalize_task_type(task_type) if task_type else None

        for layer in self.patched_layers:
            router = layer.adapter.router

            use_task_type = query_task_type or getattr(router, 'current_task_type', None)

            if use_task_type:
                counts = getattr(router, f'{use_task_type}_activation_counts', None)
                samples = getattr(router, f'{use_task_type}_total_samples', None)
                if counts is not None:
                    global_counts += counts.cpu()
                if samples is not None:
                    total_samples = max(total_samples, samples.item())
            elif hasattr(router, 'activation_counts'):

                if not used_fallback:
                    used_fallback = True
                global_counts += router.activation_counts.cpu()
                if hasattr(router, 'total_samples'):
                    total_samples = max(total_samples, router.total_samples.item())
            else:
                logger.warning(f"⚠️ [FALLBACK] The router does not have an activation_counts attribute, so activation statistics cannot be obtained.")

        return global_counts, total_samples

    def freeze_topk_activated_experts(self, task_name, k=None):

        encoder_frozen = []
        bridge_frozen = []

        if k is None:
            k = self.top_k

        global_activation, total_samples = self._get_global_activation_counts(task_type=task_name)

        logger.info(f"[freeze_topk_activated_experts] task={task_name}, total_samples={total_samples}")

        if getattr(self, 'disable_encoder_freeze', False):
            logger.info(f"[freeze_topk] ENCODER freeze SKIPPED - disable_encoder_freeze=True")
        else:

            _, topk_indices = global_activation.topk(k)
            encoder_frozen = [f"expert_{i}" for i in topk_indices.tolist()]

            for layer in self.patched_layers:
                for expert_name in encoder_frozen:
                    layer.adapter.freeze_expert(expert_name)

                layer.adapter.mark_task_frozen_experts(task_name, encoder_frozen)

        if getattr(self, 'disable_bridge_freeze', False):
            logger.info(f"[freeze_topk] BRIDGE freeze SKIPPED - disable_bridge_freeze=True")
            bridge_frozen = []
        else:
            if hasattr(self, 'residual_bridge') and hasattr(self.residual_bridge, 'freeze_topk_activated_experts'):
                result = self.residual_bridge.freeze_topk_activated_experts(
                    k=self.bridge_top_k, task_type=task_name
                )
                bridge_frozen = result if result is not None else []
            else:
                bridge_frozen = []

        all_frozen = encoder_frozen + bridge_frozen

        if task_name in self.task_frozen_experts:

            existing = set(self.task_frozen_experts[task_name])
            new = set(all_frozen)
            self.task_frozen_experts[task_name] = list(existing | new)
            logger.info(f"[freeze_topk] Accumulated experts for {task_name}: {len(existing)} + {len(new - existing)} new = {len(existing | new)}")
        else:
            self.task_frozen_experts[task_name] = all_frozen
        self.completed_tasks.add(task_name.lower())

        print(f"[CMMG] Task '{task_name}' completed. Frozen: encoder={encoder_frozen}, bridge={bridge_frozen}")

        return all_frozen

    def mark_task_completed(self, task_name):

        return self.freeze_topk_activated_experts(task_name)

    def reset_expert_stats(self):

        for layer in self.patched_layers:
            layer.adapter.router.reset_stats()

        if hasattr(self, 'residual_bridge'):
            self.residual_bridge.reset_stats()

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

        for task_type, expert_names in self.task_frozen_experts.items():
            frozen.update(expert_names)
        return list(frozen)

    def get_expert_activation_stats(self, task_type: str = None):

        global_counts = torch.zeros(self.num_experts)
        total_samples = 0

        from .router import TaskAwareRouter
        use_task_type = TaskAwareRouter.normalize_task_type(task_type) if task_type else None

        for i, layer in enumerate(self.patched_layers):
            if hasattr(layer.adapter, 'router'):
                router = layer.adapter.router

                query_task_type = use_task_type or router.current_task_type

                if query_task_type:
                    counts = getattr(router, f'{query_task_type}_activation_counts', None)
                    samples = getattr(router, f'{query_task_type}_total_samples', None)

                    if i == 0:
                        logger.info(f"[get_expert_activation_stats] layer0: query_task={query_task_type}, samples={samples.item() if samples is not None else 'None'}")

                    if counts is not None:
                        global_counts += counts.cpu()
                    if samples is not None:
                        total_samples = max(total_samples, samples.item())
                else:

                    if i == 0:
                        logger.warning(f"[get_expert_activation_stats] layer0: no task_type available")
                    logger.warning("⚠️ [FALLBACK] get_expert_activation_stats:  No task_type, use general attributes")
                    if hasattr(router, 'activation_counts'):
                        global_counts += router.activation_counts.cpu()
                    if hasattr(router, 'total_samples'):
                        total_samples = max(total_samples, router.total_samples.item())

        logger.info(f"[CMoEWrapper.get_expert_activation_stats] total_samples={total_samples}, num_layers={len(self.patched_layers)}")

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
            raw_gate = self.residual_bridge.gate.item()
            gate_value = torch.sigmoid(self.residual_bridge.gate).item()
            logger.info(f"[get_gate_value] raw_gate={raw_gate:.4f}, sigmoid(gate)={gate_value:.4f}")
            return gate_value

        task_count = len(self.completed_tasks)
        default_value = 0.1 + task_count * 0.08
        logger.warning(f"⚠️ [FALLBACK] get_gate_value: No ResidualBridge.gate, returns default value {default_value:.4f}")
        return default_value

    def get_frozen_experts(self):

        return self.get_all_frozen_experts()

    def get_router_gate_status(self):

        status = {}
        current_task = self.current_task_name.lower() if hasattr(self, 'current_task_name') and self.current_task_name else None

        logger.info(f"[CMoEWrapper.get_router_gate_status] current_task_name={self.current_task_name}")

        task_mapping = {
            'asc': 'masc', 'masc': 'masc',
            'ate': 'mate', 'mate': 'mate',
            'ner': 'mner', 'mner': 'mner',
            'absa': 'mabsa', 'mabsa': 'mabsa',
        }

        current_base_type = task_mapping.get(current_task, None)

        for task_type in ['masc', 'mate', 'mner', 'mabsa']:
            status[task_type] = (task_type == current_base_type)

        logger.info(f"[CMoEWrapper.get_router_gate_status] Returns status: {status}")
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
        global_activation, _ = self._get_global_activation_counts()

        sorted_indices = global_activation.argsort(descending=True)
        for idx in sorted_indices[:10]:
            name = f"expert_{idx}"
            count = int(global_activation[idx].item())
            frozen_str = "❄️" if name in all_frozen else "🔥"
            logger.info(f"  {name}: {count:,} activations {frozen_str}")

        logger.info("=" * 80)

    def save_expert_stats(self, session_name, phase="train", epoch=None):

        global_counts, total_samples = self._get_global_activation_counts()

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
            name = f"expert_{idx}"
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

    def save_cl_state(self, save_path: str):

        state = {
            "completed_tasks": list(self.completed_tasks),
            "task_frozen_experts": {k: list(v) for k, v in self.task_frozen_experts.items()},
        }

        try:
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            logger.info(f"[CMMG] CL state saved to {save_path}")
        except Exception as e:
            logger.error(f"[CMMG] Failed to save CL state: {e}")

    def restore_cl_state(self, state_path: str):

        import os
        if not os.path.exists(state_path):
            logger.warning(f"[CMMG] CL state file not found: {state_path}")
            return False

        try:
            with open(state_path, 'r', encoding='utf-8') as f:
                state = json.load(f)

            self.completed_tasks = set(state.get("completed_tasks", []))

            self.task_frozen_experts = {
                k: list(v) for k, v in state.get("task_frozen_experts", {}).items()
            }

            frozen_count_per_layer = []
            for layer_idx, layer in enumerate(self.patched_layers):
                layer.adapter.task_frozen_experts = {
                    k: set(v) for k, v in self.task_frozen_experts.items()
                }

                all_frozen = set()
                for experts in self.task_frozen_experts.values():
                    all_frozen.update(experts)
                layer.adapter.frozen_experts = all_frozen

                frozen_params_count = 0
                for expert_name in all_frozen:
                    if expert_name in layer.adapter.experts:
                        for p in layer.adapter.experts[expert_name].parameters():
                            p.requires_grad = False
                            frozen_params_count += 1

                frozen_count_per_layer.append(len(all_frozen))

            logger.info(f"[CMMG] CL state restored from {state_path}")
            logger.info(f"  - Completed tasks: {self.completed_tasks}")
            logger.info(f"  - Task frozen experts: {self.task_frozen_experts}")

            if frozen_count_per_layer:
                logger.info(f"  - 🔍 Verification: {frozen_count_per_layer[0]} experts frozen per layer (total {len(self.patched_layers)} layers)")

                first_adapter = self.patched_layers[0].adapter
                logger.info(f"  - 🔍 Layer0 adapter.frozen_experts: {first_adapter.frozen_experts}")
                logger.info(f"  - 🔍 Layer0 adapter.task_frozen_experts: {first_adapter.task_frozen_experts}")

            return True

        except Exception as e:
            logger.error(f"[CMMG] Failed to restore CL state: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False

    def verify_frozen_state(self) -> dict:

        result = {
            "wrapper_task_frozen_experts": self.task_frozen_experts,
            "wrapper_completed_tasks": list(self.completed_tasks),
            "layers_status": [],
            "requires_grad_violations": []
        }

        for layer_idx, layer in enumerate(self.patched_layers):
            adapter = layer.adapter

            if not hasattr(adapter, 'frozen_experts'):
                layer_status = {
                    "layer_idx": layer_idx,
                    "adapter_type": type(adapter).__name__,
                    "note": "SingleLoRAAdapter - no expert tracking"
                }
                result["layers_status"].append(layer_status)
                continue

            layer_status = {
                "layer_idx": layer_idx,
                "adapter_frozen_experts": list(adapter.frozen_experts),
                "adapter_task_frozen_experts": {k: list(v) for k, v in adapter.task_frozen_experts.items()},
            }

            for expert_name in adapter.frozen_experts:
                if hasattr(adapter, 'experts') and expert_name in adapter.experts:
                    for param_name, p in adapter.experts[expert_name].named_parameters():
                        if p.requires_grad:
                            result["requires_grad_violations"].append({
                                "layer": layer_idx,
                                "expert": expert_name,
                                "param": param_name
                            })

            result["layers_status"].append(layer_status)

        if result["layers_status"]:
            result["sample_layer"] = result["layers_status"][0]
            result["layers_status"] = f"{len(result['layers_status'])} layers (same status)"

        return result

    def reapply_frozen_state(self):

        if not self.task_frozen_experts:
            logger.info("[CMMG] reapply_frozen_state: No frozen experts to apply")
            return 0

        frozen_count = 0
        all_frozen = set()
        for experts in self.task_frozen_experts.values():
            all_frozen.update(experts)

        for layer in self.patched_layers:

            if not hasattr(layer.adapter, 'experts'):
                continue
            for expert_name in all_frozen:
                if expert_name in layer.adapter.experts:
                    for p in layer.adapter.experts[expert_name].parameters():
                        if p.requires_grad:
                            p.requires_grad = False
                            frozen_count += 1

        if frozen_count > 0:
            logger.warning(f"[CMMG] ⚠️ reapply_frozen_state: Fixed {frozen_count} params that had requires_grad=True (should be False)")
        else:
            logger.info(f"[CMMG] ✓ reapply_frozen_state: All {len(all_frozen)} frozen experts confirmed (requires_grad=False)")

        return frozen_count

cmmg_ModelWrapper = CMoEWrapper
