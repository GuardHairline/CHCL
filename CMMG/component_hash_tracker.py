import torch
import hashlib
import json
import os
import logging
from typing import Dict, List, Optional, Set, Any
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

class ComponentHashTracker:

    COMPONENT_TYPES = [
        'backbone',
        'router_gate_masc',
        'router_gate_mate',
        'router_gate_mner',
        'router_gate_mabsa',
        'experts',
        'task_head',
        'residual_bridge',
    ]

    def __init__(self, save_dir: str = None):

        self.save_dir = Path(save_dir) if save_dir else None

        self.training_hashes: Dict[str, Dict[str, str]] = {}

        self.eval_hashes: Dict[str, Dict[str, str]] = {}

        self.differences: Dict[str, List[Dict]] = {}

    @staticmethod
    def compute_param_hash(params: torch.Tensor) -> str:

        param_bytes = params.detach().cpu().numpy().tobytes()
        return hashlib.sha256(param_bytes).hexdigest()[:16]

    @staticmethod
    def compute_module_hash(module: torch.nn.Module) -> str:

        hasher = hashlib.sha256()
        for name, param in module.named_parameters():
            param_bytes = param.detach().cpu().numpy().tobytes()
            hasher.update(param_bytes)
        return hasher.hexdigest()[:16]

    @staticmethod
    def compute_state_dict_hash(state_dict: Dict[str, torch.Tensor]) -> str:

        hasher = hashlib.sha256()
        for key in sorted(state_dict.keys()):
            param = state_dict[key]
            if isinstance(param, torch.Tensor):
                param_bytes = param.detach().cpu().numpy().tobytes()
                hasher.update(key.encode())
                hasher.update(param_bytes)
        return hasher.hexdigest()[:16]

    def extract_component_hashes(self,
                                  full_model,
                                  task_name: str,
                                  session_name: str,
                                  frozen_experts: List[str] = None) -> Dict[str, str]:

        hashes = {}
        base_model = full_model.base_model if hasattr(full_model, 'base_model') else full_model

        try:
            if hasattr(base_model, 'base_model') and hasattr(base_model.base_model, 'text_encoder'):
                backbone = base_model.base_model.text_encoder
                hashes['backbone'] = self.compute_module_hash(backbone)
            elif hasattr(base_model, 'text_encoder'):
                hashes['backbone'] = self.compute_module_hash(base_model.text_encoder)
            else:
                hashes['backbone'] = 'NOT_FOUND'
        except Exception as e:
            hashes['backbone'] = f'ERROR:{str(e)[:20]}'
            logger.debug(f"Failed to compute backbone hash: {e}")

        try:
            if hasattr(base_model, 'patched_layers') and len(base_model.patched_layers) > 0:

                for gate_name in ['masc', 'mate', 'mner', 'mabsa']:
                    gate_hasher = hashlib.sha256()
                    gate_found = False
                    for layer_idx, layer in enumerate(base_model.patched_layers):
                        router = layer.adapter.router
                        if hasattr(router, 'task_gates') and gate_name in router.task_gates:
                            gate = router.task_gates[gate_name]
                            for param in gate.parameters():
                                gate_hasher.update(param.detach().cpu().numpy().tobytes())
                            gate_found = True
                    if gate_found:
                        hashes[f'router_gate_{gate_name}'] = gate_hasher.hexdigest()[:16]
        except Exception as e:
            logger.debug(f"Failed to compute router gate hash: {e}")

        try:
            if hasattr(base_model, 'patched_layers') and len(base_model.patched_layers) > 0:

                first_adapter = base_model.patched_layers[0].adapter
                if hasattr(first_adapter, 'experts'):
                    for expert_name in first_adapter.experts.keys():
                        expert_hasher = hashlib.sha256()
                        for layer_idx, layer in enumerate(base_model.patched_layers):
                            if expert_name in layer.adapter.experts:
                                expert = layer.adapter.experts[expert_name]
                                for param in expert.parameters():
                                    expert_hasher.update(param.detach().cpu().numpy().tobytes())
                        hash_val = expert_hasher.hexdigest()[:16]
                        is_frozen = expert_name in (frozen_experts or [])
                        hashes[f'expert_{expert_name}'] = f"{hash_val}[{'frozen' if is_frozen else 'active'}]"
        except Exception as e:
            logger.debug(f"Failed to compute expert hash: {e}")

        try:
            if hasattr(full_model, 'head'):
                hashes[f'head_{session_name}'] = self.compute_module_hash(full_model.head)
            if hasattr(full_model, 'head_manager'):

                head = full_model.head_manager.get_head(session_name)
                if head is not None:
                    hashes[f'head_{session_name}'] = self.compute_module_hash(head)
        except Exception as e:
            logger.debug(f"Failed to compute head hash: {e}")

        try:
            if hasattr(base_model, 'residual_bridge'):
                hashes['residual_bridge'] = self.compute_module_hash(base_model.residual_bridge)
        except Exception as e:
            logger.debug(f"Failed to compute residual_bridge hash: {e}")

        return hashes

    def record_training_complete(self,
                                   full_model,
                                   task_name: str,
                                   session_name: str,
                                   frozen_experts: List[str] = None):

        hashes = self.extract_component_hashes(full_model, task_name, session_name, frozen_experts)

        self.training_hashes[session_name] = {
            'task_name': task_name,
            'timestamp': datetime.now().isoformat(),
            'frozen_experts': frozen_experts or [],
            'hashes': hashes
        }

        logger.info(f"[HashTracker] 📝 Recorded training hashes for {session_name}")
        logger.info(f"  - Components tracked: {len(hashes)}")

        if self.save_dir:
            self.save()

    def verify_eval_components(self,
                                full_model,
                                task_name: str,
                                session_name: str,
                                frozen_experts: List[str] = None) -> Dict[str, Any]:

        eval_hashes = self.extract_component_hashes(full_model, task_name, session_name, frozen_experts)

        self.eval_hashes[session_name] = {
            'task_name': task_name,
            'timestamp': datetime.now().isoformat(),
            'current_frozen_experts': frozen_experts or [],
            'hashes': eval_hashes
        }

        result = {
            'match': True,
            'differences': [],
            'eval_hashes': eval_hashes
        }

        if session_name not in self.training_hashes:
            result['match'] = False
            result['error'] = f"No training hashes found for {session_name}"
            logger.warning(f"[HashTracker] ⚠️ No training record for {session_name}")
            return result

        train_record = self.training_hashes[session_name]
        train_hashes = train_record['hashes']
        train_frozen = set(train_record.get('frozen_experts', []))

        task_frozen_experts = set()
        for exp in train_frozen:
            task_frozen_experts.add(f'expert_{exp}' if not exp.startswith('expert_') else exp)

        all_components = set(train_hashes.keys()) | set(eval_hashes.keys())

        for component in sorted(all_components):
            train_hash = train_hashes.get(component, 'NOT_RECORDED')
            eval_hash = eval_hashes.get(component, 'NOT_FOUND')

            if component.startswith('expert_'):

                train_pure = train_hash.split('[')[0] if '[' in train_hash else train_hash
                eval_pure = eval_hash.split('[')[0] if '[' in eval_hash else eval_hash

                is_task_frozen = component in task_frozen_experts

                if train_pure != eval_pure:
                    if is_task_frozen:

                        result['match'] = False
                        result['differences'].append({
                            'component': component,
                            'train_hash': train_hash,
                            'eval_hash': eval_hash,
                            'status': 'FROZEN CHANGED ❌'
                        })
                    else:

                        result['differences'].append({
                            'component': component,
                            'train_hash': train_hash,
                            'eval_hash': eval_hash,
                            'status': 'SHARED UPDATED (expected)'
                        })
            else:
                if train_hash != eval_hash:
                    result['match'] = False
                    result['differences'].append({
                        'component': component,
                        'train_hash': train_hash,
                        'eval_hash': eval_hash,
                        'status': 'CHANGED ❌'
                    })

        self.differences[session_name] = result['differences']

        if result['match']:
            logger.info(f"[HashTracker] ✅ All components match for {session_name}")
        else:
            logger.error(f"[HashTracker] ❌ Component mismatch detected for {session_name}!")
            for diff in result['differences']:
                logger.error(f"  - {diff['component']}: {diff['status']}")
                logger.error(f"    Train: {diff['train_hash']}")
                logger.error(f"    Eval:  {diff['eval_hash']}")

        if self.save_dir:
            self.save()

        return result

    def generate_diagnostic_report(self) -> str:

        lines = []
        lines.append("=" * 80)
        lines.append("📊 Component Hash Tracker Diagnostic Report")
        lines.append("=" * 80)
        lines.append("")

        lines.append("📝 Training Records:")
        lines.append("-" * 40)
        for session_name, record in self.training_hashes.items():
            lines.append(f"  {session_name} ({record['task_name']})")
            lines.append(f"    Timestamp: {record['timestamp']}")
            lines.append(f"    Frozen experts: {record['frozen_experts']}")
            lines.append(f"    Components: {len(record['hashes'])}")
        lines.append("")

        if self.differences:
            lines.append("❌ Detected Differences:")
            lines.append("-" * 40)
            for session_name, diffs in self.differences.items():
                if diffs:
                    lines.append(f"  {session_name}:")
                    for diff in diffs:
                        lines.append(f"    - {diff['component']}")
                        lines.append(f"      Train: {diff['train_hash']}")
                        lines.append(f"      Eval:  {diff['eval_hash']}")
        else:
            lines.append("✅ No differences detected")

        lines.append("")
        lines.append("=" * 80)

        return "\n".join(lines)

    def save(self, filename: str = "component_hashes.json"):

        if not self.save_dir:
            return

        self.save_dir.mkdir(parents=True, exist_ok=True)
        save_path = self.save_dir / filename

        data = {
            'training_hashes': self.training_hashes,
            'eval_hashes': self.eval_hashes,
            'differences': self.differences
        }

        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.debug(f"[HashTracker] Saved to {save_path}")

    def load(self, filename: str = "component_hashes.json"):

        if not self.save_dir:
            return

        load_path = self.save_dir / filename
        if not load_path.exists():
            return

        with open(load_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.training_hashes = data.get('training_hashes', {})
        self.eval_hashes = data.get('eval_hashes', {})
        self.differences = data.get('differences', {})

        logger.info(f"[HashTracker] Loaded {len(self.training_hashes)} training records")

_tracker_instance: Optional[ComponentHashTracker] = None

def get_hash_tracker(save_dir: str = None) -> ComponentHashTracker:

    global _tracker_instance
    if _tracker_instance is None:
        _tracker_instance = ComponentHashTracker(save_dir)
    elif save_dir and _tracker_instance.save_dir is None:
        _tracker_instance.save_dir = Path(save_dir)
    return _tracker_instance

def record_training_hashes(full_model, task_name: str, session_name: str,
                           frozen_experts: List[str] = None, save_dir: str = None):

    tracker = get_hash_tracker(save_dir)
    tracker.record_training_complete(full_model, task_name, session_name, frozen_experts)

def verify_eval_hashes(full_model, task_name: str, session_name: str,
                       frozen_experts: List[str] = None, save_dir: str = None) -> Dict[str, Any]:

    tracker = get_hash_tracker(save_dir)
    return tracker.verify_eval_components(full_model, task_name, session_name, frozen_experts)
