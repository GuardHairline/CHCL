import logging
import json
import os
from typing import Dict, List, Optional, Any
from datetime import datetime

logger = logging.getLogger(__name__)

class CMoEDiagnosticLogger:

    def __init__(self, save_dir: str = None):
        self.save_dir = save_dir
        self.logs = []
        self.current_phase = "unknown"
        self.current_task = None
        self.current_session = None
        self.call_count = 0

        self.log_frequency = 100
        self.detailed_log_count = 5

    def set_phase(self, phase: str, task: str = None, session: str = None):

        self.current_phase = phase
        self.current_task = task
        self.current_session = session
        self.call_count = 0

        logger.info(f"[Diagnostic] Phase changed to: {phase}, task={task}, session={session}")

    def log_component_state(self, wrapper, full_model=None,
                           selected_experts: Dict[int, List[int]] = None,
                           force: bool = False):

        self.call_count += 1

        if not force and self.call_count > self.detailed_log_count:
            if self.call_count % self.log_frequency != 0:
                return

        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "call_count": self.call_count,
            "phase": self.current_phase,
            "task": self.current_task,
            "session": self.current_session,
            "training_mode": wrapper.training if hasattr(wrapper, 'training') else None,
        }

        log_entry["router"] = self._get_router_state(wrapper)

        log_entry["frozen_experts"] = self._get_frozen_state(wrapper)

        if selected_experts:
            log_entry["selected_experts"] = selected_experts

        if full_model:
            log_entry["head"] = self._get_head_state(full_model)

        self.logs.append(log_entry)

        self._print_summary(log_entry)

    def _get_router_state(self, wrapper) -> Dict[str, Any]:

        state = {
            "current_task_type": None,
            "gate_trainable": {},
            "gate_requires_grad": {},
        }

        if not hasattr(wrapper, 'patched_layers') or len(wrapper.patched_layers) == 0:
            return state

        first_adapter = wrapper.patched_layers[0].adapter
        if hasattr(first_adapter, 'router'):
            router = first_adapter.router
            state["current_task_type"] = getattr(router, 'current_task_type', None)

            if hasattr(router, 'task_gates'):
                for task_type, gate in router.task_gates.items():

                    for param in gate.parameters():
                        state["gate_requires_grad"][task_type] = param.requires_grad
                        break

        return state

    def _get_frozen_state(self, wrapper) -> Dict[str, Any]:

        state = {
            "task_frozen_experts": {},
            "adapter_frozen_experts": [],
            "total_frozen_count": 0,
            "all_frozen_list": [],
        }

        if hasattr(wrapper, 'task_frozen_experts'):
            state["task_frozen_experts"] = {
                k: list(v) if isinstance(v, (set, list)) else v
                for k, v in wrapper.task_frozen_experts.items()
            }

        if hasattr(wrapper, 'patched_layers') and len(wrapper.patched_layers) > 0:

            first_adapter = wrapper.patched_layers[0].adapter
            if hasattr(first_adapter, 'frozen_experts'):
                state["adapter_frozen_experts"] = list(first_adapter.frozen_experts)

            if hasattr(first_adapter, 'task_frozen_experts'):
                state["adapter_task_frozen"] = {
                    k: list(v) if isinstance(v, (set, list)) else v
                    for k, v in first_adapter.task_frozen_experts.items()
                }

        if hasattr(wrapper, 'get_all_frozen_experts'):
            all_frozen = wrapper.get_all_frozen_experts()
            state["all_frozen_list"] = all_frozen
            state["total_frozen_count"] = len(all_frozen)

        return state

    def _get_head_state(self, full_model) -> Dict[str, Any]:

        state = {
            "current_session": None,
            "head_class": None,
            "registered_sessions": [],
        }

        if hasattr(full_model, 'current_session'):
            state["current_session"] = full_model.current_session

        if hasattr(full_model, 'head') and full_model.head is not None:
            state["head_class"] = full_model.head.__class__.__name__

        if hasattr(full_model, 'head_manager'):
            state["registered_sessions"] = full_model.head_manager.get_all_sessions()
        elif hasattr(full_model, 'task_heads'):
            state["registered_sessions"] = list(full_model.task_heads.keys())

        return state

    def _print_summary(self, entry: Dict):

        phase_emoji = "🏋️" if entry["phase"] == "train" else "📊"
        mode_emoji = "🔄" if entry.get("training_mode") else "❄️"

        router_info = entry.get("router", {})
        frozen_info = entry.get("frozen_experts", {})
        head_info = entry.get("head", {})

        msg = (
            f"\n{'='*60}\n"
            f"{phase_emoji} [CMMG Diagnostic] Call #{entry['call_count']} {mode_emoji}\n"
            f"   Phase: {entry['phase']} | Task: {entry['task']} | Session: {entry['session']}\n"
            f"   Training Mode: {entry.get('training_mode')}\n"
            f"   Router active task: {router_info.get('current_task_type')}\n"
            f"   Router gates requires_grad: {router_info.get('gate_requires_grad')}\n"
            f"   Total frozen experts (CMMG): {frozen_info.get('total_frozen_count')}\n"
            f"   Frozen by task (CMMG): {frozen_info.get('task_frozen_experts')}\n"
            f"   Adapter frozen (CMMG): {frozen_info.get('adapter_frozen_experts')}\n"
            f"   Current head session: {head_info.get('current_session')}\n"
            f"   Head class: {head_info.get('head_class')}\n"
            f"{'='*60}"
        )

        logger.info(msg)
        print(msg)

    def log_expert_selection(self, layer_idx: int, task_type: str,
                            selected_indices: List[int],
                            excluded_indices: List[int] = None,
                            frozen_experts: List[str] = None):

        if self.call_count > self.detailed_log_count:
            if self.call_count % self.log_frequency != 0:
                return

        msg = (
            f"[ExpertSelection] Layer {layer_idx} | Task: {task_type}\n"
            f"   Selected: {selected_indices}\n"
            f"   Excluded: {excluded_indices}\n"
            f"   Frozen: {frozen_experts}"
        )
        logger.info(msg)

    def save_logs(self, filename: str = None):

        if not self.save_dir:
            return

        if filename is None:
            filename = f"cmoe_diagnostic_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        filepath = os.path.join(self.save_dir, filename)

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.logs, f, indent=2, ensure_ascii=False)

        logger.info(f"[Diagnostic] Logs saved to {filepath}")
        return filepath

    def get_summary(self) -> Dict:

        if not self.logs:
            return {"total_logs": 0}

        return {
            "total_logs": len(self.logs),
            "phases": list(set(log.get("phase") for log in self.logs)),
            "tasks": list(set(log.get("task") for log in self.logs if log.get("task"))),
            "sessions": list(set(log.get("session") for log in self.logs if log.get("session"))),
        }

_diagnostic_logger: Optional[CMoEDiagnosticLogger] = None

def get_diagnostic_logger(save_dir: str = None) -> CMoEDiagnosticLogger:

    global _diagnostic_logger
    if _diagnostic_logger is None:
        _diagnostic_logger = CMoEDiagnosticLogger(save_dir)
    elif save_dir and _diagnostic_logger.save_dir != save_dir:
        _diagnostic_logger.save_dir = save_dir
    return _diagnostic_logger

def reset_diagnostic_logger():

    global _diagnostic_logger
    _diagnostic_logger = None
