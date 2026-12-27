import os
import torch
import torch.nn as nn
from typing import Dict, Optional, Any, List
from dataclasses import dataclass
import logging
import argparse
try:
    from torch.serialization import add_safe_globals
except ImportError:
    add_safe_globals = None
logger = logging.getLogger(__name__)

@dataclass
class TaskHeadInfo:
    session_name: str
    task_name: str
    head: nn.Module
    args: Any
    created_at: str
    is_frozen: bool = False
    head_key: Optional[str] = None

    def freeze(self):
        for param in self.head.parameters():
            param.requires_grad = False
        self.is_frozen = True

    def unfreeze(self):
        for param in self.head.parameters():
            param.requires_grad = True
        self.is_frozen = False

class TaskHeadManager:

    def __init__(self, base_model,  device='cuda'):
        self.base_model = base_model
        self.device = device

        self._task_heads: Dict[str, TaskHeadInfo] = {}

        self._session_to_headkey: Dict[str, str] = {}

        self._current_session: Optional[str] = None
        self._current_head: Optional[nn.Module] = None

        self._head_usage_count: Dict[str, int] = {}
    def _resolve_key(self, session_name: str) -> Optional[str]:
        return self._session_to_headkey.get(session_name)
    def register_head(self, session_name: str, task_name: str,
                     head: nn.Module, args: Any, freeze: bool = False,
                     head_key: Optional[str] = None) -> bool:

        key = head_key or session_name

        if session_name in self._session_to_headkey:
            logger.warning(f"Session '{session_name}' already registered (mapped to '{self._session_to_headkey[session_name]}'). Overwriting mapping.")
        self._session_to_headkey[session_name] = key

        if key in self._task_heads:
            logger.info(f"♻️ Head '{key}' already exists. Session '{session_name}' will reuse it.")

            return True

        head = head.to(self.device)

        import time
        head_info = TaskHeadInfo(
            session_name=session_name,
            task_name=task_name,
            head=head,
            args=args,
            created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            is_frozen=freeze,
            head_key=key
        )

        if freeze:
            head_info.freeze()

        self._task_heads[key] = head_info
        self._head_usage_count[key] = 0

        logger.info(f"Registered task head: {key} ({task_name}), frozen={freeze}, session='{session_name}'")
        return True

    def create_and_register_head(self, session_name: str, task_name: str,
                                args: Any,
                                head_key: Optional[str] = None) -> Optional[nn.Module]:

        key = head_key or session_name

        if key in self._task_heads:
            logger.info(f"Task head '{key}' already exists, reusing (session '{session_name}')")
            self._session_to_headkey[session_name] = key
            return self._task_heads[key].head
        try:
            from models.task_heads.get_head import get_head

            head = get_head(task_name, self.base_model, args)

            self.register_head(session_name, task_name, head, args, head_key=head_key)

            return head

        except Exception as e:
            logger.error(f"Failed to create head for '{session_name}': {e}")
            import traceback
            traceback.print_exc()
            return None

    def set_active_head(self, session_name: str, strict: bool = True) -> bool:

        key = self._resolve_key(session_name)

        if not key or key not in self._task_heads:
            msg = f"Session '{session_name}' not mapped to any registered head."
            if strict: raise ValueError(msg)
            logger.warning(msg)
            return False

        head_info = self._task_heads[key]
        self._current_session = session_name
        self._current_head = head_info.head

        self._head_usage_count[key] += 1

        logger.debug(f"Switched to head: {key} (Session: {session_name})")
        return True

    def get_current_head(self) -> Optional[nn.Module]:
        return self._current_head

    def get_current_session(self) -> Optional[str]:
        return self._current_session

    def get_head(self, session_name: str) -> Optional[nn.Module]:
        key = self._resolve_key(session_name)
        if key and key in self._task_heads:
            return self._task_heads[key].head
        return None

    def get_task_name(self, session_name: str) -> Optional[str]:
        key = self._resolve_key(session_name)
        if key and key in self._task_heads:
            return self._task_heads[key].task_name
        return None

    def has_head(self, session_name: str) -> bool:
        key = self._resolve_key(session_name)
        return key is not None and key in self._task_heads

    def remove_head(self, session_name: str) -> bool:

        if session_name not in self._session_to_headkey:
            return False

        key = self._session_to_headkey[session_name]

        del self._session_to_headkey[session_name]

        has_refs = any(k == key for k in self._session_to_headkey.values())

        if not has_refs:
            if key in self._task_heads:
                del self._task_heads[key]
            if key in self._head_usage_count:
                del self._head_usage_count[key]
            logger.info(f"Removed physical head '{key}' (was linked to '{session_name}')")
        else:
            logger.info(f"Unmapped session '{session_name}' from head '{key}' (Head still active)")

        if self._current_session == session_name:
            self._current_session = None
            self._current_head = None

        return True

    def freeze_head(self, session_name: str) -> bool:
        key = self._resolve_key(session_name)
        if key and key in self._task_heads:
            self._task_heads[key].freeze()
            return True
        return False

    def freeze_all_except(self, session_name: str) -> int:
        target_key = self._resolve_key(session_name)
        count = 0
        for key, info in self._task_heads.items():
            if key != target_key:
                info.freeze()
                count += 1
            else:
                info.unfreeze()
        return count

    def unfreeze_head(self, session_name: str) -> bool:
        key = self._resolve_key(session_name)
        if key and key in self._task_heads:
            self._task_heads[key].unfreeze()
            return True
        return False

    def get_all_sessions(self) -> List[str]:
        return list(self._session_to_headkey.keys())

    def get_head_count(self) -> int:
        return len(self._task_heads)

    def save_heads(self, save_path: str) -> bool:
        try:
            state = {
                'physical_heads': {
                    key: {
                        'state_dict': info.head.state_dict(),
                        'task_name': info.task_name,
                        'args': info.args,
                        'created_at': info.created_at,
                        'is_frozen': info.is_frozen
                    }
                    for key, info in self._task_heads.items()
                },
                'session_mapping': self._session_to_headkey
            }
            torch.save(state, save_path)
            logger.info(f"Saved {len(self._task_heads)} heads and {len(self._session_to_headkey)} sessions to {save_path}")
            return True
        except Exception as e:
            logger.error(f"Save failed: {e}")
            return False
    def _torch_load_with_weights(self, load_path, map_location):

        if add_safe_globals is not None:
            try:
                add_safe_globals([argparse.Namespace])
            except Exception:
                pass

        try:
            return torch.load(load_path, map_location=map_location, weights_only=False)
        except TypeError:
            return torch.load(load_path, map_location=map_location)
    def load_heads(self, load_path: str, strict: bool = False) -> int:
        if not os.path.exists(load_path):
            if strict: raise FileNotFoundError(load_path)
            return 0

        try:
            state = self._torch_load_with_weights(load_path, map_location=self.device)

            if isinstance(state, dict) and 'physical_heads' in state:
                phy_heads = state['physical_heads']
                mapping = state.get('session_mapping', {})
            else:
                phy_heads = {}
                mapping = {}
                for k, v in state.items():
                    phy_heads[k] = {
                        'state_dict': v['head_state_dict'],
                        'task_name': v['task_name'],
                        'args': v['args']
                    }
                    mapping[k] = k

            loaded = 0
            self._session_to_headkey.update(mapping)

            for key, data in phy_heads.items():
                try:
                    self.create_and_register_head(
                        session_name=key,
                        task_name=data['task_name'],
                        args=data['args'],
                        head_key=key
                    )

                    if key in self._task_heads:
                        self._task_heads[key].head.load_state_dict(data['state_dict'])

                        if data.get('is_frozen', False):
                            self._task_heads[key].freeze()

                        loaded += 1

                except Exception as e:
                    logger.warning(f"Failed to restore head '{key}': {e}")

            logger.info(f"Restored {loaded} physical heads.")
            return loaded

        except Exception as e:
            logger.error(f"Load failed: {e}")
            return 0

    def print_summary(self):
        print(f"\n[HeadManager] Physical Heads: {len(self._task_heads)} | Mapped Sessions: {len(self._session_to_headkey)}")
        for key, info in self._task_heads.items():
            sessions = [s for s, k in self._session_to_headkey.items() if k == key]
            print(f"  - Key: {key:<20} | Task: {info.task_name:<5} | Used by: {sessions}")

def create_task_head_manager(base_model, device='cuda') -> TaskHeadManager:
    return TaskHeadManager(base_model, device)
