from .config import (
    get_encoder_expert_config,
    get_bridge_expert_config,
    get_all_expert_config,
    DEFAULT_ENCODER_EXPERTS,
    DEFAULT_BRIDGE_EXPERTS,
    DEFAULT_ENCODER_TOP_K,
    DEFAULT_BRIDGE_TOP_K,
    TASK_NAME_MAP,
    MODE_NAME_MAP,
)

from .expert import LoRAExpert
from .router import TaskAwareRouter
from .moe_adapter import MoEAdapter
from .residual_bridge import ResidualBridge
from .wrapper import CMoEWrapper, LayerWrapper
from .visualization import CMoEVisualizer, create_demo_visualizations
from .component_hash_tracker import (
    ComponentHashTracker,
    get_hash_tracker,
    record_training_hashes,
    verify_eval_hashes
)

cmmg_ModelWrapper = CMoEWrapper
cmmg_Block = MoEAdapter
DynamicRouter = TaskAwareRouter
PureDynamicRouter = TaskAwareRouter
CrossModalAdapter = ResidualBridge
cmmg_LayerWrapper = LayerWrapper

__all__ = [

    'CMoEWrapper',
    'TaskAwareRouter',
    'MoEAdapter',
    'ResidualBridge',
    'LoRAExpert',
    'LayerWrapper',
    'CMoEVisualizer',
    'create_demo_visualizations',

    'ComponentHashTracker',
    'get_hash_tracker',
    'record_training_hashes',
    'verify_eval_hashes',

    'get_encoder_expert_config',
    'get_bridge_expert_config',
    'get_all_expert_config',
    'DEFAULT_ENCODER_EXPERTS',
    'DEFAULT_BRIDGE_EXPERTS',
    'DEFAULT_ENCODER_TOP_K',
    'DEFAULT_BRIDGE_TOP_K',
    'TASK_NAME_MAP',
    'MODE_NAME_MAP',

    'cmmg_ModelWrapper',
    'cmmg_Block',
    'DynamicRouter',
    'PureDynamicRouter',
    'CrossModalAdapter',
    'cmmg_LayerWrapper',
]
