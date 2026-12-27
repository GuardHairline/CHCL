from CMMG import (
    CMoEWrapper,
    DynamicRouter,
    MoEAdapter,
    ResidualBridge,
    LoRAExpert,
    LayerWrapper,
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

cmmg_ModelWrapper = CMoEWrapper
cmmg_Block = MoEAdapter
PureDynamicRouter = DynamicRouter
CrossModalAdapter = ResidualBridge
cmmg_LayerWrapper = LayerWrapper

get_text_encoder_expert_config = get_encoder_expert_config
get_cross_modal_expert_config = get_bridge_expert_config
get_expert_config = get_all_expert_config
DEFAULT_TEXT_EXPERTS = DEFAULT_ENCODER_EXPERTS
DEFAULT_CROSS_MODAL_EXPERTS = DEFAULT_BRIDGE_EXPERTS
DEFAULT_TEXT_TOP_K = DEFAULT_ENCODER_TOP_K
DEFAULT_CROSS_MODAL_TOP_K = DEFAULT_BRIDGE_TOP_K

__all__ = [
    'cmmg_ModelWrapper',
    'cmmg_Block',
    'PureDynamicRouter',
    'CrossModalAdapter',
    'cmmg_LayerWrapper',
    'get_text_encoder_expert_config',
    'get_cross_modal_expert_config',
    'get_expert_config',
    'LoRAExpert',
    'DEFAULT_TEXT_EXPERTS',
    'DEFAULT_CROSS_MODAL_EXPERTS',
    'DEFAULT_TEXT_TOP_K',
    'DEFAULT_CROSS_MODAL_TOP_K',
    'TASK_NAME_MAP',
    'MODE_NAME_MAP',
]
