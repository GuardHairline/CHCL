TASK_NAME_MAP = {"masc": 0, "mate": 1, "mner": 2, "mabsa": 3}
MODE_NAME_MAP = {"text_only": 0, "multimodal": 1}

def get_encoder_expert_config(hidden_size=768, r=8, num_experts=24):

    configs = {}

    for i in range(num_experts):
        configs[f"expert_{i}"] = {
            "dim": hidden_size,
            "r": r,
            "location": "encoder"
        }

    return configs

def get_bridge_expert_config(hidden_size=768, r=8, num_flex=10):

    configs = {}

    for i in range(num_flex):
        configs[f"bridge_expert_{i}"] = {
            "dim": hidden_size,
            "r": r,
            "location": "bridge"
        }

    return configs

def get_all_expert_config(hidden_size=768, r=8, num_encoder_experts=30, num_bridge_flex=10):

    configs = {}
    configs.update(get_encoder_expert_config(hidden_size, r, num_encoder_experts))
    configs.update(get_bridge_expert_config(hidden_size, r, num_bridge_flex))
    return configs

DEFAULT_ENCODER_EXPERTS = 15
DEFAULT_BRIDGE_EXPERTS = 10
DEFAULT_ENCODER_TOP_K = 3
DEFAULT_BRIDGE_TOP_K = 2
