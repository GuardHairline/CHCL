TASK_NAME_MAP = {"masc": 0, "mate": 1, "mner": 2, "mabsa": 3}
MODE_NAME_MAP = {"text_only": 0, "multimodal": 1}

def get_text_encoder_expert_config(hidden_size=768, r=8, num_experts=15):

    configs = {}

    for i in range(num_experts):
        configs[f"expert_flex_{i}"] = {
            "dim": hidden_size,
            "r": r,
            "location": "text_encoder"
        }

    return configs

def get_cross_modal_expert_config(hidden_size=768, r=8, num_flex=10):

    configs = {}

    for i in range(num_flex):
        configs[f"expert_flex_cross_{i}"] = {
            "dim": hidden_size,
            "r": r,
            "location": "cross_modal"
        }

    configs["expert_deqa"] = {
        "dim": hidden_size,
        "r": r,
        "location": "cross_modal"
    }

    return configs

def get_expert_config(hidden_size=768, r=8):

    configs = {}
    configs.update(get_text_encoder_expert_config(hidden_size, r))
    configs.update(get_cross_modal_expert_config(hidden_size, r))
    return configs

DEFAULT_TEXT_EXPERTS = 20
DEFAULT_CROSS_MODAL_EXPERTS = 11
DEFAULT_TEXT_TOP_K = 4
DEFAULT_CROSS_MODAL_TOP_K = 2
