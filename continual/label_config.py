from typing import Dict, Tuple, List, Optional
from dataclasses import dataclass
from enum import Enum

class TaskType(Enum):

    TOKEN_LEVEL = "token"
    SENTENCE_LEVEL = "sentence"

@dataclass
class TaskLabelConfig:

    task_name: str
    task_type: TaskType
    num_labels: int
    label_names: List[str]
    label_descriptions: Dict[int, str]
    sentiment_mapping: Optional[Dict[int, Tuple[int, int]]] = None

    def get_label_text(self, label_id: int) -> str:

        return self.label_descriptions.get(label_id, f"label_{label_id}")

    def validate_label_id(self, label_id: int) -> bool:

        return 0 <= label_id < self.num_labels

class UnifiedLabelManager:

    def __init__(self):
        self._task_configs: Dict[str, TaskLabelConfig] = {}
        self._global_label_mapping: Dict[Tuple[str, int], int] = {}
        self._reverse_mapping: Dict[int, Tuple[str, int]] = {}
        self._initialize_task_configs()
        self._build_global_mapping()

    def _initialize_task_configs(self):

        self._task_configs["mabsa"] = TaskLabelConfig(
            task_name="mabsa",
            task_type=TaskType.TOKEN_LEVEL,
            num_labels=7,
            label_names=["O", "B-NEG", "I-NEG", "B-NEU", "I-NEU", "B-POS", "I-POS"],
            label_descriptions={
                0: "outside",
                1: "begin negative aspect",
                2: "inside negative aspect",
                3: "begin neutral aspect",
                4: "inside neutral aspect",
                5: "begin positive aspect",
                6: "inside positive aspect"
            },
            sentiment_mapping={
                -1: (1, 2),
                0: (3, 4),
                1: (5, 6)
            }
        )

        self._task_configs["masc"] = TaskLabelConfig(
            task_name="masc",
            task_type=TaskType.SENTENCE_LEVEL,
            num_labels=3,
            label_names=["NEG", "NEU", "POS"],
            label_descriptions={
                0: "negative sentiment",
                1: "neutral sentiment",
                2: "positive sentiment"
            },
            sentiment_mapping={
                -1: (0, 0),
                0: (1, 1),
                1: (2, 2)
            }
        )

        self._task_configs["mate"] = TaskLabelConfig(
            task_name="mate",
            task_type=TaskType.TOKEN_LEVEL,
            num_labels=3,
            label_names=["O", "B", "I"],
            label_descriptions={
                0: "outside aspect term",
                1: "begin aspect term",
                2: "inside aspect term"
            }
        )

        self._task_configs["mner"] = TaskLabelConfig(
            task_name="mner",
            task_type=TaskType.TOKEN_LEVEL,
            num_labels=9,
            label_names=[
                "O",
                "B-PER", "I-PER",
                "B-ORG", "I-ORG",
                "B-LOC", "I-LOC",
                "B-MISC", "I-MISC"
            ],
            label_descriptions={
                0: "outside entity",
                1: "begin person entity",
                2: "inside person entity",
                3: "begin organization entity",
                4: "inside organization entity",
                5: "begin location entity",
                6: "inside location entity",
                7: "begin miscellaneous entity",
                8: "inside miscellaneous entity"
            }
        )

    def _build_global_mapping(self):

        global_idx = 0
        for task_name, config in self._task_configs.items():
            for label_id in range(config.num_labels):
                key = (task_name, label_id)
                self._global_label_mapping[key] = global_idx
                self._reverse_mapping[global_idx] = key
                global_idx += 1

    def get_task_config(self, task_name: str) -> Optional[TaskLabelConfig]:

        return self._task_configs.get(task_name)

    def get_global_label_id(self, task_name: str, local_label_id: int) -> Optional[int]:

        return self._global_label_mapping.get((task_name, local_label_id))

    def get_task_and_label(self, global_label_id: int) -> Optional[Tuple[str, int]]:

        return self._reverse_mapping.get(global_label_id)

    def get_label_text_mapping(self) -> Dict[Tuple[str, int], str]:

        mapping = {}
        for task_name, config in self._task_configs.items():
            for label_id in range(config.num_labels):
                key = (task_name, label_id)
                mapping[key] = config.get_label_text(label_id)
        return mapping

    def get_label2idx(self) -> Dict[Tuple[str, int], int]:

        return self._global_label_mapping.copy()

    def get_task_num_labels(self, task_name: str) -> int:

        config = self._task_configs.get(task_name)
        return config.num_labels if config else 0

    def is_token_level_task(self, task_name: str) -> bool:

        config = self._task_configs.get(task_name)
        return config.task_type == TaskType.TOKEN_LEVEL if config else False

    def is_sentence_level_task(self, task_name: str) -> bool:

        config = self._task_configs.get(task_name)
        return config.task_type == TaskType.SENTENCE_LEVEL if config else False

    def get_sentiment_labels(self, task_name: str, sentiment: int) -> Optional[Tuple[int, int]]:

        config = self._task_configs.get(task_name)
        if config and config.sentiment_mapping:
            return config.sentiment_mapping.get(sentiment)
        return None

    def get_class_weights(self, task_name: str, device: str = "cpu") -> Optional['torch.Tensor']:

        import torch

        weights = {
            "masc": [5.0, 1.0, 2.0],
            "mner": [0.1, 10.0, 10.0, 18.0, 13.0, 12.0, 13.0, 13.0, 16.0],
            "mate": [0.5, 5.0, 5.0],
            "mabsa": [0.5, 20.0, 20.0, 6.0, 6.0, 10.0, 10.0],
        }
        weight_values = weights.get(task_name)
        if weight_values is None:
            return None

        return torch.tensor(weight_values, dtype=torch.float32, device=device)

    def create_label_groups(self) -> Dict[str, List[Tuple[str, int]]]:

        return {
            "O": [
                ("mabsa", 0), ("mate", 0), ("mner", 0)
            ],
            "NEG": [
                ("mabsa", 1), ("mabsa", 2),
                ("masc", 0)
            ],
            "NEU": [
                ("mabsa", 3), ("mabsa", 4),
                ("masc", 1)
            ],
            "POS": [
                ("mabsa", 5), ("mabsa", 6),
                ("masc", 2)
            ],
            "B_ENTITY": [
                ("mate", 1),
                ("mner", 1), ("mner", 3), ("mner", 5), ("mner", 7),
            ],
            "I_ENTITY": [
                ("mate", 2),
                ("mner", 2), ("mner", 4), ("mner", 6), ("mner", 8),
            ]
        }

    def validate_labels(self, task_name: str, labels: List[int]) -> Tuple[bool, str]:

        config = self._task_configs.get(task_name)
        if config is None:
            return False, f"Unknown task: {task_name}"

        for label_id in labels:
            if label_id == -100:
                continue
            if not config.validate_label_id(label_id):
                return False, f"Invalid label_id {label_id} for task {task_name} (valid range: 0-{config.num_labels-1})"

        return True, ""

    def print_summary(self):

        print("=" * 80)
        print("Unified Label Manager Summary")
        print("=" * 80)

        for task_name, config in self._task_configs.items():
            print(f"\n[{task_name.upper()}] {config.task_type.value}-level task")
            print(f"  Number of labels: {config.num_labels}")
            print(f"  Label names: {', '.join(config.label_names)}")

            print(f"  Global mapping:")
            for label_id in range(config.num_labels):
                global_id = self._global_label_mapping[(task_name, label_id)]
                desc = config.get_label_text(label_id)
                print(f"    {label_id} -> {global_id} ({desc})")

        print(f"\n{'=' * 80}")
        print(f"Total global labels: {len(self._global_label_mapping)}")
        print("=" * 80)

_global_label_manager = None

def get_label_manager() -> UnifiedLabelManager:

    global _global_label_manager
    if _global_label_manager is None:
        _global_label_manager = UnifiedLabelManager()
    return _global_label_manager

def build_global_label_mapping() -> Dict[Tuple[str, int], int]:

    return get_label_manager().get_label2idx()

def get_label_text_mapping() -> Dict[Tuple[str, int], str]:

    return get_label_manager().get_label_text_mapping()

def create_label_groups() -> Dict[str, List[Tuple[str, int]]]:

    return get_label_manager().create_label_groups()

def is_sequence_task(task_name: str) -> bool:

    return get_label_manager().is_token_level_task(task_name)

def get_class_weights(task_name: str, device: str = "cpu"):

    return get_label_manager().get_class_weights(task_name, device)
