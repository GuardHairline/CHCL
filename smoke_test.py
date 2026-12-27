import json
from pathlib import Path

import torch

from CMMG.expert import LoRAExpert
from CMMG.router import TaskAwareRouter
from data.NER_transformer import process_data
from scripts.train_with_zero_shot import _build_args


def main():
    torch.manual_seed(42)
    configs = sorted(Path("scripts/configs/local_cmmg").glob("seq*.json"))
    assert len(configs) == 6
    for path in configs:
        config = json.loads(path.read_text(encoding="utf-8"))
        assert len(config["tasks"]) == 8
        for task in config["tasks"]:
            args = _build_args(task, config["global_params"], "")
            assert (args.ta_moe_num_experts, args.ta_moe_top_k) == (24, 3)
            assert (args.rb_moe_num_experts, args.rb_moe_top_k) == (15, 3)
    assert process_data(["IMGID:1", "Hi\tO", "Alex\tB-PER"]) == ["Hi\t$T$", "Alex", "-1", "1"]
    x = torch.randn(2, 5, 16)
    expert = LoRAExpert(16).eval()
    y = expert(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.sum().backward()
    assert expert.lora_B.weight.grad is not None
    for size in (24, 15):
        router = TaskAwareRouter(16, size, top_k=3).eval()
        for name in ("masc", "mate", "mner", "mabsa"):
            ids, weights = router(x, task_type=name, excluded_experts={0})
            assert ids.shape == weights.shape == (2, 3)
            assert (ids > 0).all() and (ids < size).all()
            assert torch.allclose(weights.sum(-1), torch.ones(2))
    print("Passed: 48 stage configurations, NER conversion, LoRA and task-aware routing.")


if __name__ == "__main__":
    main()
