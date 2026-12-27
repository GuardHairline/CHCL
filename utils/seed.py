import random
import numpy as np
import torch
import os


def set_seed(seed: int = 42):

    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"✓ Random seed set to {seed} for reproducibility")


if __name__ == "__main__":

    set_seed(42)
    print(f"Random int: {random.randint(0, 100)}")
    print(f"Numpy random: {np.random.rand()}")
    print(f"Torch random: {torch.rand(1).item()}")
