import logging
import os
from datetime import datetime

def setup_logger(log_level=logging.INFO, args=None):

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = "log"

    task_name = args.task_name if args else "unknown"

    if args and hasattr(args, 'mode'):
        mode = "t" if args.mode == "text_only" else "m"
    else:
        mode = "u"

    method_map = [
        ('cmmg', 'cmmg'),
    ]

    active_strategies = []
    if args:
        for arg_name, short_name in method_map:

            val = getattr(args, arg_name, None)
            if val:

                if isinstance(val, int) and val == 0:
                    continue
                active_strategies.append(short_name)

    if not active_strategies:
        strategy = "none"
    else:

        strategy = "_".join(active_strategies)

    dataset_id = ""
    train_file = getattr(args, 'train_text_file', '')
    if isinstance(train_file, str):
        if '2015' in train_file:
            dataset_id = "15"
        elif '2017' in train_file:
            dataset_id = "17"
        elif 'mix' in train_file.lower():
            dataset_id = "mix"

    parts = [timestamp]
    if dataset_id: parts.append(dataset_id)
    parts.append(task_name)
    parts.append(mode)
    parts.append(strategy)

    logname = "-".join(parts)

    os.makedirs(log_dir, exist_ok=True)
    log_filename = f"{logname}.log"
    log_filepath = os.path.join(log_dir, log_filename)

    logger = logging.getLogger()
    logger.setLevel(log_level)

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_filepath, encoding='utf-8')
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    logger.info(f"Log file is saved to: {log_filepath}")

    return logger
