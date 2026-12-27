import os
import logging
logger = logging.getLogger("info")

def ensure_directory_exists(path):

    normalized_path = os.path.normpath(path)

    if os.path.exists(normalized_path):
        if os.path.isfile(normalized_path):

            parent_dir = os.path.dirname(normalized_path)
        else:

            return
    else:

        is_dir = normalized_path.endswith(os.sep) or not os.path.splitext(normalized_path)[1]
        if is_dir:

            parent_dir = normalized_path
        else:

            parent_dir = os.path.dirname(normalized_path)

    if parent_dir and not os.path.exists(parent_dir):
        os.makedirs(parent_dir, exist_ok=True)
        logger.info(f"Created directory: {parent_dir}")
