from datasets.mabsa_dataset import MABSADataset
from datasets.masc_dataset import MASCDataset
from datasets.mate_dataset import MATEDataset
from datasets.mner_dataset import MNERDataset
def get_dataset(task, split, args):

    if isinstance(args, dict):
        text_file = args.get(f"{split}_text_file")
        image_dir = args.get("image_dir")
        text_model_name = args.get("text_model_name")
        use_deqa = args.get("deqa", False)
        description_file = args.get("description_file", None)
        mode = args.get("mode", "multimodal")
    else:
        text_file = getattr(args, f"{split}_text_file")
        image_dir = args.image_dir
        text_model_name = args.text_model_name
        use_deqa = getattr(args, 'deqa', False)
        description_file = getattr(args, 'description_file', None)
        mode = getattr(args, 'mode', 'multimodal')

    max_seq_length = 128

    if task == "mabsa":
        return MABSADataset(
            text_file=text_file,
            image_dir=image_dir,
            tokenizer_name=text_model_name,
            max_seq_length=max_seq_length,
            mode=mode
        )
    elif task == "mner":
        return MNERDataset(
            text_file=text_file,
            image_dir=image_dir,
            tokenizer_name=text_model_name,
            max_seq_length=max_seq_length,
            mode=mode
        )
    elif task == "mate":
        return MATEDataset(
            text_file=text_file,
            image_dir=image_dir,
            tokenizer_name=text_model_name,
            max_seq_length=max_seq_length,
            mode=mode
        )
    elif task == "masc":
        return MASCDataset(
            text_file=text_file,
            image_dir=image_dir,
            tokenizer_name=text_model_name,
            max_seq_length=max_seq_length,
            mode=mode
        )
    else:
        raise ValueError(f"Unsupported task: {task}")
