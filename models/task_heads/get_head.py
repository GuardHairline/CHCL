from models.task_heads.mabsa_head import MABSAHead
from models.task_heads.mner_head import MNERHead
from models.task_heads.masc_head import MASCHead
from models.task_heads.mate_head import MATEHead
def get_head(task, base_model, args):

    if isinstance(args, dict):
        num_labels = args.get("num_labels")
        dropout_prob = args.get("dropout_prob", 0.3)
        use_crf = bool(args.get("use_crf", 1))
    else:
        num_labels = args.num_labels
        dropout_prob = getattr(args, 'dropout_prob', 0.3)
        use_crf = bool(getattr(args, 'use_crf', 1))

    input_dim = base_model.fusion_output_dim

    if task == "mabsa":
        return MABSAHead(
            input_dim=input_dim,
            num_labels=num_labels,
            dropout_prob=dropout_prob,
            use_crf=use_crf
        )
    elif task == "mner":
        return MNERHead(
            input_dim=input_dim,
            num_labels=num_labels,
            dropout_prob=dropout_prob,
            use_crf=use_crf
        )
    elif task == "mate":
        return MATEHead(
            input_dim=input_dim,
            num_labels=num_labels,
            dropout_prob=dropout_prob,
            use_crf=use_crf
        )
    elif task == "masc":
        return MASCHead(
            input_dim=input_dim,
            num_labels=num_labels,
            dropout_prob=dropout_prob,
        )

    else:
        raise ValueError(f"Unsupported task: {task}")
