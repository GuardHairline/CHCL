from models.task_heads.mner_head import MNERHead

class MABSAHead(MNERHead):

    def __init__(
        self,
        input_dim: int = 768,
        num_labels: int = 7,
        dropout_prob: float = 0.3,
        hidden_dim: int = None,
        use_crf: bool = True
    ):
        super().__init__(
            input_dim=input_dim,
            num_labels=num_labels,
            dropout_prob=dropout_prob,
            hidden_dim=hidden_dim,
            use_crf=use_crf
        )
