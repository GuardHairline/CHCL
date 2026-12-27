import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from PIL import Image
import os
import torchvision.transforms as transforms
from continual.label_config import get_label_manager

class MASCDataset(Dataset):

    def __init__(self,
                 text_file: str,
                 image_dir: str,
                 tokenizer_name: str = "microsoft/deberta-v3-base",
                 max_seq_length: int = 128,
                 mode: str = "multimodal"):
        super().__init__()
        if tokenizer_name == "microsoft/deberta-v3-base":
            model_path = "downloaded_model/deberta-v3-base"
        elif "clip" in tokenizer_name.lower():
            model_path = tokenizer_name
        else:
            model_path = tokenizer_name
        self.text_file = text_file
        self.image_dir = image_dir
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.max_seq_length = max_seq_length
        self.mode = mode

        self.samples = []
        self._read_data()

        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def _read_data(self):

        lines = []
        with open(self.text_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f.readlines()]

        assert len(lines) % 4 == 0, "MASC data format error, each sample should have 4 lines."

        for i in range(0, len(lines), 4):
            text_with_T = lines[i]
            aspect_term = lines[i+1]
            sentiment_str = lines[i+2]
            image_name = lines[i+3]

            if not image_name.endswith(".jpg"):
                image_name += ".jpg"
            image_path = os.path.join(self.image_dir, image_name)

            clean_text = " ".join(text_with_T.split())

            sentiment = int(sentiment_str)

            self.samples.append((clean_text, aspect_term, sentiment, image_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text_with_T, aspect_term, sentiment, image_path = self.samples[idx]

        if self.mode == "image_only":

            tokenized_input = {
                "input_ids": [self.tokenizer.cls_token_id] + [self.tokenizer.pad_token_id] * (self.max_seq_length - 1),
                "attention_mask": [0] * self.max_seq_length
            }
        else:

            if "$T$" in text_with_T:
                replaced_text = text_with_T.replace("$T$", f"<asp> {aspect_term} </asp>")
            else:

                replaced_text = text_with_T + f" <asp> {aspect_term} </asp>"

            tokenized_input = self.tokenizer(
                replaced_text,
                max_length=self.max_seq_length,
                padding='max_length',
                truncation=True
            )

        image_tensor = self._load_image(image_path)

        sentiment_labels = get_label_manager().get_sentiment_labels("masc", sentiment)
        if sentiment_labels is None:
            raise ValueError(f"Invalid sentiment value: {sentiment} for MASC task")
        label_id = sentiment_labels[0]

        out_item = {
            "input_ids": torch.tensor(tokenized_input["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(tokenized_input["attention_mask"], dtype=torch.long),
            "image_tensor": image_tensor,
            "labels": torch.tensor(label_id, dtype=torch.long)
        }

        if "token_type_ids" in tokenized_input:
            out_item["token_type_ids"] = torch.tensor(tokenized_input["token_type_ids"], dtype=torch.long)

        out_item["cross_labels"] = torch.zeros_like(out_item["input_ids"])

        return out_item

    def _load_image(self, image_path):
        if self.mode == "text_only":
            return torch.zeros(3, 224, 224)
        try:
            with Image.open(image_path).convert("RGB") as img:
                return self.image_transform(img)
        except Exception:
            return torch.zeros(3, 224, 224)

    def get_aspect_only_item(self, idx):

        text_with_T, aspect_term, sentiment, image_path = self.samples[idx]

        tokenized_input = self.tokenizer(
            aspect_term,
            max_length=self.max_seq_length,
            padding='max_length',
            truncation=True
        )

        image_tensor = self._load_image(image_path)

        sentiment_labels = get_label_manager().get_sentiment_labels("masc", sentiment)
        if sentiment_labels is None:
            raise ValueError(f"Invalid sentiment value: {sentiment} for MASC task")
        label_id = sentiment_labels[0]

        out_item = {
            "input_ids": torch.tensor(tokenized_input["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(tokenized_input["attention_mask"], dtype=torch.long),
            "image_tensor": image_tensor,
            "labels": torch.tensor(label_id, dtype=torch.long)
        }

        if "token_type_ids" in tokenized_input:
            out_item["token_type_ids"] = torch.tensor(tokenized_input["token_type_ids"], dtype=torch.long)

        out_item["cross_labels"] = torch.zeros_like(out_item["input_ids"])

        return out_item
