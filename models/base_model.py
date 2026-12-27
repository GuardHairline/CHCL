import torch
import torch.nn as nn
from transformers import AutoModel
from torchvision import models
from torchvision.models import ResNet50_Weights

class BaseMultimodalModel(nn.Module):
    def __init__(self, text_model_name="microsoft/deberta-v3-base",
                 image_model_name="google/vit-base-patch16-224-in21k",
                 hidden_dim=768,
                 multimodal_fusion="concat",
                 num_heads=8,
                 mode="multimodal",
                 dropout_prob=0.1,
                 image_weight=0.1):

        super().__init__()

        if text_model_name == "microsoft/deberta-v3-base":
            model_path = "downloaded_model/deberta-v3-base"
        elif text_model_name == "bert-base-uncased":
            model_path = "bert-base-uncased"
        else:
            model_path = text_model_name

        if image_model_name == "google/vit-base-patch16-224-in21k":
            image_model_path = "downloaded_model/vit-base-patch16-224-in21k"
        elif image_model_name == "resnet18":
            image_model_path = "resnet18"
        else:
            image_model_path = image_model_name

        self.text_encoder = AutoModel.from_pretrained(model_path)
        self.text_hidden_size = self.text_encoder.config.hidden_size

        self.image_encoder = AutoModel.from_pretrained(image_model_path)
        self.image_hidden_size = self.image_encoder.config.hidden_size

        self.image_proj = nn.Linear(self.image_hidden_size, self.text_hidden_size)

        self.fusion_strategy = multimodal_fusion
        self.mode = mode

        if self.fusion_strategy == "multi_head_attention":
            self.fusion_output_dim = self.text_hidden_size

            self.mha = nn.MultiheadAttention(embed_dim=self.text_hidden_size,
                                             num_heads=num_heads,
                                             batch_first=False)

        elif self.fusion_strategy == "concat":
            self.fusion_output_dim = self.text_hidden_size
        elif self.fusion_strategy == "add":
            self.fusion_output_dim = self.text_hidden_size
        else:
            self.fusion_output_dim = self.text_hidden_size

        self.dropout = nn.Dropout(dropout_prob)
        self.fc_concat = nn.Linear(self.text_hidden_size * 2, self.text_hidden_size)
        self.image_weight = image_weight
    def get_image_features(self, image_tensor):

        outputs = self.image_encoder(image_tensor)
        features = outputs.last_hidden_state[:, 0, :]
        return self.image_proj(features)
    def forward(self, input_ids, attention_mask, token_type_ids, image_tensor, return_sequence=False):

        if self.mode == "image_only":
            batch_size = image_tensor.shape[0]
            seq_len = input_ids.shape[1] if input_ids is not None else 128

            text_sequence = torch.zeros(
                batch_size, seq_len, self.text_hidden_size,
                device=image_tensor.device,
                dtype=torch.float32,
                requires_grad=False
            )
            text_cls = text_sequence[:, 0, :]

        else:
            if token_type_ids is not None:
                text_outputs = self.text_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
            else:
                text_outputs = self.text_encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )

            text_sequence = text_outputs.last_hidden_state

            text_cls = text_sequence[:, 0, :]

        if self.mode == "text_only":

            if return_sequence:
                return text_sequence
            else:
                return text_cls

        img_feat = self.get_image_features(image_tensor)

        if self.fusion_strategy == "multi_head_attention":

            if return_sequence:

                text_seq = text_sequence.transpose(0, 1)

                img_seq = img_feat.unsqueeze(0)

                img_seq = img_seq * self.image_weight

                out_seq, _ = self.mha(query=text_seq, key=img_seq, value=img_seq)

                out_seq = out_seq.transpose(0, 1)

                if hasattr(self, 'cross_modal_adapter'):
                    if getattr(self, 'use_residual_adapter', False):
                        out_seq = self.cross_modal_adapter(out_seq, text_features=text_sequence)
                    else:
                        out_seq = self.cross_modal_adapter(out_seq)
                return out_seq
            else:

                text_seq = text_cls.unsqueeze(0)
                img_seq = img_feat.unsqueeze(0)

                img_seq = img_seq * self.image_weight

                out_seq, _ = self.mha(query=text_seq, key=img_seq, value=img_seq)
                fused_cls = out_seq.squeeze(0)

                if hasattr(self, 'cross_modal_adapter'):
                    if getattr(self, 'use_residual_adapter', False):
                        fused_cls = self.cross_modal_adapter(fused_cls, text_features=text_cls)
                    else:
                        fused_cls = self.cross_modal_adapter(fused_cls)
                return fused_cls

        elif self.fusion_strategy == "concat":
            if return_sequence:

                expanded_img = img_feat.unsqueeze(1).repeat(1, text_sequence.size(1), 1)

                if self.mode == "image_only":
                    fused_seq = torch.cat([expanded_img, expanded_img], dim=-1)
                else:
                    fused_seq = torch.cat([text_sequence, expanded_img], dim=-1)

                fused_seq = self.fc_concat(fused_seq)

                if hasattr(self, 'cross_modal_adapter'):

                    if not hasattr(self, '_adapter_call_count'):
                        self._adapter_call_count = 0
                    self._adapter_call_count += 1
                    if self._adapter_call_count <= 3:
                        print(f"\n🔍 [BaseModel] Before cross_modal_adapter (call #{self._adapter_call_count}):")
                        print(f"  fused_seq.requires_grad: {fused_seq.requires_grad}")
                        print(f"  fused_seq.grad_fn: {fused_seq.grad_fn}")
                        if self.mode != "image_only":
                            print(f"  text_sequence.requires_grad: {text_sequence.requires_grad}")
                            print(f"  text_sequence.grad_fn: {text_sequence.grad_fn}")

                    if getattr(self, 'use_residual_adapter', False):
                        if self.mode == "image_only":
                            fused_seq = self.cross_modal_adapter(fused_seq, text_features=expanded_img)
                        else:
                            fused_seq = self.cross_modal_adapter(fused_seq, text_features=text_sequence)
                    else:
                        fused_seq = self.cross_modal_adapter(fused_seq)
                return fused_seq
            else:

                if self.mode == "image_only":
                    fused_cls = torch.cat([img_feat, img_feat], dim=-1)
                else:
                    fused_cls = torch.cat([text_cls, img_feat], dim=-1)

                fused_cls = self.fc_concat(fused_cls)

                if hasattr(self, 'cross_modal_adapter'):

                    if getattr(self, 'use_residual_adapter', False):
                        if self.mode == "image_only":
                            fused_cls = self.cross_modal_adapter(fused_cls, text_features=img_feat)
                        else:
                            fused_cls = self.cross_modal_adapter(fused_cls, text_features=text_cls)
                    else:
                        fused_cls = self.cross_modal_adapter(fused_cls)
                return fused_cls

        elif self.fusion_strategy == "add":
            if return_sequence:
                expanded_img = img_feat.unsqueeze(1).expand(-1, text_sequence.size(1), -1)
                fused_seq = text_sequence + expanded_img

                if hasattr(self, 'cross_modal_adapter'):
                    if getattr(self, 'use_residual_adapter', False):
                        fused_seq = self.cross_modal_adapter(fused_seq, text_features=text_sequence)
                    else:
                        fused_seq = self.cross_modal_adapter(fused_seq)
                return fused_seq
            else:
                fused_cls = text_cls + img_feat

                if hasattr(self, 'cross_modal_adapter'):
                    if getattr(self, 'use_residual_adapter', False):
                        fused_cls = self.cross_modal_adapter(fused_cls, text_features=text_cls)
                    else:
                        fused_cls = self.cross_modal_adapter(fused_cls)
                return fused_cls

        else:

            import logging
            logger = logging.getLogger(__name__)
            logger.warning(f"Unknown fusion_strategy '{self.fusion_strategy}', falling back to 'concat'")

            if return_sequence:
                expanded_img = img_feat.unsqueeze(1).repeat(1, text_sequence.size(1), 1)
                fused_seq = torch.cat([text_sequence, expanded_img], dim=-1)
                fused_seq = self.fc_concat(fused_seq)
                return fused_seq
            else:
                fused_cls = torch.cat([text_cls, img_feat], dim=-1)
                fused_cls = self.fc_concat(fused_cls)
                return fused_cls
