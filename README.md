# CHCL

**CHCL: A Cross-Modal Framework for Continual Learning Across Heterogeneous Tasks**

AAAI-27 · Main Track · [arXiv:2612.43227](https://arxiv.org/abs/2612.43227) · [PDF](https://arxiv.org/pdf/2612.43227)

Mengting Hu, Xuan Li, Zhixin Han, Peiyu Xu, Zhiyuan Guang, Xiaoru Zhang, Wenjie Xue, Sicheng Wei, Bingyang Fan, Junpeng Huang, Yuhua Zhao, Hang Gao

CHCL learns a sequence of text-only and image–text tasks with different prediction heads. The text encoder routes each input to a subset of LoRA experts. A residual bridge adds information from the fused image and text features for multimodal tasks.

This repository contains the CHCL implementation and six eight-stage configurations for the main Twitter experiments. It does not include the full baseline suite, all supplementary experiments, raw tweets, images or pretrained weights. The implementation retains the original internal package name `CMMG` and configuration flags.

## Getting started

From the repository root, use a fresh Python 3.11 environment. Install the PyTorch build appropriate for your hardware and the dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

The smoke test checks all 48 stage configurations, converts a synthetic NER example, and exercises the LoRA expert and task-aware router on CPU. It requires no dataset or pretrained weights. It does not reproduce training scores.

## Data and pretrained models

Obtain the Twitter2015 and Twitter2017 splits and associated images from the dataset providers under their terms. For sentiment tasks, use the data from Yu and Jiang (2019), refined in *RethinkingTMSC* by Ye et al. (2023). For NER, use Zhang et al. (2018) for Twitter2015 and Lu et al. (2018) for Twitter2017.

Place the Hugging Face model files for [DeBERTa-v3-base](https://huggingface.co/microsoft/deberta-v3-base) (including tokenizer files) and [ViT-base](https://huggingface.co/google/vit-base-patch16-224-in21k) under the local paths below. The default loaders read these directories directly.

```text
downloaded_model/
  deberta-v3-base/
  vit-base-patch16-224-in21k/
data/
  MASC/{twitter2015,twitter2017,mix}/{train,dev,test}.txt
  MNER/{twitter2015,twitter2017,mix}/{train,dev,test}.txt
  img/*.jpg
```

Each record occupies four lines with no blank separator. Use a sentence containing `$T$` in place of the target, the target text, an integer label, and the image filename or ID. The sentiment labels are −1 (negative), 0 (neutral) and 1 (positive). MASC, MATE and MABSA share the MASC files. Prepare the mixed corpus by combining the corresponding splits of both years separately for each dataset family. Keep train, dev and test disjoint.

For raw MNER files with `IMGID:` headers and tab-separated token and BIO tag columns, run the converter for each split before combining years. It maps PER, ORG, LOC and OTHER to −1, 0, 1 and 2 respectively.

```bash
python data/NER_transformer.py raw/twitter2015/train.txt data/MNER/twitter2015/train.txt
```

## Running an experiment

```bash
python -m scripts.train_with_zero_shot --config scripts/configs/local_cmmg/seq1_15.json
```

Select a file under `scripts/configs/local_cmmg/` for each independent run.

| Task order | Twitter2015 | Twitter2017 | TwitterMix |
| --- | --- | --- | --- |
| Seq-1 | `seq1_15.json` | `seq1_17.json` | `seq1_mix.json` |
| Seq-2 | `seq2_15.json` | `seq2_17.json` | `seq2_mix.json` |

- **Seq-1** runs ASC, ATE, NER and ABSA in text-only mode, then repeats the order with images.
- **Seq-2** runs each text-only task immediately before its multimodal counterpart, in the same task order.

Each configuration selects 3 of 24 experts per text layer and 3 of 15 bridge experts. The default seed is 42. Each command runs one sequence. The included configurations do not aggregate repeated runs automatically.

Inspect `checkpoints/<configuration>/train_info.json` for results. Use a fresh output directory for each run. The training script removes intermediate model files at the end when `save_checkpoints` is 0. To retain them, set it to 1 in the global parameters and each task. Keep existing checkpoints separate from new experiments.

## Implementation guide

| Component | Source |
| --- | --- |
| Task-aware routing and experts | [Router](CMMG/router.py), [LoRA expert](CMMG/expert.py), [adapter](CMMG/moe_adapter.py) |
| Residual bridge and model integration | [Bridge](CMMG/residual_bridge.py), [wrapper](CMMG/wrapper.py) |
| Task heads and data loaders | [Heads](models/task_heads/), [datasets](datasets/) |
| Training and evaluation | [Training](modules/train_refactored.py), [evaluation](modules/evaluate.py), [metrics](continual/metrics.py) |

## License

This project is for research purposes only.
