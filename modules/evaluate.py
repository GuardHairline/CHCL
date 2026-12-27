from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from transformers import AutoTokenizer
from datasets.get_dataset import get_dataset
from utils.decode import decode_mate, decode_mner, decode_mabsa
import logging

logger = logging.getLogger("evaluate")

def evaluate_single_task(model, task_name, split, device, args):

    logger.info("=" * 80)
    logger.info(f"🔍 [EVAL TRACE 1] evaluate_single_task called")
    logger.info(f"  - task_name: {task_name}")
    logger.info(f"  - split: {split}")
    logger.info(f"  - args type: {type(args)}")
    logger.info(f"  - has session_name: {hasattr(args, 'session_name')}")
    if hasattr(args, 'session_name'):
        logger.info(f"  - session_name: {args.session_name}")
    logger.info(f"  - model type: {type(model)}")
    logger.info(f"  - model.base_model type: {type(model.base_model) if hasattr(model, 'base_model') else 'N/A'}")
    logger.info("=" * 80)

    if hasattr(model, 'base_model') and hasattr(model.base_model, 'set_task_name'):

        model.base_model.set_task_name(task_name, args.mode)

    logger.info("🔍 [EVAL TRACE 2] Checking MoE-Adapters router switch conditions")
    logger.info(f"  - hasattr(model, 'base_model'): {hasattr(model, 'base_model')}")
    if hasattr(model, 'base_model'):
        logger.info(f"  - hasattr(base_model, 'set_task_by_session'): {hasattr(model.base_model, 'set_task_by_session')}")
        logger.info(f"  - base_model class: {model.base_model.__class__.__name__}")
    logger.info(f"  - hasattr(args, 'session_name'): {hasattr(args, 'session_name')}")
    if hasattr(model, 'base_model') and hasattr(model.base_model, 'set_task_by_session'):
        if hasattr(args, 'session_name'):
            logger.info(f"🔍 [EVAL TRACE 3] Calling set_task_by_session('{args.session_name}')")
            success = model.base_model.set_task_by_session(args.session_name)
            logger.info(f"🔍 [EVAL TRACE 4] set_task_by_session returned: {success}")
            if success:
                logger.info(f"[MoE-Adapters] ✅ Switched to router for session: {args.session_name}")
            else:
                logger.warning(f"[MoE-Adapters] ⚠️ Failed to switch router for session: {args.session_name}")
                logger.warning(f"[MoE-Adapters] This may cause evaluation to use wrong router!")
        else:
            logger.warning("🔍 [EVAL TRACE 3] args does NOT have session_name - CANNOT switch router!")
    else:
        logger.warning("🔍 [EVAL TRACE 3] Conditions not met for router switch - SKIPPED!")

    if hasattr(model, 'set_active_head') and hasattr(args, 'session_name'):
        try:

            model.set_active_head(args.session_name, strict=False)
        except Exception as e:

            logger.warning(f"Failed to set active head for session {args.session_name}: {e}")

    if hasattr(model, 'set_current_task') and hasattr(args, 'session_name'):
        try:
            model.set_current_task(args.session_name)
        except Exception as e:
            logger.warning(f"Failed to set current task for session {args.session_name}: {e}")

    if isinstance(args, dict):
        batch_size = args.get("batch_size")
        mode = args.get("mode")
    else:
        batch_size = args.batch_size
        mode = args.mode

    model.base_model.mode = mode

    try:
        from CMMG.diagnostic_logger import get_diagnostic_logger
        diag = get_diagnostic_logger()
        diag.set_phase("eval", task=task_name, session=getattr(args, 'session_name', None))

        if hasattr(model, 'base_model'):
            diag.log_component_state(model.base_model, full_model=model, force=True)
    except Exception as e:
        logger.debug(f"Diagnostic logger not available: {e}")

    ds = get_dataset(task_name, split, args)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    model.eval()

    is_sequence_task = (task_name in ["mate", "mner", "mabsa"])

    all_preds_token = []
    all_labels_token = []

    all_chunks_pred = []
    all_chunks_gold = []

    label_counter = Counter()
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch.get("token_type_ids", None)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)
            image_tensor = batch["image_tensor"].to(device)
            labels = batch["labels"].to(device)

            if is_sequence_task:

                for label in labels.view(-1).cpu().tolist():
                    if label != -100:
                        label_counter[label] += 1

                try:
                    fused_feat = model.base_model(input_ids, attention_mask, token_type_ids, image_tensor,
                                                    return_sequence=True)

                    if hasattr(model, 'head'):
                        try:
                            logits = model.head(fused_feat)
                        except ValueError as e:
                            if "not enough values to unpack" in str(e):

                                logger.warning(f"Head type mismatch for task {task_name}, using fallback")

                                if not hasattr(model, '_fallback_head'):
                                    model._fallback_head = nn.Linear(fused_feat.size(-1), args.num_labels).to(fused_feat.device)

                                pooled_feat = fused_feat.mean(dim=1)
                                logits = model._fallback_head(pooled_feat)
                            else:
                                raise e
                    else:
                        raise ValueError("Model has no head")
                except Exception as e:
                    logger.warning(f"Standard model forward failed: {e}")

                    if hasattr(model, 'head'):
                        logits = model.head(fused_feat)
                    else:
                        raise e

                use_crf = getattr(args, 'use_crf', 0) if not isinstance(args, dict) else args.get('use_crf', 0)

                if use_crf and hasattr(model, 'head') and hasattr(model.head, 'crf'):

                    batch_size, max_len, _ = logits.size()
                    preds = torch.zeros(batch_size, max_len, dtype=torch.long, device=logits.device)

                    for i in range(batch_size):

                        valid_mask = (labels[i] != -100)
                        if valid_mask.any():
                            valid_indices = valid_mask.nonzero(as_tuple=True)[0]
                            start_idx = valid_indices[0].item()
                            end_idx = valid_indices[-1].item() + 1

                            sample_logits = logits[i:i+1, start_idx:end_idx, :]
                            sample_mask = torch.ones(1, end_idx - start_idx, dtype=torch.bool, device=logits.device)

                            pred_seq_list = model.head.crf.decode(sample_logits, mask=sample_mask)
                            pred_seq = pred_seq_list[0]

                            for j, pred_label in enumerate(pred_seq):
                                if start_idx + j < max_len:
                                    preds[i, start_idx + j] = pred_label

                    if logger and getattr(evaluate_single_task, '_crf_decode_logged', 0) < 3:
                        evaluate_single_task._crf_decode_logged = getattr(evaluate_single_task, '_crf_decode_logged', 0) + 1
                else:

                    preds = torch.argmax(logits, dim=2)

                all_preds_token.extend(preds.view(-1).cpu().tolist())
                all_labels_token.extend(labels.view(-1).cpu().tolist())

                if preds.dim() == 2:
                    bsz, seqlen = preds.shape
                elif preds.dim() == 3:
                    bsz, seqlen, num_labels = preds.shape
                elif preds.dim() == 4:
                    bsz, seqlen, _, num_labels = preds.shape
                else:
                    raise ValueError(f"Unexpected preds dimension: {preds.dim()}")

                for i in range(bsz):

                    valid_mask = (labels[i] != -100)
                    valid_len = valid_mask.sum().item()
                    if valid_len == 0:
                        pred_i = []
                        gold_i = []
                    else:
                        pred_i = preds[i][valid_mask].cpu().tolist()
                        gold_i = labels[i][valid_mask].cpu().tolist()

                    if task_name == "mate":
                        pred_chunks = decode_mate(pred_i)
                        gold_chunks = decode_mate(gold_i)
                    elif task_name == "mner":
                        pred_chunks = decode_mner(pred_i)
                        gold_chunks = decode_mner(gold_i)
                    elif task_name == "mabsa":
                        pred_chunks = decode_mabsa(pred_i)
                        gold_chunks = decode_mabsa(gold_i)
                    else:
                        pred_chunks = set()
                        gold_chunks = set()

                    all_chunks_pred.append(pred_chunks)
                    all_chunks_gold.append(gold_chunks)

            else:

                label_counter.update(labels.cpu().tolist())
                try:
                    fused_cls = model.base_model(input_ids, attention_mask, token_type_ids, image_tensor,
                                                    return_sequence=False)

                    if hasattr(model, 'head'):
                        try:
                            logits = model.head(fused_cls)
                        except ValueError as e:
                            if "not enough values to unpack" in str(e):

                                logger.warning(f"Head type mismatch for task {task_name}, using fallback")

                                if not hasattr(model, '_fallback_head'):
                                    model._fallback_head = nn.Linear(fused_cls.size(-1), args.num_labels).to(fused_cls.device)
                                logits = model._fallback_head(fused_cls)
                            else:
                                raise e
                    else:
                        raise ValueError("Model has no head")
                except Exception as e:
                    logger.warning(f"Standard model forward failed: {e}")

                    if hasattr(model, 'head'):
                        logits = model.head(fused_cls)
                    else:
                        raise e

                preds = torch.argmax(logits, dim=1)
                all_preds_token.extend(preds.cpu().tolist())
                all_labels_token.extend(labels.cpu().tolist())

    valid_preds = []
    valid_labels = []
    for p, g in zip(all_preds_token, all_labels_token):
        if g != -100:
            valid_preds.append(p)
            valid_labels.append(g)

    token_acc = accuracy_score(valid_labels, valid_preds)

    if is_sequence_task:

        tp, fp, fn = 0, 0, 0
        for pset, gset in zip(all_chunks_pred, all_chunks_gold):
            tp += len(pset.intersection(gset))
            fp += len(pset - gset)
            fn += len(gset - pset)

        chunk_prec = tp/(tp+fp) if (tp+fp)>0 else 0.0
        chunk_rec = tp/(tp+fn) if (tp+fn)>0 else 0.0
        chunk_f1 = 2*chunk_prec*chunk_rec/(chunk_prec+chunk_rec) if (chunk_prec+chunk_rec)>0 else 0.0

        token_macro_prec, token_macro_rec, token_macro_f1, _ = precision_recall_fscore_support(
            valid_labels, valid_preds, average='macro', zero_division=0
        )

        valid_preds_no_o = []
        valid_labels_no_o = []
        for p, g in zip(valid_preds, valid_labels):
            if g != 0:
                valid_preds_no_o.append(p)
                valid_labels_no_o.append(g)

        if len(valid_labels_no_o) > 0:
            token_micro_prec, token_micro_rec, token_micro_f1, _ = precision_recall_fscore_support(
                valid_labels_no_o, valid_preds_no_o, average='micro', zero_division=0
            )
        else:
            token_micro_prec = token_micro_rec = token_micro_f1 = 0.0

        metrics = {
            "acc": chunk_f1 * 100.0,
            "chunk_precision": chunk_prec * 100.0,
            "chunk_recall": chunk_rec * 100.0,
            "chunk_f1": chunk_f1 * 100.0,
            "token_acc": token_acc * 100.0,
            "token_macro_f1": token_macro_f1 * 100.0,
            "token_micro_f1_no_o": token_micro_f1 * 100.0,
            "token_micro_precision_no_o": token_micro_prec * 100.0,
            "token_micro_recall_no_o": token_micro_rec * 100.0,
            "label_counter": label_counter,
        }
        logger.info(f"[{task_name}] Chunk F1: {chunk_f1*100:.2f}% (MainResult1), "
                   f"Token Micro F1: {token_micro_f1*100:.2f}% (MainResult2), "
                   f"Token Acc: {token_acc*100:.2f}% (Reference)")

    else:

        macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(
            valid_labels, valid_preds, average='macro', zero_division=0
        )

        micro_prec, micro_rec, micro_f1, _ = precision_recall_fscore_support(
            valid_labels, valid_preds, average='micro', zero_division=0
        )

        weighted_prec, weighted_rec, weighted_f1, _ = precision_recall_fscore_support(
            valid_labels, valid_preds, average='weighted', zero_division=0
        )

        metrics = {
            "acc": micro_f1 * 100.0,
            "accuracy": token_acc * 100.0,
            "macro_precision": macro_prec * 100.0,
            "macro_recall": macro_rec * 100.0,
            "macro_f1": macro_f1 * 100.0,
            "micro_f1": micro_f1 * 100.0,
            "weighted_f1": weighted_f1 * 100.0,
            "label_counter": label_counter,
        }
        logger.info(f"[{task_name}] Micro F1: {micro_f1*100:.2f}% (MainResult), "
                   f"Macro F1: {macro_f1*100:.2f}% (Reference), "
                   f"Accuracy: {token_acc*100:.2f}% (Reference)")

    logger.info(f"Label Distribution for {task_name} {split}: {label_counter}")
    return metrics

def evaluate_all_learned_tasks(model, sessions_list, device, train_info):
    acc_list = []
    seen_sessions = set()

    logger.info(f"Evaluating {len(sessions_list)} sessions")
    for i, session in enumerate(sessions_list):
        if "task_name" not in session:
            logger.info(f"Session {session['session_name']} has no task_name, skipping")
            continue
        if "session_name" not in session:
            logger.info(f"Session at index {i} has no session_name, skipping")
            continue

        session_name = session["session_name"]
        tname = session["task_name"]

        if session_name in seen_sessions:
            logger.warning(f"Duplicate session {session_name} found at index {i}, skipping")
            continue
        seen_sessions.add(session_name)

        args = session["args"]

        try:
            if hasattr(model, 'set_active_head'):
                model.set_active_head(session["session_name"])
        except Exception as e:
            logger.warning(f"Could not set active head for session {session['session_name']}: {e}")

        if hasattr(model, 'base_model') and hasattr(model.base_model, 'set_task_id'):
            model.base_model.set_task_id(i)
            logger.info(f"[MoE] Set task_id={i} for evaluating {session_name}")

        metrics = evaluate_single_task(model, tname, "test", device, args)

        logger.info(f"[Info] Evaluation metrics for {tname} on test set: {metrics['acc']}")
        acc_list.append(metrics["acc"])

    logger.info(f"Final acc_list: {acc_list}")
    return acc_list

def evaluate_image_only(model, args, device, train_info, logger=None):

    if logger is None:
        logger = logging.getLogger("evaluate")

        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)

    logger.info("=" * 60)
    logger.info("🖼️ Starting Image-Only Evaluation")
    logger.info("=" * 60)

    results = {}

    try:

        if isinstance(args, dict):
            text_model_name = args.get("text_model_name", "microsoft/deberta-v3-base")
            batch_size = args.get("batch_size", 16)
        else:
            text_model_name = getattr(args, "text_model_name", "microsoft/deberta-v3-base")
            batch_size = getattr(args, "batch_size", 16)

        if text_model_name == "microsoft/deberta-v3-base":
            tokenizer_path = "downloaded_model/deberta-v3-base"
        else:
            tokenizer_path = text_model_name

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 1
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 2

        max_seq_length = 128

        sessions = train_info.get("sessions", [])

        for i, session in enumerate(sessions):
            task_name = session.get("task_name")
            session_name = session.get("session_name")
            mode = session.get("args", {}).get("mode", "multimodal")

            if task_name != "masc" or mode != "multimodal":
                logger.info(f"⏭️ Skipping {session_name}: task={task_name}, mode={mode}")
                continue

            logger.info(f"🔍 Evaluating Image-Only for: {session_name}")

            try:

                if hasattr(model, 'set_active_head'):
                    model.set_active_head(session_name, strict=False)

                if hasattr(model, 'base_model') and hasattr(model.base_model, 'set_task_id'):
                    model.base_model.set_task_id(i)

                original_mode = model.base_model.mode
                model.base_model.mode = "multimodal"

                session_args = session.get("args", {})
                ds = get_dataset(task_name, "test", session_args)

                if not hasattr(ds, 'get_aspect_only_item'):
                    logger.warning(f"Dataset does not support aspect-only mode, skipping {session_name}")
                    model.base_model.mode = original_mode
                    continue

                model.eval()
                all_preds = []
                all_labels = []

                with torch.no_grad():

                    for idx in range(len(ds)):
                        try:

                            item = ds.get_aspect_only_item(idx)

                            input_ids = item["input_ids"].unsqueeze(0).to(device)
                            attention_mask = item["attention_mask"].unsqueeze(0).to(device)
                            image_tensor = item["image_tensor"].unsqueeze(0).to(device)
                            labels = item["labels"].unsqueeze(0).to(device)

                            token_type_ids = item.get("token_type_ids")
                            if token_type_ids is not None:
                                token_type_ids = token_type_ids.unsqueeze(0).to(device)

                            fused_cls = model.base_model(
                                input_ids, attention_mask, token_type_ids, image_tensor,
                                return_sequence=False
                            )
                            logits = model.head(fused_cls)
                            preds = torch.argmax(logits, dim=1)

                            all_preds.extend(preds.cpu().tolist())
                            all_labels.extend(labels.cpu().tolist())
                        except Exception as e:
                            logger.warning(f"Failed to process sample {idx}: {e}")
                            continue

                model.base_model.mode = original_mode

                if len(all_preds) > 0:
                    micro_prec, micro_rec, micro_f1, _ = precision_recall_fscore_support(
                        all_labels, all_preds, average='micro', zero_division=0
                    )
                    accuracy = accuracy_score(all_labels, all_preds)

                    results[session_name] = {
                        "micro_f1": micro_f1 * 100.0,
                        "accuracy": accuracy * 100.0,
                        "num_samples": len(all_preds)
                    }

                    logger.info(f"  ✅ {session_name} Image-Only: "
                               f"Micro F1={micro_f1*100:.2f}%, Acc={accuracy*100:.2f}%")
                else:
                    logger.warning(f"  ⚠️ {session_name}: No predictions made")

            except Exception as e:
                logger.error(f"  ❌ {session_name} evaluation failed: {e}")
                continue

        if results:
            avg_f1 = sum(r["micro_f1"] for r in results.values()) / len(results)
            logger.info(f"\n📊 Image-Only Average Micro F1: {avg_f1:.2f}%")
            results["average_micro_f1"] = avg_f1

    except Exception as e:
        logger.error(f"❌ Image-Only evaluation failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return {}

    logger.info("=" * 60)
    logger.info("🖼️ Image-Only Evaluation Complete")
    logger.info("=" * 60)

    return results
