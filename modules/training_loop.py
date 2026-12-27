import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, Tuple
import os
from pathlib import Path
import json
import time
import logging
from collections import Counter

from continual.metrics import ContinualMetrics, compute_metrics_example
from continual.label_config import get_label_manager
from modules.evaluate import evaluate_single_task
from utils.decode import decode_mate, decode_mner, decode_mabsa
import json

logger = logging.getLogger(__name__)

def select_debug_records(debug_records, debug_samples):

    if debug_samples <= 0 or not debug_records:
        return [], 0, 0

    records_to_write = debug_records
    front_written = 0
    back_written = 0

    if len(debug_records) > debug_samples:
        front_n = min(50, debug_samples)
        back_n = min(50, debug_samples - front_n)
        if back_n == 0 and debug_samples > front_n:
            back_n = debug_samples - front_n
        if back_n > 0:
            records_to_write = debug_records[:front_n] + debug_records[-back_n:]
        else:
            records_to_write = debug_records[:front_n]
        front_written, back_written = front_n, back_n
    elif len(debug_records) > 100:
        front_n = min(50, len(debug_records))
        back_n = min(50, len(debug_records) - front_n)
        records_to_write = debug_records[:front_n] + (debug_records[-back_n:] if back_n else [])
        front_written, back_written = front_n, back_n
    else:
        front_written = len(records_to_write)

    return records_to_write, front_written, back_written

def train_epoch(model, train_loader, optimizer, device, args,
                scheduler=None, logger_obj=None):

    if hasattr(model, 'set_active_head') and hasattr(args, 'session_name'):
        try:
            model.set_active_head(args.session_name, strict=False)
        except:
            pass

    if hasattr(model.base_model, 'set_task_name'):
        model.base_model.set_task_name(args.task_name, args.mode)

    if hasattr(model, 'base_model') and hasattr(model.base_model, 'mode'):
        current_mode = getattr(args, 'mode', 'multimodal')
        model.base_model.mode = current_mode
        if logger_obj:
            logger_obj.info(f"Set base_model.mode to: {current_mode}")

    model.train()
    total_loss = 0.0
    total_samples = 0
    label_counter = Counter()

    task_config = get_label_manager().get_task_config(args.task_name)
    is_seq_task = task_config.task_type.value == "token" if task_config else False

    for batch_idx, batch in enumerate(train_loader):

        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        token_type_ids = batch.get('token_type_ids', None)
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)
        image_tensor = batch['image_tensor'].to(device)
        labels = batch['labels'].to(device)

        if hasattr(labels, 'cpu'):
            label_counter.update(labels.cpu().numpy().flatten())
        optimizer.zero_grad()

        batch_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "image_tensor": image_tensor
        }

        logits = None
        classification_loss = None
        fused_feat = None

        if is_seq_task:

            if logger_obj and batch_idx == 0:
                logger_obj.info(f"DEBUG: Training sequence task, base_model.mode={getattr(model.base_model, 'mode', 'unknown')}")

            fused_feat = model.base_model(
                input_ids, attention_mask, token_type_ids, image_tensor,
                return_sequence=True
            )

            if fused_feat is None:
                error_msg = f"ERROR: fused_feat is None! base_model.mode={getattr(model.base_model, 'mode', 'unknown')}, task={args.task_name}"
                if logger_obj:
                    logger_obj.error(error_msg)
                raise ValueError(error_msg)

            head_output = model.head(fused_feat, labels=labels, mask=attention_mask)

            if isinstance(head_output, tuple):

                nll, logits = head_output
                loss = nll
                if logger_obj and batch_idx % 50 == 0:
                    logger_obj.debug(f"CRF loss (NLL): {loss.item():.4f}")
            else:

                logits = head_output
                class_weights = get_label_manager().get_class_weights(args.task_name, device)
                if class_weights is not None:
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        labels.reshape(-1),
                        weight=class_weights,
                        ignore_index=-100
                    )
                else:
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        labels.reshape(-1),
                        ignore_index=-100
                    )
        else:
            fused_feat = model.base_model(
                input_ids, attention_mask, token_type_ids, image_tensor,
                return_sequence=False
            )
            logits = model.head(fused_feat)

            class_weights = get_label_manager().get_class_weights(args.task_name, device)
            if class_weights is not None:
                loss = F.cross_entropy(logits, labels, weight=class_weights)
            else:
                loss = F.cross_entropy(logits, labels)

            label_counter.update(labels.cpu().numpy().flatten())

        if torch.isnan(loss) or torch.isinf(loss):
            logger.warning(f"Batch {batch_idx}: Invalid loss detected (NaN or Inf), skipping batch")
            continue

        loss.backward()

        if batch_idx == 0 and hasattr(model, 'base_model') and hasattr(model.base_model, 'residual_bridge'):
            bridge = model.base_model.residual_bridge
            if hasattr(bridge, 'gate') and bridge.gate is not None:
                if logger_obj:
                    logger_obj.info(f"🔍 [Gate Gradient Check] After backward (batch 0):")
                    logger_obj.info(f"  gate.grad: {bridge.gate.grad}")
                    if bridge.gate.grad is None:
                        logger_obj.warning(f"  ⚠️ gate.grad is None! Gradient NOT flowing to gate!")
                    else:
                        logger_obj.info(f"  ✅ gate.grad value: {bridge.gate.grad.item():.8f}")

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        if hasattr(model, 'set_active_head'):
            model.set_active_head(args.session_name, strict=False)

        batch_size = input_ids.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if logger_obj and batch_idx % 10 == 0:
            logger_obj.info(f"Batch {batch_idx}/{len(train_loader)}: loss={loss.item():.4f}")

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    if logger_obj:
        logger_obj.info(f"Epoch total_loss={total_loss:.4f}, avg_loss={avg_loss:.4f}, total_samples={total_samples}")

    return avg_loss

def validate_epoch(model, val_loader, device, args, logger=None):

    debug_samples = getattr(args, "debug_samples", 0)
    debug_records = []

    if hasattr(model, 'set_active_head') and hasattr(args, 'session_name'):
        try:
            model.set_active_head(args.session_name, strict=False)
        except:
            pass

    if hasattr(model, 'base_model') and hasattr(model.base_model, 'mode'):
        current_mode = getattr(args, 'mode', 'multimodal')
        model.base_model.mode = current_mode

    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch.get('labels', None)

            token_type_ids = batch.get('token_type_ids', None)
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(device)

            image_tensor = batch.get('image_tensor', None)
            if image_tensor is not None:
                image_tensor = image_tensor.to(device)

            if labels is None:
                continue
            labels = labels.to(device)

            try:
                task_config = get_label_manager().get_task_config(args.task_name)
                is_seq_task = task_config.task_type.value == "token" if task_config else False
                if is_seq_task:

                    fused_feat = model.base_model(
                        input_ids, attention_mask, token_type_ids, image_tensor,
                        return_sequence=True
                    )
                    head_out = model.head(fused_feat, labels=labels, mask=attention_mask)
                    if isinstance(head_out, tuple):
                        loss, logits = head_out
                    else:
                        logits = head_out
                        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                        num_labels = logits.size(-1)
                        loss = loss_fct(logits.view(-1, num_labels), labels.view(-1))
                else:

                    out = model(input_ids, attention_mask, token_type_ids, image_tensor)
                    if isinstance(out, tuple):

                        if len(out) >= 2 and isinstance(out[0], torch.Tensor) and out[0].dim() == 0:
                            loss = out[0]
                            logits = out[1]
                        else:
                            logits = out[0]
                            loss = None
                    elif isinstance(out, dict):

                        logits = out.get('logits', None)
                        loss = out.get('loss', None)
                        if logits is None:

                             for k in ['pred', 'prediction', 'output']:
                                 if k in out:
                                     logits = out[k]
                                     break
                    else:
                        logits = out
                        loss = None

                    if loss is None and logits is not None:
                        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                        loss = loss_fct(logits, labels)

                if loss is not None:
                    bs = input_ids.size(0)
                    total_loss += loss.item() * bs
                    total_samples += bs

                    if debug_samples and len(debug_records) < debug_samples and logits is not None:
                        preds = logits.argmax(dim=-1) if logits.dim() >= 2 else logits.argmax(dim=-1)
                        for i in range(min(bs, debug_samples - len(debug_records))):

                            valid_mask = labels[i] != -100
                            gold_seq = labels[i][valid_mask].cpu().tolist()
                            if preds.dim() > 1:
                                pred_seq = preds[i][valid_mask].cpu().tolist()
                            else:

                                pred_seq = [preds[i].item()]
                            if args.task_name == "mner":
                                pred_span = list(decode_mner(pred_seq))
                                gold_span = list(decode_mner(gold_seq))
                            elif args.task_name == "mate":
                                pred_span = list(decode_mate(pred_seq))
                                gold_span = list(decode_mate(gold_seq))
                            elif args.task_name == "mabsa":
                                pred_span = list(decode_mabsa(pred_seq))
                                gold_span = list(decode_mabsa(gold_seq))
                            else:
                                pred_span = []
                                gold_span = []
                            debug_records.append({
                                "batch_idx": batch_idx,
                                "sample_idx": i,
                                "valid_len": int(valid_mask.sum().item()),
                                "gold_seq": gold_seq,
                                "pred_seq": pred_seq,
                                "gold_spans": gold_span,
                                "pred_spans": pred_span
                            })

            except Exception as e:
                if logger:
                    logger.warning(f"Loss calculation failed during verification.: {e}")
                continue

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0

    metrics = evaluate_single_task(model, args.task_name, "dev", device, args)
    if debug_samples > 0 and debug_records:
        log_dir = Path(os.path.dirname(args.output_model_path) or ".")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / f"{args.session_name}_debug_samples.jsonl"

        records_to_write, front_written, back_written = select_debug_records(debug_records, debug_samples)

        with log_file.open("a", encoding="utf-8") as f:
            for rec in records_to_write:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if logger:
            logger.info(f"✅ Debug samples written to {log_file} (first {front_written}, last {back_written})")

    return avg_loss, metrics

def train_model(model, train_loader, val_loader, optimizer, scheduler, device, args,
                logger=None):

    best_val_metric = 0.0
    best_metrics = None
    best_epoch = 0
    patience = args.patience
    no_improve_count = 0

    epoch_losses = []
    dev_losses = []
    dev_metrics_history = []
    if args.output_model_path:
        os.makedirs(os.path.dirname(args.output_model_path) or '.', exist_ok=True)
        torch.save(model.state_dict(), args.output_model_path)
        if logger:
            logger.info(f"💾 Saved initial model to {args.output_model_path}")

    head_warmup_epochs = getattr(args, 'head_warmup_epochs', 0)

    if head_warmup_epochs > 0 and args.cmmg:
        logger.info(f"\n🔥 [Head Warmup] Starting Head Warmup for {head_warmup_epochs} epochs...")
        logger.info("   Locking Adapters/Experts, training ONLY the Task Head.")

        frozen_params = []
        if hasattr(model, 'base_model'):
            for name, param in model.base_model.named_parameters():
                if param.requires_grad:
                    param.requires_grad = False
                    frozen_params.append(param)

        logger.info(f"   Frozen {len(frozen_params)} adapter parameters.")

        for wp_epoch in range(head_warmup_epochs):
            model.train()
            total_wp_loss = 0
            count = 0

            for batch in train_loader:

                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                token_type_ids = batch.get('token_type_ids', None)
                if token_type_ids is not None: token_type_ids = token_type_ids.to(device)
                image_tensor = batch['image_tensor'].to(device)
                labels = batch['labels'].to(device)

                optimizer.zero_grad()
                is_sequence_task = args.task_name in ["mate", "mner", "mabsa"]

                if is_sequence_task :
                    out = model.base_model(input_ids, attention_mask, token_type_ids, image_tensor, return_sequence=True)
                    logits = model.head(out)
                    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
                else:
                    out = model.base_model(input_ids, attention_mask, token_type_ids, image_tensor, return_sequence=False)
                    logits = model.head(out)
                    loss = F.cross_entropy(logits, labels)

                loss.backward()
                optimizer.step()
                total_wp_loss += loss.item()
                count += 1

            avg_wp_loss = total_wp_loss / count if count > 0 else 0

            _, wp_metrics = validate_epoch(model, val_loader, device, args, logger=None)
            score = wp_metrics.get('acc', 0)
            logger.info(f"   Warmup Ep {wp_epoch+1}/{head_warmup_epochs} | Loss: {avg_wp_loss:.4f} | Dev Acc: {score:.2f}%")

        for param in frozen_params:
            param.requires_grad = True
        logger.info(f"❄️ [Head Warmup] Finished. Unfroze {len(frozen_params)} adapter parameters.")
        logger.info("🚀 Starting Main Training Phase (Joint Training)...\n")

    if hasattr(model, 'base_model') and hasattr(model.base_model, 'residual_bridge'):
        bridge = model.base_model.residual_bridge
        if hasattr(bridge, 'log_gate_diagnostics') and logger:
            logger.info("\n📌 Gate Initial State (Before Training):")
            bridge.log_gate_diagnostics(logger, prefix="INITIAL")

    for epoch in range(args.epochs):
        start_time = time.time()

        if logger:
            logger.info(f"{'='*80}")
            logger.info(f"Epoch {epoch+1}/{args.epochs}")
            logger.info(f"{'='*80}")
        if hasattr(model, 'base_model') and hasattr(model.base_model, 'reset_expert_stats'):
            model.base_model.reset_expert_stats()

        train_loss = train_epoch(
            model, train_loader, optimizer, device, args,
            scheduler=scheduler,
            logger_obj=logger
        )

        if hasattr(model, 'base_model') and hasattr(model.base_model, 'log_expert_statistics'):
            model.base_model.log_expert_statistics(logger, phase="TRAIN FINAL")

        if hasattr(model, 'base_model') and hasattr(model.base_model, 'residual_bridge'):
            bridge = model.base_model.residual_bridge
            if hasattr(bridge, 'log_gate_diagnostics'):
                bridge.log_gate_diagnostics(logger, prefix=f"After Epoch {epoch+1}")

        val_loss, metrics = validate_epoch(model, val_loader, device, args, logger)

        epoch_losses.append(train_loss)
        dev_losses.append(val_loss)
        dev_metrics_history.append(metrics)

        current_metric = metrics.get('acc', 0.0)
        if current_metric > best_val_metric:
            best_val_metric = current_metric
            best_metrics = metrics.copy()
            best_epoch = epoch + 1
            no_improve_count = 0
            if logger:

                task_name = args.task_name
                is_sequence_task = task_name in ["mate", "mner", "mabsa"]
                metric_name = "Chunk F1 (Span-level)" if is_sequence_task else "Micro F1"
                logger.info(f"✓ New best {metric_name}: {best_val_metric:.4f} at epoch {best_epoch}")
            if args.output_model_path:
                torch.save(model.state_dict(), args.output_model_path)
                if logger:
                    logger.info(f"✓ Saved best model to {args.output_model_path}")
        else:
            no_improve_count += 1
            if logger:
                logger.info(f"✗ No improvement for {no_improve_count} epoch(s)")

        epoch_time = time.time() - start_time

        if logger:
            logger.info(f"Epoch {epoch+1}/{args.epochs} - "
                       f"Train Loss: {train_loss:.4f}, "
                       f"Val Acc: {current_metric:.4f}, "
                       f"Time: {epoch_time:.2f}s")

        if no_improve_count >= patience:
            if logger:
                logger.info(f"Early stopping triggered after {epoch+1} epochs")
            break

    if args.output_model_path and os.path.exists(args.output_model_path):
        if logger:
            logger.info(f"📥 Loading best model from {args.output_model_path} for final evaluation")
        model.load_state_dict(torch.load(args.output_model_path, map_location=device))
    final_dev_metrics = evaluate_single_task(model, args.task_name, "dev", device, args)
    final_test_metrics = evaluate_single_task(model, args.task_name, "test", device, args)

    if best_metrics is None:
        best_metrics = final_dev_metrics
        best_epoch = args.epochs

    task_name = args.task_name
    is_sequence_task = task_name in ["mate", "mner", "mabsa"]

    best_metric_summary = {
        "best_epoch": best_epoch,
        "best_dev_metric": best_val_metric,
        "metric_type": "chunk_f1 (span-level)" if is_sequence_task else "micro_f1",
        "all_metrics": best_metrics,
    }

    if logger:
        logger.info("="*80)
        logger.info("📊 Training Summary")
        logger.info("="*80)
        logger.info(f"Best Epoch: {best_epoch}/{args.epochs}")
        logger.info(f"Best Dev {best_metric_summary['metric_type']}: {best_val_metric:.4f}")
        logger.info(f"Final Dev {best_metric_summary['metric_type']}: {final_dev_metrics.get('acc', 0.0):.4f}")
        logger.info(f"Final Test {best_metric_summary['metric_type']}: {final_test_metrics.get('acc', 0.0):.4f}")
        logger.info("="*80)

    return {
        "best_metrics": best_metrics,
        "best_metric_summary": best_metric_summary,
        "epoch_losses": epoch_losses,
        "dev_losses": dev_losses,
        "dev_metrics_history": dev_metrics_history,
        "final_dev_metrics": final_dev_metrics,
        "final_test_metrics": final_test_metrics
    }
