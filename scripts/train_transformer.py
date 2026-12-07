"""Train the multi-task MiniLM CVSS model.

  --variant frozen    encoder frozen; embeddings computed once, MLP heads trained for many epochs
  --variant finetune  full fine-tuning of the encoder + heads (CPU: uses a training subsample)

Usage:
  python scripts/train_transformer.py --variant frozen
  python scripts/train_transformer.py --variant finetune
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from vulntriage.config import get_settings
from vulntriage.cvss import METRICS
from vulntriage.data.prepare import load_split, save_json
from vulntriage.evaluation import evaluate, headline, slice_report
from vulntriage.logging_utils import get_logger
from vulntriage.models.transformer import CvssTransformer, multitask_loss
from vulntriage.training.tracking import log_metrics, mlflow_run

log = get_logger("train_transformer")


def label_tensor(df: pd.DataFrame) -> torch.Tensor:
    return torch.tensor(np.stack([df[k].map(METRICS[k].index).to_numpy() for k in METRICS], 1), dtype=torch.long)


def class_weights(y: torch.Tensor) -> dict[str, torch.Tensor]:
    """Inverse-sqrt-frequency weights: lifts rare classes (AV:P, PR:H) without the instability of full inversion."""
    out = {}
    for j, k in enumerate(METRICS):
        counts = torch.bincount(y[:, j], minlength=len(METRICS[k])).float().clamp(min=1)
        w = counts.rsqrt()
        out[k] = w / (w * counts).sum() * counts.sum()
    return out


def as_targets(yb: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: yb[:, j] for j, k in enumerate(METRICS)}


def length_bucketed_batches(lengths: torch.Tensor, batch_size: int, seed: int, epoch: int) -> list[list[int]]:
    """Shuffle, then sort by length inside large pools so each batch has similar lengths.

    On CPU, compute scales with the padded width of each batch; bucketing removes most padding
    while keeping batches shuffled across epochs.
    """
    g = torch.Generator().manual_seed(seed + epoch)
    perm = torch.randperm(len(lengths), generator=g).tolist()
    pool = batch_size * 50
    batches = []
    for i in range(0, len(perm), pool):
        chunk = sorted(perm[i : i + pool], key=lambda j: int(lengths[j]))
        batches += [chunk[k : k + batch_size] for k in range(0, len(chunk), batch_size)]
    order = torch.randperm(len(batches), generator=g).tolist()
    return [batches[i] for i in order]


def tokenize(tok, texts, max_len):
    enc = tok(list(texts), truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def _sorted_batches(mask, bs):
    order = torch.argsort(mask.sum(1))
    return [order[i : i + bs] for i in range(0, len(order), bs)], order


@torch.no_grad()
def predict_logits(model, ids, mask, bs=128):
    """Batched inference in length order (minimal padding), results returned in input order."""
    model.eval()
    batches, order = _sorted_batches(mask, bs)
    outs = {k: [] for k in METRICS}
    for b in batches:
        width = int(mask[b].sum(1).max())
        logits = model(ids[b, :width], mask[b, :width])
        for k in METRICS:
            outs[k].append(logits[k])
    inv = torch.argsort(order)
    return {k: torch.cat(v)[inv] for k, v in outs.items()}


@torch.no_grad()
def embed(model, ids, mask, bs=128):
    model.eval()
    batches, order = _sorted_batches(mask, bs)
    parts = []
    for b in batches:
        width = int(mask[b].sum(1).max())
        parts.append(model.encode(ids[b, :width], mask[b, :width]))
    return torch.cat(parts)[torch.argsort(order)]


def to_probs(logits):
    return {k: torch.softmax(v, -1).numpy() for k, v in logits.items()}


def mean_val_f1(df, probs):
    r = evaluate(df, probs)
    return r["mean_metric_macro_f1"], r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["frozen", "finetune"], required=True)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--max-train-rows", type=int)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    cfg, seed = s.transformer, s.data["random_seed"]
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    proc = s.paths.processed_dir

    train, val, test = (load_split(proc, n) for n in ("train", "val", "test"))
    max_rows = args.max_train_rows or cfg.get("max_train_rows")
    if args.quick:
        max_rows, val, test = 1500, val.head(500), test.head(500)
    if max_rows and len(train) > max_rows:
        train = train.sample(max_rows, random_state=seed).reset_index(drop=True)
    log.info("variant=%s rows train=%d val=%d test=%d", args.variant, len(train), len(val), len(test))

    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    ml = cfg["max_length"]
    tr_ids, tr_mask = tokenize(tok, train["description"], ml)
    va_ids, va_mask = tokenize(tok, val["description"], ml)
    te_ids, te_mask = tokenize(tok, test["description"], ml)
    y_tr, y_va = label_tensor(train), label_tensor(val)
    weights = class_weights(y_tr)
    truncated_share = float((tr_mask.sum(1) >= ml).float().mean())

    frozen = args.variant == "frozen"
    freeze_layers = 0 if frozen else int(cfg.get("freeze_layers", 0))
    model = CvssTransformer(cfg["base_model"], freeze_encoder=frozen, head_hidden=256 if frozen else None,
                            freeze_layers=freeze_layers)
    history: list[dict] = []
    params = {**cfg, "variant": args.variant, "n_train": len(train), "truncated_share": round(truncated_share, 4)}
    t_start = time.time()

    with mlflow_run("cvss-transformer", args.variant, params):
        if frozen:
            # Encoder is fixed, so encode once and train only the heads on cached embeddings.
            t0 = time.time()
            e_tr, e_va = embed(model, tr_ids, tr_mask), embed(model, va_ids, va_mask)
            log.info("embedded train+val in %.0fs", time.time() - t0)
            epochs = args.epochs or (5 if args.quick else 40)
            opt = torch.optim.AdamW(model.head.parameters(), lr=2e-3, weight_decay=1e-4)
            loader = DataLoader(TensorDataset(e_tr, y_tr), batch_size=256, shuffle=True)
            best_state, best_loss, patience = None, math.inf, 0
            for ep in range(1, epochs + 1):
                model.head.train()
                tot = 0.0
                for xb, yb in loader:
                    loss = multitask_loss(model.head(xb), as_targets(yb), weights)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    tot += loss.item() * len(xb)
                model.head.eval()
                with torch.no_grad():
                    vl = multitask_loss(model.head(e_va), as_targets(y_va), weights).item()
                    vprobs = {k: torch.softmax(v, -1).numpy() for k, v in model.head(e_va).items()}
                vf1, _ = mean_val_f1(val, vprobs)
                history.append({"epoch": ep, "train_loss": tot / len(e_tr), "val_loss": vl, "val_mean_macro_f1": vf1})
                log_metrics({"train_loss": tot / len(e_tr), "val_loss": vl, "val_mean_macro_f1": vf1}, step=ep)
                log.info("epoch %d train=%.4f val=%.4f valF1=%.4f", ep, tot / len(e_tr), vl, vf1)
                if vl < best_loss - 1e-4:
                    best_loss, best_state, patience = vl, copy.deepcopy(model.state_dict()), 0
                else:
                    patience += 1
                    if patience >= 5:
                        log.info("early stop at epoch %d", ep)
                        break
        else:
            epochs = args.epochs or (1 if args.quick else cfg["epochs"])
            bs = cfg["batch_size"]
            lengths = tr_mask.sum(1)
            steps_per_epoch = math.ceil(len(train) / bs)
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=float(cfg["learning_rate"]), weight_decay=cfg["weight_decay"])
            total_steps = epochs * steps_per_epoch
            sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup_ratio"] * total_steps), total_steps)
            best_state, best_f1, step = None, -1.0, 0
            for ep in range(1, epochs + 1):
                model.train()
                tot, n, t_ep = 0.0, 0, time.time()
                for b in length_bucketed_batches(lengths, bs, seed, ep):
                    ids, mask, yb = tr_ids[b], tr_mask[b], y_tr[b]
                    width = int(mask.sum(1).max())
                    loss = multitask_loss(model(ids[:, :width], mask[:, :width]), as_targets(yb), weights)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    sched.step()
                    tot, n, step = tot + loss.item() * len(yb), n + len(yb), step + 1
                    if step % 50 == 0:
                        log_metrics({"train_loss_step": loss.item()}, step=step)
                        log.info("ep %d step %d/%d loss %.4f (%.0fs)", ep, step, total_steps, loss.item(), time.time() - t_ep)
                vlog = predict_logits(model, va_ids, va_mask)
                vl = multitask_loss(vlog, as_targets(y_va), weights).item()
                vf1, _ = mean_val_f1(val, to_probs(vlog))
                history.append({"epoch": ep, "train_loss": tot / n, "val_loss": vl, "val_mean_macro_f1": vf1,
                                "epoch_seconds": round(time.time() - t_ep, 1)})
                log_metrics({"train_loss": tot / n, "val_loss": vl, "val_mean_macro_f1": vf1}, step=ep)
                log.info("epoch %d train=%.4f val=%.4f valF1=%.4f", ep, tot / n, vl, vf1)
                # Checkpoint on validation macro-F1, the same criterion used to pick models elsewhere.
                # (The class-weighted loss and macro-F1 disagreed in the 16k-row run.)
                if vf1 > best_f1:
                    best_f1, best_state = vf1, copy.deepcopy(model.state_dict())

        model.load_state_dict(best_state)
        train_seconds = time.time() - t_start

        p_va = to_probs(predict_logits(model, va_ids, va_mask))
        t0 = time.time()
        p_te = to_probs(predict_logits(model, te_ids, te_mask))
        ms_per_doc = (time.time() - t0) / max(1, len(test)) * 1000
        r_va, r_te = evaluate(val, p_va), evaluate(test, p_te)
        log_metrics(headline(r_va), "val.")
        log_metrics(headline(r_te), "test.")
        log.info("val %s", json.dumps(headline(r_va)))
        log.info("test %s", json.dumps(headline(r_te)))

    suffix = "_quick" if args.quick else ""
    result = {
        "variant": args.variant, "base_model": cfg["base_model"], "n_train": len(train),
        "train_seconds": round(train_seconds, 1), "test_ms_per_doc_batched": round(ms_per_doc, 2),
        "truncated_share_at_max_length": truncated_share, "history": history,
        "val": r_va, "test": r_te,
        "test_by_label_source": slice_report(test, p_te, "cvss31_source"),
        "test_by_kev": slice_report(test, p_te, "in_kev"),
    }
    save_json(result, s.paths.results_dir / f"transformer_{args.variant}_results{suffix}.json")
    # Probabilities are cached under models/ (not committed) so model comparison need not re-run inference.
    probs_dir = s.paths.models_dir / "predictions"
    probs_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(probs_dir / f"transformer_{args.variant}_val{suffix}.npz", **p_va)
    np.savez_compressed(probs_dir / f"transformer_{args.variant}_test{suffix}.npz", **p_te)

    if not args.quick:
        out = s.paths.models_dir / f"transformer_{args.variant}"
        out.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), out / "model.pt")
        tok.save_pretrained(out / "tokenizer")
        meta = {"base_model": cfg["base_model"], "freeze_encoder": frozen, "head_hidden": model.head_hidden,
                "freeze_layers": freeze_layers, "max_length": ml, "variant": args.variant}
        (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log.info("saved %s", out)


if __name__ == "__main__":
    main()
