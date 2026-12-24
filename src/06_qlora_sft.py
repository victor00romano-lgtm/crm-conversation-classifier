#!/usr/bin/env python
"""SFT of Qwen3 with TRL (QLoRA, or plain LoRA with --no-4bit). The prompt is rendered as text (identical to eval) and
the loss is on the completion only (prompt/completion).

Usage (on the L4, inside tmux):
  python src/06_qlora_sft.py --out outputs/qlora-run1 [--smoke]
--smoke: 10 examples, 10 steps, no push (checks the pipeline).

WARNING: the TRL API changes between versions. On an argument error, check the installed version
(pip show trl) and adjust SFTConfig/SFTTrainer. The script prints one rendered example: check
the tail (<|im_end|>) and that no token is duplicated before training.
"""
import argparse
import inspect
import math
import json
import time
from datetime import datetime
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import SFTConfig, SFTTrainer

from common import load_config, read_jsonl, render_prompt, target_json


class ProgressLog(TrainerCallback):
    """One readable line per trainer log + train_log.jsonl (follow it with tools/watch_train.py)."""

    def __init__(self, outdir):
        self.path = Path(outdir) / "train_log.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = None

    def _write(self, rec):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def on_train_begin(self, args, state, control, **kw):
        self.t0 = time.time()
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
        print(f"[train] start {datetime.now():%H:%M:%S} | {state.max_steps} steps | {gpu} | log in {self.path}", flush=True)
        self._write({"evento": "inicio", "t": datetime.now().isoformat(timespec="seconds"),
                     "max_steps": state.max_steps, "gpu": gpu})

    def on_log(self, args, state, control, logs=None, **kw):
        if not logs or "loss" not in logs:
            return
        step, mx = state.global_step, max(state.max_steps, 1)
        el = time.time() - self.t0
        eta = el / step * (mx - step) if step else None
        mem = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None
        rec = {"evento": "log", "t": datetime.now().isoformat(timespec="seconds"), "step": step, "max_steps": mx,
               "epoch": round(logs.get("epoch", 0.0), 3), "loss": logs["loss"], "lr": logs.get("learning_rate"),
               "grad_norm": logs.get("grad_norm"), "token_acc": logs.get("mean_token_accuracy"),
               "elapsed_s": round(el), "eta_s": round(eta) if eta is not None else None, "gpu_mem_gb": mem}
        self._write(rec)
        eta_txt = f"{int(eta // 60)}min" if eta is not None else "?"
        acc = f" acc {rec['token_acc']:.3f}" if rec["token_acc"] is not None else ""
        gn = f" gnorm {rec['grad_norm']:.2f}" if rec["grad_norm"] is not None else ""
        print(f"[train] step {step}/{mx} ({100 * step / mx:.0f}%) epoch {rec['epoch']:.2f} | loss {rec['loss']:.4f}{acc}{gn}"
              f" | lr {rec['lr'] or 0:.2e} | {int(el // 60)}min, ~{eta_txt} left | GPU max {mem} GB", flush=True)
        if rec["loss"] != rec["loss"]:  # nan
            print("[train] WARNING: loss is NaN. Stop, lower the lr or check the rendered example.", flush=True)

    def on_save(self, args, state, control, **kw):
        print(f"[train] checkpoint saved at step {state.global_step}", flush=True)
        self._write({"evento": "checkpoint", "step": state.global_step})

    def on_train_end(self, args, state, control, **kw):
        el = round(time.time() - self.t0)
        print(f"[train] done | {el // 60}min | {state.global_step} steps", flush=True)
        self._write({"evento": "fim", "t": datetime.now().isoformat(timespec="seconds"), "elapsed_s": el,
                     "step": state.global_step})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--train", default=None)
    ap.add_argument("--out", default="outputs/qlora-run1")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--ga", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--flash", action="store_true", help="use flash-attn 2 (L4 yes, T4 no)")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--seed", type=int, default=42, help="seed: LoRA initialization, data order and dropout")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tb", action="store_true", help="also writes TensorBoard to <out>/runs (needs tensorboard installed)")
    ap.add_argument("--model", default=None, help="overrides model.base from the config (e.g. Qwen/Qwen3-4B)")
    ap.add_argument("--init-adapter", default=None, help="continues training from an already trained LoRA adapter (same base); rank/alpha come from the adapter and --rank is ignored")
    ap.add_argument("--no-4bit", action="store_true", help="LoRA without quantization: base in bf16/fp16 (default is 4-bit QLoRA)")
    args = ap.parse_args()

    from transformers import set_seed

    set_seed(args.seed)  # before creating the model/LoRA: otherwise the LoRA initialization was not controlled

    cfg = load_config(args.config)
    base = args.model or cfg["model"]["base"]
    max_len = args.max_len or cfg["model"]["max_len"]
    train_path = args.train or str(Path(cfg["data"]["dir"]) / "train_labeled.jsonl")
    rows = read_jsonl(train_path)
    if args.smoke:
        rows = rows[:10]

    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    examples = [
        {
            "prompt": render_prompt(tok, cfg, r["text"]),
            "completion": target_json(cfg, r["labels"]) + tok.eos_token,
        }
        for r in rows
    ]
    print("=== rendered example (check it) ===")
    print(examples[0]["prompt"] + "[[COMPLETION]]" + examples[0]["completion"])
    print("=====================================")
    ds = Dataset.from_list(examples)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        base,
        quantization_config=None if args.no_4bit else bnb,
        torch_dtype=dtype,
        device_map={"": 0},
        attn_implementation="flash_attention_2" if (args.flash and use_bf16) else "sdpa",
    )
    if args.no_4bit:
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    peft_cfg = lora
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        peft_cfg = None  # the model is already a PeftModel: do not stack a second LoRA on top
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[init-adapter] continuing from {args.init_adapter}; trainable parameters: {n_tr} (rank/alpha from the adapter)")
        assert n_tr > 0, "adapter loaded with no trainable parameters (is_trainable failed): do not train"

    kw = dict(
        output_dir=args.out,
        seed=args.seed,
        data_seed=args.seed,
        num_train_epochs=args.epochs,
        max_steps=10 if args.smoke else -1,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.ga,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        logging_steps=5 if args.smoke else 10,
        save_steps=5 if args.smoke else 50,
        save_total_limit=2,
        gradient_checkpointing=True,
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to="tensorboard" if args.tb else "none",
        push_to_hub=not (args.no_push or args.smoke),
        hub_model_id=cfg["model"]["hub_repo"],
        hub_strategy="every_save",
        hub_private_repo=True,
    )
    params = inspect.signature(SFTConfig.__init__).parameters
    kw["max_length" if "max_length" in params else "max_seq_length"] = max_len
    # newer transformers/TRL versions removed warmup_ratio: use it if it exists, else explicit warmup_steps (3% of steps)
    n_steps = 10 if args.smoke else args.epochs * math.ceil(len(ds) / (args.bs * args.ga))
    if "warmup_ratio" in params:
        kw["warmup_ratio"] = 0.03
    else:
        kw["warmup_steps"] = max(1, int(0.03 * n_steps))
    # loss on the completion only: depends on the TRL version (prompt/completion). Check the log below.
    if "completion_only_loss" in params:
        kw["completion_only_loss"] = True
        print("[trl] completion_only_loss=True")
    else:
        print("[trl] WARNING: this SFTConfig version has no completion_only_loss; confirm the loss ignores the prompt (pip show trl)")
    sft_args = SFTConfig(**kw)

    tp = inspect.signature(SFTTrainer.__init__).parameters
    tok_kw = {"processing_class": tok} if "processing_class" in tp else {"tokenizer": tok}
    trainer = SFTTrainer(model=model, args=sft_args, train_dataset=ds, peft_config=peft_cfg,
                         callbacks=[ProgressLog(args.out)], **tok_kw)
    trainer.train()
    trainer.save_model(args.out)
    if args.init_adapter:
        (Path(args.out) / "init_adapter.txt").write_text(str(args.init_adapter), encoding="utf-8")
    if sft_args.push_to_hub:
        trainer.push_to_hub()
    print("adapter saved to", args.out)


if __name__ == "__main__":
    main()
