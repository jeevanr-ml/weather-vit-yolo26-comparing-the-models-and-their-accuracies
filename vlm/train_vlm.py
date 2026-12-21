"""Fine-tune a small pretrained vision-language model (SmolVLM) on VisDrone question/answer pairs with LoRA.

LoRA freezes the pretrained model and trains only small add-on matrices (~1% of the weights), so it fits a free
Colab GPU. Run `make_qa.py` first. Needs: transformers, peft, accelerate, torch, pillow.

    python vlm/train_vlm.py train --data train.jsonl --out ckpt
    python vlm/train_vlm.py eval  --data val.jsonl   --out ckpt     # accuracy per question type
    python vlm/train_vlm.py merge --out ckpt --merged model          # one folder for the desktop app
    python vlm/train_vlm.py ask   --out ckpt --image x.jpg --question "How many cars are in the image?"
"""
import argparse
import json
import random
import sys
from collections import defaultdict

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

BASE = "HuggingFaceTB/SmolVLM-500M-Instruct"


def load(base, adapter=None, longest_edge=1536):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(base, size={"longest_edge": longest_edge})
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(base, torch_dtype=dtype)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return proc, model.to("cuda" if torch.cuda.is_available() else "cpu")


def prompt_of(proc, question, answer=None):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    if answer is None:
        return proc.apply_chat_template(msgs, add_generation_prompt=True)
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return proc.apply_chat_template(msgs, add_generation_prompt=False)


class QA(Dataset):
    def __init__(self, path, limit=0):
        self.rows = [json.loads(l) for l in open(path, encoding="utf8")]
        random.Random(0).shuffle(self.rows)
        if limit:
            self.rows = self.rows[:limit]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def collate(proc):
    def fn(rows):
        images = [[Image.open(r["image"]).convert("RGB")] for r in rows]
        full = [prompt_of(proc, r["question"], r["answer"]) for r in rows]
        batch = proc(text=full, images=images, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        # train only on the answer: mask the image + question part of every sequence
        for i, r in enumerate(rows):
            n_prompt = len(proc(text=[prompt_of(proc, r["question"])], images=[images[i]], return_tensors="pt")["input_ids"][0])
            if proc.tokenizer.padding_side == "left":
                n_prompt += int((batch["attention_mask"][i] == 0).sum())
            labels[i, :n_prompt] = -100
        batch["labels"] = labels
        return batch
    return fn


def train(a):
    from peft import LoraConfig, get_peft_model
    proc, model = load(a.base, longest_edge=a.longest_edge)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    dl = DataLoader(QA(a.data, a.limit), batch_size=a.batch, shuffle=True, collate_fn=collate(proc), num_workers=2 if sys.platform == "linux" else 0)
    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()   # keep the small trainable matrices in fp32 for stable updates
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = a.epochs * len(dl) // a.accum
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=max(total, 1), pct_start=0.05)
    model.train()
    step = 0
    for ep in range(a.epochs):
        for i, b in enumerate(dl):
            b = {k: v.to(model.device) for k, v in b.items()}
            loss = model(**b).loss / a.accum
            loss.backward()
            if (i + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 20 == 0:
                    print(f"epoch {ep} step {step}/{total} loss {loss.item() * a.accum:.4f}", flush=True)
        model.save_pretrained(a.out)   # saved every epoch, so a Colab disconnect loses at most one
        print("saved", a.out)


@torch.no_grad()
def answer(proc, model, image, question, max_new=48):
    inp = proc(text=[prompt_of(proc, question)], images=[[image]], return_tensors="pt").to(model.device)
    out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def evaluate(a):
    proc, model = load(a.base, a.out, a.longest_edge)
    model.eval()
    rows = QA(a.data, a.limit).rows
    hit, tot, err = defaultdict(int), defaultdict(int), defaultdict(float)
    for r in rows:
        pred = answer(proc, model, Image.open(r["image"]).convert("RGB"), r["question"])
        t = r["type"]
        tot[t] += 1
        if t == "describe":
            continue   # free text: read a few by hand instead of scoring
        hit[t] += pred.lower().rstrip(".") == r["answer"].lower()
        if r["answer"].isdigit() and pred.isdigit():
            err[t] += abs(int(pred) - int(r["answer"]))
    for t in sorted(tot):
        if t != "describe":
            extra = f"  mean abs count error {err[t] / tot[t]:.2f}" if t in ("count", "region_count") else ""
            print(f"{t:14s} exact-match {hit[t] / tot[t]:.3f}  (n={tot[t]}){extra}")


def merge(a):
    """Bake the LoRA add-on into the base model and save one self-contained folder (no internet needed to load it)."""
    proc, model = load(a.base, a.out, a.longest_edge)
    model = model.merge_and_unload()
    model.save_pretrained(a.merged)
    proc.save_pretrained(a.merged)
    print("saved merged model to", a.merged)


def ask(a):
    proc, model = load(a.base, a.out, a.longest_edge)
    model.eval()
    print(answer(proc, model, Image.open(a.image).convert("RGB"), a.question))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "eval", "ask", "merge"])
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--merged", help="folder for the merged model (merge mode)")
    ap.add_argument("--image")
    ap.add_argument("--question")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8, help="gradient accumulation: effective batch = batch * accum")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--longest-edge", dest="longest_edge", type=int, default=1536,
                    help="image resolution fed to the model; drone objects are tiny, so higher is better but slower")
    a = ap.parse_args()
    {"train": train, "eval": evaluate, "ask": ask, "merge": merge}[a.mode](a)
