# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Run the decision-model and backbone-LLM arms of one pair on teacher-forced SLATE decision items.

Arm kinds
  strands       Strands decider via its own engine (pointer head)
  jevify        Jevify readout model via load_jevified (its own prompt and recipe)
  agentdecision AgentDecision-4B: Qwen3-4B + LoRA, the card's prompt, letter logits A-Z a-z
  openjev       OpenJev shim prompt, letter logits A-Z a-z
  backbone      the backbone LLM the decision model was trained from: neutral prompt, first-token
                letter logits (thinking off)

Every arm sees the same state, step, instruction and options in the same saved order.
Output: <out>/<arm>.jsonl, one line per item; <out>/<arm>.status.json.

    python run.py --arms arms/qwen3-4b.json --items items.jsonl --out out
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

LETTERS52 = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)]
BACKBONE_SYSTEM = "You are the decision module of an AI agent. Read the state and choose the best option for the current step."
LOGIT_TAIL = "Answer with the option label only."


def question_text(it: dict) -> str:
    return f"CURRENT STEP: {it['current_step']}\n{it['instruction']}"


def criteria(it: dict) -> dict[str, str]:
    return dict(zip(it["options"], it["descriptions"]))  # insertion order == saved order


def backbone_user(it: dict, tail: str = LOGIT_TAIL) -> str:
    opts = "\n".join(f"{LETTERS52[i]}. {n} -- {d}" for i, (n, d) in enumerate(zip(it["options"], it["descriptions"])))
    return f"{it['state']}\n\n{question_text(it)}\nOPTIONS:\n{opts}\n\n{tail}"


# --------------------------------------------------------------------------- HF helpers


class LM:
    def __init__(self, repo: str, revision: str | None, adapter: dict | None = None, tokenizer: dict | None = None):
        import torch
        import transformers
        from huggingface_hub import snapshot_download

        self.torch = torch
        tok_src = tokenizer or ({"repo": adapter["repo"], "revision": adapter.get("revision")} if adapter else
                                {"repo": repo, "revision": revision})
        self.tok = transformers.AutoTokenizer.from_pretrained(tok_src["repo"], revision=tok_src.get("revision"))
        cfg = transformers.AutoConfig.from_pretrained(repo, revision=revision)
        arch = (cfg.architectures or ["AutoModelForCausalLM"])[0]
        cls = getattr(transformers, arch, transformers.AutoModelForCausalLM)
        self.model = cls.from_pretrained(repo, revision=revision, dtype=torch.bfloat16, device_map="cuda").eval()
        if adapter:
            from peft import PeftModel

            path = snapshot_download(adapter["repo"], revision=adapter.get("revision"))
            self.model = PeftModel.from_pretrained(self.model, path).merge_and_unload().eval()
        self.letter_ids = []
        for L in LETTERS52:
            ids = self.tok.encode(L, add_special_tokens=False)
            assert len(ids) == 1, f"label {L!r} is not one token"
            self.letter_ids.append(ids[0])

    def chat(self, messages: list[dict], thinking: bool) -> list[int]:
        try:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=thinking)
        except TypeError:
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)

    def letter_logits(self, ids: list[int], n: int) -> list[float]:
        torch = self.torch
        with torch.inference_mode():
            x = torch.tensor([ids], device=self.model.device)
            logits = self.model(input_ids=x, logits_to_keep=1).logits[0, -1].float()
        return logits[self.letter_ids[:n]].cpu().tolist()

    def generate_ids(self, ids: list[int], max_new_tokens: int) -> list[int]:
        torch = self.torch
        with torch.inference_mode():
            x = torch.tensor([ids], device=self.model.device)
            out = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens,
                                      do_sample=False, pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        gen = out[0, len(ids):].tolist()
        eos = {self.tok.eos_token_id, self.tok.pad_token_id} - {None}
        while gen and gen[-1] in eos:
            gen.pop()
        return gen


def softmax(z: list[float]) -> list[float]:
    import math

    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


# --------------------------------------------------------------------------- arms


def make_arm(arm: dict):
    kind = arm["kind"]
    if kind == "strands":
        from huggingface_hub import snapshot_download
        from strands_decider.infer import load_engine
        from strands_decider.schema import ChoiceQuestion

        engine = load_engine(snapshot_download(arm["repo"], revision=arm.get("revision")), device="cuda")

        def run(it):
            r = engine.ask(it["state"], {"tool": ChoiceQuestion(instructions=question_text(it), criteria=criteria(it))})
            p = r.answers["tool"].probabilities
            return {"probs": [p.get(n, 0.0) for n in it["options"]]}
        return run

    if kind == "jevify":
        from huggingface_hub import snapshot_download
        from jevify import load_jevified

        model = load_jevified(snapshot_download(arm["repo"], revision=arm.get("revision")), device="cuda")

        def run(it):
            r = model.ask(it["state"], {"tool": {"type": "choice", "instructions": question_text(it),
                                                 "criteria": criteria(it)}})
            a = r["tool"]
            a = a if isinstance(a, dict) else a.model_dump()
            p = a["probabilities"]
            return {"probs": [p.get(n, 0.0) for n in it["options"]]}
        return run

    if kind == "agentdecision":
        lm = LM(arm["base"], arm["base_revision"], adapter={"repo": arm["repo"], "revision": arm.get("revision")})
        system = ("You are a fast decision module inside an AI agent. Read the state and answer the question "
                  "with exactly one token: the label of your answer.")

        def run(it):
            n = len(it["options"])
            lines = "\n".join(f"{LETTERS52[i]}. {o} -- {d}" for i, (o, d) in enumerate(zip(it["options"], it["descriptions"])))
            prompt = (f"STATE:\n{it['state']}\n\nQUESTION: {it['instruction']} Current step: {it['current_step']}\n"
                      f"OPTIONS:\n{lines}\n\nAnswer with the option label only.")
            ids = lm.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], False)[-4096:]
            return {"logits": lm.letter_logits(ids, n), "prompt_tokens": len(ids)}
        return run

    if kind == "openjev":
        lm = LM(arm["repo"], arm.get("revision"))

        def run(it):
            n = len(it["options"])
            lines = "\n".join(f"[{LETTERS52[i]}] {o}: {d}" for i, (o, d) in enumerate(zip(it["options"], it["descriptions"])))
            prompt = (f"State:\n{it['state']}\n\nQuestion: {question_text(it)}\nOptions:\n{lines}"
                      "\n\nAnswer with the letter of the best option only.")
            ids = lm.chat([{"role": "user", "content": prompt}], False)
            return {"logits": lm.letter_logits(ids, n), "prompt_tokens": len(ids)}
        return run

    if kind == "backbone":
        lm = LM(arm["repo"], arm.get("revision"), tokenizer=arm.get("tokenizer"))

        def run(it):
            ids = lm.chat([{"role": "system", "content": BACKBONE_SYSTEM},
                           {"role": "user", "content": backbone_user(it)}], False)
            return {"logits": lm.letter_logits(ids, len(it["options"])), "prompt_tokens": len(ids)}
        return run

    raise ValueError(f"unknown arm kind {kind}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    items = [json.loads(line) for line in a.items.read_text().splitlines() if line.strip()]
    a.out.mkdir(parents=True, exist_ok=True)

    for arm in json.loads(a.arms.read_text())["arms"]:
        name = arm["name"]
        out_path, status_path = a.out / f"{name}.jsonl", a.out / f"{name}.status.json"
        done = {json.loads(l)["id"] for l in out_path.read_text().splitlines()} if out_path.exists() else set()
        status: dict[str, Any] = {"arm": name, "kind": arm["kind"], "n_items": len(items)}
        t0 = time.time()
        try:
            run = make_arm(arm)
            status["load_seconds"] = round(time.time() - t0, 1)
        except Exception as e:  # noqa: BLE001 -- record and move on to the next arm
            status.update(ok=False, stage="load", error=repr(e), trace=traceback.format_exc()[-3000:])
            status_path.write_text(json.dumps(status, indent=1))
            print(f"[{name}] LOAD FAILED: {e!r}", flush=True)
            continue
        n_ok = n_err = n_correct = 0
        with out_path.open("a") as f:
            for it in items:
                if it["id"] in done:
                    continue
                t = time.time()
                rec: dict[str, Any] = {"id": it["id"], "gold": it["gold"]}
                try:
                    r = run(it)
                    if "logits" in r:
                        r["probs"] = softmax(r["logits"])
                    if "probs" in r:
                        r["pred"] = it["options"][max(range(len(r["probs"])), key=r["probs"].__getitem__)]
                    else:
                        r["pred"] = it["options"][LETTERS52.index(r["label"])] if r.get("label") else None
                    rec.update(r)
                    n_ok += 1
                    n_correct += rec["pred"] == it["gold"]
                except Exception as e:  # noqa: BLE001
                    rec["error"] = repr(e)
                    n_err += 1
                    if n_err == 1:
                        rec["trace"] = traceback.format_exc()[-2000:]
                rec["seconds"] = round(time.time() - t, 3)
                f.write(json.dumps(rec) + "\n")
                f.flush()
        status.update(ok=n_err == 0, n_ok=n_ok, n_err=n_err, accuracy=round(n_correct / max(n_ok, 1), 3),
                      total_seconds=round(time.time() - t0, 1))
        status_path.write_text(json.dumps(status, indent=1))
        print(f"[{name}] {json.dumps(status)}", flush=True)
        del run
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
