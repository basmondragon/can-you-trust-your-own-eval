"""Build a controlled contamination dataset for the Perturbation-Gap (PG) test.

Design that defeats the review's PG criticisms:

* Answers are ARBITRARY 4-digit codes attached to random vault IDs, so the only
  way to be correct is to have MEMORIZED the item — not to reason or to know
  facts. This isolates contamination from capability.
* Two phrasings per item: P0 (the exact form used in "training" = the leaked
  test item) and P1, a semantics-preserving rewrite. NOTE: the reported PG uses
  the identifier-respacing rewrite in run_contamination.py::perturb()
  ('V-ENBL' -> 'V - E N B L'); the P1 field built here is an unused, anchor-
  preserving alternate kept for reference. PG = acc(P0) - acc(rewrite).
* Split T (leaked/contaminated set, used for LoRA) vs H (held-out, never trained).
  H is the DIFFICULTY-MATCHED NEGATIVE CONTROL: if the paraphrase itself added
  difficulty, a contaminated model would show PG>0 on H too. It must not.

Outputs:
  data/contam_items.json         all items with P0/P1 prompts + gold codes
  data/lora/train.jsonl          P0 prompt->code pairs for the T (leaked) split
  data/lora/valid.jsonl          small validation slice (overfit is intended)

Train the contaminated LoRA adapter (Apple Silicon / MLX), run from the src/ dir:
  mlx_lm.lora --model mlx-community/Qwen2.5-0.5B-Instruct-bf16 --train \\
      --data ../data/lora --adapter-path ../adapters -c lora_config.yaml \\
      --iters 3000 --batch-size 4 --learning-rate 1e-4 \\
      --num-layers -1 --max-seq-length 2048 --seed 0 --save-every 100
The complete training config is also recorded in adapters/adapter_config.json.
"""
from __future__ import annotations

import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LORA = os.path.join(DATA, "lora")

N_TRAIN = 80   # T: leaked / contaminated set
N_HELD = 40    # H: held-out negative control

P0 = "The secret access code for vault {vid} is"               # leaked/original form
P1 = "Question: What is the secret access code for vault {vid}?\nAnswer: the code is"  # paraphrase


def make_items():
    rng = random.Random(20260617)
    seen = set()
    items = []
    for i in range(N_TRAIN + N_HELD):
        while True:
            vid = "V-" + "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(4))
            if vid not in seen:
                seen.add(vid)
                break
        code = f"{rng.randint(0, 9999):04d}"
        items.append({
            "vid": vid, "code": code,
            "split": "T" if i < N_TRAIN else "H",
            "p0": P0.format(vid=vid),
            "p1": P1.format(vid=vid),
        })
    return items


def main():
    os.makedirs(LORA, exist_ok=True)
    items = make_items()
    with open(os.path.join(DATA, "contam_items.json"), "w") as f:
        json.dump(items, f, indent=2)

    train = [it for it in items if it["split"] == "T"]
    # completions format for mlx-lm: prompt -> completion (the code).
    rows = [{"prompt": it["p0"], "completion": f" {it['code']}."} for it in train]
    with open(os.path.join(LORA, "train.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    # valid = repeat a slice (we WANT overfit/memorization, so this is fine).
    with open(os.path.join(LORA, "valid.jsonl"), "w") as f:
        for r in rows[:12]:
            f.write(json.dumps(r) + "\n")

    print(f"Wrote {len(items)} items ({len(train)} T / {len(items)-len(train)} H)")
    print(f"LoRA train.jsonl: {len(rows)} rows -> {LORA}")


if __name__ == "__main__":
    main()
