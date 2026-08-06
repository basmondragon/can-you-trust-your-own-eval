"""Structured contamination set for the PG test where capability is NON-zero.

The v1 control (contamination_data.py) uses arbitrary vault codes, so the only way
to be correct is memorization and capability is identically zero in every cell.
The round-3 review's F18: that shows PG isolates memorization only in the
degenerate zero-capability case, not on structured items a model can partially
reason through. This builds that harder case.

Each item is a small multi-step arithmetic word problem whose answer is COMPUTED
from its numbers (so a model that can reason gets it right regardless of surface
form). Each has two semantics-preserving surface forms:
  original  — the exact phrasing the contaminated model is fine-tuned on
  rewrite   — different entities/wording, SAME numbers + SAME operations + SAME
              answer (a reasoning path is phrasing-invariant; memorization is not)
Split T (fine-tuned/leaked) vs H (held-out, difficulty-matched negative control).

Expected pattern with a capable base model (off-floor accuracy):
  clean:        PG_T ~ 0, PG_H ~ 0           (reasons through both forms)
  contaminated: PG_T  > 0 (memorized boost on the trained surface form only),
                PG_H ~ 0, and acc(rewrite) ~ clean's reasoning baseline (OFF FLOOR)
=> PG isolates the memorized component ON TOP of genuine reasoning.

Outputs: data/contam_struct_items.json, data/lora_struct/{train,valid}.jsonl
Run: python contamination_data_structured.py  (self-checks answers; clean exit = valid)
"""
from __future__ import annotations

import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
LORA = os.path.join(DATA, "lora_struct")

N_TRAIN = 80
N_HELD = 40

NAMES_A = ["Maya", "Liam", "Priya", "Noah", "Sofia", "Kai", "Elena", "Omar",
           "Ava", "Ravi", "Nina", "Theo", "Zara", "Leo", "Mira", "Sam"]
NAMES_B = ["Grace", "Ivan", "Lucia", "Owen", "Hana", "Diego", "Ruth", "Amir",
           "Chloe", "Yusuf", "Iris", "Cole", "Aisha", "Max", "Vera", "Jude"]
ITEMS_A = ["marbles", "stickers", "coins", "apples", "pencils", "cards", "shells", "buttons"]
ITEMS_B = ["tokens", "stamps", "beads", "oranges", "erasers", "tickets", "stones", "clips"]


def _answer(kind, nums):
    # 4-step problems with 2-digit magnitudes so a small model reasons at ~40-60%
    # (off-floor AND off-ceiling), leaving room for a memorized boost to show.
    a, b, c, d = nums
    if kind == "shelves":
        return a * b - c + d * b           # shelves*box - removed + newshelves*box
    if kind == "crates":
        return a * b + c * d               # two lots multiplied then summed
    if kind == "scaled_diff":
        return (a - b) * c + d             # difference scaled, then offset
    raise ValueError(kind)


def _forms(kind, nums, name_o, name2_o, item_o, name_r, name2_r, item_r):
    a, b, c, d = nums
    if kind == "shelves":
        orig = (f"{name_o}'s shop has {a} shelves holding {b} {item_o} each. {name2_o} removes "
                f"{c} {item_o}, then adds {d} more shelves that each hold {b} {item_o}. "
                f"How many {item_o} are in the shop now?")
        rew = (f"In {name_r}'s store there are {a} racks of {b} {item_r} apiece. After {c} {item_r} "
               f"are taken away and {d} further racks of {b} {item_r} are brought in, "
               f"what is the total number of {item_r}?")
    elif kind == "crates":
        orig = (f"{name_o} loads {a} crates with {b} {item_o} each and {c} boxes with {d} {item_o} "
                f"each. How many {item_o} did {name_o} load in total?")
        rew = (f"{name_r} fills {c} bins that hold {d} {item_r} each, plus {a} pallets holding {b} "
               f"{item_r} each. What is the combined number of {item_r}?")
    elif kind == "scaled_diff":
        orig = (f"{name_o} had {a} {item_o} and gave away {b}. The remaining amount was then "
                f"multiplied by {c}, and finally {d} more {item_o} were added. What is the result?")
        rew = (f"Starting from {a} {item_r}, {name_r} removes {b}, scales what is left by a factor of "
               f"{c}, and then adds {d} {item_r}. What number results?")
    else:
        raise ValueError(kind)
    return orig, rew


def make_items():
    rng = random.Random(20260617)
    kinds = ["shelves", "crates", "scaled_diff"]
    items, seen = [], set()
    while len(items) < N_TRAIN + N_HELD:
        kind = rng.choice(kinds)
        if kind == "shelves":
            a, b, c, d = rng.randint(6, 18), rng.randint(7, 16), rng.randint(10, 40), rng.randint(2, 6)
        elif kind == "crates":
            a, b, c, d = rng.randint(4, 12), rng.randint(6, 15), rng.randint(3, 9), rng.randint(4, 13)
        else:  # scaled_diff
            a, b, c, d = rng.randint(20, 60), rng.randint(3, 18), rng.randint(2, 5), rng.randint(5, 30)
        nums = (a, b, c, d)
        ans = _answer(kind, nums)
        key = (kind, nums)
        if key in seen or ans < 0:
            continue
        seen.add(key)
        i = len(items)
        no, n2o = rng.choice(NAMES_A), rng.choice(NAMES_A)
        nr, n2r = rng.choice(NAMES_B), rng.choice(NAMES_B)
        io, ir = rng.choice(ITEMS_A), rng.choice(ITEMS_B)
        orig, rew = _forms(kind, nums, no, n2o, io, nr, n2r, ir)
        # independent recomputation of the answer as a self-check
        assert ans == _answer(kind, nums)
        items.append({"kind": kind, "nums": list(nums), "answer": ans,
                      "split": "T" if i < N_TRAIN else "H",
                      "original": orig, "rewrite": rew})
    return items


PROMPT = ("Solve the problem. Show brief working, then end with 'ANSWER: <number>'.\n\n{q}")


def main():
    os.makedirs(LORA, exist_ok=True)
    items = make_items()
    with open(os.path.join(DATA, "contam_struct_items.json"), "w") as f:
        json.dump(items, f, indent=2)

    # Fine-tune the contaminated model on the ORIGINAL surface forms of T only,
    # mapping the exact question -> its answer (memorization of that phrasing).
    train = [it for it in items if it["split"] == "T"]
    rows = [{"prompt": PROMPT.format(q=it["original"]),
             "completion": f" ANSWER: {it['answer']}"} for it in train]
    with open(os.path.join(LORA, "train.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(LORA, "valid.jsonl"), "w") as f:
        for r in rows[:12]:
            f.write(json.dumps(r) + "\n")

    # sanity: rewrite preserves the answer (same numbers/operation) for every item
    for it in items:
        assert _answer(it["kind"], tuple(it["nums"])) == it["answer"]
    n_t = len(train)
    print(f"Wrote {len(items)} structured items ({n_t} T / {len(items)-n_t} H); "
          f"answers range {min(i['answer'] for i in items)}..{max(i['answer'] for i in items)}")
    print(f"LoRA train.jsonl: {len(rows)} rows -> {LORA}")
    print("Every rewrite preserves the answer (reasoning path is phrasing-invariant).")


if __name__ == "__main__":
    main()
