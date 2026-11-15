"""实验3: 本地 Qwen2.5-7B 温度采样 (替代 nonce), 跑 SC 和 BoN"""
import os, sys, json, math, random
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "/mnt/ssd/ynj/pro3/models/qwen2.5-7b"
DEVICE = "cuda"

print("Loading model...")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map=DEVICE)
model.eval()

SYSTEM = ("You are a precise graph reasoner executing a fixed relation "
          "sequence. Given the current entity and its available edges, "
          "choose the single best edge. Reply with ONLY one JSON: "
          '{"relation": "<relation>", "neighbor": "<entity>"}')

def rebuild_obs(q, ents, cats, adj, node, step_i, ents_rev):
    gt_pair = None
    if step_i < len(q.get("gt_path", [])):
        _, r, tn = q["gt_path"][step_i]
        tid = ents_rev.get(tn, -1)
        gt_pair = (r, tid) if tid >= 0 else None
    pairs = sorted(set(adj[node]))
    if gt_pair and gt_pair in pairs:
        others = [p for p in pairs if p != gt_pair]
        rng = random.Random(hash((q["qid"], step_i)) & 0xffffff)
        rng.shuffle(others)
        pos = rng.randrange(len(others) + 1)
        keep = others[:pos] + [gt_pair] + others[pos:][:24 - pos - 1]
        keep += others[:24 - len(keep)]
    else:
        keep = pairs[:24]
    lines = [f"- ({r}) -> {ents[t]} [{cats[t]}]" for (r, t) in keep if t in ents]
    return (f"Question: Start at '{q['start']}'. Follow these relations "
            f"in order: {' -> '.join(q['rel_seq'])}. "
            f"Final entity type: '{q['answer_type']}'.\n"
            f"Currently at: {ents[node]} [{cats.get(node,'')}] "
            f"(step {step_i+1}/{q['hop']})\nAvailable edges:\n" + "\n".join(lines))

@torch.no_grad()
def generate(prompt_msgs, temperature=1.0, max_new=64):
    text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=1600).to(DEVICE)
    out = model.generate(**ids, max_new_tokens=max_new, temperature=temperature,
                         do_sample=temperature > 0, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)

import re
def parse_json(text):
    for m in re.finditer(r'\{[^{}]*\}', text, re.S):
        try: return json.loads(m.group(0))
        except: pass
    return {}

# 加载数据
data = json.loads(open("data/questions.json").read())
from env.kg_env import load_all
ents, cats, adj = load_all()
ents_rev = {v: k for k, v in ents.items()}

N_SAMPLES = 8
results = []
questions = data["questions"]

for qi, q in enumerate(questions):
    finals = []
    corrects = []
    for si in range(N_SAMPLES):
        cur = q["start_id"]
        for step in range(q["hop"]):
            obs = rebuild_obs(q, ents, cats, adj, cur, step, ents_rev)
            out = generate([{"role":"system","content":SYSTEM},
                           {"role":"user","content":obs}], temperature=1.0)
            a = parse_json(out)
            rel, nb = a.get("relation",""), a.get("neighbor","")
            nid = ents_rev.get(nb, -1)
            if nid >= 0 and any(rr == rel and tt == nid for rr, tt in adj[cur]):
                cur = nid
        finals.append(ents[cur])
        corrects.append(cur in set(q.get("answer_ids", [q.get("answer_id", cur)])))

    # SC: majority vote
    from collections import Counter
    votes = Counter(finals)
    sc_pick = votes.most_common(1)[0][0]
    sc_correct = sc_pick in {ents[i] for i in q.get("answer_ids", [q.get("answer_id", 0)])}

    # BoN: pick best by any-hit
    bon_correct = any(corrects)

    results.append({"qid": q["qid"], "hop": q["hop"],
                    "sc_correct": sc_correct, "bon_correct": bon_correct,
                    "any_hit": bon_correct, "finals": finals})
    if (qi+1) % 20 == 0:
        n = len(results)
        print(f"  {n}/{len(questions)}: SC={sum(r['sc_correct'] for r in results)/n:.3f} "
              f"AnyHit={sum(r['bon_correct'] for r in results)/n:.3f}")

# 终数
n = len(results)
sc_acc = sum(r["sc_correct"] for r in results)/n
ah_acc = sum(r["any_hit"] for r in results)/n
print(f"\nFinal (n={n}): SC={sc_acc:.3f} AnyHit={ah_acc:.3f}")
json.dump(results, open("outputs/results_local_sampling.json","w"))
print("saved -> outputs/results_local_sampling.json")
