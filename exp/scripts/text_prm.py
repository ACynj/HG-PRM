"""实验4: Text-PRM (GraphPRM 式) — 用 LoRA 微调 LLM 做步骤验证器，替代符号层"""
import os, sys, json, random
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset, DataLoader

MODEL = "/mnt/ssd/ynj/pro3/models/qwen2.5-7b"

SYSTEM_PRM = ("You are a graph reasoning verifier. Given a question, the current "
              "entity, its available edges, and a proposed action, judge if the action "
              "is structurally valid and on-track. Reply with ONLY a JSON: "
              '{"score": <float 0.0-1.0>}')

# ===== 1. 构建训练数据 =====
from env.kg_env import load_all
from symbolic.checker import Schema
data = json.loads(open("data/questions.json").read())
schema = Schema(triples={tuple(t) for t in data["schema"]})
ents, cats, adj = load_all()
ents_rev = {v: k for k, v in ents.items()}

def ontrack(node, remaining, finals):
    frontier = {node}
    for r in remaining:
        frontier = {t for n in frontier for (rr, t) in adj[n] if rr == r}
        if not frontier: return False
    return bool(frontier & finals)

def build_prompt(q, cur, action_rel, action_nb, step_i):
    """与 beam search 相同格式的观测 + 动作"""
    pairs = sorted(set(adj[cur]))[:20]
    lines = [f"- ({r}) -> {ents[t]} [{cats[t]}]" for (r, t) in pairs if t in ents]
    obs = (f"Question: Start at '{q['start']}'. Follow: {' -> '.join(q['rel_seq'])}. "
           f"Answer type: '{q['answer_type']}'.\n"
           f"Currently at: {ents[cur]} [{cats.get(cur,'')}] (step {step_i+1}/{q['hop']})\n"
           f"Edges:\n" + "\n".join(lines) +
           f"\n\nProposed action: {action_rel} -> {action_nb}")
    return obs

# 从已有轨迹生成标签
print("Building training data...")
recs = [json.loads(l) for l in open("outputs/results_main.jsonl") if 'error' not in json.loads(l)]
train_data = []
rng = random.Random(42)

for r in recs[:800]:  # 用部分轨迹
    q = next(x for x in data["questions"] if x["qid"] == r["qid"])
    finals = set(q.get("answer_ids", [q.get("answer_id", 0)]))
    cur = q["start_id"]
    for i, a in enumerate(r["actions"][:q["hop"]]):
        rel, nb = a["relation"], a.get("neighbor", "")
        nid = ents_rev.get(nb, -1)
        edge_ok = nid >= 0 and any(rr == rel and tt == nid for rr, tt in adj[cur])
        y = 1.0 if (edge_ok and ontrack(nid, q["rel_seq"][i+1:], finals)) else 0.0
        prompt = build_prompt(q, cur, rel, nb, i)
        train_data.append({"prompt": prompt, "score": y})
        # 负采样
        if len(adj[cur]) > 1:
            rr, tt = rng.choice(adj[cur])
            neg_nb = ents[tt]
            neg_y = 1.0 if ontrack(tt, q["rel_seq"][i+1:], finals) else 0.0
            train_data.append({"prompt": build_prompt(q, cur, rr, neg_nb, i), "score": neg_y})
        if edge_ok: cur = nid

print(f"Training pairs: {len(train_data)}")
print(f"  positive: {sum(1 for d in train_data if d['score'] > 0.5)}")
print(f"  negative: {sum(1 for d in train_data if d['score'] <= 0.5)}")

# ===== 2. LoRA 微调 =====
print("\nLoading model for LoRA fine-tune...")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                   target_modules=["q_proj","v_proj"])
model = get_peft_model(model, lora)
model.print_trainable_parameters()

class PRMDataset(Dataset):
    def __len__(self): return len(train_data)
    def __getitem__(self, idx):
        d = train_data[idx]
        msgs = [{"role":"system","content":SYSTEM_PRM},{"role":"user","content":d["prompt"]}]
        text = tok.apply_chat_template(msgs, tokenize=False) + f'{{"score": {d["score"]}}}'
        ids = tok(text, truncation=True, max_length=1024, return_tensors="pt")
        return ids.input_ids[0]  # just return ids, collate handles padding

def collate_fn(batch):
    max_len = max(len(x) for x in batch)
    pad_id = tok.pad_token_id or tok.eos_token_id
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, x in enumerate(batch):
        input_ids[i, :len(x)] = x
        labels[i, :len(x)] = x
    return {"input_ids": input_ids, "labels": labels}

loader = DataLoader(PRMDataset(), batch_size=2, shuffle=True, collate_fn=collate_fn)
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
model.train()
for epoch in range(3):
    tot = 0
    for bi, batch in enumerate(loader):
        ids = batch["input_ids"].to("cuda")
        labels = batch["labels"].to("cuda")
        out = model(input_ids=ids, labels=labels)
        out.loss.backward()
        if bi % 4 == 3:
            opt.step(); opt.zero_grad()
        tot += out.loss.item()
        if bi % 100 == 0:
            print(f"  ep{epoch+1} step{bi}: loss={tot/(bi+1):.4f}")
    print(f"Epoch {epoch+1}: avg loss={tot/len(loader):.4f}")

model.save_pretrained("outputs/ckpt_text_prm")
print("\nText-PRM saved -> outputs/ckpt_text_prm")

# ===== 3. 用 text-PRM 替代符号层跑 beam =====
print("\nEvaluating text-PRM as beam verifier...")
model.eval()

@torch.no_grad()
def prm_score(q, cur, rel, nb, step_i):
    prompt = build_prompt(q, cur, rel, nb, step_i)
    msgs = [{"role":"system","content":SYSTEM_PRM},{"role":"user","content":prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).to("cuda")
    out = model.generate(**ids, max_new_tokens=16, do_sample=False)
    resp = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
    parsed = parse_json_score(resp)
    return parsed

def parse_json_score(text):
    import re
    for m in re.finditer(r'"score"[:\s]*([0-9.]+)', text):
        try: return float(m.group(1))
        except: pass
    return 0.5

# 简化 beam: 在每步用 text-PRM 打分替代符号分
correct_count = 0
test_qs = data["questions"]
for qi, q in enumerate(test_qs):
    cur = q["start_id"]
    required = q["rel_seq"]
    for step in range(q["hop"]):
        # 生成候选
        cands = [(rr, tt) for (rr, tt) in adj[cur] if rr == required[step]][:5]
        if not cands: break
        # 用 text-PRM 打分
        best, best_s = None, -1
        for (rr, tt) in cands:
            s = prm_score(q, cur, rr, ents[tt], step)
            if s > best_s: best_s, best = s, (rr, tt)
        if best: cur = best[1]
    finals = set(q.get("answer_ids", [q.get("answer_id", 0)]))
    correct = cur in finals
    correct_count += correct
    if (qi+1) % 20 == 0:
        print(f"  {qi+1}/{len(test_qs)}: acc={correct_count/(qi+1):.3f}")

print(f"\nText-PRM Beam Final: {100*correct_count/len(test_qs):.1f}% ({correct_count}/{len(test_qs)})")
