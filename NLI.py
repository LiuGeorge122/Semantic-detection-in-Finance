import json
import torch
import re
from tqdm import tqdm
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import huggingface_hub

huggingface_hub.constants.HF_ENDPOINT = "https://hf-mirror.com"

############################################
# CONFIG
############################################

CACHE_DIR = "./cache"
INPUT_DIR = "./outputs_faith_qwen"

NUM_SAMPLES = 7

OUTPUT_FILE = "./clustered_responses.jsonl"
SIMPLE_OUTPUT_FILE = "./clustered_answers_only.jsonl"

NLI_MODEL = "microsoft/deberta-large-mnli"
EMBED_MODEL = "all-MiniLM-L6-v2"

BATCH_SIZE = 16
SIM_THRESHOLD = 0.0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

############################################
# SAFE JSON LOAD
############################################

def safe_json_load(line):
    # 去控制字符
    line = re.sub(r'[\x00-\x1f\x7f]', '', line)

    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None

############################################
# TEXT CLEANING
############################################

def normalize_answer(x):
    if not isinstance(x, str):
        return ""

    x = re.sub(r'[\x00-\x1f\x7f]', '', x)  # 控制字符
    x = x.strip().lower()
    x = x.replace(",", "")
    x = re.sub(r'\s+', ' ', x)

    return x

############################################
# LOAD MODELS
############################################

print("Loading embedding model...")

embedder = SentenceTransformer(
    EMBED_MODEL,
    cache_folder=CACHE_DIR,
    device=DEVICE
)

print("Loading NLI model...")

tokenizer = AutoTokenizer.from_pretrained(
    NLI_MODEL,
    cache_dir=CACHE_DIR
)

model = AutoModelForSequenceClassification.from_pretrained(
    NLI_MODEL,
    cache_dir=CACHE_DIR
).to(DEVICE)

model.eval()

label_map = {0: "contradiction", 1: "neutral", 2: "entailment"}

############################################
# BATCH ENTAILMENT
############################################

def batch_entailment(premises, hypotheses):

    results = []

    for i in range(0, len(premises), BATCH_SIZE):

        batch_p = premises[i:i+BATCH_SIZE]
        batch_h = hypotheses[i:i+BATCH_SIZE]

        try:
            inputs = tokenizer(
                batch_p,
                batch_h,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(DEVICE)

            with torch.no_grad():
                outputs = model(**inputs)

            preds = torch.argmax(outputs.logits, dim=1)

            for p in preds:
                results.append(label_map[p.item()])

        except:
            # 出错直接当 neutral
            results.extend(["neutral"] * len(batch_p))

    return results

############################################
# LOAD GENERATION RESULTS（鲁棒版）
############################################

print("Loading responses...")

answers_by_qid = defaultdict(list)

bad_lines = 0
total_lines = 0

for i in range(1, NUM_SAMPLES + 1):

    path = f"{INPUT_DIR}/response_{i}.jsonl"

    print(f"Reading {path}")

    with open(path, encoding="utf-8") as f:

        for line in f:

            total_lines += 1

            item = safe_json_load(line)

            if item is None:
                bad_lines += 1
                continue

            qid = item.get("question_id")

            if qid is None:
                bad_lines += 1
                continue

            answers_by_qid[qid].append(item)

print("Questions:", len(answers_by_qid))
print(f"Bad lines skipped: {bad_lines}/{total_lines}")

############################################
# NLI CACHE
############################################

nli_cache = {}

def bidirectional_entailment(a, b):

    key = (a, b)

    if key in nli_cache:
        return nli_cache[key]

    preds = batch_entailment([a, b], [b, a])

    result = preds[0] == "entailment" and preds[1] == "entailment"

    nli_cache[key] = result

    return result

############################################
# CLUSTERING（鲁棒版）
############################################

print("Start clustering...")

output = []
simple_output = []

counting = 0

for qid in tqdm(answers_by_qid):

    samples = answers_by_qid[qid]

    answers = [
        normalize_answer(s.get("answer", ""))
        for s in samples
    ]

    # 过滤空答案
    valid_idx = [i for i, a in enumerate(answers) if a != ""]

    if len(valid_idx) == 0:
        continue

    answers = [answers[i] for i in valid_idx]
    samples = [samples[i] for i in valid_idx]

    # embedding（加保护）
    try:
        embeddings = embedder.encode(
            answers,
            convert_to_tensor=True
        )
    except:
        continue

    clusters = []

    for idx, s in enumerate(samples):

        answer = answers[idx]
        emb = embeddings[idx]

        placed = False

        for c in clusters:

            rep = normalize_answer(c[0].get("answer", ""))
            rep_idx = samples.index(c[0])
            rep_emb = embeddings[rep_idx]

            # cosine sim（加保护）
            try:
                sim = cosine_similarity(
                    emb.cpu().reshape(1, -1),
                    rep_emb.cpu().reshape(1, -1)
                )[0][0]
            except:
                continue

            if sim < SIM_THRESHOLD:
                continue

            if bidirectional_entailment(answer, rep):
                counting += 1
                c.append(s)
                placed = True
                break

        if not placed:
            clusters.append([s])

    ############################################
    # 原始输出
    ############################################

    output.append({
        "question_id": qid,
        "clusters": clusters
    })

    ############################################
    # 精简输出
    ############################################

    simple_clusters = []

    for c in clusters:
        cluster_answers = [
            normalize_answer(x.get("answer", ""))
            for x in c
        ]
        simple_clusters.append(cluster_answers)

    simple_output.append({
        "question_id": qid,
        "clusters": simple_clusters
    })

############################################
# SAVE RESULTS
############################################

print("Saving full clusters...")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for item in output:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("Saving simplified clusters...")

with open(SIMPLE_OUTPUT_FILE, "w", encoding="utf-8") as f:
    for item in simple_output:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("Done.")
print(f'count = {counting}')