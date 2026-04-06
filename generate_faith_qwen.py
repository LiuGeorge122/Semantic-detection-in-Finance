import os
import json
import torch
import re
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor

########################################
# CONFIG
########################################

CACHE_DIR = "./cache"

MODEL_NAME = os.environ.get(
    "MODEL_NAME",
    "Qwen/Qwen3.5-9B"
)

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    "./outputs_faith_qwen"
)

DATA_PATH = "./data/main_prompt.json"

NUM_SAMPLES = 7

MAX_NEW_TOKENS = 12
TEMPERATURE = 0.2
TOP_P = 0.95

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

########################################
# LOAD DATASET
########################################

with open(DATA_PATH) as f:
    reports = json.load(f)

dataset = []

for report in reports:

    tables = report["tables"]
    table_text = ""

    for table in tables:
        cells = table["cells"]
        for row in cells:
            table_text += " | ".join(row) + "\n"
        table_text += "\n"

    for inst in report["instances"]:
        uid = inst["uid"]
        masked_sentence = inst["masked_sentence"]
        pre = inst["pre_sentence"]
        post = inst["post_sentence"]
        ground_truth = inst["ground_truth"]

        prompt = f"""
You are a professional financial analyst.

Below is context from a financial report including tables.

Tables:
{table_text}

Context:
{pre}
{masked_sentence}
{post}

The masked value is represented as [MASK].

Example 1:
Input: "SG&A as a percentage of Total revenues increased by [MASK] and R&D..."
Output: 210 basis points

Example 2:
Input: "Total operating expenses increased $830 million due to an increase in SG&A expense of [MASK]..."
Output: $651 million

Recover the missing numerical span.

Output ONLY the value.
Do not explain.

Answer:
"""

        dataset.append({
            "uid": uid,
            "prompt": prompt.strip(),
            "ground_truth": ground_truth
        })

print("Total instances:", len(dataset))

########################################
# LOAD MODEL
########################################

print("Loading model:", MODEL_NAME)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    cache_dir=CACHE_DIR,
    trust_remote_code=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    cache_dir=CACHE_DIR,
    device_map="auto",
    trust_remote_code=True,
     use_safetensors=False
)

model.eval()

########################################
# <think> 屏蔽 LogitsProcessor
########################################

think_token_id = tokenizer.convert_tokens_to_ids("<think>")

class SuppressThink(LogitsProcessor):
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if think_token_id is not None:
            scores[:, think_token_id] = float("-inf")
        return scores

suppress_think_processor = [SuppressThink()]

########################################
# ANSWER CLEANING
########################################

def extract_numeric_span(text):
    text = text.strip().split("\n")[0]
    pattern = r"\$?\d[\d,]*\.?\d*\s?(million|billion|%|basis points)?"
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        return match.group(0)
    # fallback
    return text

########################################
# GENERATE FUNCTION
########################################

def generate_answer(prompt):

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            logits_processor=suppress_think_processor,  # ✅ 屏蔽 <think>
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tokenizer.eos_token_id
        )

    sequence = outputs.sequences[0]
    scores = outputs.scores
    input_len = inputs.input_ids.shape[1]

    probs, logits, token_ids = [], [], []

    for step, score in enumerate(scores):
        prob_dist = torch.softmax(score[0], dim=-1)
        token_id = sequence[input_len + step]
        probs.append(prob_dist[token_id].item())
        logits.append(score[0][token_id].item())
        token_ids.append(token_id.item())

    answer = tokenizer.decode(sequence[input_len:], skip_special_tokens=True)
    answer = extract_numeric_span(answer)

    return answer, probs, logits, token_ids

########################################
# GENERATION LOOP
########################################

for sample_idx in range(1, NUM_SAMPLES + 1):

    output_path = os.path.join(
        OUTPUT_DIR,
        f"response_{sample_idx}.jsonl"
    )

    print("Generating sample", sample_idx)

    with open(output_path, "w", encoding="utf-8") as fout:

        for qid, item in enumerate(tqdm(dataset)):

            answer, probs, logits, token_ids = generate_answer(item["prompt"])

            record = {
                "question_id": qid,
                "uid": item["uid"],
                "question": item["prompt"],
                "answer": answer,
                "probs": probs,
                "logits": logits,
                "token_ids": token_ids,
                "ground_truth": item["ground_truth"]
            }

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Done.")
print("Results saved to:", OUTPUT_DIR)