import os
import json
import torch
import pandas as pd
import re
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor

#########################################
# CONFIG
#########################################

CACHE_DIR = "./cache"

MODEL_NAME = os.environ.get(
    "MODEL_NAME",
    "Qwen/Qwen3.5-9B"
)

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    "outputs_qwen"
)

DATA_PATH = "./data/financebench_open_source.jsonl"

NUM_SAMPLES = 7
MAX_NEW_TOKENS = 32

TEMPERATURE = 0.2
TOP_P = 0.95

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

#########################################
# LOAD DATASET
#########################################

print("Loading FinanceBench dataset...")

df = pd.read_json(DATA_PATH, lines=True)
questions = df["question"].tolist()

print("Total questions:", len(questions))

#########################################
# PROMPT TEMPLATE
#########################################

def build_prompt(question):

    prompt = f"""
You are a professional financial analyst.

Answer the following question concisely.

STRICT RULES:
- Do NOT output any reasoning
- Do NOT output "Thinking Process"
- Do NOT output <think>
- Do NOT explain
- Output ONLY the final answer

If the answer is a number, output ONLY the number.
If yes/no, output ONLY Yes or No.

If you output anything else, it is incorrect.

Question:
{question}

Answer:
"""
    return prompt.strip()

#########################################
# LOAD MODEL
#########################################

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
    device_map="auto",
    cache_dir=CACHE_DIR,
    trust_remote_code=True
)

model.eval()

#########################################
# <think> 屏蔽 LogitsProcessor
#########################################

# 获取 <think> token id
think_token_id = tokenizer.convert_tokens_to_ids("<think>")

class SuppressThink(LogitsProcessor):
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if think_token_id is not None:
            scores[:, think_token_id] = float("-inf")
        return scores

suppress_think_processor = [SuppressThink()]

#########################################
# CLEANING FUNCTIONS
#########################################

def clean_answer(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"Thinking Process:.*", "", text, flags=re.DOTALL)
    text = re.sub(r"(Reasoning|Analysis):.*", "", text, flags=re.DOTALL)
    return text.strip()

def extract_final_answer(text):
    text = text.strip()
    nums = re.findall(r"[-+]?\d*\.?\d+", text)
    if nums:
        return nums[0]
    if re.search(r"\byes\b", text, re.IGNORECASE):
        return "Yes"
    if re.search(r"\bno\b", text, re.IGNORECASE):
        return "No"
    if any(k in text.lower() for k in ["think", "reason", "analysis"]):
        return ""
    return text.split("\n")[0].strip()

#########################################
# GENERATION FUNCTION
#########################################

def generate_answer(question):

    prompt = build_prompt(question)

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

    probs = []
    logits = []
    token_ids = []

    input_len = inputs.input_ids.shape[1]

    for step, score in enumerate(scores):
        prob_dist = torch.softmax(score[0], dim=-1)
        token_id = sequence[input_len + step]
        probs.append(prob_dist[token_id].item())
        logits.append(score[0][token_id].item())
        token_ids.append(token_id.item())

    raw_text = tokenizer.decode(
        sequence[input_len:],
        skip_special_tokens=True
    )

    cleaned = clean_answer(raw_text)
    answer_text = extract_final_answer(cleaned)

    if answer_text == "":
        fallback = raw_text.replace("<think>", "").replace("</think>", "")
        answer_text = fallback.strip().split("\n")[0]

    return answer_text, probs, logits, token_ids

#########################################
# GENERATE RESPONSES
#########################################

for sample_idx in range(1, NUM_SAMPLES + 1):

    output_path = os.path.join(
        OUTPUT_DIR,
        f"response_{sample_idx}.jsonl"
    )

    print("\nGenerating sample set", sample_idx)

    with open(output_path, "w", encoding="utf-8") as f:

        for qid, question in enumerate(tqdm(questions)):

            answer, probs, logits, token_ids = generate_answer(question)

            record = {
                "question_id": qid,
                "question": question,
                "answer": answer,
                "probs": probs,
                "logits": logits,
                "token_ids": token_ids
            }

            f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("\nGeneration finished.")
print("Results saved in:", OUTPUT_DIR)