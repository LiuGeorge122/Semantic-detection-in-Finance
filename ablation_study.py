import os
import json
import torch
import re
import random
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

########################################
# CONFIG
########################################

CACHE_DIR = "./cache"

MODEL_NAME = os.environ.get(
    "MODEL_NAME",
    "meta-llama/Llama-3.1-8B-Instruct"
)

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    "./outputs_fewshot_split"
)

DATA_PATH = "./data/main_prompt.json"

NUM_SAMPLES = 3
MAX_NEW_TOKENS = 12
TEMPERATURE = 0.2
TOP_P = 0.95

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# few-shot 设置
FEW_SHOT_SETTINGS = [0, 1, 2, 3]

# 👉 数据划分
NUM_EXAMPLES_POOL = 10
NUM_TEST = 200

os.makedirs(OUTPUT_DIR, exist_ok=True)

########################################
# LOAD DATASET
########################################

with open(DATA_PATH) as f:
    reports = json.load(f)

all_data = []

for report in reports:

    table_text = ""

    for table in report["tables"]:
        for row in table["cells"]:
            table_text += " | ".join(row) + "\n"
        table_text += "\n"

    for inst in report["instances"]:

        all_data.append({
            "uid": inst["uid"],
            "table_text": table_text,
            "pre": inst["pre_sentence"],
            "masked_sentence": inst["masked_sentence"],
            "post": inst["post_sentence"],
            "ground_truth": inst["ground_truth"]
        })

print("Total raw instances:", len(all_data))

########################################
# 👉 SPLIT DATA
########################################

# 固定随机种子
random.seed(42)

# 打乱数据（更科学）
random.shuffle(all_data)

# 前10个做 example pool
example_pool_raw = all_data[:NUM_EXAMPLES_POOL]

# 后200个做测试
test_dataset = all_data[NUM_EXAMPLES_POOL:NUM_EXAMPLES_POOL + NUM_TEST]

print("Example pool size:", len(example_pool_raw))
print("Test set size:", len(test_dataset))

########################################
# 👉 BUILD EXAMPLE POOL
########################################

def build_example(item):
    """把数据转成 few-shot example 格式"""
    input_text = f"{item['pre']} {item['masked_sentence']} {item['post']}"
    output_text = item["ground_truth"]

    return {
        "input": input_text,
        "output": output_text
    }

EXAMPLES = [build_example(x) for x in example_pool_raw]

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
    trust_remote_code=True
)

model.eval()

########################################
# PROMPT BUILDER
########################################

def build_prompt(item, k):

    examples_text = ""

    if k > 0:
        selected_examples = random.sample(EXAMPLES, k)

        for i, ex in enumerate(selected_examples):
            examples_text += f"""
Example {i+1}:
Input: "{ex['input']}"
Output: {ex['output']}
"""

    prompt = f"""
You are a professional financial analyst.

Below is context from a financial report including tables.

Tables:
{item['table_text']}

Context:
{item['pre']}
{item['masked_sentence']}
{item['post']}

The masked value is represented as [MASK].

{examples_text}

Recover the missing numerical span.

Output ONLY the value.
Do not explain.

Answer:
"""

    return prompt.strip()

########################################
# ANSWER CLEANING
########################################

def extract_numeric_span(text):

    text = text.strip().split("\n")[0]

    pattern = r"\$?\d[\d,]*\.?\d*\s?(million|billion|%|basis points)?"

    match = re.search(pattern, text, re.IGNORECASE)

    if match:
        return match.group(0)

    return text

########################################
# GENERATE FUNCTION
########################################

def generate_answer(prompt):

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=TOP_P,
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
# MAIN LOOP（few-shot 消融）
########################################

torch.manual_seed(42)

for k in FEW_SHOT_SETTINGS:

    print(f"\n===== Running {k}-shot =====")

    setting_dir = os.path.join(OUTPUT_DIR, f"{k}_shot")
    os.makedirs(setting_dir, exist_ok=True)

    for sample_idx in range(1, NUM_SAMPLES + 1):

        output_path = os.path.join(
            setting_dir,
            f"response_{sample_idx}.jsonl"
        )

        print(f"Generating sample {sample_idx} | {k}-shot")

        with open(output_path, "w", encoding="utf-8") as fout:

            for qid, item in enumerate(tqdm(test_dataset)):

                prompt = build_prompt(item, k)

                answer, probs, logits, token_ids = generate_answer(prompt)

                record = {
                    "question_id": qid,
                    "uid": item["uid"],
                    "k_shot": k,
                    "question": prompt,
                    "answer": answer,
                    "probs": probs,
                    "logits": logits,
                    "token_ids": token_ids,
                    "ground_truth": item["ground_truth"]
                }

                fout.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Done.")
print("Saved to:", OUTPUT_DIR)