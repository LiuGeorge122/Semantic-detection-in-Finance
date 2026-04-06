import os
import json
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

#########################################
# CONFIG
#########################################

CACHE_DIR = "./cache"

MODEL_NAME = os.environ.get(
    "MODEL_NAME",
    "meta-llama/Llama-3.1-8B-Instruct"
)

OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR",
    "./outputs_Llama-3.1-8B-Instruct"
)

DATA_PATH = "./data/financebench_open_source.jsonl"

NUM_SAMPLES = 7
MAX_NEW_TOKENS = 12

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

If the answer is a number, output ONLY the number.
If the answer is yes/no, output ONLY Yes or No.

Do not explain. 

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

# 防止 pad_token 报错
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

    answer_text = tokenizer.decode(
        sequence[input_len:],
        skip_special_tokens=True
    )

    # 只保留第一行（防止解释）
    answer_text = answer_text.strip().split("\n")[0]
    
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