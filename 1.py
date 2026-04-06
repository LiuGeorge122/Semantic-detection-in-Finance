# -*- coding: utf-8 -*-
"""
Created on 2026-03-29

@author: LIUSI
Description: 从 main_prompt.json 中提取 masked_sentence，并保存 question_id
"""

import os
import json
from tqdm import tqdm

########################################
# CONFIG
########################################

DATA_PATH = "./data/main_prompt.json"   # 原始数据路径
OUTPUT_DIR = "./outputs_masked_sentence" # 输出目录
OUTPUT_FILE = "masked_sentences.jsonl"   # 输出文件名

os.makedirs(OUTPUT_DIR, exist_ok=True)

########################################
# LOAD DATASET
########################################

with open(DATA_PATH, "r", encoding="utf-8") as f:
    reports = json.load(f)

dataset = []

for report in reports:
    for inst in report.get("instances", []):
        uid = inst.get("uid")
        masked_sentence = inst.get("masked_sentence", "")

        dataset.append({
            "uid": uid,
            "masked_sentence": masked_sentence
        })

print(f"Total instances loaded: {len(dataset)}")

########################################
# SAVE question_id 和 masked_sentence
########################################

output_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

with open(output_path, "w", encoding="utf-8") as fout:
    for qid, item in enumerate(tqdm(dataset)):
        record = {
            "question_id": qid,
            "masked_sentence": item["masked_sentence"]
        }
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"Masked sentences saved to: {output_path}")