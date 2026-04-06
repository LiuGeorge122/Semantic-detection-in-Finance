import os
import subprocess

#########################################
# MODEL LIST
#########################################

models = {
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
    "qwen": "Qwen/Qwen3.5-9B"
}

#########################################
# TASK LIST
#########################################

tasks = [
    {
        "script": "generate.py",
        "output_prefix": "outputs"
    },
    {
        "script": "generate_faith.py",
        "output_prefix": "outputs_faith"
    }
]

#########################################
# RUN LOOP
#########################################

for task in tasks:

    for model_name, model_path in models.items():

        output_dir = f"./{task['output_prefix']}_{model_name}"

        env = os.environ.copy()
        env["MODEL_NAME"] = model_path
        env["OUTPUT_DIR"] = output_dir

        print("\n================================")
        print("Running:", task["script"])
        print("Model:", model_name)
        print("Output:", output_dir)
        print("================================\n")

        subprocess.run(
            ["python", task["script"]],
            env=env,
            check=True
        )

print("\nAll experiments finished.")