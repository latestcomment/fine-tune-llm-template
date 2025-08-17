import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer,
)

import os
import atexit
from dotenv import load_dotenv
load_dotenv()
import yaml

from evaluate import compute_metrics

### PARAMETERS
PROJECT_NAME = "test-monitoring-experiment"
RUN_NAME = "exp_run_2"
RESULT_DIR = f"results/{PROJECT_NAME}/{RUN_NAME}"
HYP_FILE = "hyperparameters/hyp-1.yaml"
MODEL_NAME = "bert-base-uncased"
REPORT_TO = ["wandb", "tensorboard"]

LOGGING_STEPS = 1
SAVE_TOTAL_LIMIT = 2

### LOG REPORT
# Weights and Biases (WandB)
if "wandb" in REPORT_TO:
    import wandb
    # Set "offline" if using wandb local
    os.environ["WANDB_MODE"] = "offline"
    # Set report dir
    os.environ["WANDB_DIR"] = "reports/wand"
    # Project and Run
    os.environ["WANDB_PROJECT"] = PROJECT_NAME

    # wandb login
    wandb.login(key=os.getenv("WANDB_API_KEY"), host=os.getenv("WANDB_BASE_URL"))

### DEVICE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
if DEVICE.type == "cpu":
    raise RuntimeError("The program is using CPU. Please use CUDA or MPS.\nDON'T EVEN TRY IT!")
print(f"Using device: {DEVICE}")

### MODEL & TOKENIZER
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model.to(DEVICE)

### DATASET
# Load dataset
dataset = load_dataset("imdb", split={
    "train": "train[:100]",
    "test": "test[:20]"
})

# Tokenize dataset
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)
tokenized_datasets = dataset.map(tokenize_function, batched=True)

### TRAIN
# Training Arguments
def load_hyperparameters(yaml_file):
    with open(yaml_file, "r") as f:
        hyp = yaml.safe_load(f)

    for k, v in hyp.items():
        if isinstance(v, str):
            try:
                if "." in v or "e" in v.lower():
                    hyp[k] = float(v)
                else:
                    hyp[k] = int(v)
            except ValueError:
                pass
    return hyp

hyp = load_hyperparameters(HYP_FILE)

training_args_dict = {
    "output_dir": RESULT_DIR,
    "report_to": REPORT_TO,
    "logging_steps": LOGGING_STEPS,
    "save_total_limit": SAVE_TOTAL_LIMIT,
    **hyp,
}
# Set run name for wandb
if "wandb" in REPORT_TO:
    training_args_dict.update({"run_name": RUN_NAME})
# Set log dir for tensorboard
if "tensorboard" in REPORT_TO:
    training_args_dict.update({"logging_dir": "./reports/tb_logs"})

# Don't use mixed precision when use "mps"
if DEVICE.type == "mps":
    training_args_dict.update({"fp16": False, "no_cuda": True})

training_args = TrainingArguments(**training_args_dict)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    compute_metrics=compute_metrics,
)

# Start Train
trainer.train()

# Save model and tokenizer
model.save_pretrained(RESULT_DIR)
tokenizer.save_pretrained(RESULT_DIR)