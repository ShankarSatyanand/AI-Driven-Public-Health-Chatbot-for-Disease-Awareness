import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np

# 1. Load dataset
df = pd.read_csv("health_chatbot_intents.csv")  # 100 per intent

# Map intents to labels
label2id = {label: i for i, label in enumerate(sorted(df["intent"].unique()))}

id2label = {i: label for label, i in label2id.items()}
df["label"] = df["intent"].map(label2id)

# Train-validation split
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"], df["label"], test_size=0.15, random_state=42, stratify=df["label"]
)

# Create HuggingFace datasets
train_dataset = Dataset.from_dict({"text": train_texts.tolist(), "label": train_labels.tolist()})
val_dataset = Dataset.from_dict({"text": val_texts.tolist(), "label": val_labels.tolist()})

# 2. Tokenizer & model
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=128)

train_dataset = train_dataset.map(tokenize, batched=True)
val_dataset = val_dataset.map(tokenize, batched=True)

train_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])
val_dataset.set_format("torch", columns=["input_ids", "attention_mask", "label"])

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
)

# 3. TrainingArguments
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=8,
    learning_rate=5e-5,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=20,
    save_total_limit=2,
    do_train=True,
    do_eval=True,
    no_cuda=True  # CPU only
)

# 4. Metric function
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc}

# 5. Trainer (no EarlyStopping to avoid errors)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics
)

# 6. Train
trainer.train()

# 7. Save model & tokenizer
trainer.save_model("./health_chatbot_model")
tokenizer.save_pretrained("./health_chatbot_model")

# 8. Evaluate
predictions = trainer.predict(val_dataset)
preds = np.argmax(predictions.predictions, axis=1)
labels = predictions.label_ids

print(f"Validation Accuracy: {accuracy_score(labels, preds)*100:.2f}%")
print("\nClassification Report:")
print(classification_report(labels, preds, target_names=list(label2id.keys())))
print("\nConfusion Matrix:")
print(confusion_matrix(labels, preds))