import pandas as pd
import numpy as np
import re
import torch
from pathlib import Path
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from transformers import DataCollatorWithPadding

# ✅ Load CSV files with cross-platform path handling
base_dir = Path(__file__).resolve().parent
data_dir = base_dir / "Data-set"
fake_csv_path = data_dir / "Fake.csv"
true_csv_path = data_dir / "True.csv"

if not fake_csv_path.exists() or not true_csv_path.exists():
    raise FileNotFoundError(
        f"Expected dataset files at '{fake_csv_path}' and '{true_csv_path}'."
    )

# Use default (C) engine for performance; keep bad-line handling
data_fake = pd.read_csv(fake_csv_path, on_bad_lines='warn')
data_true = pd.read_csv(true_csv_path, on_bad_lines='warn')

# ✅ Label and concat
data_fake['label'] = 0
data_true['label'] = 1
df = pd.concat([data_fake, data_true])[['text', 'label']].dropna().reset_index(drop=True)

# ✅ Clean text (keep structure important for BERT)
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r"@\w+|#\w+", '', text)
    text = re.sub(r"\n", ' ', text)
    text = re.sub(r"[^a-zA-Z0-9\s]", '', text)
    text = re.sub(r"\s+", ' ', text).strip()
    return text

df['text'] = df['text'].apply(clean_text)

# ✅ Balance dataset
fake = df[df['label'] == 0]
real = df[df['label'] == 1]
min_len = min(len(fake), len(real))
df_balanced = pd.concat([fake.sample(min_len, random_state=42), real.sample(min_len, random_state=42)]).sample(frac=1).reset_index(drop=True)

# ✅ Split data
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df_balanced['text'].tolist(),
    df_balanced['label'].tolist(),
    test_size=0.2,
    random_state=42
)

# ✅ Tokenization (defer padding to collator for per-batch efficiency)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
train_encodings = tokenizer(train_texts, truncation=True, padding=False, max_length=512)
val_encodings = tokenizer(test_texts, truncation=True, padding=False, max_length=512)

# Use dynamic padding at batch time to avoid padding entire dataset to max length
data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    pad_to_multiple_of=8 if torch.cuda.is_available() else None,
)

# ✅ Dataset class
class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Return raw lists/ints; DataCollatorWithPadding will handle padding and tensorization
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': int(self.labels[idx]),
        }

train_dataset = NewsDataset(train_encodings, train_labels)
val_dataset = NewsDataset(val_encodings, test_labels)

# ✅ Load model
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# ✅ Metrics (robust to different HF Trainer eval output shapes)
def compute_metrics(eval_pred):
    # Hugging Face may pass a tuple or an EvalPrediction object
    if isinstance(eval_pred, tuple):
        logits, labels = eval_pred
    else:
        logits = getattr(eval_pred, 'predictions', None)
        labels = getattr(eval_pred, 'label_ids', None)

    # Some models return a tuple for predictions (e.g., with logits as first element)
    if isinstance(logits, tuple):
        logits = logits[0]

    preds = np.argmax(logits, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary', zero_division=0
    )
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
    }

# ✅ Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    evaluation_strategy='epoch',
    save_strategy='epoch',
    num_train_epochs=4,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    warmup_steps=100,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=10,
    load_best_model_at_end=True,
    report_to='none'
)

# ✅ Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    data_collator=data_collator,
)

# ✅ Train and save
trainer.train()
trainer.evaluate()
model.save_pretrained('./fake-news-bert-model')
tokenizer.save_pretrained('./fake-news-bert-model')
