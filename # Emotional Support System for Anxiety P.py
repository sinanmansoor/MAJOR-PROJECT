# Emotional Support System for Anxiety Patients - Project
# Repository layout (all files provided below in this single document):
# README.md
# requirements.txt
# data/sample_dataset.json
# data_preprocessing.py
# model_training.py
# inference.py
# app_streamlit.py
# utils.py


### File: README.md
"""
# Emotional Support System for Anxiety Patients

This project builds a simple end-to-end emotional support system for anxiety patients using NLP and ML.
It includes: data preprocessing, fine-tuning a seq2seq model (T5-small) on empathetic dialogues, a simple sentiment/emotion detector, and a Streamlit app for chat.

**Important**: This system is for research/educational/demo purposes only. It is NOT a replacement for professional medical advice. Always include disclaimers and crisis resources.

## Quick start
1. Create a Python 3.10+ virtualenv and activate it.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) If you have an EmpatheticDialogues dataset, place it or use the Hugging Face dataset loader.
4. Preprocess data / create small sample dataset:
   ```bash
   python data_preprocessing.py --create-sample
   ```
5. Train (this example uses Hugging Face Trainer for convenience):
   ```bash
   python model_training.py --train
   ```
6. Run the Streamlit app:
   ```bash
   streamlit run app_streamlit.py
   ```

## Files
- `data_preprocessing.py` : Loads dataset or creates sample dataset, tokenizes inputs for T5.
- `model_training.py` : Fine-tunes T5-small with Hugging Face `Trainer`.
- `inference.py` : Simple inference wrapper that also does sentiment detection and safety checks.
- `app_streamlit.py` : Streamlit chat UI to interact with the model.
- `utils.py` : Utilities such as disclaimer and coping techniques.

"""


### File: requirements.txt
"""
transformers>=4.30.0
datasets>=2.12.0
torch>=1.13.0
streamlit
sentencepiece
scikit-learn
pandas
accelerate
evaluate
numpy
"""


### File: data/sample_dataset.json
"""
[
  {
    "user": "I keep worrying about everything. I can't sleep and my heart races.",
    "assistant": "I'm really sorry you're feeling this way. That sounds exhausting. Would you like to try a short breathing exercise with me? We'll breathe in for 4 counts, hold for 4, then out for 6."
  },
  {
    "user": "I have a presentation tomorrow and I'm panicking. I feel like I might faint.",
    "assistant": "Public speaking anxiety is so common — you are not alone. Let's try grounding: name three things you can see, two things you can touch, and one thing you can smell. It can help center you."
  },
  {
    "user": "Sometimes I feel worthless and like nothing will get better.",
    "assistant": "I'm really sorry you're going through that. Those thoughts are painful and real. You deserve care and kindness. Can I share a few small coping ideas that have helped others?"
  }
]
"""


### File: data_preprocessing.py
"""
Preprocess data for T5 fine-tuning. Tokenizes pair (prompt -> response) as text-to-text.
"""
import json
import os
import argparse
from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer


def create_sample_dataset(path="data/sample_dataset.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # sample file already provided in repo; this function will ensure it exists
    if not os.path.exists(path):
        sample = [
            {"user": "I keep worrying about everything. I can't sleep and my heart races.",
             "assistant": "I'm really sorry you're feeling this way. That sounds exhausting. Would you like to try a short breathing exercise with me? We'll breathe in for 4 counts, hold for 4, then out for 6."},
            {"user": "I have a presentation tomorrow and I'm panicking. I feel like I might faint.",
             "assistant": "Public speaking anxiety is so common — you are not alone. Let's try grounding: name three things you can see, two things you can touch, and one thing you can smell. It can help center you."},
            {"user": "Sometimes I feel worthless and like nothing will get better.",
             "assistant": "I'm really sorry you're going through that. Those thoughts are painful and real. You deserve care and kindness. Can I share a few small coping ideas that have helped others?"}
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(sample, f, ensure_ascii=False, indent=2)
    print(f"Sample dataset ready at {path}")


def load_local_dataset(path="data/sample_dataset.json"):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list([{"input": d["user"], "target": d["assistant"]} for d in data])


def prepare_dataset(tokenizer_name="t5-small", max_input_length=256, max_target_length=256, split_ratio=0.1):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Try to load EmpatheticDialogues from huggingface; fallback to sample
    try:
        ds = load_dataset("empathetic_dialogues")
        # The available config might have 'train' split; transform to input-target pairs
        def to_pairs(example):
            # EmpatheticDialogues contains 'conv' and 'emotion' fields; this is approximate
            # We'll take last utterance as user and preceding assistant utterance as response when possible.
            conv = example.get("conv", [])
            if not conv:
                return {"input": "", "target": ""}
            # naive pairing: last speaker message as user
            user_msg = conv[-1]
            # target: a short empathetic reply placeholder
            target = "I hear you. That sounds difficult. Can you tell me more?"
            return {"input": user_msg, "target": target}

        prepared = ds["train"].map(to_pairs)
        dataset = Dataset.from_dict({"input": prepared["input"], "target": prepared["target"]})
    except Exception as e:
        print("Could not load EmpatheticDialogues from HF (falling back to sample).", e)
        dataset = load_local_dataset()

    # train-test split
    ds = dataset.train_test_split(test_size=split_ratio)

    def tokenize(batch):
        inputs = tokenizer(batch["input"], padding="max_length", truncation=True, max_length=max_input_length)
        targets = tokenizer(batch["target"], padding="max_length", truncation=True, max_length=max_target_length)
        inputs["labels"] = targets["input_ids"]
        return inputs

    tokenized = ds.map(tokenize, batched=True, remove_columns=["input", "target"])
    return tokenized


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--create-sample", action="store_true")
    parser.add_argument("--tokenizer", type=str, default="t5-small")
    args = parser.parse_args()
    if args.create_sample:
        create_sample_dataset()
    else:
        print("Preparing tokenized dataset (this may download models).\nCall with --create-sample to only create sample dataset.")
        ds = prepare_dataset(tokenizer_name=args.tokenizer)
        print(ds)


### File: model_training.py
"""
Fine-tune T5-small with Hugging Face Trainer for text-to-text (input -> empathetic response)
"""
import os
import argparse
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Seq2SeqTrainingArguments, Seq2SeqTrainer
from datasets import load_from_disk
import torch


def train_model(model_name="t5-small", output_dir="saved_model", epochs=3, batch_size=8, learning_rate=5e-5):
    # Prepare tokenized dataset using data_preprocessing.prepare_dataset
    from data_preprocessing import prepare_dataset
    tokenized = prepare_dataset(tokenizer_name=model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        save_strategy="epoch",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        predict_with_generate=True,
        fp16=torch.cuda.is_available()
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        tokenizer=tokenizer
    )

    trainer.train()
    trainer.save_model(output_dir)
    print(f"Model saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--model", type=str, default="t5-small")
    parser.add_argument("--output-dir", type=str, default="saved_model")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()
    if args.train:
        train_model(model_name=args.model, output_dir=args.output_dir, epochs=args.epochs, batch_size=args.batch, learning_rate=args.lr)
    else:
        print("Run with --train to start training")


### File: inference.py
"""
Lightweight inference utilities that load the fine-tuned model and do generation.
Also includes a simple sentiment/emotion detector to adapt responses.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from utils import DISCLAIMER, COPING_STRATEGIES


class EmotionalSupportBot:
    def __init__(self, model_dir="saved_model", base_model="t5-small", device=None):
        self.device = device if device is not None else (0 if torch.cuda.is_available() else -1)
        # If you saved a fine-tuned model, point model_dir to it. Otherwise we load base.
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
        except Exception:
            # fallback: load base model
            self.tokenizer = AutoTokenizer.from_pretrained(base_model)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(base_model)

        if self.device == 0:
            self.model.to('cuda')

        # sentiment pipeline - will be used to adapt response style
        try:
            self.sentiment = pipeline("sentiment-analysis")
        except Exception:
            self.sentiment = None

    def detect_sentiment(self, text):
        if not self.sentiment:
            return {"label": "NEUTRAL", "score": 0.0}
        out = self.sentiment(text[:512])
        return out[0]

    def generate_response(self, user_text, max_length=150):
        # Safety: short check for crisis words
        crisis_indicators = ["suicide", "kill myself", "end my life", "harm myself"]
        if any(k in user_text.lower() for k in crisis_indicators):
            return ("I’m really sorry that you’re feeling this way. I’m not able to provide the help you deserve in a crisis. "
                    "Please contact your local emergency services or a suicide prevention hotline right away. ")

        # Augment prompt with a brief system instruction so model knows to be empathetic
        prompt = "You are a calm, empathetic assistant that helps users with anxiety. Respond in a short, supportive, non-judgmental way. User: " + user_text + "\nAssistant:"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        if self.device == 0:
            inputs = {k: v.to('cuda') for k, v in inputs.items()}
        generated = self.model.generate(**inputs, max_length=max_length, do_sample=True, top_p=0.9, temperature=0.8)
        resp = self.tokenizer.decode(generated[0], skip_special_tokens=True)

        # sentiment-aware augmentation
        sent = self.detect_sentiment(user_text)
        if sent.get("label", "") == "NEGATIVE" and sent.get("score", 0) > 0.85:
            # append a calm coping suggestion
            resp = resp + "\n\nIf you'd like a simple technique, try this breathing exercise: inhale 4s, hold 4s, exhale 6s. "

        resp = resp + "\n\n" + DISCLAIMER
        return resp


if __name__ == "__main__":
    bot = EmotionalSupportBot()
    print("Emotional Support Bot ready. Type your message (type 'quit' to exit).")
    while True:
        text = input("You: ")
        if text.strip().lower() == "quit":
            break
        print("Bot:", bot.generate_response(text))


### File: utils.py
"""
Small utilities: disclaimers, coping strategies, and helpline placeholder.
"""
DISCLAIMER = ("I am an AI-based support assistant and cannot replace a trained medical professional. "
              "If your feelings are urgent or you are considering harming yourself, please contact local emergency services or a crisis hotline immediately.")

COPING_STRATEGIES = [
    "4-4-6 breathing: breathe in 4s, hold 4s, breathe out 6s",
    "Grounding: name 5 things you see, 4 things you can touch, 3 things you hear",
    "Progressive muscle relaxation: tense and relax muscle groups one at a time",
    "Journaling: write 3 things that went well today, no matter how small"
]

def get_random_coping():
    import random
    return random.choice(COPING_STRATEGIES)


### File: app_streamlit.py
"""
Streamlit chat UI that uses inference.EmotionalSupportBot
Run with: streamlit run app_streamlit.py
"""
import streamlit as st
from inference import EmotionalSupportBot
from utils import get_random_coping, DISCLAIMER

st.set_page_config(page_title="Emotional Support Assistant", layout="centered")
st.title("Emotional Support Assistant (Anxiety)")
st.markdown("""This assistant offers empathetic, non-clinical support and coping suggestions for anxiety. """)
st.markdown("**Disclaimer:** " + DISCLAIMER)

if 'bot' not in st.session_state:
    st.session_state.bot = EmotionalSupportBot()

if 'messages' not in st.session_state:
    st.session_state.messages = []

with st.form(key='input_form'):
    user_input = st.text_area("How are you feeling?", height=120)
    submit = st.form_submit_button("Send")

if submit and user_input.strip():
    st.session_state.messages.append(("You", user_input))
    bot_resp = st.session_state.bot.generate_response(user_input)
    st.session_state.messages.append(("Bot", bot_resp))

for speaker, msg in st.session_state.messages:
    if speaker == "You":
        st.markdown(f"**You:** {msg}")
    else:
        st.markdown(f"**Assistant:** {msg}")

st.write("---")
if st.button("Get a coping suggestion"):
    st.info(get_random_coping())


# End of project files
# Notes:
# - Training a full model requires GPU and time. The provided Trainer-based script is designed for simplicity.
# - You can skip training and use a base model for demo by setting saved_model to a base checkpoint or omitting training.
# - Always include local crisis hotline links for deployment in your country.
