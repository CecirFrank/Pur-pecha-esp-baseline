
"""Simple inference utility: load a model and translate single sentences from pu->es."""
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import argparse

def translate(model_name, texts, max_length=128):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    outs = []
    for t in texts:
        inputs = tokenizer(t, return_tensors='pt', truncation=True, padding=True)
        gen = model.generate(**inputs, max_length=max_length)
        outs.append(tokenizer.decode(gen[0], skip_special_tokens=True))
    return outs

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--text', type=str, required=True)
    args = parser.parse_args()
    print(translate(args.model_name, [args.text])[0])
