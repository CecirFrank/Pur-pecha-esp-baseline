
"""Evaluation utilities: compute BLEU and CHRF using sacrebleu/evaluate package."""
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate
import argparse

def compute_metrics(references, predictions):
    bleu = evaluate.load('sacrebleu')
    chrf = evaluate.load('chrf')
    bleu_score = bleu.compute(predictions=predictions, references=[[r] for r in references])
    chrf_score = chrf.compute(predictions=predictions, references=references)
    return {'bleu': bleu_score['score'], 'chrf': chrf_score['score']}

def translate_with_model(model_name, dataset_path, split='test', max_samples=None):
    dataset = load_from_disk(dataset_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    preds = []
    refs = []
    ds = dataset[split]
    if max_samples:
        ds = ds.select(range(max_samples))
    for ex in ds:
        src = ex['translation']['pu']
        ref = ex['translation']['es']
        inputs = tokenizer(src, return_tensors='pt', truncation=True, padding=True)
        generated = model.generate(**inputs, max_length=128)
        pred = tokenizer.decode(generated[0], skip_special_tokens=True)
        preds.append(pred)
        refs.append(ref)
    return compute_metrics(refs, preds)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--split', type=str, default='test')
    args = parser.parse_args()
    print(translate_with_model(args.model_name, args.dataset_path, split=args.split, max_samples=200))
