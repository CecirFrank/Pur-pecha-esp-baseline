
"""Train a MarianMT model. Note: Marian models are language-pair specific and may not have a pu<->es pretrained model.
This script shows how to fine-tune an available Marian model or use Marian for experiments.

Usage:
python train_marianmt.py --dataset_path /path/to/datasetdict --model_name Helsinki-NLP/opus-mt-es-xx --output_dir ./models/marian_pu_es
"""
import argparse
from datasets import load_from_disk
from transformers import MarianMTModel, MarianTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
from src.common_tokenize import tokenize_for_seq2seq

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--model_name', type=str, default='Helsinki-NLP/opus-mt-es-en')
    parser.add_argument('--output_dir', type=str, default='./models/marian_pu_es')
    parser.add_argument('--per_device_train_batch_size', type=int, default=8)
    parser.add_argument('--num_train_epochs', type=int, default=3)
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset_path)
    tokenizer = MarianTokenizer.from_pretrained(args.model_name)
    model = MarianMTModel.from_pretrained(args.model_name)

    tokenized = dataset.map(lambda batch: tokenize_for_seq2seq(batch, tokenizer, source_key='pu', target_key='es'), batched=True, remove_columns=dataset['train'].column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy='epoch',
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_train_batch_size,
        save_total_limit=2,
        num_train_epochs=args.num_train_epochs,
        predict_with_generate=True
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized['train'],
        eval_dataset=tokenized['test'],
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    trainer.train()
    trainer.save_model(args.output_dir)

if __name__ == '__main__':
    main()
