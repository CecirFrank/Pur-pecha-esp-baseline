
"""Train / fine-tune mBART-50 on pu->es DatasetDict.

Usage example:
python train_mbart50.py --dataset_path /path/to/datasetdict --output_dir ./models/mbart50_pu_es
"""
import argparse
from datasets import load_from_disk
from transformers import MBartForConditionalGeneration, MBart50TokenizerFast, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
from src.common_tokenize import tokenize_for_seq2seq
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./models/mbart50_pu_es')
    parser.add_argument('--per_device_train_batch_size', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--num_train_epochs', type=int, default=3)
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset_path)
    tokenizer = MBart50TokenizerFast.from_pretrained('facebook/mbart-large-50-many-to-many-mmt')
    model = MBartForConditionalGeneration.from_pretrained('facebook/mbart-large-50-many-to-many-mmt')

    # Set language tokens
    tokenizer.src_lang = 'es_XX'  # placeholder, we will set at generation time
    tokenizer.tgt_lang = 'es_XX'

    # Tokenize
    tokenized = dataset.map(lambda batch: tokenize_for_seq2seq(batch, tokenizer, source_key='pu', target_key='es'), batched=True, remove_columns=dataset['train'].column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        evaluation_strategy='epoch',
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_train_batch_size,
        weight_decay=0.01,
        save_total_limit=2,
        num_train_epochs=args.num_train_epochs,
        predict_with_generate=True,
        fp16=False,
        push_to_hub=False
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
