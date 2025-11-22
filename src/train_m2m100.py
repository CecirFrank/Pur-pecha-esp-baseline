
"""Train / fine-tune M2M100 on pu->es DatasetDict.

Usage example:
python train_m2m100.py --dataset_path /path/to/datasetdict --output_dir ./models/m2m100_pu_es
"""
import argparse
from datasets import load_from_disk
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
from src.common_tokenize import tokenize_for_seq2seq

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./models/m2m100_pu_es')
    parser.add_argument('--per_device_train_batch_size', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--num_train_epochs', type=int, default=3)
    args = parser.parse_args()

    dataset = load_from_disk(args.dataset_path)
    tokenizer = M2M100Tokenizer.from_pretrained('facebook/m2m100_418M')
    model = M2M100ForConditionalGeneration.from_pretrained('facebook/m2m100_418M')

    # M2M tokenization requires setting forced_bos_token_id for language codes at generation time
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
