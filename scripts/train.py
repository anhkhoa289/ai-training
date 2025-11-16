"""
Basic training script cho Hugging Face models
Fine-tune pre-trained models trên custom datasets
"""

import os
import argparse
import logging
from dataclasses import dataclass, field
from typing import Optional

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
import evaluate

# Setup logging
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train Hugging Face model')

    # Model arguments
    parser.add_argument(
        '--model_name_or_path',
        type=str,
        default='bert-base-uncased',
        help='Model checkpoint from Hugging Face Hub',
    )

    # Data arguments
    parser.add_argument(
        '--dataset_name',
        type=str,
        default='imdb',
        help='Dataset name from Hugging Face Datasets',
    )
    parser.add_argument(
        '--dataset_config_name',
        type=str,
        default=None,
        help='Dataset configuration name',
    )
    parser.add_argument(
        '--max_length',
        type=int,
        default=512,
        help='Maximum sequence length',
    )

    # Training arguments
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./output',
        help='Output directory for model checkpoints',
    )
    parser.add_argument(
        '--num_train_epochs',
        type=int,
        default=3,
        help='Number of training epochs',
    )
    parser.add_argument(
        '--per_device_train_batch_size',
        type=int,
        default=16,
        help='Batch size per device during training',
    )
    parser.add_argument(
        '--per_device_eval_batch_size',
        type=int,
        default=16,
        help='Batch size per device during evaluation',
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=2e-5,
        help='Learning rate',
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=0.01,
        help='Weight decay',
    )
    parser.add_argument(
        '--warmup_ratio',
        type=float,
        default=0.1,
        help='Warmup ratio',
    )
    parser.add_argument(
        '--fp16',
        action='store_true',
        help='Use mixed precision training',
    )
    parser.add_argument(
        '--gradient_accumulation_steps',
        type=int,
        default=1,
        help='Number of gradient accumulation steps',
    )

    # Logging arguments
    parser.add_argument(
        '--logging_steps',
        type=int,
        default=100,
        help='Log every X steps',
    )
    parser.add_argument(
        '--save_steps',
        type=int,
        default=500,
        help='Save checkpoint every X steps',
    )
    parser.add_argument(
        '--eval_steps',
        type=int,
        default=500,
        help='Evaluate every X steps',
    )
    parser.add_argument(
        '--save_total_limit',
        type=int,
        default=3,
        help='Maximum number of checkpoints to keep',
    )

    # Other arguments
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed',
    )
    parser.add_argument(
        '--push_to_hub',
        action='store_true',
        help='Push model to Hugging Face Hub',
    )
    parser.add_argument(
        '--hub_model_id',
        type=str,
        default=None,
        help='Model ID on Hub',
    )

    return parser.parse_args()


def main():
    args = parse_args()

    logger.info(f"Arguments: {args}")

    # Set seed
    torch.manual_seed(args.seed)

    # Load dataset
    logger.info(f"Loading dataset: {args.dataset_name}")
    dataset = load_dataset(
        args.dataset_name,
        args.dataset_config_name,
    )

    # Get number of labels
    if 'label' in dataset['train'].features:
        num_labels = dataset['train'].features['label'].num_classes
    else:
        num_labels = 2  # Binary classification default

    logger.info(f"Number of labels: {num_labels}")

    # Load tokenizer
    logger.info(f"Loading tokenizer: {args.model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    # Tokenize function
    def tokenize_function(examples):
        # Handle different dataset formats
        if 'text' in examples:
            texts = examples['text']
        elif 'sentence' in examples:
            texts = examples['sentence']
        elif 'premise' in examples and 'hypothesis' in examples:
            texts = list(zip(examples['premise'], examples['hypothesis']))
        else:
            raise ValueError("Dataset format not supported")

        return tokenizer(
            texts,
            padding='max_length',
            truncation=True,
            max_length=args.max_length,
        )

    # Tokenize datasets
    logger.info("Tokenizing datasets...")
    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset['train'].column_names,
    )

    # Load model
    logger.info(f"Loading model: {args.model_name_or_path}")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        num_labels=num_labels,
    )

    # Data collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Metrics
    accuracy_metric = evaluate.load('accuracy')

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        predictions = predictions.argmax(axis=-1)
        return accuracy_metric.compute(
            predictions=predictions,
            references=labels,
        )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        fp16=args.fp16,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        # Logging
        logging_dir=f'{args.output_dir}/logs',
        logging_steps=args.logging_steps,
        logging_first_step=True,

        # Evaluation
        evaluation_strategy='steps',
        eval_steps=args.eval_steps,
        save_strategy='steps',
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',

        # Other
        seed=args.seed,
        report_to=['tensorboard'],
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets.get('validation') or tokenized_datasets.get('test'),
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # Train
    logger.info("Starting training...")
    train_result = trainer.train()

    # Save model
    logger.info(f"Saving model to {args.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)

    # Log metrics
    metrics = train_result.metrics
    trainer.log_metrics('train', metrics)
    trainer.save_metrics('train', metrics)

    # Evaluate
    logger.info("Evaluating model...")
    eval_metrics = trainer.evaluate()
    trainer.log_metrics('eval', eval_metrics)
    trainer.save_metrics('eval', eval_metrics)

    logger.info("Training completed!")
    logger.info(f"Best model saved to: {args.output_dir}")

    # Push to hub
    if args.push_to_hub:
        logger.info("Pushing model to Hugging Face Hub...")
        trainer.push_to_hub()


if __name__ == '__main__':
    main()
