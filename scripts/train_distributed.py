"""
Distributed training script cho Hugging Face models
Supports multi-GPU và multi-node training với PyTorch DDP
"""

import os
import argparse
import logging

import torch
import torch.distributed as dist
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

# Setup logging
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s',
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()

    # Model
    parser.add_argument('--model_name_or_path', type=str, default='gpt2')

    # Data
    parser.add_argument('--dataset_name', type=str, default='wikitext')
    parser.add_argument('--dataset_config_name', type=str, default='wikitext-2-raw-v1')
    parser.add_argument('--block_size', type=int, default=512)

    # Training
    parser.add_argument('--output_dir', type=str, default='./output')
    parser.add_argument('--num_train_epochs', type=int, default=3)
    parser.add_argument('--per_device_train_batch_size', type=int, default=4)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=4)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4)
    parser.add_argument('--learning_rate', type=float, default=5e-5)
    parser.add_argument('--fp16', action='store_true')
    parser.add_argument('--bf16', action='store_true')

    # Distributed
    parser.add_argument('--local_rank', type=int, default=-1)

    # Logging
    parser.add_argument('--logging_steps', type=int, default=10)
    parser.add_argument('--save_steps', type=int, default=500)
    parser.add_argument('--eval_steps', type=int, default=500)

    # DeepSpeed
    parser.add_argument('--deepspeed', type=str, default=None)
    parser.add_argument('--sharded_ddp', type=str, default=None)

    return parser.parse_args()


def setup_distributed():
    """Setup distributed training"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=rank,
        )

    return rank, world_size, local_rank


def main():
    args = parse_args()

    # Setup distributed
    rank, world_size, local_rank = setup_distributed()

    if rank == 0:
        logger.info(f"World size: {world_size}")
        logger.info(f"Arguments: {args}")

    # Load dataset
    if rank == 0:
        logger.info(f"Loading dataset: {args.dataset_name}")

    dataset = load_dataset(
        args.dataset_name,
        args.dataset_config_name,
    )

    # Load tokenizer
    if rank == 0:
        logger.info(f"Loading tokenizer: {args.model_name_or_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenize function
    def tokenize_function(examples):
        return tokenizer(examples['text'])

    # Tokenize datasets
    if rank == 0:
        logger.info("Tokenizing datasets...")

    tokenized_datasets = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset['train'].column_names,
    )

    # Group texts into blocks
    def group_texts(examples):
        # Concatenate all texts
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])

        # Drop the small remainder
        if total_length >= args.block_size:
            total_length = (total_length // args.block_size) * args.block_size

        # Split by chunks
        result = {
            k: [t[i : i + args.block_size] for i in range(0, total_length, args.block_size)]
            for k, t in concatenated_examples.items()
        }
        result['labels'] = result['input_ids'].copy()
        return result

    lm_datasets = tokenized_datasets.map(
        group_texts,
        batched=True,
    )

    # Load model
    if rank == 0:
        logger.info(f"Loading model: {args.model_name_or_path}")

    model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path)

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,

        # Distributed training
        local_rank=local_rank,
        ddp_find_unused_parameters=False,
        sharded_ddp=args.sharded_ddp,
        deepspeed=args.deepspeed,

        # Mixed precision
        fp16=args.fp16,
        bf16=args.bf16,

        # Logging
        logging_dir=f'{args.output_dir}/logs',
        logging_steps=args.logging_steps,
        logging_first_step=True,

        # Evaluation
        evaluation_strategy='steps',
        eval_steps=args.eval_steps,
        save_strategy='steps',
        save_steps=args.save_steps,
        save_total_limit=3,

        # Other
        report_to=['tensorboard'],
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=lm_datasets['train'],
        eval_dataset=lm_datasets.get('validation') or lm_datasets.get('test'),
        data_collator=data_collator,
    )

    # Train
    if rank == 0:
        logger.info("Starting distributed training...")

    train_result = trainer.train()

    # Save model (only on main process)
    if rank == 0:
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

    # Cleanup
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
