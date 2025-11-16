# Training Scripts

Example training scripts cho Hugging Face Transformers.

## Files

- `train.py` - Basic training script cho sequence classification
- `train_distributed.py` - Distributed training cho language modeling
- `requirements.txt` - Python dependencies

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Single GPU Training

```bash
python train.py \
  --model_name_or_path bert-base-uncased \
  --dataset_name imdb \
  --output_dir ./output/bert-imdb \
  --num_train_epochs 3 \
  --per_device_train_batch_size 16 \
  --learning_rate 2e-5 \
  --fp16 \
  --logging_steps 100 \
  --save_steps 500 \
  --eval_steps 500
```

### Multi-GPU Training (Single Node)

```bash
python -m torch.distributed.launch \
  --nproc_per_node=4 \
  train_distributed.py \
  --model_name_or_path gpt2 \
  --dataset_name wikitext \
  --dataset_config_name wikitext-2-raw-v1 \
  --output_dir ./output/gpt2-wikitext \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --fp16
```

### Multi-Node Training

```bash
# Node 0
python -m torch.distributed.launch \
  --nproc_per_node=4 \
  --nnodes=2 \
  --node_rank=0 \
  --master_addr=<master-ip> \
  --master_port=29500 \
  train_distributed.py

# Node 1
python -m torch.distributed.launch \
  --nproc_per_node=4 \
  --nnodes=2 \
  --node_rank=1 \
  --master_addr=<master-ip> \
  --master_port=29500 \
  train_distributed.py
```

### With DeepSpeed

```bash
# Create DeepSpeed config
cat > ds_config.json <<EOF
{
  "train_batch_size": 32,
  "gradient_accumulation_steps": 2,
  "fp16": {
    "enabled": true
  },
  "zero_optimization": {
    "stage": 2
  }
}
EOF

# Run with DeepSpeed
deepspeed train_distributed.py \
  --deepspeed ds_config.json \
  --model_name_or_path gpt2-large
```

## Common Arguments

### Model Arguments
- `--model_name_or_path`: Model checkpoint (default: bert-base-uncased)
- `--max_length`: Maximum sequence length (default: 512)

### Data Arguments
- `--dataset_name`: Dataset from HF Hub (default: imdb)
- `--dataset_config_name`: Dataset configuration

### Training Arguments
- `--output_dir`: Output directory (default: ./output)
- `--num_train_epochs`: Number of epochs (default: 3)
- `--per_device_train_batch_size`: Batch size per GPU (default: 16)
- `--learning_rate`: Learning rate (default: 2e-5)
- `--fp16`: Use mixed precision training
- `--gradient_accumulation_steps`: Gradient accumulation (default: 1)

### Logging Arguments
- `--logging_steps`: Log every N steps (default: 100)
- `--save_steps`: Save checkpoint every N steps (default: 500)
- `--eval_steps`: Evaluate every N steps (default: 500)

## Supported Datasets

### Text Classification
- `imdb` - Movie reviews sentiment
- `ag_news` - News articles classification
- `sst2` - Stanford Sentiment Treebank
- `yelp_polarity` - Yelp reviews

### Language Modeling
- `wikitext` - Wikipedia text
- `bookcorpus` - Books corpus
- `openwebtext` - Web text

### Question Answering
- `squad` - Stanford Question Answering
- `squad_v2` - SQuAD 2.0

## Monitoring

### TensorBoard

```bash
tensorboard --logdir ./output/logs
```

### Weights & Biases

Set environment variable:
```bash
export WANDB_API_KEY=your_key
```

Then training scripts sẽ tự động log to W&B.

## Tips

1. **Start small**: Test với small model và dataset trước
2. **Monitor GPU usage**: `watch -n 1 nvidia-smi`
3. **Use gradient accumulation**: Nếu batch size quá lớn
4. **Enable fp16**: Faster training và less memory
5. **Use checkpointing**: Resume từ failures
6. **Log extensively**: Track metrics carefully
