# Docker Setup cho Hugging Face Training

## Tổng Quan

Thư mục này chứa Docker configurations để run Hugging Face training locally hoặc trên cloud.

## Prerequisites

1. **Docker:** >= 20.10
2. **Docker Compose:** >= 2.0
3. **NVIDIA Docker:** (cho GPU support)
   ```bash
   # Install NVIDIA Container Toolkit
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
     sudo tee /etc/apt/sources.list.d/nvidia-docker.list

   sudo apt-get update
   sudo apt-get install -y nvidia-container-toolkit
   sudo systemctl restart docker
   ```

4. **Verify GPU access:**
   ```bash
   docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
   ```

## Quick Start

### 1. Setup Environment

```bash
# Copy environment template
cp .env.example .env

# Edit với your tokens
vim .env
```

### 2. Build Images

```bash
# Build training image
docker build -f Dockerfile.training -t hf-training:latest ..

# Build inference image
docker build -f Dockerfile.inference -t hf-inference:latest ..

# Hoặc dùng docker-compose
docker-compose build
```

### 3. Run Services

```bash
# Start all services
docker-compose up -d

# Chỉ training service
docker-compose up -d training

# View logs
docker-compose logs -f training
```

### 4. Access Services

- **Jupyter Notebook:** http://localhost:8888
- **TensorBoard:** http://localhost:6007
- **MLflow UI:** http://localhost:5000
- **Inference API:** http://localhost:8000

## Usage Examples

### Interactive Training

```bash
# Start container với interactive shell
docker-compose run --rm training bash

# Bên trong container
python scripts/train.py \
  --model_name_or_path bert-base-uncased \
  --dataset_name imdb \
  --output_dir /output/model \
  --num_train_epochs 3 \
  --per_device_train_batch_size 16
```

### Background Training Job

```bash
# Run training trong background
docker-compose run -d training python /workspace/scripts/train.py \
  --model_name_or_path gpt2 \
  --dataset_name wikitext \
  --output_dir /output/gpt2-finetuned

# Check logs
docker-compose logs -f training
```

### Jupyter Notebook

```bash
# Start training service (already runs Jupyter)
docker-compose up -d training

# Get token
docker-compose logs training | grep token

# Open browser: http://localhost:8888
```

### Multi-GPU Training

```bash
# Specify GPUs in docker-compose.override.yml
cat > docker-compose.override.yml <<EOF
version: '3.8'
services:
  training:
    environment:
      - CUDA_VISIBLE_DEVICES=0,1
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ['0', '1']
              capabilities: [gpu]
EOF

# Run distributed training
docker-compose run --rm training \
  python -m torch.distributed.launch \
  --nproc_per_node=2 \
  /workspace/scripts/train_distributed.py
```

## Dockerfile Targets

### Development

Includes development tools (pytest, black, etc.):

```bash
docker build \
  -f Dockerfile.training \
  --target development \
  -t hf-training:dev \
  ..
```

### Production

Minimal image với only training code:

```bash
docker build \
  -f Dockerfile.training \
  --target production \
  -t hf-training:prod \
  ..
```

## Volume Management

### Persistent Data

Volumes được define trong `docker-compose.yml`:

- `hf-cache`: Hugging Face models và datasets cache
- `training-logs`: TensorBoard logs
- `mlflow-data`: MLflow experiments

### Backup và Restore

```bash
# Backup cache
docker run --rm \
  -v ai-training_hf-cache:/data \
  -v $(pwd):/backup \
  ubuntu tar czf /backup/hf-cache-backup.tar.gz /data

# Restore cache
docker run --rm \
  -v ai-training_hf-cache:/data \
  -v $(pwd):/backup \
  ubuntu tar xzf /backup/hf-cache-backup.tar.gz -C /
```

### Clean Up

```bash
# Stop và remove containers
docker-compose down

# Remove volumes (WARNING: deletes all data)
docker-compose down -v

# Remove images
docker rmi hf-training:latest hf-inference:latest
```

## Advanced Usage

### Custom Training Script

Tạo file `scripts/my_train.py` và run:

```bash
docker-compose run --rm training python /workspace/scripts/my_train.py
```

### DeepSpeed Training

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

# Run với DeepSpeed
docker-compose run --rm training \
  deepspeed /workspace/scripts/train.py \
  --deepspeed ds_config.json
```

### Inference API

```bash
# Start inference service
docker-compose up -d inference

# Test API
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie is amazing!"}'
```

## Cloud Deployment

### AWS EC2

```bash
# On EC2 instance với GPU
# Install Docker và NVIDIA Docker
# Clone repo và cd to docker/

# Run with host network
docker-compose up -d

# Or use specific GPU instance types (p3, p4, g4, etc.)
```

### Google Cloud Platform

```bash
# Create VM với GPU
gcloud compute instances create ml-training \
  --zone=us-central1-a \
  --machine-type=n1-standard-8 \
  --accelerator=type=nvidia-tesla-v100,count=1 \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=200GB

# SSH và run Docker
gcloud compute ssh ml-training
git clone <your-repo>
cd ai-training/docker
docker-compose up -d
```

### Azure

```bash
# Create VM với GPU
az vm create \
  --resource-group ml-training-rg \
  --name ml-training-vm \
  --size Standard_NC6s_v3 \
  --image microsoft-dsvm:ubuntu-hpc:2004:latest

# Setup và run
```

## Monitoring

### TensorBoard

```bash
# TensorBoard runs automatically
# Access: http://localhost:6007

# Or run standalone
docker run --rm \
  -v $(pwd)/../output:/logs \
  -p 6006:6006 \
  tensorflow/tensorflow:latest \
  tensorboard --logdir=/logs --host=0.0.0.0
```

### MLflow

```bash
# MLflow runs automatically
# Access: http://localhost:5000

# Log experiments trong training code:
import mlflow
mlflow.set_tracking_uri("http://mlflow:5000")
mlflow.start_run()
mlflow.log_param("learning_rate", 2e-5)
mlflow.log_metric("loss", loss)
```

### Weights & Biases

```bash
# Ensure WANDB_API_KEY in .env
# Trong training script:
import wandb
wandb.init(project="my-project")
```

## Troubleshooting

### GPU not detected

```bash
# Check NVIDIA Docker
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi

# Check Docker Compose GPU config
docker-compose config
```

### Out of Memory

- Reduce batch size
- Enable gradient accumulation
- Use mixed precision (fp16/bf16)
- Increase shared memory:

```yaml
services:
  training:
    shm_size: '8gb'  # Add this
```

### Permission Issues

```bash
# Fix volume permissions
docker-compose run --rm training chown -R $(id -u):$(id -g) /output
```

### Container crashes

```bash
# Check logs
docker-compose logs training

# Run với interactive mode
docker-compose run --rm training bash
```

## Best Practices

1. **Use .env file** cho sensitive data
2. **Mount scripts** thay vì bake vào image (faster iteration)
3. **Use volumes** cho cache và outputs
4. **Enable GPU monitoring:**
   ```bash
   docker run -d --gpus all \
     -p 9400:9400 \
     nvidia/dcgm-exporter:latest
   ```
5. **Resource limits:**
   ```yaml
   deploy:
     resources:
       limits:
         cpus: '8'
         memory: 32G
   ```

## Performance Tips

1. **Shared Memory:** Tăng shm_size cho DataLoader workers
2. **Cache:** Mount cache volume để tránh re-download models
3. **Multi-stage builds:** Reduce image size
4. **BuildKit:** Enable cho faster builds
   ```bash
   DOCKER_BUILDKIT=1 docker build ...
   ```

## Security

1. **Don't commit .env** - add to .gitignore
2. **Use secrets** cho production:
   ```bash
   docker secret create hf_token ./hf_token.txt
   ```
3. **Scan images:**
   ```bash
   docker scan hf-training:latest
   ```

## References

- [NVIDIA Docker](https://github.com/NVIDIA/nvidia-docker)
- [Docker Compose](https://docs.docker.com/compose/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
