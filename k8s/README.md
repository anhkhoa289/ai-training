# Kubernetes Configuration cho Hugging Face Training

## Tổng Quan

Thư mục này chứa các Kubernetes manifests để deploy training jobs cho Hugging Face models.

## Prerequisites

1. **Kubernetes Cluster** với GPU nodes
2. **NVIDIA GPU Operator** hoặc device plugin
3. **Kubeflow Training Operator** (cho distributed training)
4. **Storage Class** hỗ trợ ReadWriteMany (NFS, CephFS, etc.)

## Setup Instructions

### 1. Install NVIDIA GPU Operator (nếu chưa có)

```bash
# Add NVIDIA Helm repository
helm repo add nvidia https://nvidia.github.io/gpu-operator
helm repo update

# Install GPU Operator
helm install gpu-operator nvidia/gpu-operator \
  --namespace gpu-operator-resources \
  --create-namespace
```

### 2. Install Kubeflow Training Operator

```bash
kubectl apply -k "github.com/kubeflow/training-operator/manifests/overlays/standalone?ref=v1.7.0"
```

### 3. Create Namespace và Resources

```bash
# Tạo namespace
kubectl apply -f 01-namespace.yaml

# Tạo PVCs
kubectl apply -f 03-persistent-volumes.yaml

# Tạo secrets (chỉnh sửa file trước!)
kubectl apply -f 04-secrets.yaml
```

### 4. Verify GPU Nodes

```bash
kubectl get nodes -o custom-columns=NAME:.metadata.name,GPUs:.status.capacity."nvidia\.com/gpu"
```

## Running Training Jobs

### Single GPU Job

```bash
# Đảm bảo đã có training script trong ConfigMap
kubectl create configmap training-scripts \
  --from-file=train.py=../scripts/train.py \
  -n ml-training

# Run job
kubectl apply -f 02-gpu-job.yaml

# Monitor job
kubectl get jobs -n ml-training
kubectl logs -f job/huggingface-training-job -n ml-training
```

### Distributed Training (Multi-GPU/Multi-Node)

```bash
# Tạo ConfigMap với distributed training script
kubectl create configmap training-scripts \
  --from-file=train_distributed.py=../scripts/train_distributed.py \
  -n ml-training

# Run PyTorchJob
kubectl apply -f 05-distributed-training-pytorch.yaml

# Monitor
kubectl get pytorchjobs -n ml-training
kubectl describe pytorchjob huggingface-distributed-training -n ml-training

# Xem logs của master
kubectl logs -n ml-training -l pytorch-job-name=huggingface-distributed-training,pytorch-replica-type=master

# Xem logs của worker
kubectl logs -n ml-training -l pytorch-job-name=huggingface-distributed-training,pytorch-replica-type=worker
```

## File Structure

```
k8s/
├── 01-namespace.yaml                      # ML training namespace
├── 02-gpu-job.yaml                        # Single GPU training job
├── 03-persistent-volumes.yaml             # PVCs cho data, models, cache
├── 04-secrets.yaml                        # Secrets cho HF token, W&B
├── 05-distributed-training-pytorch.yaml   # Distributed PyTorch training
└── README.md                              # This file
```

## Configuration Options

### Resource Limits

Chỉnh sửa trong `resources` section:

```yaml
resources:
  requests:
    memory: "16Gi"
    cpu: "4"
    nvidia.com/gpu: 1
  limits:
    memory: "32Gi"
    cpu: "8"
    nvidia.com/gpu: 1
```

### Node Selection

Chọn nodes cụ thể:

```yaml
nodeSelector:
  accelerator: nvidia-gpu
  gpu-type: a100  # Example: specific GPU type
```

Hoặc dùng node affinity:

```yaml
affinity:
  nodeAffinity:
    requiredDuringSchedulingIgnoredDuringExecution:
      nodeSelectorTerms:
      - matchExpressions:
        - key: nvidia.com/gpu.product
          operator: In
          values:
          - NVIDIA-A100-SXM4-40GB
```

### Training Parameters

Chỉnh sửa trong `args` section:

```yaml
args:
  - --model_name_or_path=bert-base-uncased
  - --output_dir=/output/model
  - --num_train_epochs=3
  - --per_device_train_batch_size=16
  - --learning_rate=5e-5
  - --fp16                              # Mixed precision
  - --gradient_accumulation_steps=4
```

## Monitoring và Logging

### TensorBoard

Deploy TensorBoard để visualize training:

```bash
kubectl create deployment tensorboard \
  --image=tensorflow/tensorflow:latest \
  -n ml-training

kubectl set env deployment/tensorboard \
  LOGDIR=/output/logs -n ml-training

# Expose service
kubectl expose deployment tensorboard \
  --type=LoadBalancer \
  --port=6006 \
  -n ml-training
```

### Weights & Biases

Đã configure trong training jobs. Cần:
1. Tạo account tại wandb.ai
2. Lấy API key
3. Update secret trong `04-secrets.yaml`

## Troubleshooting

### Job không start

```bash
# Check pod status
kubectl get pods -n ml-training

# Describe pod
kubectl describe pod <pod-name> -n ml-training

# Check events
kubectl get events -n ml-training --sort-by='.lastTimestamp'
```

### GPU không được detect

```bash
# Verify GPU operator
kubectl get pods -n gpu-operator-resources

# Check node labels
kubectl describe node <node-name> | grep nvidia
```

### Out of Memory

- Giảm `per_device_train_batch_size`
- Tăng `gradient_accumulation_steps`
- Enable `fp16` hoặc `bf16`
- Tăng resource limits

### PVC mounting issues

```bash
# Check PVC status
kubectl get pvc -n ml-training

# Verify storage class
kubectl get storageclass

# Check PV
kubectl get pv
```

## Best Practices

1. **Use ConfigMaps** cho training scripts thay vì bake vào image
2. **Enable checkpointing** để resume training
3. **Use PVCs** cho persistent storage
4. **Monitor resources** với Prometheus/Grafana
5. **Use spot/preemptible instances** cho worker nodes
6. **Implement health checks** trong training scripts
7. **Version your configs** với Git
8. **Use secrets** cho sensitive data (API keys, tokens)

## Cost Optimization

1. **Auto-scaling:** Use cluster autoscaler
2. **Spot Instances:** Use for worker nodes
3. **Resource limits:** Set appropriate limits
4. **PVC cleanup:** Delete unused volumes
5. **Job cleanup:** Set `ttlSecondsAfterFinished`

```yaml
spec:
  ttlSecondsAfterFinished: 86400  # Delete job after 24h
```

## Advanced Features

### Mixed Precision Training

Thêm vào args:

```yaml
- --fp16
- --fp16_opt_level=O2
```

### DeepSpeed Integration

```yaml
- --deepspeed
- --deepspeed_config=/workspace/ds_config.json
```

### Model Parallelism

Cho models lớn không fit vào single GPU:

```yaml
- --model_parallel
- --pipeline_parallel_size=2
```

## References

- [Kubeflow Training Operator](https://github.com/kubeflow/training-operator)
- [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/getting-started.html)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PyTorch Distributed](https://pytorch.org/tutorials/beginner/dist_overview.html)
