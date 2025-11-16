# Cloud Provider Configurations

## Tổng Quan

Thư mục này chứa configurations và scripts cho training trên các cloud providers khác nhau.

## Structure

```
cloud/
├── aws/                    # AWS SageMaker configs
│   ├── sagemaker-training.py
│   ├── sagemaker-distributed.py
│   └── terraform/          # Infrastructure as Code
├── gcp/                    # Google Cloud Vertex AI configs
│   └── vertex-ai-training.py
├── azure/                  # Azure ML configs
│   └── azure-ml-training.py
└── README.md
```

## Cloud Provider Comparison

| Feature | AWS SageMaker | GCP Vertex AI | Azure ML |
|---------|--------------|---------------|----------|
| **GPU Support** | Excellent | Excellent + TPU | Excellent |
| **Managed Training** | Yes | Yes | Yes |
| **Distributed Training** | Native | Native | Native |
| **Auto-scaling** | Yes | Yes | Yes |
| **Spot Instances** | Yes | Preemptible VMs | Low Priority VMs |
| **MLOps Tools** | Pipelines, Experiments | Pipelines, Metadata | Pipelines, MLflow |
| **HuggingFace Integration** | Native | Manual | Manual |
| **Pricing** | $$$ | $$$ | $$$ |

---

## AWS SageMaker

### Setup

```bash
# Install AWS CLI
pip install awscli boto3 sagemaker

# Configure credentials
aws configure

# Install SageMaker SDK
pip install sagemaker
```

### Usage

```python
# Single GPU training
python cloud/aws/sagemaker-training.py

# Distributed training
python cloud/aws/sagemaker-distributed.py
```

### Infrastructure Setup

```bash
cd cloud/aws/terraform

# Initialize Terraform
terraform init

# Review plan
terraform plan

# Apply
terraform apply

# Get outputs
terraform output sagemaker_role_arn
terraform output s3_bucket_name
```

### Features

- **Spot Training:** Save up to 70% với spot instances
- **Distributed Training:** Built-in support cho data parallelism
- **Checkpointing:** Auto-resume từ checkpoints
- **TensorBoard:** Integrated logging
- **Model Registry:** Version control cho models

### Instance Types

```python
# Single GPU
instance_type = 'ml.p3.2xlarge'   # 1x V100 16GB
instance_type = 'ml.p3.8xlarge'   # 4x V100 16GB
instance_type = 'ml.p3.16xlarge'  # 8x V100 16GB

# Multi-GPU
instance_type = 'ml.p4d.24xlarge' # 8x A100 40GB

# Cost-effective
instance_type = 'ml.g4dn.xlarge'  # 1x T4 16GB
```

### Cost Optimization

1. **Use Spot Instances:**
   ```python
   use_spot_instances=True,
   max_wait=90000,  # 25 hours
   ```

2. **Auto-stop idle instances:**
   ```python
   StoppingCondition={'MaxRuntimeInSeconds': 86400}
   ```

3. **Use smaller instances for debugging:**
   ```python
   instance_type='ml.m5.xlarge'  # CPU only
   ```

---

## Google Cloud Vertex AI

### Setup

```bash
# Install gcloud CLI
curl https://sdk.cloud.google.com | bash

# Initialize
gcloud init

# Install Vertex AI SDK
pip install google-cloud-aiplatform
```

### Authentication

```bash
# Set project
gcloud config set project YOUR_PROJECT_ID

# Authenticate
gcloud auth application-default login

# Enable APIs
gcloud services enable aiplatform.googleapis.com
gcloud services enable compute.googleapis.com
```

### Usage

```python
python cloud/gcp/vertex-ai-training.py
```

### Features

- **TPU Support:** Tốt nhất cho Transformers
- **Custom Containers:** Full flexibility
- **Hyperparameter Tuning:** Built-in
- **Vertex AI Pipelines:** Kubeflow-based
- **Model Monitoring:** Drift detection

### Machine Types

```python
# GPU instances
machine_type = 'n1-standard-8'
accelerator_type = 'NVIDIA_TESLA_V100'
accelerator_count = 1

# High-memory
machine_type = 'n1-highmem-16'
accelerator_type = 'NVIDIA_TESLA_V100'
accelerator_count = 4

# TPU
machine_type = 'cloud-tpu'
accelerator_type = 'TPU_V3'
accelerator_count = 8
```

### TPU Training

TPUs rất hiệu quả cho Transformer models:

```python
# TPU v2-8
accelerator_type = 'TPU_V2'
accelerator_count = 8

# TPU v3-8 (recommended)
accelerator_type = 'TPU_V3'
accelerator_count = 8

# TPU v4-8
accelerator_type = 'TPU_V4'
accelerator_count = 8
```

**Training code cần modifications cho TPU:**
```python
# Trong train.py
import torch_xla.core.xla_model as xm

device = xm.xla_device()
model.to(device)
```

### Cost Optimization

1. **Preemptible VMs:**
   ```python
   scheduling={'preemptible': True}
   ```

2. **Committed use discounts:** Lên đến 57% discount
3. **Sustained use discounts:** Auto-applied

---

## Azure Machine Learning

### Setup

```bash
# Install Azure CLI
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash

# Login
az login

# Install Azure ML SDK
pip install azure-ai-ml azure-identity
```

### Create Workspace

```bash
# Create resource group
az group create --name ml-training-rg --location eastus

# Create workspace
az ml workspace create \
  --name my-ml-workspace \
  --resource-group ml-training-rg \
  --location eastus
```

### Usage

```python
python cloud/azure/azure-ml-training.py
```

### Features

- **Managed Compute:** Auto-scaling clusters
- **Designer:** Visual ML pipeline builder
- **AutoML:** Automated machine learning
- **Responsible AI:** Fairness, explainability tools
- **MLflow Integration:** Native support

### VM Sizes

```python
# Single GPU
size = 'Standard_NC6'      # 1x K80
size = 'Standard_NC12'     # 2x K80
size = 'Standard_NC24'     # 4x K80

# V100
size = 'Standard_NC6s_v3'  # 1x V100
size = 'Standard_NC24s_v3' # 4x V100

# A100
size = 'Standard_ND96asr_v4'  # 8x A100
```

### Cost Optimization

1. **Low-priority VMs:**
   ```python
   tier='low_priority'
   ```

2. **Auto-shutdown idle nodes:**
   ```python
   idle_time_before_scale_down=300
   ```

3. **Use Azure Reservations:** Up to 72% savings

---

## Cost Comparison (Approximate)

### GPU Training (per hour)

| Instance Type | AWS | GCP | Azure |
|---------------|-----|-----|-------|
| 1x V100 16GB | $3.06 | $2.48 | $3.06 |
| 4x V100 16GB | $12.24 | $9.92 | $12.24 |
| 8x V100 16GB | $24.48 | $19.84 | $24.48 |
| 1x A100 40GB | $4.10 | $3.67 | $3.67 |
| 8x A100 40GB | $32.77 | $29.39 | $29.39 |

**Spot/Preemptible Pricing:** 60-90% discount

### Storage (per GB/month)

| Storage Type | AWS S3 | GCS | Azure Blob |
|--------------|--------|-----|------------|
| Standard | $0.023 | $0.020 | $0.018 |
| Infrequent Access | $0.0125 | $0.010 | $0.010 |

---

## Best Practices

### 1. Use Managed Services

Managed services handle infrastructure, giúp bạn focus vào model:
- AWS SageMaker
- GCP Vertex AI
- Azure ML

### 2. Cost Optimization

- **Always use spot/preemptible instances** cho training
- **Set timeouts** để tránh runaway costs
- **Use checkpointing** để resume từ failures
- **Monitor costs** với budgets và alerts

### 3. Data Management

- **Keep data in same region** như training để reduce transfer costs
- **Use caching** cho models và datasets
- **Compress data** khi possible

### 4. Experiment Tracking

- **Use MLflow, W&B, hoặc TensorBoard** cho tất cả experiments
- **Version datasets và code** with DVC/Git
- **Tag everything** cho easy filtering

### 5. Security

- **Never hardcode credentials** - use secrets management
- **Use IAM roles** thay vì access keys
- **Enable encryption** at rest và in transit
- **Audit access** regularly

### 6. Monitoring

- **Set up alerts** cho job failures
- **Monitor GPU utilization** - target 80%+
- **Track costs** real-time
- **Log metrics** extensively

---

## Choosing a Cloud Provider

### Choose AWS if:
- Bạn đã dùng AWS ecosystem
- Cần native Hugging Face integration
- Want mature MLOps tools

### Choose GCP if:
- Training Transformer models (TPU advantage)
- Using TensorFlow/JAX
- Want best price/performance

### Choose Azure if:
- Trong Microsoft ecosystem
- Need hybrid cloud
- Want AutoML capabilities

### Multi-Cloud Strategy:
- Development: Local/cheapest cloud
- Training: Best GPU pricing (often GCP)
- Production: Your main cloud provider

---

## Troubleshooting

### AWS SageMaker

```bash
# View logs
aws logs tail /aws/sagemaker/TrainingJobs --follow

# Describe training job
aws sagemaker describe-training-job --training-job-name <job-name>
```

### GCP Vertex AI

```bash
# List jobs
gcloud ai custom-jobs list

# Stream logs
gcloud ai custom-jobs stream-logs <job-id>
```

### Azure ML

```bash
# List jobs
az ml job list

# Show job details
az ml job show --name <job-name>

# Stream logs
az ml job stream --name <job-name>
```

---

## Migration Between Clouds

Code để easy migration:
1. Use standard Hugging Face Trainer API
2. Containerize everything
3. Store data trong cloud-agnostic format
4. Use common tools (MLflow, W&B)

---

## References

- [AWS SageMaker Docs](https://docs.aws.amazon.com/sagemaker/)
- [GCP Vertex AI Docs](https://cloud.google.com/vertex-ai/docs)
- [Azure ML Docs](https://docs.microsoft.com/azure/machine-learning/)
- [Hugging Face Documentation](https://huggingface.co/docs)
