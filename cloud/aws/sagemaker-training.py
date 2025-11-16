"""
AWS SageMaker Training Script
Sử dụng SageMaker để train Hugging Face models
"""

import boto3
from sagemaker.huggingface import HuggingFace
from sagemaker import get_execution_role

# Configuration
ROLE = get_execution_role()  # SageMaker execution role
REGION = 'us-east-1'

# Hugging Face configuration
huggingface_config = {
    'model_name_or_path': 'bert-base-uncased',
    'dataset_name': 'imdb',
    'num_train_epochs': 3,
    'per_device_train_batch_size': 16,
    'per_device_eval_batch_size': 16,
    'learning_rate': 2e-5,
    'output_dir': '/opt/ml/model',
    'fp16': True,
    'logging_steps': 100,
    'save_steps': 500,
    'evaluation_strategy': 'steps',
    'eval_steps': 500,
}

# SageMaker Hugging Face Estimator
huggingface_estimator = HuggingFace(
    # Entry point script
    entry_point='train.py',
    source_dir='./scripts',

    # Instance configuration
    instance_type='ml.p3.2xlarge',  # Single V100 GPU
    instance_count=1,

    # Hugging Face specific
    transformers_version='4.37.0',
    pytorch_version='2.1.0',
    py_version='py310',

    # IAM role
    role=ROLE,

    # Hyperparameters
    hyperparameters=huggingface_config,

    # Training configuration
    max_run=86400,  # 24 hours max
    use_spot_instances=True,  # Use spot instances để save costs
    max_wait=90000,  # Wait time cho spot instances

    # Checkpointing
    checkpoint_s3_uri='s3://your-bucket/checkpoints',

    # Output
    output_path='s3://your-bucket/output',

    # Metrics
    metric_definitions=[
        {'Name': 'train:loss', 'Regex': 'loss: ([0-9\\.]+)'},
        {'Name': 'eval:loss', 'Regex': 'eval_loss: ([0-9\\.]+)'},
        {'Name': 'eval:accuracy', 'Regex': 'eval_accuracy: ([0-9\\.]+)'},
    ],

    # Environment variables
    environment={
        'HF_TOKEN': 'your-hf-token',  # Use Secrets Manager trong production
        'WANDB_API_KEY': 'your-wandb-key',
    },

    # Debugging
    debugger_hook_config=False,

    # Tags
    tags=[
        {'Key': 'Project', 'Value': 'HuggingFace-Training'},
        {'Key': 'Environment', 'Value': 'Production'},
    ],
)

# Start training
if __name__ == '__main__':
    # Train
    huggingface_estimator.fit(
        inputs={
            'train': 's3://your-bucket/data/train',
            'test': 's3://your-bucket/data/test',
        },
        wait=True,
        logs='All',
    )

    # Deploy model (optional)
    predictor = huggingface_estimator.deploy(
        initial_instance_count=1,
        instance_type='ml.m5.xlarge',
        endpoint_name='hf-model-endpoint',
    )

    # Test prediction
    data = {
        'inputs': 'This movie is amazing!'
    }
    result = predictor.predict(data)
    print(f"Prediction: {result}")
