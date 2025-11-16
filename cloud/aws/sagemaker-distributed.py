"""
AWS SageMaker Distributed Training
Multi-GPU và Multi-Node training
"""

from sagemaker.huggingface import HuggingFace
from sagemaker import get_execution_role
from sagemaker.debugger import TensorBoardOutputConfig

ROLE = get_execution_role()

# TensorBoard configuration
tensorboard_output_config = TensorBoardOutputConfig(
    s3_output_path='s3://your-bucket/tensorboard',
    container_local_output_path='/opt/ml/output/tensorboard'
)

# Distributed training configuration
distribution = {
    'smdistributed': {
        'dataparallel': {
            'enabled': True
        }
    }
}

# Estimator cho distributed training
huggingface_estimator = HuggingFace(
    entry_point='train_distributed.py',
    source_dir='./scripts',

    # Multi-GPU instance
    instance_type='ml.p3.16xlarge',  # 8x V100 GPUs
    instance_count=2,  # 2 nodes = 16 GPUs total

    # Distribution strategy
    distribution=distribution,

    # Hugging Face versions
    transformers_version='4.37.0',
    pytorch_version='2.1.0',
    py_version='py310',

    role=ROLE,

    # Hyperparameters
    hyperparameters={
        'model_name_or_path': 'gpt2-large',
        'dataset_name': 'wikitext',
        'dataset_config_name': 'wikitext-2-raw-v1',
        'num_train_epochs': 3,
        'per_device_train_batch_size': 4,
        'gradient_accumulation_steps': 4,
        'learning_rate': 5e-5,
        'fp16': True,
        'sharded_ddp': 'zero_dp_2',  # ZeRO stage 2
        'output_dir': '/opt/ml/model',
    },

    # TensorBoard
    tensorboard_output_config=tensorboard_output_config,

    # Checkpointing
    checkpoint_s3_uri='s3://your-bucket/checkpoints',
    checkpoint_local_path='/opt/ml/checkpoints',

    # Spot instances
    use_spot_instances=True,
    max_wait=172800,  # 48 hours

    output_path='s3://your-bucket/output',

    tags=[
        {'Key': 'Training', 'Value': 'Distributed'},
    ],
)

if __name__ == '__main__':
    huggingface_estimator.fit(
        inputs='s3://your-bucket/data',
        wait=True,
        logs='All',
    )
