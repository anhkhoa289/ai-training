"""
Google Cloud Vertex AI Training Script
Sử dụng Vertex AI để train Hugging Face models
"""

from google.cloud import aiplatform
from google.cloud.aiplatform import gapic as aip

# Initialize Vertex AI
PROJECT_ID = 'your-project-id'
REGION = 'us-central1'
BUCKET_URI = 'gs://your-bucket'

aiplatform.init(
    project=PROJECT_ID,
    location=REGION,
    staging_bucket=BUCKET_URI,
)

# Custom training job
def create_custom_training_job():
    """Create a custom training job với custom container"""

    job = aiplatform.CustomContainerTrainingJob(
        display_name='huggingface-training',
        container_uri='gcr.io/your-project/hf-training:latest',

        # Command và args
        command=[
            'python',
            'train.py',
        ],
        model_serving_container_image_uri='gcr.io/your-project/hf-inference:latest',
    )

    # Run training
    model = job.run(
        replica_count=1,
        machine_type='n1-standard-8',
        accelerator_type='NVIDIA_TESLA_V100',
        accelerator_count=1,

        # Args passed to training script
        args=[
            '--model_name_or_path=bert-base-uncased',
            '--dataset_name=imdb',
            '--output_dir=/gcs/output',
            '--num_train_epochs=3',
            '--per_device_train_batch_size=16',
        ],

        # Environment variables
        environment_variables={
            'HF_TOKEN': 'your-token',
            'WANDB_API_KEY': 'your-key',
        },

        # Training config
        base_output_dir=f'{BUCKET_URI}/output',

        sync=True,
    )

    return model


# Pre-built container training
def create_prebuilt_training_job():
    """Sử dụng pre-built PyTorch container"""

    job = aiplatform.CustomTrainingJob(
        display_name='hf-prebuilt-training',
        script_path='train.py',
        container_uri='gcr.io/deeplearning-platform-release/pytorch-gpu.1-13',
        requirements=['transformers', 'datasets', 'accelerate'],

        model_serving_container_image_uri='gcr.io/cloud-aiplatform/prediction/pytorch-gpu.1-13:latest',
    )

    model = job.run(
        replica_count=1,
        machine_type='n1-highmem-8',
        accelerator_type='NVIDIA_TESLA_V100',
        accelerator_count=1,

        args=[
            '--model_name_or_path=gpt2',
            '--dataset_name=wikitext',
        ],

        base_output_dir=f'{BUCKET_URI}/models',
        sync=True,
    )

    return model


# Distributed training với TPUs
def create_tpu_training_job():
    """Training với TPU pods"""

    job = aiplatform.CustomContainerTrainingJob(
        display_name='hf-tpu-training',
        container_uri='gcr.io/your-project/hf-tpu-training:latest',
    )

    model = job.run(
        replica_count=1,
        machine_type='cloud-tpu',
        accelerator_type='TPU_V3',
        accelerator_count=8,  # TPU v3-8 pod

        args=[
            '--model_name_or_path=t5-large',
            '--use_tpu=true',
        ],

        base_output_dir=f'{BUCKET_URI}/tpu-models',
        sync=True,
    )

    return model


# Hyperparameter tuning job
def create_hyperparameter_tuning_job():
    """Tạo hyperparameter tuning job"""

    from google.cloud.aiplatform import hyperparameter_tuning as hpt

    # Custom job spec
    custom_job = aiplatform.CustomJob.from_local_script(
        display_name='hf-hp-tuning',
        script_path='train.py',
        container_uri='gcr.io/deeplearning-platform-release/pytorch-gpu.1-13',
        requirements=['transformers', 'datasets'],

        replica_count=1,
        machine_type='n1-standard-8',
        accelerator_type='NVIDIA_TESLA_V100',
        accelerator_count=1,
    )

    # HP tuning job
    hp_job = aiplatform.HyperparameterTuningJob(
        display_name='hf-hp-tuning-job',
        custom_job=custom_job,

        # Metric to optimize
        metric_spec={
            'eval_accuracy': 'maximize',
        },

        # Parameters to tune
        parameter_spec={
            'learning_rate': hpt.DoubleParameterSpec(
                min=1e-5, max=5e-5, scale='log'
            ),
            'per_device_train_batch_size': hpt.DiscreteParameterSpec(
                values=[8, 16, 32], scale='linear'
            ),
            'num_train_epochs': hpt.IntegerParameterSpec(
                min=2, max=5, scale='linear'
            ),
        },

        # Search algorithm
        search_algorithm='random',
        max_trial_count=20,
        parallel_trial_count=4,
    )

    # Run tuning
    hp_job.run(sync=True)

    return hp_job


# Pipeline với Vertex AI Pipelines
def create_training_pipeline():
    """Create end-to-end training pipeline"""

    from kfp.v2 import dsl
    from kfp.v2.dsl import component, Output, Model

    @component(
        base_image='python:3.10',
        packages_to_install=['transformers', 'datasets'],
    )
    def prepare_data(dataset_name: str, output_path: Output[str]):
        """Prepare training data"""
        from datasets import load_dataset

        dataset = load_dataset(dataset_name)
        dataset.save_to_disk(output_path)

    @component(
        base_image='gcr.io/deeplearning-platform-release/pytorch-gpu.1-13',
        packages_to_install=['transformers', 'datasets'],
    )
    def train_model(
        data_path: str,
        model_name: str,
        model: Output[Model],
    ):
        """Train model"""
        # Training code here
        pass

    @dsl.pipeline(
        name='hf-training-pipeline',
        description='Hugging Face training pipeline',
    )
    def training_pipeline(
        dataset_name: str = 'imdb',
        model_name: str = 'bert-base-uncased',
    ):
        prepare_task = prepare_data(dataset_name=dataset_name)
        train_task = train_model(
            data_path=prepare_task.outputs['output_path'],
            model_name=model_name,
        )

    # Compile và run pipeline
    from kfp.v2 import compiler

    compiler.Compiler().compile(
        pipeline_func=training_pipeline,
        package_path='pipeline.json',
    )

    job = aiplatform.PipelineJob(
        display_name='hf-training-pipeline',
        template_path='pipeline.json',
        pipeline_root=f'{BUCKET_URI}/pipeline_root',
    )

    job.run(sync=True)

    return job


if __name__ == '__main__':
    # Example usage
    print("Creating training job...")
    model = create_custom_training_job()
    print(f"Model: {model.resource_name}")

    # Deploy model
    endpoint = model.deploy(
        machine_type='n1-standard-4',
        min_replica_count=1,
        max_replica_count=3,
    )
    print(f"Endpoint: {endpoint.resource_name}")
