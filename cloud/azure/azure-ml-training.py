"""
Azure Machine Learning Training Script
Sử dụng Azure ML để train Hugging Face models
"""

from azure.ai.ml import MLClient, command, Input, Output
from azure.ai.ml.entities import (
    Environment,
    AmlCompute,
    ManagedIdentityConfiguration,
    IdentityConfiguration,
)
from azure.identity import DefaultAzureCredential
from azure.ai.ml.constants import AssetTypes

# Initialize Azure ML client
credential = DefaultAzureCredential()
ml_client = MLClient(
    credential=credential,
    subscription_id='your-subscription-id',
    resource_group_name='your-resource-group',
    workspace_name='your-workspace',
)

# Create compute cluster
def create_compute_cluster():
    """Create AML compute cluster với GPUs"""

    compute_name = 'gpu-cluster'

    try:
        compute = ml_client.compute.get(compute_name)
        print(f"Compute cluster '{compute_name}' đã tồn tại")
    except:
        print(f"Creating compute cluster '{compute_name}'...")

        compute = AmlCompute(
            name=compute_name,
            type='amlcompute',
            size='Standard_NC6',  # 1x Tesla K80
            # size='Standard_NC12',  # 2x Tesla K80
            # size='Standard_NC24',  # 4x Tesla K80
            # size='Standard_ND40rs_v2',  # 8x V100
            min_instances=0,
            max_instances=4,
            idle_time_before_scale_down=300,
            tier='dedicated',
        )

        ml_client.compute.begin_create_or_update(compute).result()

    return compute


# Create custom environment
def create_environment():
    """Create custom environment với Hugging Face"""

    env_name = 'huggingface-env'

    environment = Environment(
        name=env_name,
        description='Hugging Face training environment',
        image='mcr.microsoft.com/azureml/curated/pytorch-1.13-gpu:latest',
        conda_file='conda.yml',
    )

    ml_client.environments.create_or_update(environment)

    return environment


# Single GPU training job
def create_training_job():
    """Create single GPU training job"""

    job = command(
        code='./scripts',
        command='python train.py \
            --model_name_or_path ${{inputs.model_name}} \
            --dataset_name ${{inputs.dataset_name}} \
            --output_dir ${{outputs.model_output}} \
            --num_train_epochs ${{inputs.epochs}} \
            --per_device_train_batch_size ${{inputs.batch_size}}',

        inputs={
            'model_name': Input(type=AssetTypes.URI_FILE, default='bert-base-uncased'),
            'dataset_name': Input(type=AssetTypes.URI_FILE, default='imdb'),
            'epochs': 3,
            'batch_size': 16,
        },

        outputs={
            'model_output': Output(
                type=AssetTypes.URI_FOLDER,
                mode='rw_mount',
            ),
        },

        environment='huggingface-env@latest',
        compute='gpu-cluster',

        # Experiment name
        experiment_name='huggingface-training',
        display_name='bert-imdb-training',

        # Tags
        tags={
            'model': 'bert-base-uncased',
            'dataset': 'imdb',
        },
    )

    # Submit job
    returned_job = ml_client.jobs.create_or_update(job)

    return returned_job


# Distributed training job
def create_distributed_training_job():
    """Create distributed training job"""

    from azure.ai.ml.entities import PyTorchDistribution

    job = command(
        code='./scripts',
        command='python train_distributed.py \
            --model_name_or_path ${{inputs.model_name}} \
            --output_dir ${{outputs.model_output}}',

        inputs={
            'model_name': 'gpt2-large',
        },

        outputs={
            'model_output': Output(type=AssetTypes.URI_FOLDER),
        },

        environment='huggingface-env@latest',
        compute='gpu-cluster',

        # Distributed training config
        distribution=PyTorchDistribution(
            process_count_per_instance=2,  # GPUs per node
        ),
        instance_count=2,  # Number of nodes

        experiment_name='distributed-training',
        display_name='gpt2-distributed',
    )

    returned_job = ml_client.jobs.create_or_update(job)

    return returned_job


# Hyperparameter sweep
def create_sweep_job():
    """Create hyperparameter sweep job"""

    from azure.ai.ml.sweep import Choice, Uniform, RandomSamplingAlgorithm

    command_job = command(
        code='./scripts',
        command='python train.py \
            --learning_rate ${{inputs.learning_rate}} \
            --batch_size ${{inputs.batch_size}} \
            --num_epochs ${{inputs.num_epochs}}',

        environment='huggingface-env@latest',
        compute='gpu-cluster',
    )

    sweep_job = command_job.sweep(
        primary_metric='eval_accuracy',
        goal='Maximize',

        sampling_algorithm=RandomSamplingAlgorithm(),

        search_space={
            'learning_rate': Uniform(min_value=1e-5, max_value=5e-5),
            'batch_size': Choice(values=[8, 16, 32]),
            'num_epochs': Choice(values=[2, 3, 4, 5]),
        },

        max_total_trials=20,
        max_concurrent_trials=4,
        timeout=7200,
    )

    returned_sweep_job = ml_client.jobs.create_or_update(sweep_job)

    return returned_sweep_job


# Pipeline
def create_training_pipeline():
    """Create training pipeline"""

    from azure.ai.ml import dsl
    from azure.ai.ml.entities import PipelineJob

    @dsl.pipeline(
        name='hf_training_pipeline',
        description='Hugging Face training pipeline',
        default_compute='gpu-cluster',
    )
    def training_pipeline(
        model_name: str = 'bert-base-uncased',
        dataset_name: str = 'imdb',
    ):
        # Data preparation step
        prep_step = command(
            code='./scripts',
            command='python prepare_data.py --dataset ${{inputs.dataset}}',
            inputs={'dataset': dataset_name},
            outputs={'prepared_data': Output(type=AssetTypes.URI_FOLDER)},
            environment='huggingface-env@latest',
        )

        # Training step
        train_step = command(
            code='./scripts',
            command='python train.py \
                --data_path ${{inputs.data}} \
                --model_name ${{inputs.model}}',
            inputs={
                'data': prep_step.outputs.prepared_data,
                'model': model_name,
            },
            outputs={'model_output': Output(type=AssetTypes.URI_FOLDER)},
            environment='huggingface-env@latest',
            compute='gpu-cluster',
        )

        # Evaluation step
        eval_step = command(
            code='./scripts',
            command='python evaluate.py --model ${{inputs.model}}',
            inputs={'model': train_step.outputs.model_output},
            outputs={'metrics': Output(type=AssetTypes.URI_FILE)},
            environment='huggingface-env@latest',
        )

        return {
            'model': train_step.outputs.model_output,
            'metrics': eval_step.outputs.metrics,
        }

    # Create pipeline job
    pipeline_job = training_pipeline()

    # Submit
    returned_pipeline = ml_client.jobs.create_or_update(pipeline_job)

    return returned_pipeline


# Register model
def register_model(job_name: str):
    """Register trained model"""

    from azure.ai.ml.entities import Model

    model = Model(
        path=f'azureml://jobs/{job_name}/outputs/model_output',
        name='hf-bert-model',
        description='BERT model trained on IMDB',
        type=AssetTypes.CUSTOM_MODEL,
        tags={
            'framework': 'transformers',
            'task': 'text-classification',
        },
    )

    ml_client.models.create_or_update(model)

    return model


# Deploy model
def deploy_model(model_name: str):
    """Deploy model to endpoint"""

    from azure.ai.ml.entities import (
        ManagedOnlineEndpoint,
        ManagedOnlineDeployment,
        CodeConfiguration,
    )

    # Create endpoint
    endpoint = ManagedOnlineEndpoint(
        name='hf-endpoint',
        description='Hugging Face model endpoint',
        auth_mode='key',
    )

    ml_client.online_endpoints.begin_create_or_update(endpoint).result()

    # Create deployment
    deployment = ManagedOnlineDeployment(
        name='blue',
        endpoint_name='hf-endpoint',
        model=f'{model_name}@latest',

        code_configuration=CodeConfiguration(
            code='./inference',
            scoring_script='score.py',
        ),

        environment='huggingface-env@latest',
        instance_type='Standard_DS3_v2',
        instance_count=1,
    )

    ml_client.online_deployments.begin_create_or_update(deployment).result()

    # Set traffic
    endpoint.traffic = {'blue': 100}
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()

    return endpoint


if __name__ == '__main__':
    # Setup
    print("Creating compute cluster...")
    create_compute_cluster()

    print("Creating environment...")
    create_environment()

    # Train
    print("Creating training job...")
    job = create_training_job()
    print(f"Job name: {job.name}")
    print(f"Job URL: {job.studio_url}")

    # Monitor job
    ml_client.jobs.stream(job.name)
