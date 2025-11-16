# Terraform configuration cho AWS SageMaker Training Infrastructure

terraform {
  required_version = ">= 1.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# S3 bucket cho training data và outputs
resource "aws_s3_bucket" "ml_bucket" {
  bucket = "${var.project_name}-ml-training"

  tags = {
    Name        = "ML Training Bucket"
    Environment = var.environment
  }
}

resource "aws_s3_bucket_versioning" "ml_bucket_versioning" {
  bucket = aws_s3_bucket.ml_bucket.id

  versioning_configuration {
    status = "Enabled"
  }
}

# IAM role cho SageMaker
resource "aws_iam_role" "sagemaker_role" {
  name = "${var.project_name}-sagemaker-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Action = "sts:AssumeRole"
        Effect = "Allow"
        Principal = {
          Service = "sagemaker.amazonaws.com"
        }
      }
    ]
  })
}

# Attach SageMaker full access policy
resource "aws_iam_role_policy_attachment" "sagemaker_full_access" {
  role       = aws_iam_role.sagemaker_role.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
}

# Custom policy cho S3 access
resource "aws_iam_role_policy" "sagemaker_s3_policy" {
  name = "sagemaker-s3-policy"
  role = aws_iam_role.sagemaker_role.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect = "Allow"
        Action = [
          "s3:GetObject",
          "s3:PutObject",
          "s3:DeleteObject",
          "s3:ListBucket"
        ]
        Resource = [
          "${aws_s3_bucket.ml_bucket.arn}",
          "${aws_s3_bucket.ml_bucket.arn}/*"
        ]
      }
    ]
  })
}

# ECR repository cho custom training images
resource "aws_ecr_repository" "training_repo" {
  name                 = "${var.project_name}-training"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

# VPC cho SageMaker (optional, cho private training)
resource "aws_vpc" "ml_vpc" {
  count = var.use_vpc ? 1 : 0

  cidr_block           = "10.0.0.0/16"
  enable_dns_hostnames = true
  enable_dns_support   = true

  tags = {
    Name = "${var.project_name}-ml-vpc"
  }
}

resource "aws_subnet" "ml_subnet" {
  count = var.use_vpc ? 2 : 0

  vpc_id            = aws_vpc.ml_vpc[0].id
  cidr_block        = "10.0.${count.index}.0/24"
  availability_zone = data.aws_availability_zones.available.names[count.index]

  tags = {
    Name = "${var.project_name}-ml-subnet-${count.index}"
  }
}

data "aws_availability_zones" "available" {
  state = "available"
}

# Security group cho SageMaker
resource "aws_security_group" "sagemaker_sg" {
  count = var.use_vpc ? 1 : 0

  name        = "${var.project_name}-sagemaker-sg"
  description = "Security group for SageMaker training"
  vpc_id      = aws_vpc.ml_vpc[0].id

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "${var.project_name}-sagemaker-sg"
  }
}

# Secrets Manager cho API keys
resource "aws_secretsmanager_secret" "hf_token" {
  name = "${var.project_name}/hf-token"

  tags = {
    Name = "Hugging Face Token"
  }
}

resource "aws_secretsmanager_secret" "wandb_key" {
  name = "${var.project_name}/wandb-key"

  tags = {
    Name = "Weights & Biases API Key"
  }
}

# CloudWatch Log Group
resource "aws_cloudwatch_log_group" "sagemaker_logs" {
  name              = "/aws/sagemaker/${var.project_name}"
  retention_in_days = 7
}

# Outputs
output "sagemaker_role_arn" {
  value       = aws_iam_role.sagemaker_role.arn
  description = "SageMaker execution role ARN"
}

output "s3_bucket_name" {
  value       = aws_s3_bucket.ml_bucket.id
  description = "S3 bucket name cho training data"
}

output "ecr_repository_url" {
  value       = aws_ecr_repository.training_repo.repository_url
  description = "ECR repository URL"
}
