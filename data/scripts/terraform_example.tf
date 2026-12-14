# terraform_example.tf
# A small, safe Terraform example: one S3 bucket with public access blocked.
#
# Do not run `terraform apply` without checking your AWS account, region and
# the plan output. `terraform plan` does not create any resource.
#
# Usage:
#   terraform init
#   terraform validate
#   terraform plan  -var="bucket_prefix=your-name"
#   terraform apply -var="bucket_prefix=your-name"   # creates a real bucket

terraform {
  required_version = ">= 1.6.0"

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

variable "aws_region" {
  description = "AWS region for the bucket"
  type        = string
  default     = "eu-west-1"
}

variable "bucket_prefix" {
  description = "Prefix used in the globally unique bucket name"
  type        = string
}

variable "environment" {
  description = "Environment tag, for example dev or staging"
  type        = string
  default     = "dev"
}

resource "aws_s3_bucket" "demo" {
  bucket = "${var.bucket_prefix}-rag-demo-${var.environment}"

  tags = {
    Environment = var.environment
    ManagedBy   = "terraform"
    Purpose     = "learning"
  }
}

resource "aws_s3_bucket_public_access_block" "demo" {
  bucket = aws_s3_bucket.demo.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "demo" {
  bucket = aws_s3_bucket.demo.id

  versioning_configuration {
    status = "Enabled"
  }
}

output "bucket_name" {
  description = "Name of the created bucket"
  value       = aws_s3_bucket.demo.bucket
}

output "bucket_arn" {
  description = "ARN of the created bucket"
  value       = aws_s3_bucket.demo.arn
}
