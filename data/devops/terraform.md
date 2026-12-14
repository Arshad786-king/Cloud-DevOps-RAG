# Terraform Basics

Terraform is an infrastructure-as-code tool. You describe the infrastructure
you want in files. Terraform calculates what must change and applies it.

## Why infrastructure as code

- The infrastructure is reviewable in a pull request.
- The same configuration creates dev, staging and production.
- Drift is visible: Terraform shows the difference between code and reality.
- Resources can be recreated because the code is the source of truth.

## Core workflow

```bash
terraform init        # download providers and set up the backend
terraform validate    # check the syntax
terraform fmt         # format the files
terraform plan        # show what would change
terraform apply       # make the changes (asks for confirmation)
terraform destroy     # remove the resources (asks for confirmation)
```

Always read the plan before you apply. `destroy` deletes real infrastructure.

## Providers and resources

```hcl
terraform {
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
```

`terraform init` downloads the AWS provider plugin. Pin a major version so a
new provider release cannot break your configuration.

## Variables and outputs

```hcl
variable "aws_region" {
  description = "AWS region for all resources"
  type        = string
  default     = "eu-west-1"
}

variable "bucket_prefix" {
  description = "Prefix for the S3 bucket name"
  type        = string
}

output "bucket_name" {
  description = "Name of the created bucket"
  value       = aws_s3_bucket.demo.bucket
}
```

Values can come from `terraform.tfvars`, environment variables
(`TF_VAR_aws_region`) or the command line with `-var`.

## State

Terraform stores the mapping between code and real resources in a state file.

- Local state is fine for learning.
- For teams, use a remote backend such as S3 with DynamoDB locking.
- Never commit state files. They can contain secrets.
- Never edit the state file by hand.

```hcl
backend "s3" {
  bucket         = "my-terraform-state"
  key            = "dev/terraform.tfstate"
  region         = "eu-west-1"
  dynamodb_table = "terraform-locks"
  encrypt        = true
}
```

## Example: an S3 bucket

```hcl
resource "aws_s3_bucket" "demo" {
  bucket = "${var.bucket_prefix}-demo-bucket"
}

resource "aws_s3_bucket_versioning" "demo" {
  bucket = aws_s3_bucket.demo.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "demo" {
  bucket                  = aws_s3_bucket.demo.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
```

Bucket names are globally unique. Use a prefix with your name or account id.

## Modules

A module is a reusable group of resources.

```hcl
module "network" {
  source      = "./modules/network"
  vpc_cidr    = "10.0.0.0/16"
  environment = "dev"
}
```

Modules keep large configurations readable. Use them when the same pattern is
needed more than once.

## Good practices

- Use one state file per environment.
- Commit `.terraform.lock.hcl` to lock provider versions.
- Add `.terraform/` and `*.tfstate*` to `.gitignore`.
- Use `terraform plan -out=tfplan` and `apply tfplan` in automation.
- Run `terraform fmt -check` in CI.
- Use `prevent_destroy` for critical resources.
