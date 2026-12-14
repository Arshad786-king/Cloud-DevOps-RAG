# Core AWS Services

This guide explains the AWS services that beginners meet first: EC2, S3, IAM,
VPC and CloudWatch. All examples are safe to read. Do not run commands that
create billable resources without checking your account limits.

## Amazon EC2

EC2 (Elastic Compute Cloud) provides virtual servers, called instances.

### Key ideas

- **AMI** - Amazon Machine Image, the template used to start an instance.
- **Instance type** - the CPU and memory size, for example `t3.micro`.
- **Key pair** - the SSH key used to log in to a Linux instance.
- **Security group** - a virtual firewall that controls inbound and outbound
  traffic.
- **Elastic IP** - a fixed public IPv4 address.

### Create and connect to an instance

```bash
# List your instances (read-only)
aws ec2 describe-instances --query "Reservations[].Instances[].{Id:InstanceId,State:State.Name}"

# Connect to a Linux instance over SSH
ssh -i my-key.pem ec2-user@203.0.113.10
```

Always restrict SSH access to your own IP address. Never open port 22 to
`0.0.0.0/0` on an internet-facing server.

## Amazon S3

S3 (Simple Storage Service) stores objects in buckets. An object is a file plus
metadata. A bucket name is globally unique.

### Key ideas

- **Bucket** - the top-level container.
- **Object key** - the full path of the object inside the bucket.
- **Storage class** - Standard, Standard-IA, Glacier and others.
- **Versioning** - keeps older copies of an object.
- **Bucket policy** - a JSON document that grants or denies access.

### Common safe commands

```bash
# List buckets
aws s3 ls

# List objects in a bucket
aws s3 ls s3://my-demo-bucket/

# Copy a local file to a bucket
aws s3 cp notes.txt s3://my-demo-bucket/notes.txt

# Download a file from a bucket
aws s3 cp s3://my-demo-bucket/notes.txt ./notes.txt
```

Block public access on every bucket unless the bucket really must be public.
Encryption at rest is on by default for new buckets.

## AWS IAM

IAM (Identity and Access Management) controls who can do what.

### Key ideas

- **User** - a long-lived identity for a person or an application.
- **Group** - a collection of users that share permissions.
- **Role** - temporary permissions assumed by a service or a user.
- **Policy** - a JSON document that allows or denies actions.
- **Least privilege** - give only the permissions that are needed.

### Example policy

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:ListBucket"],
      "Resource": [
        "arn:aws:s3:::my-demo-bucket",
        "arn:aws:s3:::my-demo-bucket/*"
      ]
    }
  ]
}
```

Prefer roles over access keys. If you must use keys, rotate them and never
commit them to Git.

## Amazon VPC

VPC (Virtual Private Cloud) is your private network inside AWS.

### Key ideas

- **CIDR block** - the IP range of the VPC, for example `10.0.0.0/16`.
- **Subnet** - a smaller range inside one availability zone.
- **Public subnet** - has a route to an internet gateway.
- **Private subnet** - has no direct route to the internet.
- **Internet gateway** - connects the VPC to the internet.
- **NAT gateway** - lets private subnets reach the internet for updates.
- **Route table** - rules that decide where traffic goes.
- **Security group** - stateful firewall for resources such as EC2.

A typical beginner design uses two public subnets and two private subnets, one
of each in two availability zones.

## Amazon CloudWatch

CloudWatch collects metrics, logs and alarms.

### Key ideas

- **Metric** - a time series such as CPU utilization.
- **Log group** - a container for log streams.
- **Alarm** - a rule that changes state when a metric crosses a threshold.
- **Dashboard** - a page with graphs for a team.

```bash
# Show a metric for one instance (read-only)
aws cloudwatch get-metric-statistics \
  --namespace AWS/EC2 \
  --metric-name CPUUtilization \
  --dimensions Name=InstanceId,Value=i-0123456789abcdef0 \
  --start-time 2026-01-01T00:00:00Z \
  --end-time 2026-01-01T01:00:00Z \
  --period 300 \
  --statistics Average
```

Good alarms to start with: high CPU, low free disk, failed health checks and a
sudden drop in requests.
