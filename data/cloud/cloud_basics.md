# Cloud Computing Basics

Cloud computing means using computing resources over the internet instead of
owning and running your own servers. The cloud provider owns the hardware.
You rent what you need and pay for what you use.

## Why teams use the cloud

- **No hardware purchase** - you can start in minutes instead of weeks.
- **Elastic capacity** - add servers during a busy period and remove them later.
- **Pay as you go** - you pay for used hours, storage and network traffic.
- **Global reach** - deploy the same application in several countries.
- **Managed services** - the provider handles backups, patching and scaling.

## Service models

### IaaS (Infrastructure as a Service)

The provider gives you virtual machines, storage and networks. You install the
operating system packages, the runtime and the application. Amazon EC2 is a
common example. IaaS gives the most control and the most responsibility.

### PaaS (Platform as a Service)

The provider runs the operating system and the runtime. You upload code and
the platform starts it. You do not manage servers. Examples are AWS
Elastic Beanstalk and Azure App Service.

### SaaS (Software as a Service)

The provider runs the complete application. You only use it through a browser
or an API. Examples are Gmail, Slack and Microsoft 365.

## Deployment models

- **Public cloud** - resources are shared between many customers, but isolated.
- **Private cloud** - resources are used by one organisation only.
- **Hybrid cloud** - private and public clouds work together.
- **Multi-cloud** - one company uses two or more cloud providers.

## Regions and availability zones

A **region** is a geographic area, for example `eu-west-1` in Ireland. Each
region contains several **availability zones** (AZs). An AZ is one or more
data centres with independent power and network.

To survive a data centre failure, place copies of your application in at least
two AZs. This is called a multi-AZ design. It costs more, but the service keeps
running when one AZ fails.

## The shared responsibility model

Security is split between the provider and the customer.

- The provider secures the **cloud itself**: physical buildings, hardware,
  network backbone and the hypervisor.
- The customer secures **what runs in the cloud**: accounts, permissions,
  operating system patches, application code and data.

A common mistake is to believe the provider protects your data automatically.
It does not. You must configure access control, encryption and backups.

## Cloud cost basics

Most cloud bills come from four areas:

1. **Compute** - running virtual machines or containers per second or hour.
2. **Storage** - the amount of data stored each month.
3. **Network** - data that leaves the cloud, called egress. Inbound traffic is
   usually free.
4. **Managed services** - databases, queues, monitoring and so on.

Simple ways to reduce cost:

- Stop development servers when nobody uses them.
- Choose the smallest instance type that meets the need.
- Delete old snapshots and unattached disks.
- Use storage classes for data that is rarely read.

## Key terms

| Term | Meaning |
| --- | --- |
| Instance | One virtual server |
| Bucket | A storage container for objects |
| Region | A geographic location of cloud resources |
| Availability zone | An isolated data centre group inside a region |
| Scaling | Adding or removing capacity |
| Egress | Data that leaves the cloud network |

## What to learn next

Start with one provider, usually AWS, and learn compute, storage, identity and
networking in that order. Then learn monitoring, because you cannot operate
what you cannot see.
