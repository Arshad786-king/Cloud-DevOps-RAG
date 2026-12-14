# Docker Basics

Docker packages an application and its dependencies into an image. A container
is a running instance of that image. Containers share the host kernel, so they
start quickly and use less memory than a virtual machine.

## Images and containers

- **Image** - a read-only template built from a Dockerfile.
- **Container** - a running or stopped instance of an image.
- **Registry** - a place that stores images, for example Docker Hub.
- **Volume** - persistent storage outside the container filesystem.
- **Network** - a private network that connects containers.

A container is disposable. Store important data in a volume, never inside the
container.

## Common commands

```bash
docker version                     # client and server versions
docker info                        # engine details
docker images                      # local images
docker ps                          # running containers
docker ps -a                       # all containers, also stopped ones

docker pull nginx:1.27             # download an image
docker run -d -p 8080:80 nginx:1.27  # start nginx in the background
docker logs -f <container_id>      # follow container logs
docker stop <container_id>         # stop a container
docker rm <container_id>           # remove a stopped container
docker rmi nginx:1.27              # remove an image
```

`docker run` downloads the image if it is missing. The `-p 8080:80` flag maps
port 8080 on the host to port 80 in the container.

## A Dockerfile

```dockerfile
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8000
CMD ["python", "app.py"]
```

Build and run it:

```bash
docker build -t my-app:1.0 .
docker run --rm -p 8000:8000 my-app:1.0
```

`--rm` removes the container when it stops. This keeps your machine clean.

## Layers and caching

Each Dockerfile instruction creates a layer. Docker caches layers and reuses
them when nothing above the layer changed.

Copy `requirements.txt` and install dependencies **before** copying the source
code. Then a code change does not reinstall all packages.

## Getting a shell inside a container

```bash
docker exec -it <container_id> sh
docker exec -it <container_id> bash   # if bash is installed
```

`exec` runs a command in a running container. Use it to inspect a problem, not
to fix production by hand.

## Volumes

```bash
docker volume create app-data
docker run -d --name app -v app-data:/data my-app:1.0
docker volume ls
```

A named volume survives container removal. Bind mounts such as
`-v "$(pwd)/data:/data"` map a host folder instead.

## Docker Compose

Compose starts several containers from one YAML file.

```yaml
services:
  web:
    image: nginx:1.27
    ports:
      - "8080:80"
    depends_on:
      - api
  api:
    build: .
    environment:
      - APP_ENV=development
```

```bash
docker compose up -d        # start all services
docker compose ps           # show service state
docker compose logs -f      # follow all logs
docker compose down         # stop and remove the containers
```

`docker compose down -v` also deletes named volumes. That deletes data.

## Image hygiene

- Use a small base image such as `python:3.12-slim` or `alpine`.
- Pin versions, for example `nginx:1.27`, not `nginx:latest`.
- Run as a non-root user when possible.
- Do not copy `.env` files or SSH keys into the image.
- Add a `.dockerignore` file with `node_modules`, `.git` and `__pycache__`.
- Scan images for known vulnerabilities before deployment.
