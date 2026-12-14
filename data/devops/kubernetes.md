# Kubernetes Basics

Kubernetes runs containers on a cluster of machines. It restarts failed
containers, spreads them across nodes and scales them on demand.

## Cluster parts

- **Control plane** - the API server, scheduler and controller manager.
- **Node** - a worker machine that runs pods.
- **kubelet** - the agent on each node.
- **etcd** - the key-value store with the cluster state.

## Objects

### Pod

A pod is the smallest deployable unit. It holds one or more containers that
share a network address and storage.

```bash
kubectl get pods
kubectl describe pod my-pod        # events and configuration details
kubectl logs my-pod                # container log
kubectl exec -it my-pod -- sh      # shell inside the pod
```

### Deployment

A Deployment manages a set of identical pods and handles rolling updates.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: web
spec:
  replicas: 2
  selector:
    matchLabels:
      app: web
  template:
    metadata:
      labels:
        app: web
    spec:
      containers:
        - name: web
          image: nginx:1.27
          ports:
            - containerPort: 80
```

```bash
kubectl apply -f deployment.yaml
kubectl get deployments
kubectl rollout status deployment/web
kubectl scale deployment/web --replicas=3
kubectl rollout undo deployment/web
```

### Service

A Service gives a stable address to a group of pods.

- **ClusterIP** - internal only, the default.
- **NodePort** - opens a port on every node.
- **LoadBalancer** - asks the cloud for an external load balancer.

```yaml
apiVersion: v1
kind: Service
metadata:
  name: web
spec:
  selector:
    app: web
  ports:
    - port: 80
      targetPort: 80
  type: ClusterIP
```

### ConfigMap and Secret

A ConfigMap stores non-secret configuration. A Secret stores credentials. A
Secret is only base64-encoded by default, so enable encryption at rest and
restrict access with RBAC.

## Namespaces

Namespaces separate resources inside one cluster, for example `dev`, `staging`
and `production`.

```bash
kubectl get namespaces
kubectl get pods -n staging
kubectl config set-context --current --namespace=dev
```

## Useful commands

```bash
kubectl cluster-info
kubectl get nodes
kubectl get all
kubectl apply -f manifests/
kubectl delete -f manifests/
kubectl top pods                   # needs metrics-server
kubectl get events --sort-by=.lastTimestamp
```

Always set the namespace explicitly when you work with more than one
environment. An apply in the wrong namespace is a common mistake.

## Resource requests and limits

```yaml
resources:
  requests:
    cpu: "100m"
    memory: "128Mi"
  limits:
    cpu: "500m"
    memory: "256Mi"
```

Requests tell the scheduler how much to reserve. Limits stop a pod from using
too much. A pod that exceeds its memory limit is killed with OOMKilled.

## Health checks

- **livenessProbe** - if it fails, the container restarts.
- **readinessProbe** - if it fails, the pod receives no traffic.
- **startupProbe** - gives a slow application time to start.

Readiness probes are very important during rolling updates. Without them,
users can reach a pod before the application is ready.

## Debugging checklist

1. `kubectl get pods` - is the pod running or in CrashLoopBackOff?
2. `kubectl describe pod` - read the events at the end.
3. `kubectl logs` - check application errors.
4. Check the service selector against the pod labels.
5. Check resources, image name and tag.
