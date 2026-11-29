# Deploiement Kubernetes du dashboard

La publication de l'image doit preceder son deploiement. Le manifeste utilise
`ghcr.io/abdououe/mlops/dashboard:latest` et un service `LoadBalancer`.

```powershell
kubectl apply -f k8s/api-deployment.yaml
kubectl apply -f k8s/api-service.yaml
kubectl apply -f k8s/dashboard-deployment.yaml
kubectl apply -f k8s/dashboard-service.yaml
kubectl rollout status deployment/marocfinwatch-api
kubectl rollout status deployment/marocfinwatch-dashboard
kubectl get service marocfinwatch-dashboard
```

Pour un cluster local, remplace `type: LoadBalancer` par `NodePort` ou utilise
`kubectl port-forward service/marocfinwatch-dashboard 8501:80`.
