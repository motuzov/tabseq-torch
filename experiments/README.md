# monitoring tools
```bash
docker stats --format "table {{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}"
watch -n 1 -d "nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv"
tensorboard --host 0.0.0.0 --port 6006 --logdir=
```