# template-edge-inference

A production-ready template for deploying AI models at the network edge. Provides
model packaging (GGUF/ONNX), REST API serving, health monitoring, and an
auto-update mechanism designed for constrained edge devices.

## Architecture

```
+-------------------------------------------------------------+
|                    Edge Inference Node                       |
|                                                             |
|  +------------------+    +------------------------------+   |
|  |   CLI (Click)    |    |       REST API Layer         |   |
|  |  serve, predict, |    |  /predict  /batch  /health   |   |
|  |  models, update, |    |  /metrics  /model-info       |   |
|  |  health, rollback|    +--------+---------------------+   |
|  +--------+---------+             |                         |
|           |                       v                         |
|  +--------+-------------------------------------------+     |
|  |              Inference Engine                      |     |
|  |  +-------------+  +-----------+  +-------------+   |     |
|  |  | Preprocessor|->|  Engine   |->|Postprocessor|   |     |
|  |  | (tokenize,  |  | (GGUF,   |  | (labels,    |   |     |
|  |  |  normalize) |  |  ONNX,   |  |  top-k,     |   |     |
|  |  +-------------+  |  custom)  |  |  threshold) |   |     |
|  |                    +-----------+  +-------------+   |     |
|  |  +-------------+                                    |     |
|  |  |    Cache     | LRU + TTL expiration              |     |
|  |  +-------------+                                    |     |
|  +----------------------------------------------------+     |
|                                                             |
|  +------------------+    +------------------------------+   |
|  | Model Management |    |        Monitoring            |   |
|  |  registry.py     |    |  health.py  - system checks  |   |
|  |  loader.py       |    |  metrics.py - Prometheus fmt  |   |
|  |  packager.py     |    |  reporter.py - telemetry      |   |
|  |  validator.py    |    +------------------------------+   |
|  +------------------+                                       |
|                                                             |
|  +------------------------------------------------------+   |
|  |              Update System                            |   |
|  |  checker.py   - poll for new versions                 |   |
|  |  downloader.py - atomic download + verify             |   |
|  |  rollback.py  - keep N versions, auto-rollback        |   |
|  +------------------------------------------------------+   |
+-------------------------------------------------------------+
          |                           ^
          v                           |
  +---------------+          +-----------------+
  | Central Model |          | Telemetry       |
  | Registry      |          | Collector       |
  +---------------+          +-----------------+
```

## Quick Start

```bash
pip install template-edge-inference

# List available models
edge-inference models list

# Run a prediction
edge-inference predict --model my-model --input "sample input"

# Start the inference server
edge-inference serve --host 0.0.0.0 --port 8080

# Check system health
edge-inference health

# Check for model updates
edge-inference update check

# Rollback to previous model version
edge-inference rollback --model my-model
```

## Installation

### From source

```bash
git clone https://github.com/cwccie/template-edge-inference.git
cd template-edge-inference
pip install -e ".[dev]"
```

### Docker

```bash
docker compose up -d
```

## Configuration

Configuration is managed via YAML files. Create a `config.yaml` in your
working directory or pass `--config` to the CLI:

```yaml
server:
  host: "0.0.0.0"
  port: 8080

models:
  registry_path: "./models"
  max_loaded: 3

inference:
  timeout: 30
  batch_size: 32
  cache_size: 1000
  cache_ttl: 3600

monitoring:
  health_interval: 60
  metrics_enabled: true

updates:
  check_interval: 3600
  auto_apply: false
  keep_versions: 3
  registry_url: "https://models.example.com/api/v1"
```

## Project Structure

```
src/template_edge_inference/
    models/         Model management (registry, loader, packager, validator)
    inference/      Inference engine, pre/post processing, cache
    api/            REST API routes, middleware, schemas
    monitoring/     Health checks, metrics, telemetry
    updates/        Update checker, downloader, rollback
    cli.py          Click CLI entry point
```

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest -v

# Lint
ruff check src/ tests/
```

## License

MIT License. Copyright (c) 2026 Corey Wade.
