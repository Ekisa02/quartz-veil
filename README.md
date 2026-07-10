# quartz-veil

A Rust/Actix privacy-preserving AI service featuring differential privacy and toy federated aggregation over Tokio.

Overview
- Differential Privacy (DP): Per-example gradient clipping with Gaussian noise added server-side.
- Federated Aggregation (toy): A simple in-memory aggregator that averages client-submitted updates before applying them to the global model.
- Async Stack: Actix-Web for HTTP APIs, Tokio runtime for concurrency.
- Model: Minimal logistic regression (for demonstration) with pluggable DP engine.

Important Notes
- This repository is for educational and prototyping purposes. The DP accounting and federated aggregation are simplified demonstrations and should not be used for production-grade privacy guarantees without rigorous review and enhancement.

Architecture
- Actix Web API Layer (src/api): JSON endpoints for training, inference, federated submit/aggregate, and service health/metadata.
- Model (src/models): A modular logistic regression model with predict and DP-aware training steps.
- Privacy (src/privacy): Differential privacy mechanisms, including gradient clipping and Gaussian noise addition, with a simple step counter.
- Federated Aggregator (src/federated): In-memory collection and averaging of client updates, with a minimum client threshold.
- Config (src/config): Environment-variable based configuration.

Key Endpoints
- GET /health: Liveness probe.
- GET /model: Basic model metadata and privacy parameters (clip norm, noise multiplier, steps).
- POST /infer: Run inference with { "features": [f32, ...] }.
- POST /train: Train with single example { "features": [f32, ...], "label": f32 } (label in [0,1] for logistic loss).
- POST /federated/submit: Submit a client update { "update": [f32, ...] } where the last element is bias update.
- POST /federated/aggregate: Average all pending updates if threshold is met and apply to the global model.

Installation
1) Prerequisites
- Rust 1.70+ (2021 edition recommended)
- Cargo

2) Clone and build
- git clone https://github.com/your-org/quartz-veil.git
- cd quartz-veil
- cargo build --release

Configuration
Set via environment variables (defaults in parentheses):
- PORT (8080): HTTP server port.
- MODEL_DIM (4): Number of input features.
- LR (0.1): Learning rate for model updates.
- CLIP_NORM (1.0): L2 clip norm for per-example gradients.
- NOISE_MULTIPLIER (0.5): Gaussian noise multiplier (sigma).
- MIN_CLIENTS (3): Minimum client updates required before federated aggregation.

Run
- cargo run
Server starts on 0.0.0.0:8080 by default.

Usage Examples
- Health
  curl -s localhost:8080/health

- Inference
  curl -s -X POST localhost:8080/infer \
    -H 'Content-Type: application/json' \
    -d '{"features": [0.2, -1.1, 0.5, 0.9]}'

- Single-sample training (DP applied server-side)
  curl -s -X POST localhost:8080/train \
    -H 'Content-Type: application/json' \
    -d '{"features": [0.2, -1.1, 0.5, 0.9], "label": 1.0}'

- Federated submit (client sends an update vector; last element is bias update)
  curl -s -X POST localhost:8080/federated/submit \
    -H 'Content-Type: application/json' \
    -d '{"update": [0.01, -0.02, 0.0, 0.03, 0.005]}'

- Federated aggregate and apply
  curl -s -X POST localhost:8080/federated/aggregate

Security and Privacy Caveats
- The DP accountant is simplified and reports steps, clip norm, and noise multiplier. For formal guarantees (epsilon, delta), integrate a rigorous accountant.
- The federated aggregator here is a toy example without cryptographic secure aggregation. Do not assume client update confidentiality in adversarial environments.

Testing
- cargo test
Includes integration tests for basic health and API behaviors.

Project Layout
- src/
  - main.rs: Server bootstrap
  - lib.rs: Module wiring and shared state
  - api/: HTTP routes and types
  - models/: Logistic regression
  - privacy/: DP mechanism
  - federated/: Aggregation state
  - config.rs: Env-based config
  - error.rs: Error types
- tests/: Integration tests
- docs/: Extended docs (architecture)

License
Apache-2.0

Contributing
Issues and PRs welcome. Please include tests where appropriate.
