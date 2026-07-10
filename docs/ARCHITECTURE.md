Architecture: quartz-veil

Overview
quartz-veil is a compact Rust service designed to demonstrate key building blocks of privacy-preserving AI systems:
- Differential Privacy (DP) through clipping and noise addition
- Federated aggregation of client updates (toy)
- Async microservice APIs using Actix-Web and Tokio

Data Flow
1) Inference (/infer)
- Client sends a feature vector.
- Server computes a prediction via logistic regression.

2) Centralized DP Training (/train)
- Client submits a feature vector and label.
- Server computes a per-example gradient.
- Gradient is L2-clipped and Gaussian noise is added (server-side DP).
- Model is updated with a configurable learning rate.

3) Federated Training (toy) (/federated/submit -> /federated/aggregate)
- Clients submit updates (e.g., gradients or deltas), packed as a vector with bias update as the last element.
- Aggregator waits until MIN_CLIENTS submissions are present.
- Aggregator averages all pending updates.
- Server optionally adds DP noise (in this demo, still applied at the centralized point) and updates the model.

Modules
- api: Endpoints and types. Handlers own minimal logic and forward heavy lifting to the model/privacy/aggregator layers.
- models: Logistic regression with sigmoid, loss, gradients, and DP-aware update support.
- privacy: PrivacyEngine encapsulating L2 clipping and Gaussian noise addition.
- federated: In-memory aggregator that maintains a queue of updates and applies them in batch.
- config: Typed struct drawing from environment variables with sane defaults.

Scaling Paths and Hardening
- Replace toy aggregator with real secure aggregation (e.g., pairwise masks or homomorphic encryption) and fault tolerance.
- Integrate a formal DP accountant (e.g., RDP/zCDP or moments accountant) to produce (epsilon, delta) metrics.
- Use persistent storage for model checkpoints and updates with signature verification.
- Add authentication/authorization for API calls, TLS termination, and request throttling.
- Promote to multi-model, multi-tenant architecture with per-tenant DP budgets.
