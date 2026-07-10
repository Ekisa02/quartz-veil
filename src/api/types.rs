use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct InferRequest {
    pub features: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub struct InferResponse {
    pub y_hat: f32,
}

#[derive(Debug, Deserialize)]
pub struct TrainRequest {
    pub features: Vec<f32>,
    pub label: f32,
}

#[derive(Debug, Serialize)]
pub struct TrainResponse {
    pub loss: f32,
    pub weights_hash: String,
    pub dp: PrivacyReport,
}

#[derive(Debug, Deserialize)]
pub struct FedSubmitRequest {
    pub update: Vec<f32>, // len = dim + 1, last element is bias update
}

#[derive(Debug, Serialize)]
pub struct FedSubmitResponse {
    pub queued: bool,
    pub pending: usize,
    pub min_clients: usize,
}

#[derive(Debug, Serialize)]
pub struct AggregateResponse {
    pub applied: bool,
    pub new_weights_hash: String,
    pub dp: PrivacyReport,
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub dim: usize,
    pub bias: f32,
    pub weights_preview: Vec<f32>,
    pub weights_hash: String,
    pub dp: PrivacyReport,
}

#[derive(Debug, Serialize)]
pub struct PrivacyReport {
    pub clip_norm: f32,
    pub noise_multiplier: f32,
    pub steps: u64,
}

#[derive(Debug, Serialize)]
pub struct ApiError {
    pub error: String,
}

impl ApiError {
    pub fn bad_request(msg: String) -> Self { Self { error: msg } }
}

#[derive(Clone, Debug)]
pub struct FullGradient {
    pub w: Vec<f32>,
    pub b: f32,
}

impl FullGradient {
    pub fn with_bias_from_parts(w: Vec<f32>, b: f32) -> Self { Self { w, b } }
    pub fn with_bias(&self) -> Vec<f32> {
        let mut v = self.w.clone();
        v.push(self.b);
        v
    }
}
