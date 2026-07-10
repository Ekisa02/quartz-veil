use actix_web::{get, post, web, HttpResponse, Responder};
use serde::Serialize;

use crate::models::linear::hash_weights;
use crate::{AppState};

pub mod types;
use types::*;

pub fn configure(cfg: &mut web::ServiceConfig) {
    cfg.service(health)
        .service(model)
        .service(infer)
        .service(train)
        .service(fed_submit)
        .service(fed_aggregate);
}

#[get("/health")]
async fn health() -> impl Responder {
    HttpResponse::Ok().json(Health { status: "ok".into() })
}

#[get("/model")]
async fn model(state: web::Data<AppState>) -> impl Responder {
    let model = state.model.read().await.clone();
    let privacy = state.privacy.read().await.clone();

    let info = ModelInfo {
        dim: model.dim(),
        bias: model.bias(),
        weights_preview: model.weights_preview(4),
        weights_hash: hash_weights(&model.weights()).unwrap_or_else(|_| "n/a".into()),
        dp: PrivacyReport {
            clip_norm: privacy.clip_norm(),
            noise_multiplier: privacy.noise_multiplier(),
            steps: privacy.steps(),
        },
    };
    HttpResponse::Ok().json(info)
}

#[post("/infer")]
async fn infer(state: web::Data<AppState>, payload: web::Json<InferRequest>) -> impl Responder {
    let model = state.model.read().await;
    if payload.features.len() != model.dim() {
        return HttpResponse::BadRequest().json(ApiError::bad_request(format!(
            "feature dimension mismatch: got {}, expected {}",
            payload.features.len(),
            model.dim()
        )));
    }
    let y_hat = model.predict(&payload.features);
    HttpResponse::Ok().json(InferResponse { y_hat })
}

#[post("/train")]
async fn train(state: web::Data<AppState>, payload: web::Json<TrainRequest>) -> impl Responder {
    let mut model = state.model.write().await;
    if payload.features.len() != model.dim() {
        return HttpResponse::BadRequest().json(ApiError::bad_request(format!(
            "feature dimension mismatch: got {}, expected {}",
            payload.features.len(),
            model.dim()
        )));
    }

    let mut privacy = state.privacy.write().await;
    let (loss, grad) = model.grad_and_loss(&payload.features, payload.label);

    // Form a gradient vector including bias to clip/noise together
    let mut full_grad = grad.with_bias();
    privacy.clip(&mut full_grad);
    privacy.add_noise(&mut full_grad);
    privacy.step();

    model.apply_full_update(&full_grad);

    HttpResponse::Ok().json(TrainResponse {
        loss,
        weights_hash: hash_weights(&model.weights()).unwrap_or_else(|_| "n/a".into()),
        dp: PrivacyReport {
            clip_norm: privacy.clip_norm(),
            noise_multiplier: privacy.noise_multiplier(),
            steps: privacy.steps(),
        },
    })
}

#[post("/federated/submit")]
async fn fed_submit(state: web::Data<AppState>, payload: web::Json<FedSubmitRequest>) -> impl Responder {
    let model = state.model.read().await;
    let mut agg = state.aggregator.write().await;

    if payload.update.len() != model.dim() + 1 {
        return HttpResponse::BadRequest().json(ApiError::bad_request(format!(
            "update dimension mismatch: got {}, expected {} (including bias)",
            payload.update.len(),
            model.dim() + 1
        )));
    }

    if let Err(e) = agg.submit(payload.update.clone()) {
        return HttpResponse::BadRequest().json(ApiError::bad_request(e));
    }

    HttpResponse::Ok().json(FedSubmitResponse {
        queued: true,
        pending: agg.pending_len(),
        min_clients: agg.min_clients(),
    })
}

#[post("/federated/aggregate")]
async fn fed_aggregate(state: web::Data<AppState>) -> impl Responder {
    let mut model = state.model.write().await;
    let mut agg = state.aggregator.write().await;
    let mut privacy = state.privacy.write().await;

    match agg.aggregate_mean() {
        None => HttpResponse::BadRequest().json(ApiError::bad_request(format!(
            "not enough client updates: have {}, need {}",
            agg.pending_len(),
            agg.min_clients()
        ))),
        Some(mut mean_update) => {
            // Apply DP noise to the aggregated update (demonstration)
            privacy.clip(&mut mean_update);
            privacy.add_noise(&mut mean_update);
            privacy.step();

            model.apply_full_update(&mean_update);

            HttpResponse::Ok().json(AggregateResponse {
                applied: true,
                new_weights_hash: hash_weights(&model.weights()).unwrap_or_else(|_| "n/a".into()),
                dp: PrivacyReport {
                    clip_norm: privacy.clip_norm(),
                    noise_multiplier: privacy.noise_multiplier(),
                    steps: privacy.steps(),
                },
            })
        }
    }
}

#[derive(Serialize)]
struct Health { status: String }
