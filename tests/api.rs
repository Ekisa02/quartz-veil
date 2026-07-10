use actix_web::{test, App};
use quartz_veil::{api, config::Config, federated::FedAggregator, models::linear::LinearModel, privacy::dp::PrivacyEngine, AppState};
use serde_json::json;

#[actix_rt::test]
async fn health_and_infer() {
    let cfg = Config::from_env();
    let state = AppState::new(
        LinearModel::new(cfg.model_dim, cfg.lr),
        PrivacyEngine::new(cfg.clip_norm, cfg.noise_multiplier),
        FedAggregator::new(cfg.min_clients, cfg.model_dim + 1),
    );

    let app = test::init_service(
        App::new().app_data(actix_web::web::Data::new(state.clone())).configure(api::configure),
    )
    .await;

    // health
    let req = test::TestRequest::get().uri("/health").to_request();
    let resp = test::call_service(&app, req).await;
    assert!(resp.status().is_success());

    // infer
    let body = json!({"features": vec![0.0f32; cfg.model_dim]});
    let req = test::TestRequest::post()
        .uri("/infer")
        .set_json(&body)
        .to_request();
    let resp = test::call_service(&app, req).await;
    assert!(resp.status().is_success());
}

#[actix_rt::test]
async fn train_and_model_info() {
    let cfg = Config::from_env();
    let state = AppState::new(
        LinearModel::new(cfg.model_dim, cfg.lr),
        PrivacyEngine::new(cfg.clip_norm, cfg.noise_multiplier),
        FedAggregator::new(cfg.min_clients, cfg.model_dim + 1),
    );

    let app = test::init_service(
        App::new().app_data(actix_web::web::Data::new(state.clone())).configure(api::configure),
    )
    .await;

    // train one sample
    let mut features = vec![0.0f32; cfg.model_dim];
    if !features.is_empty() { features[0] = 1.0; }
    let body = serde_json::json!({"features": features, "label": 1.0});
    let req = test::TestRequest::post().uri("/train").set_json(&body).to_request();
    let resp = test::call_service(&app, req).await;
    assert!(resp.status().is_success());

    // model info
    let req = test::TestRequest::get().uri("/model").to_request();
    let resp = test::call_service(&app, req).await;
    assert!(resp.status().is_success());
}
