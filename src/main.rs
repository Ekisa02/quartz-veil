use actix_web::{web, App, HttpServer};
use quartz_veil::{api, config::Config, federated::FedAggregator, models::linear::LinearModel, privacy::dp::PrivacyEngine, AppState};

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    let cfg = Config::from_env();

    let model = LinearModel::new(cfg.model_dim, cfg.lr);
    let privacy = PrivacyEngine::new(cfg.clip_norm, cfg.noise_multiplier);
    let aggregator = FedAggregator::new(cfg.min_clients, cfg.model_dim + 1);

    let state = AppState::new(model, privacy, aggregator);

    println!(
        "Starting quartz-veil on 0.0.0.0:{} (dim={}, lr={}, clip={}, sigma={}, min_clients={})",
        cfg.port, cfg.model_dim, cfg.lr, cfg.clip_norm, cfg.noise_multiplier, cfg.min_clients
    );

    HttpServer::new(move || {
        App::new()
            .app_data(web::Data::new(state.clone()))
            .configure(api::configure)
    })
    .bind(("0.0.0.0", cfg.port))?
    .run()
    .await
}
