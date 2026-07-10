pub mod api;
pub mod models;
pub mod privacy;
pub mod federated;
pub mod config;
pub mod error;

use std::sync::Arc;
use tokio::sync::RwLock;

use crate::federated::FedAggregator;
use crate::models::linear::LinearModel;
use crate::privacy::dp::PrivacyEngine;

#[derive(Clone)]
pub struct AppState {
    pub model: Arc<RwLock<LinearModel>>,
    pub privacy: Arc<RwLock<PrivacyEngine>>,
    pub aggregator: Arc<RwLock<FedAggregator>>,
}

impl AppState {
    pub fn new(model: LinearModel, privacy: PrivacyEngine, aggregator: FedAggregator) -> Self {
        Self {
            model: Arc::new(RwLock::new(model)),
            privacy: Arc::new(RwLock::new(privacy)),
            aggregator: Arc::new(RwLock::new(aggregator)),
        }
    }
}
