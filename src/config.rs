use std::env;

#[derive(Debug, Clone)]
pub struct Config {
    pub port: u16,
    pub model_dim: usize,
    pub lr: f32,
    pub clip_norm: f32,
    pub noise_multiplier: f32,
    pub min_clients: usize,
}

impl Config {
    pub fn from_env() -> Self {
        Self {
            port: env_u16("PORT", 8080),
            model_dim: env_usize("MODEL_DIM", 4),
            lr: env_f32("LR", 0.1),
            clip_norm: env_f32("CLIP_NORM", 1.0),
            noise_multiplier: env_f32("NOISE_MULTIPLIER", 0.5),
            min_clients: env_usize("MIN_CLIENTS", 3),
        }
    }
}

fn env_u16(key: &str, default: u16) -> u16 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
fn env_f32(key: &str, default: f32) -> f32 {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
