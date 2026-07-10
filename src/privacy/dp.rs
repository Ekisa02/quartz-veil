use rand::thread_rng;
use rand_distr::{Distribution, Normal};

#[derive(Clone, Debug)]
pub struct PrivacyEngine {
    clip_norm: f32,
    noise_multiplier: f32,
    steps: u64,
}

impl PrivacyEngine {
    pub fn new(clip_norm: f32, noise_multiplier: f32) -> Self {
        Self { clip_norm, noise_multiplier, steps: 0 }
    }

    pub fn clip_norm(&self) -> f32 { self.clip_norm }
    pub fn noise_multiplier(&self) -> f32 { self.noise_multiplier }
    pub fn steps(&self) -> u64 { self.steps }

    pub fn step(&mut self) { self.steps += 1; }

    // L2 clipping of a full gradient [w..., b]
    pub fn clip(&self, grad: &mut Vec<f32>) {
        let norm: f32 = (grad.iter().map(|g| (g * g) as f32).sum::<f32>()).sqrt();
        if norm > 0.0 && norm > self.clip_norm {
            let scale = self.clip_norm / norm;
            for g in grad.iter_mut() { *g *= scale; }
        }
    }

    // Gaussian noise addition to each coordinate, stddev = sigma * clip_norm
    pub fn add_noise(&self, grad: &mut Vec<f32>) {
        if self.noise_multiplier <= 0.0 { return; }
        let sigma = self.noise_multiplier * self.clip_norm as f32;
        let normal = Normal::new(0.0, sigma as f64).expect("valid normal");
        let mut rng = thread_rng();
        for g in grad.iter_mut() {
            let noise = normal.sample(&mut rng) as f32;
            *g += noise;
        }
    }
}
