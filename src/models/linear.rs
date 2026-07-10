use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LinearModel {
    w: Vec<f32>,
    b: f32,
    lr: f32,
}

#[derive(Clone, Debug)]
pub struct Gradient {
    pub w: Vec<f32>,
    pub b: f32,
}

impl LinearModel {
    pub fn new(dim: usize, lr: f32) -> Self {
        // Small random init
        let mut rng = StdRng::from_entropy();
        let w: Vec<f32> = (0..dim).map(|_| rng.gen::<f32>() * 0.01 - 0.005).collect();
        Self { w, b: 0.0, lr }
    }

    pub fn dim(&self) -> usize { self.w.len() }
    pub fn bias(&self) -> f32 { self.b }
    pub fn weights(&self) -> Vec<f32> { self.w.clone() }

    pub fn weights_preview(&self, n: usize) -> Vec<f32> {
        let mut p = self.w.clone();
        p.truncate(n.min(self.w.len()));
        p
    }

    pub fn predict(&self, x: &Vec<f32>) -> f32 {
        let z = dot(&self.w, x) + self.b;
        sigmoid(z)
    }

    pub fn grad_and_loss(&self, x: &Vec<f32>, y: f32) -> (f32, super::linear::Gradient) {
        let y_hat = self.predict(x);
        let err = y_hat - y;
        let grad_w: Vec<f32> = x.iter().map(|xi| err * xi).collect();
        let grad_b = err;

        // Logistic loss
        let loss = - (y * (y_hat + 1e-8).ln() + (1.0 - y) * (1.0 - y_hat + 1e-8).ln());
        (loss, Gradient { w: grad_w, b: grad_b })
    }

    pub fn apply_full_update(&mut self, full_grad: &Vec<f32>) {
        assert_eq!(full_grad.len(), self.w.len() + 1);
        let (gw, gb) = full_grad.split_at(self.w.len());
        for (wi, gi) in self.w.iter_mut().zip(gw.iter()) {
            *wi -= self.lr * (*gi);
        }
        self.b -= self.lr * gb[0];
    }
}

pub fn hash_weights(w: &Vec<f32>) -> Result<String, std::io::Error> {
    let mut hasher = Sha256::new();
    for wi in w {
        hasher.update(&wi.to_le_bytes());
    }
    Ok(hex::encode(hasher.finalize()))
}

fn dot(a: &Vec<f32>, b: &Vec<f32>) -> f32 { a.iter().zip(b.iter()).map(|(x, y)| x * y).sum() }
fn sigmoid(z: f32) -> f32 { 1.0 / (1.0 + (-z).exp()) }
