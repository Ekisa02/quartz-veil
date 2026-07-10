#[derive(Clone, Debug)]
pub struct FedAggregator {
    pending: Vec<Vec<f32>>, // queued updates, each [w..., b]
    min_clients: usize,
    expected_len: usize,
}

impl FedAggregator {
    pub fn new(min_clients: usize, expected_len: usize) -> Self {
        Self { pending: Vec::new(), min_clients, expected_len }
    }

    pub fn submit(&mut self, update: Vec<f32>) -> Result<(), String> {
        if update.len() != self.expected_len {
            return Err(format!("update length {}, expected {}", update.len(), self.expected_len));
        }
        self.pending.push(update);
        Ok(())
    }

    pub fn pending_len(&self) -> usize { self.pending.len() }
    pub fn min_clients(&self) -> usize { self.min_clients }

    pub fn aggregate_mean(&mut self) -> Option<Vec<f32>> {
        if self.pending.len() < self.min_clients { return None; }
        let n = self.pending.len();
        let mut acc = vec![0.0f32; self.expected_len];
        for upd in self.pending.iter() {
            for (i, v) in upd.iter().enumerate() { acc[i] += *v; }
        }
        for v in acc.iter_mut() { *v /= n as f32; }
        self.pending.clear();
        Some(acc)
    }
}
