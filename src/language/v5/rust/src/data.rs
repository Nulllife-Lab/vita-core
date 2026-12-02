//! Native .safetensors loader for VITA v5 Wikipedia 256-D concept chains.

use safetensors::SafeTensors;
use std::fs;
use std::path::Path;

pub struct ConceptDataset {
    pub n_sequences: usize,
    pub n_steps: usize,
    pub concept_dim: usize,
    pub z_goals: Vec<f32>, // [N, D]
    pub z_steps: Vec<f32>, // [N, K, D]
    pub roles: Vec<i32>,   // [N, K]
}

impl ConceptDataset {
    pub fn load_safetensors<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read(path.as_ref())
            .map_err(|e| format!("Failed to read {}: {}", path.as_ref().display(), e))?;
        let st = SafeTensors::deserialize(&raw)
            .map_err(|e| format!("Failed to deserialize safetensors: {}", e))?;

        let zg_view = st.tensor("z_goals").map_err(|e| format!("Missing z_goals: {}", e))?;
        let zs_view = st.tensor("z_steps").map_err(|e| format!("Missing z_steps: {}", e))?;
        let r_view = st.tensor("roles").map_err(|e| format!("Missing roles: {}", e))?;

        let n_sequences = zg_view.shape()[0];
        let concept_dim = zg_view.shape()[1];
        let n_steps = zs_view.shape()[1];

        let z_goals: Vec<f32> = bytemuck::cast_slice(zg_view.data()).to_vec();
        let z_steps: Vec<f32> = bytemuck::cast_slice(zs_view.data()).to_vec();
        let roles: Vec<i32> = bytemuck::cast_slice(r_view.data()).to_vec();

        Ok(Self {
            n_sequences,
            n_steps,
            concept_dim,
            z_goals,
            z_steps,
            roles,
        })
    }

    pub fn goal_slice(&self, seq_idx: usize) -> &[f32] {
        let d = self.concept_dim;
        &self.z_goals[seq_idx * d..(seq_idx + 1) * d]
    }

    pub fn step_slice(&self, seq_idx: usize, step_k: usize) -> &[f32] {
        let d = self.concept_dim;
        let off = (seq_idx * self.n_steps + step_k) * d;
        &self.z_steps[off..off + d]
    }

    pub fn role_at(&self, seq_idx: usize, step_k: usize) -> usize {
        self.roles[seq_idx * self.n_steps + step_k].clamp(0, 6) as usize
    }
}
