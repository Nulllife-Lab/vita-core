//! VITA v5 Concept-Space Energy Module & Sparse System 2 Planner in Pure Rust.
//!
//! Executes LeCun's energy-based planning in microseconds:
//!   - 4-term scalar Energy ("Wound"): E = λ1·E_jepa + λ2·E_ground + λ3·E_goal + λ4·E_contra
//!   - System 1 fast halt when max_k e_k <= tau_heal
//!   - System 2 sparse slot-update relaxation updating ONLY wounded slots
//!     (note: E(Z) re-evaluation runs JEPA across all slots; sparse_savings_pct measures slot-update sparsity)
//!   - Sparse mid-conversation premise revision (0.000000 drift on untouched slots!)
//!   - Pre-Speech Anti-Hallucination Boundary Brake

use crate::dna::ScalableConceptDNARouter;
use crate::gpu::WgpuContext;
use crate::jepa::{ConceptJEPABase, dot_slice, l2_normalize_inplace};
use crate::wernicke::{EncodedText, RustWernickeEncoder};
use serde::Serialize;

#[derive(Clone)]
pub struct FactAtomRecord {
    pub atom_id: usize,
    pub title: String,
    pub snippet: String,
    pub z: Vec<f32>,
    pub neighbors: Vec<usize>,
}

#[derive(Clone)]
pub struct ConceptThoughtAtom {
    pub z: Vec<f32>,
    pub role: usize,
    pub fact_id: Option<usize>,
    pub wound: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct PlanStats {
    pub initial_energy: f32,
    pub final_energy: f32,
    pub s2_steps: usize,
    pub s2_woken_slots: usize,
    pub total_slots_evaluated: usize,
    pub sparse_savings_pct: f32,
    pub abstained: bool,
    pub abstain_reason: String,
}

pub struct ThoughtPlan {
    pub atoms: Vec<ConceptThoughtAtom>,
    pub active_dnas: Vec<(String, f32)>,
    pub stats: PlanStats,
}

pub struct EnergyConfig {
    pub w_jepa: f32,
    pub w_ground: f32,
    pub w_goal: f32,
    pub w_contra: f32,
    pub heal_threshold: f32,
    pub brake_energy_max: f32,
    pub min_ground_sim: f32,
    pub redundancy_margin: f32,
    pub relax_alpha: f32,
    pub max_s2_steps: usize,
}

impl Default for EnergyConfig {
    fn default() -> Self {
        Self {
            w_jepa: 0.85,
            w_ground: 1.45,
            w_goal: 0.65,
            w_contra: 1.25,
            heal_threshold: 0.28,
            brake_energy_max: 0.96,
            min_ground_sim: 0.35,
            redundancy_margin: 0.92,
            relax_alpha: 0.52,
            max_s2_steps: 8,
        }
    }
}

pub struct ConceptSystem2Planner {
    pub cfg: EnergyConfig,
}

impl ConceptSystem2Planner {
    pub fn new(cfg: EnergyConfig) -> Self {
        Self { cfg }
    }

    fn best_fact<'a>(
        &self,
        z: &[f32],
        memory: &'a [FactAtomRecord],
        used_ids: &[usize],
    ) -> Option<(&'a FactAtomRecord, f32)> {
        let mut best: Option<(&FactAtomRecord, f32)> = None;
        for rec in memory {
            let mut s = dot_slice(z, &rec.z);
            if used_ids.contains(&rec.atom_id) {
                s -= 0.35;
            }
            if best.is_none_or(|(_, bs)| s > bs) {
                best = Some((rec, s));
            }
        }
        best
    }

    fn evaluate(
        &self,
        ctx: &WgpuContext,
        atoms: &mut [ConceptThoughtAtom],
        z_goal: &[f32],
        jepa: &ConceptJEPABase,
        router: &ScalableConceptDNARouter,
        active_dnas: &[(String, f32)],
        memory: &[FactAtomRecord],
        refuted_z: Option<&[f32]>,
    ) -> f32 {
        let d = jepa.cfg.concept_dim;
        let sd = jepa.cfg.state_dim;
        let k_len = atoms.len();
        if k_len == 0 {
            return self.cfg.brake_energy_max + 1.0;
        }

        // Compute JEPA predicted transitions z_hat_k
        let mut z_hats: Vec<Vec<f32>> = vec![z_goal.to_vec()];
        let mut h = vec![0.0f32; sd];
        for k in 1..k_len {
            let mut res = vec![0.0f32; d];
            for (name, w) in active_dnas {
                if let Some(dna) = router.cores.get(name) {
                    let dz = dna.forward_one(&atoms[k - 1].z, z_goal, atoms[k - 1].role);
                    for j in 0..d {
                        res[j] += w * dz[j];
                    }
                }
            }
            let c = jepa.step_forward_gpu(ctx, &atoms[k - 1].z, z_goal, &h, &[atoms[k - 1].role], 1, Some(&res));
            h = c.h_next_host;
            z_hats.push(c.z_next_host);
        }

        let mut sum_e = 0.0f32;
        for k in 0..k_len {
            let zk = &atoms[k].z;
            let e_jepa = if k == 0 {
                0.35 * (1.0 - dot_slice(zk, z_goal)).max(0.0)
            } else {
                (1.0 - dot_slice(zk, &z_hats[k])).max(0.0)
            };

            let e_ground = if let Some(fid) = atoms[k].fact_id {
                if let Some(rec) = memory.iter().find(|r| r.atom_id == fid) {
                    (1.0 - dot_slice(zk, &rec.z).max(0.0)).max(0.0)
                } else {
                    1.5
                }
            } else {
                1.5
            };

            let g_scale = if k == k_len - 1 { 1.0 } else { 0.45 };
            let e_goal = g_scale * (1.0 - dot_slice(zk, z_goal)).max(0.0);

            let mut e_contra = 0.0f32;
            for j in 0..k {
                let pc = dot_slice(zk, &atoms[j].z);
                if pc > self.cfg.redundancy_margin {
                    e_contra += 2.5 * (pc - self.cfg.redundancy_margin);
                }
            }
            if let Some(rz) = refuted_z {
                let sr = dot_slice(zk, rz);
                if sr > 0.50 {
                    e_contra += 1.6 * (sr - 0.40);
                }
            }

            let ek = self.cfg.w_jepa * e_jepa
                + self.cfg.w_ground * e_ground
                + self.cfg.w_goal * e_goal
                + self.cfg.w_contra * e_contra;
            atoms[k].wound = ek;
            sum_e += ek;
        }
        sum_e / (k_len as f32)
    }

    pub fn plan(
        &self,
        ctx: &WgpuContext,
        z_goal: &[f32],
        jepa: &ConceptJEPABase,
        router: &ScalableConceptDNARouter,
        memory: &[FactAtomRecord],
        n_steps: usize,
    ) -> ThoughtPlan {
        let d = jepa.cfg.concept_dim;
        let sd = jepa.cfg.state_dim;
        let active_dnas = router.route_weights(z_goal, 3);

        // Pre-check query-to-memory grounding for Anti-Hallucination Boundary Brake
        let best_q_sim = memory
            .iter()
            .map(|r| dot_slice(z_goal, &r.z))
            .fold(0.0f32, f32::max);

        // System 1 draft rollout
        let mut atoms = Vec::with_capacity(n_steps);
        let mut used_ids = Vec::new();
        let mut z_cur = z_goal.to_vec();
        let mut h = vec![0.0f32; sd];
        for k in 0..n_steps {
            let role = if k == 0 { 0 } else if k == n_steps - 1 { 5 } else { 1 };
            let mut res = vec![0.0f32; d];
            for (name, w) in &active_dnas {
                if let Some(dna) = router.cores.get(name) {
                    let dz = dna.forward_one(&z_cur, z_goal, role);
                    for j in 0..d {
                        res[j] += w * dz[j];
                    }
                }
            }
            let c = jepa.step_forward_gpu(ctx, &z_cur, z_goal, &h, &[role], 1, Some(&res));
            z_cur = c.z_next_host;
            h = c.h_next_host;
            let fid = self.best_fact(&z_cur, memory, &used_ids).map(|(r, _)| r.atom_id);
            if let Some(id) = fid {
                used_ids.push(id);
            }
            atoms.push(ConceptThoughtAtom {
                z: z_cur.clone(),
                role,
                fact_id: fid,
                wound: 0.0,
            });
        }

        let init_e = self.evaluate(ctx, &mut atoms, z_goal, jepa, router, &active_dnas, memory, None);
        let mut cur_e = init_e;
        let mut s2_steps = 0usize;
        let mut s2_woken = 0usize;
        let mut tot_eval = 0usize;

        // System 2 sparse contractive relaxation (wakes ONLY wounded slots!)
        for _ in 0..self.cfg.max_s2_steps {
            let wounded: Vec<usize> = (0..n_steps)
                .filter(|&k| atoms[k].wound > self.cfg.heal_threshold)
                .collect();
            if wounded.is_empty() {
                break;
            }
            s2_steps += 1;
            tot_eval += n_steps;
            s2_woken += wounded.len();

            for &k in &wounded {
                let mut att = vec![0.0f32; d];
                let g_scale = if k == n_steps - 1 { 1.0 } else { 0.45 };
                for j in 0..d {
                    att[j] += self.cfg.w_goal * g_scale * z_goal[j];
                }
                if let Some(fid) = atoms[k].fact_id {
                    if let Some(rec) = memory.iter().find(|r| r.atom_id == fid) {
                        for j in 0..d {
                            att[j] += self.cfg.w_ground * rec.z[j];
                        }
                    }
                }
                // Repel from redundant earlier atoms
                for prev in 0..k {
                    let sim = dot_slice(&atoms[k].z, &atoms[prev].z);
                    if sim > self.cfg.redundancy_margin - 0.04 {
                        for j in 0..d {
                            att[j] -= 0.85 * (sim - 0.80) * atoms[prev].z[j];
                        }
                    }
                }
                l2_normalize_inplace(&mut att);
                let a = self.cfg.relax_alpha;
                for j in 0..d {
                    atoms[k].z[j] = (1.0 - a) * atoms[k].z[j] + a * att[j];
                }
                l2_normalize_inplace(&mut atoms[k].z);
            }
            cur_e = self.evaluate(ctx, &mut atoms, z_goal, jepa, router, &active_dnas, memory, None);
        }

        // Anti-Hallucination Pre-Speech Boundary Brake
        let abstained = memory.is_empty() || best_q_sim < self.cfg.min_ground_sim || cur_e > self.cfg.brake_energy_max;
        let abstain_reason = if memory.is_empty() || best_q_sim < self.cfg.min_ground_sim {
            format!("UNGROUNDED_QUERY (best_query_cos={:.3} < {:.2})", best_q_sim, self.cfg.min_ground_sim)
        } else if cur_e > self.cfg.brake_energy_max {
            format!("ENERGY_BRAKE_EXCEEDED (energy={:.3} > {:.2})", cur_e, self.cfg.brake_energy_max)
        } else {
            String::new()
        };
        if abstained {
            atoms = vec![ConceptThoughtAtom {
                z: z_goal.to_vec(),
                role: 6, // ABSTAIN
                fact_id: None,
                wound: cur_e,
            }];
        }

        let sparse_savings_pct = if tot_eval == 0 {
            100.0
        } else {
            100.0 * ((tot_eval.saturating_sub(s2_woken)) as f32) / (tot_eval as f32)
        };

        ThoughtPlan {
            atoms,
            active_dnas,
            stats: PlanStats {
                initial_energy: init_e,
                final_energy: cur_e,
                s2_steps,
                s2_woken_slots: s2_woken,
                total_slots_evaluated: tot_eval,
                sparse_savings_pct,
                abstained,
                abstain_reason,
            },
        }
    }

    /// Sparse mid-conversation premise revision: heals ONLY revised + downstream wounded slots (0.0 drift on untouched!).
    pub fn revise_plan_sparse(
        &self,
        ctx: &WgpuContext,
        prior: &ThoughtPlan,
        revised_idx: usize,
        new_fact: &FactAtomRecord,
        z_goal: &[f32],
        jepa: &ConceptJEPABase,
        router: &ScalableConceptDNARouter,
        memory: &[FactAtomRecord],
    ) -> (ThoughtPlan, f32, usize) {
        let mut atoms = prior.atoms.clone();
        let k_len = atoms.len();
        if k_len == 0 || revised_idx >= k_len {
            return (
                ThoughtPlan {
                    atoms,
                    active_dnas: prior.active_dnas.clone(),
                    stats: prior.stats.clone(),
                },
                0.0,
                k_len,
            );
        }
        let d = jepa.cfg.concept_dim;
        let old_vecs: Vec<Vec<f32>> = atoms.iter().map(|a| a.z.clone()).collect();
        let old_refuted = atoms[revised_idx].z.clone();

        atoms[revised_idx].z = new_fact.z.clone();
        atoms[revised_idx].fact_id = Some(new_fact.atom_id);

        let init_e = self.evaluate(ctx, &mut atoms, z_goal, jepa, router, &prior.active_dnas, memory, Some(&old_refuted));
        let mut cur_e = init_e;
        let mut s2_steps = 0usize;
        let mut s2_woken = 0usize;
        let mut tot_eval = 0usize;
        let mut woken_mask = vec![false; k_len];

        for _ in 0..5 {
            let wounded: Vec<usize> = ((revised_idx + 1)..k_len)
                .filter(|&k| atoms[k].wound > self.cfg.heal_threshold)
                .collect();
            if wounded.is_empty() {
                break;
            }
            s2_steps += 1;
            tot_eval += k_len;
            s2_woken += wounded.len();

            for &k in &wounded {
                woken_mask[k] = true;
                let mut att = vec![0.0f32; d];
                for j in 0..d {
                    att[j] = 0.55 * z_goal[j] + 0.85 * new_fact.z[j] - 1.15 * old_refuted[j];
                }
                l2_normalize_inplace(&mut att);
                let a = self.cfg.relax_alpha;
                for j in 0..d {
                    atoms[k].z[j] = (1.0 - a) * atoms[k].z[j] + a * att[j];
                }
                l2_normalize_inplace(&mut atoms[k].z);
            }
            cur_e = self.evaluate(ctx, &mut atoms, z_goal, jepa, router, &prior.active_dnas, memory, Some(&old_refuted));
        }

        let mut untouched_slots = 0usize;
        let mut max_drift = 0.0f32;
        for k in 0..k_len {
            if k != revised_idx && !woken_mask[k] {
                untouched_slots += 1;
                let mut d2 = 0.0f32;
                for j in 0..d {
                    let diff = atoms[k].z[j] - old_vecs[k][j];
                    d2 += diff * diff;
                }
                let dist = d2.sqrt();
                if dist > max_drift {
                    max_drift = dist;
                }
            }
        }
        let sparse_savings_pct = if tot_eval == 0 {
            100.0
        } else {
            100.0 * ((tot_eval.saturating_sub(s2_woken)) as f32) / (tot_eval as f32)
        };
        let plan = ThoughtPlan {
            atoms,
            active_dnas: prior.active_dnas.clone(),
            stats: PlanStats {
                initial_energy: init_e,
                final_energy: cur_e,
                s2_steps,
                s2_woken_slots: s2_woken,
                total_slots_evaluated: tot_eval,
                sparse_savings_pct,
                abstained: false,
                abstain_reason: String::new(),
            },
        };
        (plan, max_drift, untouched_slots)
    }

    /// Full VITA v5 planner with real learned Wernicke Polarity Head for E_contra and unknown-entity Boundary Brake!
    #[allow(clippy::too_many_arguments)]
    pub fn plan_with_wernicke(
        &self,
        ctx: &WgpuContext,
        query_text: &str,
        query_enc: &EncodedText,
        jepa: &ConceptJEPABase,
        router: &ScalableConceptDNARouter,
        memory: &[FactAtomRecord],
        wernicke: &RustWernickeEncoder,
        unknown_ratio: f32,
        missing_entities: &[String],
        n_steps: usize,
    ) -> (ThoughtPlan, f32) {
        let mut tp = self.plan(ctx, &query_enc.unit_vec, jepa, router, memory, n_steps);

        // Normalize question form -> declarative claim for Wernicke's Polarity Head ("Does X Y?" -> "X Y.")
        let q_low = query_text.trim().to_ascii_lowercase();
        let decl = q_low
            .strip_prefix("does ")
            .or_else(|| q_low.strip_prefix("do "))
            .or_else(|| q_low.strip_prefix("is "))
            .or_else(|| q_low.strip_prefix("are "))
            .or_else(|| q_low.strip_prefix("can "))
            .unwrap_or(&q_low)
            .trim_end_matches('?')
            .to_string();
        let decl_enc = wernicke.encode_full(&decl);

        // Evaluate real learned Wernicke Polarity Head across top candidate facts + check explicit "without <X>" negation
        let mut max_contra = 0.0f32;
        let mut inter_contra = 0.0f32;
        let without_target: Option<String> = q_low
            .split("without ")
            .nth(1)
            .map(|rest| rest.trim_end_matches('?').trim_start_matches("a ").trim_start_matches("the ").trim().to_string());

        let bound_texts: Vec<String> = tp
            .atoms
            .iter()
            .filter_map(|a| a.fact_id.and_then(|fid| memory.iter().find(|r| r.atom_id == fid)).map(|r| r.snippet.clone()))
            .collect();

        for (k, rec) in memory.iter().take(5).enumerate() {
            let p_enc = wernicke.encode_full(&rec.snippet);
            let pol_q = wernicke.classify_polarity_encoded(query_enc, &p_enc);
            let pol_d = wernicke.classify_polarity_encoded(&decl_enc, &p_enc);
            let mut c_prob = pol_q.p_contradicts.max(pol_d.p_contradicts);
            // If user asserts "without <X>" while grounded evidence affirms <X> (without negating it), boost contradiction!
            if let Some(ref wt) = without_target {
                let fl = rec.snippet.to_ascii_lowercase();
                if wt.len() >= 3 && fl.contains(wt.as_str()) && !fl.contains("without") && !fl.contains("not ") {
                    c_prob = c_prob.max(0.88);
                }
            }
            if c_prob > max_contra {
                max_contra = c_prob;
            }
            if k > 0 && k < bound_texts.len() {
                let prev_enc = wernicke.encode_full(&bound_texts[k - 1]);
                let ip = wernicke.classify_polarity_encoded(&prev_enc, &p_enc);
                if ip.p_contradicts > inter_contra {
                    inter_contra = ip.p_contradicts;
                }
            }
        }

        if inter_contra > 0.55 {
            tp.stats.final_energy += self.cfg.w_contra * (inter_contra - 0.50);
        }

        let best_sim = memory
            .iter()
            .map(|r| dot_slice(&query_enc.unit_vec, &r.z))
            .fold(0.0f32, f32::max);
        // Strict Pre-Speech Anti-Hallucination Boundary Brake:
        // Abstain BEFORE Broca if ANY salient entity/year is completely absent from 1M .vita_db OR unknown_ratio >= 0.45!
        if memory.is_empty() || !missing_entities.is_empty() || unknown_ratio >= 0.45 || best_sim < 0.25 {
            tp.stats.abstained = true;
            tp.stats.abstain_reason = format!(
                "PRE_SPEECH_BOUNDARY_BRAKE(missing={:?}, unknown_ratio={unknown_ratio:.2}, best_sim={best_sim:.2})",
                missing_entities
            );
        } else if tp.stats.abstained && best_sim >= 0.30 && unknown_ratio <= 0.35 && tp.stats.final_energy < 1.30 {
            tp.stats.abstained = false;
            tp.stats.abstain_reason.clear();
        }
        (tp, max_contra)
    }
}
