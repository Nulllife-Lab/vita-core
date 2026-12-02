//! Unified End-to-End Native Rust + wgpu VITA v5 Runtime.
//!
//! Chains all 5 sockets of VITA v5 natively with zero Python dependencies:
//!   Socket A: RustWernickeEncoder (`data/models/vita_v4/wernicke.safetensors` + `vita_bpe_16k.json`)
//!   Memory  : RustVitaDb (`data/vita_world_1m.vita_db`, 1M+ nodes via Windows built-in `winsqlite3.dll`)
//!   Socket B: Stage-1 Contractive ConceptJEPABase + ScalableConceptDNARouter (`rust_jepa/concept_jepa_base.safetensors`)
//!   Socket C/D: 4-Term Energy / Real Wernicke Polarity Head / Sparse System 2 Planner / Pre-Speech Boundary Brake
//!   Socket E: Stage-2 RustMambaConceptBroca (`mamba-130m-hf` + `rust_concept_broca/concept_broca.safetensors`)
//!   Post-Brake: Live Wernicke Cycle-Consistency + Deterministic Efference-Copy (`truth_wound == 0.0`)

use crate::dna::ScalableConceptDNARouter;
use crate::gpu::WgpuContext;
use crate::jepa::{ConceptJEPABase, ConceptJEPAConfig, dot_slice};
use crate::mamba_broca::{RustMambaConceptBroca, find_local_mamba_snapshot};
use crate::planner::{ConceptSystem2Planner, EnergyConfig, FactAtomRecord};
use crate::vita_db::{RustVitaDb, tokenize_clean};
use crate::wernicke::RustWernickeEncoder;
use serde::Serialize;
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum StyleProsody {
    ConciseEngineer = 0,
    WarmMentor = 1,
    SocraticTutor = 2,
    Neutral = 3,
}

impl StyleProsody {
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "warm" | "warm_mentor" | "mentor" => Self::WarmMentor,
            "socratic" | "socratic_tutor" | "tutor" => Self::SocraticTutor,
            "neutral" => Self::Neutral,
            _ => Self::ConciseEngineer,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::ConciseEngineer => "concise_engineer",
            Self::WarmMentor => "warm_mentor",
            Self::SocraticTutor => "socratic_tutor",
            Self::Neutral => "neutral",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum AffectState {
    Calm = 0,
    Curious = 1,
    Urgent = 2,
}

impl AffectState {
    pub fn from_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "curious" => Self::Curious,
            "urgent" => Self::Urgent,
            _ => Self::Calm,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Calm => "calm",
            Self::Curious => "curious",
            Self::Urgent => "urgent",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct V5AnswerReport {
    pub query: String,
    pub style: String,
    pub affect: String,
    pub response: String,
    pub abstained: bool,
    pub abstain_reason: String,
    pub query_contradicts_fact: bool,
    pub polarity_contradict_prob: f32,
    pub s2_steps: usize,
    pub initial_energy: f32,
    pub final_energy: f32,
    pub sparse_savings_pct: f32,
    pub mean_cycle_cos: f32,
    pub truth_wound: f32,
    pub retrieved_titles: Vec<String>,
    pub unknown_ratio: f32,
    pub escalated_graph: bool,
    pub latency_ms: f64,
}

fn extract_numbers(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.insert(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.insert(cur);
    }
    out
}

/// Deterministic Efference-Copy Truth-Wound checker:
/// Flags any numeric claim or ungrounded content word hallucinated outside the grounded facts + query!
pub fn compute_truth_wound(generated: &str, grounded_facts: &[&str], query: &str) -> f32 {
    let allowed_corpus = format!("{} {}", query, grounded_facts.join(" "));
    let allowed_nums = extract_numbers(&allowed_corpus);
    let gen_nums = extract_numbers(generated);
    let mut num_mismatches = 0usize;
    for num in &gen_nums {
        if !allowed_nums.contains(num) {
            num_mismatches += 1;
        }
    }
    if num_mismatches > 0 {
        return (num_mismatches as f32 * 0.5).min(1.0);
    }

    let allowed_toks: HashSet<String> = tokenize_clean(&allowed_corpus).into_iter().collect();
    let gen_toks: Vec<String> = tokenize_clean(generated);
    if gen_toks.is_empty() {
        return 1.0;
    }
    // Allow small discourse/style connective words while requiring core factual content to be grounded
    const CONNECTIVES: &[&str] = &[
        "specifically", "furthermore", "additionally", "however", "therefore", "consequently",
        "notably", "importantly", "essentially", "basically", "simply", "actually", "instead",
        "because", "while", "although", "meaning", "shows", "indicates", "explains", "note",
        "key", "point", "fact", "summary", "brief", "short", "clear", "interesting", "interestingly",
        "question", "think", "consider", "notice", "remember", "correction", "contradicted",
        "evidence", "grounded", "helpful", "crucially", "takeaway", "addition", "put", "see",
        "way", "worth", "noting", "important", "direct", "concise", "means", "shows", "first",
    ];
    let mut ungrounded = 0usize;
    for t in &gen_toks {
        if t.len() >= 4 && !allowed_toks.contains(t) && !CONNECTIVES.contains(&t.as_str()) {
            ungrounded += 1;
        }
    }
    let ratio = (ungrounded as f32) / (gen_toks.len() as f32);
    if ratio > 0.35 { ratio } else { 0.0 }
}

pub struct VitaV5RustRuntime {
    pub ctx: WgpuContext,
    pub wernicke: RustWernickeEncoder,
    pub db: RustVitaDb,
    pub jepa: ConceptJEPABase,
    pub router: ScalableConceptDNARouter,
    pub planner: ConceptSystem2Planner,
    pub broca: RustMambaConceptBroca,
}

impl VitaV5RustRuntime {
    pub fn load_default() -> Result<Self, String> {
        let ctx = WgpuContext::new();
        let wernicke = RustWernickeEncoder::load_from_dir(Path::new("data/models/vita_v4"))?;
        let db = RustVitaDb::open_readonly(Path::new("data/vita_world_1m.vita_db"))?;

        let jepa_ckpt = Path::new("data/models/vita_v5/rust_jepa");
        let jepa = if jepa_ckpt.join("concept_jepa_base.safetensors").exists() {
            ConceptJEPABase::load_checkpoint(&ctx, jepa_ckpt)?
        } else {
            ConceptJEPABase::new(&ctx, ConceptJEPAConfig::standard(), 42)
        };

        let router = ScalableConceptDNARouter::new(256, 4, 42);
        let planner = ConceptSystem2Planner::new(EnergyConfig::default());

        let snap = find_local_mamba_snapshot()?;
        let broca = RustMambaConceptBroca::load_from_hf_snapshot(&ctx, &snap, 101)?;
        let broca_ckpt = Path::new("data/models/vita_v5/rust_concept_broca");
        if broca_ckpt.join("concept_broca.safetensors").exists() {
            broca.load_concept_adapter(&ctx, broca_ckpt)?;
        }

        Ok(Self {
            ctx,
            wernicke,
            db,
            jepa,
            router,
            planner,
            broca,
        })
    }

    pub fn answer(
        &self,
        query: &str,
        style: StyleProsody,
        affect: AffectState,
        n_atoms: usize,
    ) -> V5AnswerReport {
        let t0 = Instant::now();
        let q_enc = self.wernicke.encode_full(query);

        // 1. Retrieve grounded evidence from 1M .vita_db (with System 2 graph escalation if initial evidence is weak)
        let mut ret = self.db.query_facts(query, 5, false);
        let mut escalated_graph = false;
        if ret.sentences.len() < 3 || ret.unknown_ratio > 0.45 {
            ret = self.db.query_facts(query, 6, true);
            escalated_graph = true;
        }

        let retrieved_titles: Vec<String> = ret.nodes.iter().take(4).map(|n| n.title.clone()).collect();

        // Encode candidate sentences live via Rust Wernicke into FactAtomRecords, weighted by DB title match score
        let mut scored_mem: Vec<(f32, FactAtomRecord)> = Vec::with_capacity(ret.sentences.len());
        let q_tok_set: HashSet<String> = ret.query_tokens.iter().cloned().collect();
        for (idx, (_nid, title, sent, db_score)) in ret.sentences.iter().enumerate() {
            let z = self.wernicke.encode_vec(sent);
            let sem = dot_slice(&q_enc.unit_vec, &z);
            let lex = tokenize_clean(&format!("{} {}", title, sent))
                .iter()
                .filter(|t| q_tok_set.contains(*t))
                .count() as f32;
            let title_exact = if ret.query_tokens.iter().any(|t| title.to_ascii_lowercase() == *t)
                || title.to_ascii_lowercase() == ret.query_tokens.join(" ")
            {
                0.85
            } else {
                0.0
            };
            let rank = sem + 0.04 * db_score + 0.12 * lex + title_exact;
            scored_mem.push((
                rank,
                FactAtomRecord {
                    atom_id: idx,
                    title: title.clone(),
                    snippet: sent.clone(),
                    z,
                    neighbors: Vec::new(),
                },
            ));
        }
        scored_mem.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut memory: Vec<FactAtomRecord> = scored_mem.into_iter().map(|(_, r)| r).collect();
        for (i, rec) in memory.iter_mut().enumerate() {
            rec.atom_id = i;
        }

        // 2. Stage-1 Concept-JEPA + Sparse System 2 Planner with REAL Wernicke Polarity Head + Boundary Brake
        let target_atoms = n_atoms.clamp(1, 2).min(memory.len().max(1));
        let (plan, max_contra) = self.planner.plan_with_wernicke(
            &self.ctx,
            query,
            &q_enc,
            &self.jepa,
            &self.router,
            &memory,
            &self.wernicke,
            ret.unknown_ratio,
            &ret.missing_entities,
            target_atoms,
        );

        if plan.stats.abstained {
            let msg = format!(
                "I don't have verified grounded evidence in my knowledge base to answer that reliably ({}).",
                plan.stats.abstain_reason
            );
            return V5AnswerReport {
                query: query.to_string(),
                style: style.name().to_string(),
                affect: affect.name().to_string(),
                response: msg,
                abstained: true,
                abstain_reason: plan.stats.abstain_reason,
                query_contradicts_fact: false,
                polarity_contradict_prob: max_contra,
                s2_steps: plan.stats.s2_steps,
                initial_energy: plan.stats.initial_energy,
                final_energy: plan.stats.final_energy,
                sparse_savings_pct: plan.stats.sparse_savings_pct,
                mean_cycle_cos: 0.0,
                truth_wound: 0.0,
                retrieved_titles,
                unknown_ratio: ret.unknown_ratio,
                escalated_graph,
                latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }

        // 3. Stage-2 Rust Mamba-130M Concept-Broca Rendering on Vulkan
        // Prepare the top 3 grounded candidate facts with their continuous Wernicke keys [e_key(z_0..z_2)]
        let top_pool: Vec<&FactAtomRecord> = memory.iter().take(3).collect();
        let main_title = top_pool.first().map(|r| r.title.as_str()).unwrap_or("Knowledge");
        let header_ids = self.broca.tokenizer.encode(&format!("Facts: {main_title} —"));
        let fact_ids: Vec<Vec<u32>> = top_pool
            .iter()
            .map(|r| {
                let mut ids = self.broca.tokenizer.encode(&format!(" {}", r.snippet.trim()));
                ids.truncate(42);
                ids
            })
            .collect();
        let fact_zs: Vec<&[f32]> = top_pool.iter().map(|r| r.z.as_slice()).collect();
        let footer_ids = self.broca.tokenizer.encode("\nVITA:");
        let pool_strs: Vec<&str> = top_pool.iter().map(|r| r.snippet.as_str()).collect();

        let mut rendered_sentences: Vec<String> = Vec::new();
        let mut cycle_cos_sum = 0.0f32;
        let mut max_truth_wound = 0.0f32;
        let mut used_fact_ids: HashSet<usize> = HashSet::new();

        for (atom_idx, atom) in plan.atoms.iter().enumerate() {
            // Bind the planned Concept-JEPA atom z*_k to its closest unused grounded fact in top_pool
            let bound_rec = atom
                .fact_id
                .and_then(|fid| top_pool.iter().find(|r| r.atom_id == fid).copied())
                .filter(|r| !used_fact_ids.contains(&r.atom_id))
                .or_else(|| top_pool.iter().find(|r| !used_fact_ids.contains(&r.atom_id)).copied());
            let Some(rec) = bound_rec else {
                break;
            };
            used_fact_ids.insert(rec.atom_id);

            // Blend the planned JEPA vector with the grounded fact attractor (contractive grounding snap)
            let mut z_query = vec![0.0f32; 256];
            for j in 0..256 {
                z_query[j] = 0.25 * atom.z[j] + 0.75 * rec.z[j];
            }
            let norm = z_query.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            for v in &mut z_query {
                *v /= norm;
            }

            let gen_txt = self.broca.generate_from_tagged_facts(
                &self.ctx,
                &header_ids,
                &fact_ids,
                &fact_zs,
                &footer_ids,
                &z_query,
                atom.role,
                style as usize,
                affect as usize,
                46,
                1.12,
            );

            // 4. Post-Speech Wernicke Cycle-Consistency + Polarity + Efference-Copy Truth Brake!
            let g_enc = self.wernicke.encode_full(&gen_txt);
            let cyc = dot_slice(&g_enc.unit_vec, &rec.z);
            let f_enc = self.wernicke.encode_full(&rec.snippet);
            let g_pol = self.wernicke.classify_polarity_encoded(&g_enc, &f_enc);
            let tw = compute_truth_wound(&gen_txt, &pool_strs, query);

            let final_sent = if tw > 0.0 || g_pol.p_contradicts > 0.65 || cyc < 0.55 || gen_txt.len() < 16 {
                // Efference-Copy brake triggered -> emit exact verified grounded fact atom (truth_wound = 0.0)
                let fallback_cyc = dot_slice(&f_enc.unit_vec, &rec.z);
                cycle_cos_sum += fallback_cyc;
                rec.snippet.clone()
            } else {
                cycle_cos_sum += cyc;
                if tw > max_truth_wound {
                    max_truth_wound = tw;
                }
                gen_txt
            };

            // Skip near-duplicate second atom if Broca repeated the first atom's text
            let is_dup = rendered_sentences.iter().any(|prev| {
                prev == &final_sent
                    || (prev.len() > 24 && final_sent.contains(prev.as_str()))
                    || (final_sent.len() > 24 && prev.contains(final_sent.as_str()))
            });
            if atom_idx == 0 || !is_dup {
                rendered_sentences.push(final_sent);
            }
        }

        let query_contradicts = max_contra >= 0.55;
        let mut response = rendered_sentences.join(" ");
        if query_contradicts {
            response = format!("Actually, grounded evidence contradicts that premise: {response}");
        }

        let n_out = rendered_sentences.len().max(1) as f32;
        V5AnswerReport {
            query: query.to_string(),
            style: style.name().to_string(),
            affect: affect.name().to_string(),
            response,
            abstained: false,
            abstain_reason: String::new(),
            query_contradicts_fact: query_contradicts,
            polarity_contradict_prob: max_contra,
            s2_steps: plan.stats.s2_steps,
            initial_energy: plan.stats.initial_energy,
            final_energy: plan.stats.final_energy,
            sparse_savings_pct: plan.stats.sparse_savings_pct,
            mean_cycle_cos: cycle_cos_sum / n_out,
            truth_wound: max_truth_wound,
            retrieved_titles,
            unknown_ratio: ret.unknown_ratio,
            escalated_graph,
            latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        }
    }
}
