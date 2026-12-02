//! Pure-Rust GPT-NeoX byte-level BPE tokenizer reading HuggingFace `tokenizer.json` directly.
//! Zero C/C++ build dependencies — supports both `encode(text)` and `decode(ids)` cleanly.

use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct BpeTokenizer {
    pub vocab: HashMap<String, u32>,
    pub id_to_token: Vec<String>,
    pub merges: HashMap<(String, String), usize>,
    pub eos_id: u32,
    pub pad_id: u32,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..256 {
        let b8 = b as u8;
        if !bs.contains(&b8) {
            bs.push(b8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c_code) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c_code).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl BpeTokenizer {
    pub fn from_hf_json<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let raw = fs::read_to_string(path.as_ref())
            .map_err(|e| format!("Failed to read tokenizer {}: {}", path.as_ref().display(), e))?;
        let v: Value = serde_json::from_str(&raw).map_err(|e| e.to_string())?;
        let model = &v["model"];

        let vocab_obj = model["vocab"]
            .as_object()
            .ok_or("tokenizer.json missing model.vocab")?;
        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut max_id = 0usize;
        for (tok, id_val) in vocab_obj {
            let id = id_val.as_u64().ok_or("invalid vocab id")? as u32;
            vocab.insert(tok.clone(), id);
            if (id as usize) > max_id {
                max_id = id as usize;
            }
        }
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = tok.clone();
        }
        if let Some(added) = v["added_tokens"].as_array() {
            for item in added {
                if let (Some(content), Some(id)) = (item["content"].as_str(), item["id"].as_u64()) {
                    let id_u = id as usize;
                    if id_u >= id_to_token.len() {
                        id_to_token.resize(id_u + 1, String::new());
                    }
                    id_to_token[id_u] = content.to_string();
                    vocab.insert(content.to_string(), id as u32);
                }
            }
        }

        let merges_arr = model["merges"]
            .as_array()
            .ok_or("tokenizer.json missing model.merges")?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, m) in merges_arr.iter().enumerate() {
            if let Some(s) = m.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            } else if let Some(pair) = m.as_array() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let eos_id = vocab
            .get("<|endoftext|>")
            .or_else(|| vocab.get("<eos>"))
            .copied()
            .unwrap_or(0);
        let pad_id = vocab.get("<pad>").copied().unwrap_or(eos_id);
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        Ok(Self {
            vocab,
            id_to_token,
            merges,
            eos_id,
            pad_id,
            byte_to_char,
            char_to_byte,
        })
    }

    fn pretokenize(text: &str) -> Vec<String> {
        // Lightweight GPT-2 / GPT-NeoX style splitter preserving leading spaces & newlines
        let mut pieces: Vec<String> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut i = 0;
        while i < n {
            let c = chars[i];
            if c == '\n' || c == '\r' {
                let mut s = String::new();
                while i < n && (chars[i] == '\n' || chars[i] == '\r') {
                    s.push(chars[i]);
                    i += 1;
                }
                pieces.push(s);
            } else if c == ' ' {
                let mut s = String::from(" ");
                i += 1;
                if i < n {
                    let nxt = chars[i];
                    if nxt.is_alphabetic() {
                        while i < n && chars[i].is_alphabetic() {
                            s.push(chars[i]);
                            i += 1;
                        }
                    } else if nxt.is_ascii_digit() {
                        while i < n && chars[i].is_ascii_digit() {
                            s.push(chars[i]);
                            i += 1;
                        }
                    } else if nxt != ' ' && nxt != '\n' && nxt != '\r' {
                        while i < n && !chars[i].is_whitespace() && !chars[i].is_alphanumeric() {
                            s.push(chars[i]);
                            i += 1;
                        }
                    }
                }
                pieces.push(s);
            } else if c.is_alphabetic() {
                let mut s = String::new();
                while i < n && chars[i].is_alphabetic() {
                    s.push(chars[i]);
                    i += 1;
                }
                pieces.push(s);
            } else if c.is_ascii_digit() {
                let mut s = String::new();
                while i < n && chars[i].is_ascii_digit() {
                    s.push(chars[i]);
                    i += 1;
                }
                pieces.push(s);
            } else {
                let mut s = String::new();
                while i < n && !chars[i].is_whitespace() && !chars[i].is_alphanumeric() {
                    s.push(chars[i]);
                    i += 1;
                }
                pieces.push(s);
            }
        }
        pieces
    }

    fn bpe_merge(&self, piece: &str) -> Vec<String> {
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        if word.len() <= 1 {
            return word;
        }
        loop {
            let mut best_rank = usize::MAX;
            let mut best_pos = usize::MAX;
            for i in 0..(word.len() - 1) {
                if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = i;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            let merged = format!("{}{}", word[best_pos], word[best_pos + 1]);
            word[best_pos] = merged;
            word.remove(best_pos + 1);
            if word.len() <= 1 {
                break;
            }
        }
        word
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for piece in Self::pretokenize(text) {
            for tok in self.bpe_merge(&piece) {
                if let Some(&id) = self.vocab.get(&tok) {
                    out.push(id);
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if id == self.eos_id {
                continue;
            }
            if let Some(tok) = self.id_to_token.get(id as usize) {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
