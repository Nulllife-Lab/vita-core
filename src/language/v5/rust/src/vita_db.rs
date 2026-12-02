//! Native Rust 1M+ Node `.vita_db` Reader via built-in Windows `winsqlite3.dll` (FTS5 Porter BM25 + Graph Edges).
//!
//! Zero external crates or Python subprocesses — opens `data/vita_world_1m.vita_db` (1.75 GB, 1M+ nodes)
//! read-only with 512 MB OS mmap in <5 ms and delivers exact title/alias lookup, FTS5 BM25 search,
//! and 1-hop semantic graph expansion for VITA v5 System 2 grounding escalation!

use std::collections::HashSet;
use std::ffi::{CStr, CString, c_char, c_double, c_int, c_void};
use std::path::Path;
use std::ptr;

const SQLITE_OK: c_int = 0;
const SQLITE_ROW: c_int = 100;
const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
const SQLITE_TRANSIENT: isize = -1;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
}

type FnOpenV2 = unsafe extern "system" fn(*const c_char, *mut *mut c_void, c_int, *const c_char) -> c_int;
type FnClose = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnExec = unsafe extern "system" fn(*mut c_void, *const c_char, *mut c_void, *mut c_void, *mut *mut c_char) -> c_int;
type FnPrepareV2 = unsafe extern "system" fn(*mut c_void, *const c_char, c_int, *mut *mut c_void, *mut *const c_char) -> c_int;
type FnBindText = unsafe extern "system" fn(*mut c_void, c_int, *const c_char, c_int, isize) -> c_int;
type FnBindInt64 = unsafe extern "system" fn(*mut c_void, c_int, i64) -> c_int;
type FnStep = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnColInt64 = unsafe extern "system" fn(*mut c_void, c_int) -> i64;
type FnColDouble = unsafe extern "system" fn(*mut c_void, c_int) -> c_double;
type FnColText = unsafe extern "system" fn(*mut c_void, c_int) -> *const c_char;
type FnFinalize = unsafe extern "system" fn(*mut c_void) -> c_int;

struct SqliteApi {
    open_v2: FnOpenV2,
    close: FnClose,
    exec: FnExec,
    prepare_v2: FnPrepareV2,
    bind_text: FnBindText,
    bind_int64: FnBindInt64,
    step: FnStep,
    col_int64: FnColInt64,
    col_double: FnColDouble,
    col_text: FnColText,
    finalize: FnFinalize,
}

unsafe fn load_sym<T>(module: *mut c_void, name: &str) -> Result<T, String> {
    let c_name = CString::new(name).map_err(|e| e.to_string())?;
    let ptr = unsafe { GetProcAddress(module, c_name.as_ptr()) };
    if ptr.is_null() {
        return Err(format!("winsqlite3.dll missing symbol {name}"));
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

impl SqliteApi {
    fn load() -> Result<Self, String> {
        let dll = CString::new("winsqlite3.dll").unwrap();
        let module = unsafe { LoadLibraryA(dll.as_ptr()) };
        if module.is_null() {
            return Err("Failed to load Windows built-in winsqlite3.dll".to_string());
        }
        unsafe {
            Ok(Self {
                open_v2: load_sym(module, "sqlite3_open_v2")?,
                close: load_sym(module, "sqlite3_close")?,
                exec: load_sym(module, "sqlite3_exec")?,
                prepare_v2: load_sym(module, "sqlite3_prepare_v2")?,
                bind_text: load_sym(module, "sqlite3_bind_text")?,
                bind_int64: load_sym(module, "sqlite3_bind_int64")?,
                step: load_sym(module, "sqlite3_step")?,
                col_int64: load_sym(module, "sqlite3_column_int64")?,
                col_double: load_sym(module, "sqlite3_column_double")?,
                col_text: load_sym(module, "sqlite3_column_text")?,
                finalize: load_sym(module, "sqlite3_finalize")?,
            })
        }
    }
}

#[derive(Debug, Clone)]
pub struct DbNode {
    pub id: i64,
    pub title: String,
    pub domain: String,
    pub summary: String,
    pub detail: String,
    pub score: f32,
}

#[derive(Debug, Clone)]
pub struct DbRetrieval {
    pub nodes: Vec<DbNode>,
    pub sentences: Vec<(i64, String, String, f32)>, // (node_id, title, clean_sentence, node_score)
    pub query_tokens: Vec<String>,
    pub unknown_ratio: f32,
    pub missing_entities: Vec<String>,
    pub total_nodes: i64,
}

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "for", "from", "had", "has", "have", "he", "her", "here",
    "him", "his", "how", "if", "in", "into", "is", "it", "its", "just", "know", "like",
    "me", "more", "my", "no", "not", "of", "on", "or", "our", "out", "please", "really",
    "say", "she", "should", "so", "some", "tell", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "thing", "think", "this", "those", "to", "too",
    "us", "very", "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your", "about", "explain", "define", "describe",
    "compare", "between", "difference", "connected", "related", "mean", "means", "works",
    "work", "happened", "happen", "actually", "true", "false", "right", "wrong", "also",
    "much", "many", "most", "other", "such", "only", "own", "same", "still", "both",
    "each", "few", "all", "any", "give", "talk", "chat", "ask", "hey", "hi", "hello",
    "without", "never", "cannot", "doesnt", "dont", "isnt", "wasnt", "didnt",
];

pub fn tokenize_clean(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            cur.push(ch.to_ascii_lowercase());
        } else if !cur.is_empty() {
            if cur.len() >= 2 && !STOPWORDS.contains(&cur.as_str()) {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 && !STOPWORDS.contains(&cur.as_str()) {
        out.push(cur);
    }
    out
}

fn is_clean_fact_sentence(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    s.len() >= 28
        && s.len() <= 210
        && !s.contains("==")
        && !s.contains("...")
        && !s.starts_with('-')
        && !s.starts_with('*')
        && !low.contains("may refer to")
        && !low.contains("can refer to")
        && !low.contains("disambiguation")
}

pub fn split_sentences(text: &str) -> Vec<String> {
    let norm = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = Vec::new();
    let mut start = 0usize;
    let bytes = norm.as_bytes();
    let n = bytes.len();
    for i in 0..n {
        let b = bytes[i];
        let is_end = (b == b'.' || b == b'!' || b == b'?')
            && (i + 1 == n || bytes[i + 1] == b' ');
        if is_end {
            let s = norm[start..=i].trim();
            if is_clean_fact_sentence(s) {
                out.push(s.to_string());
            }
            start = (i + 2).min(n);
        }
    }
    if start < n {
        let tail = norm[start..].trim();
        if is_clean_fact_sentence(tail) {
            out.push(tail.to_string());
        }
    }
    out
}

/// Extract salient proper-noun / rare entity / 4-digit year tokens from a user query for Boundary Brake verification.
pub fn extract_salient_entities(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    let words: Vec<&str> = query.split_whitespace().collect();
    for (idx, raw) in words.iter().enumerate() {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect();
        if cleaned.len() < 3 {
            continue;
        }
        let low = cleaned.to_ascii_lowercase();
        if STOPWORDS.contains(&low.as_str()) {
            continue;
        }
        // Specific 4-digit year (e.g. 2039, 2084) or hyphenated/numeric code (e.g. Zorblaxium-99)
        let is_year = cleaned.len() == 4 && cleaned.chars().all(|c| c.is_ascii_digit());
        let has_digit = cleaned.chars().any(|c| c.is_ascii_digit());
        // Mid-sentence capitalized proper noun (e.g. Blorptopia, Quixotius, Flargleblat, Marie, Curie, Sun)
        let is_mid_cap = idx > 0 && cleaned.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        if is_year || has_digit || is_mid_cap {
            // Strip trailing punctuation/hyphen parts for base check
            let base = low.split('-').next().unwrap_or(&low).to_string();
            if base.len() >= 3 && !STOPWORDS.contains(&base.as_str()) && !out.contains(&base) {
                out.push(base);
            }
        }
    }
    out
}

pub struct RustVitaDb {
    api: SqliteApi,
    db: *mut c_void,
    pub total_nodes: i64,
}

impl RustVitaDb {
    pub fn open_readonly<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let api = SqliteApi::load()?;
        let p_str = path.as_ref().to_string_lossy().to_string();
        let c_path = CString::new(p_str.clone()).map_err(|e| e.to_string())?;
        let mut db: *mut c_void = ptr::null_mut();
        let rc = unsafe { (api.open_v2)(c_path.as_ptr(), &mut db, SQLITE_OPEN_READONLY, ptr::null()) };
        if rc != SQLITE_OK || db.is_null() {
            return Err(format!("Failed to open .vita_db at {p_str} (rc={rc})"));
        }
        let pragma = CString::new("PRAGMA mmap_size=536870912; PRAGMA cache_size=-32000; PRAGMA query_only=ON;").unwrap();
        unsafe {
            (api.exec)(db, pragma.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut());
        }
        let mut inst = Self { api, db, total_nodes: 0 };
        inst.total_nodes = inst.count_nodes();
        Ok(inst)
    }

    fn count_nodes(&self) -> i64 {
        let sql = CString::new("SELECT COUNT(*) FROM nodes").unwrap();
        let mut stmt: *mut c_void = ptr::null_mut();
        unsafe {
            if (self.api.prepare_v2)(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) != SQLITE_OK {
                return 0;
            }
            let cnt = if (self.api.step)(stmt) == SQLITE_ROW {
                (self.api.col_int64)(stmt, 0)
            } else {
                0
            };
            (self.api.finalize)(stmt);
            cnt
        }
    }

    fn read_text(&self, stmt: *mut c_void, col: c_int) -> String {
        unsafe {
            let p = (self.api.col_text)(stmt, col);
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    fn fetch_exact_title(&self, title_lower: &str) -> Option<DbNode> {
        let sql = CString::new(
            "SELECT id, title, domain, summary, detail FROM nodes WHERE title_lower = ?1 LIMIT 1",
        )
        .unwrap();
        let c_t = CString::new(title_lower).ok()?;
        let mut stmt: *mut c_void = ptr::null_mut();
        unsafe {
            if (self.api.prepare_v2)(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) != SQLITE_OK {
                return None;
            }
            (self.api.bind_text)(stmt, 1, c_t.as_ptr(), -1, SQLITE_TRANSIENT);
            let res = if (self.api.step)(stmt) == SQLITE_ROW {
                Some(DbNode {
                    id: (self.api.col_int64)(stmt, 0),
                    title: self.read_text(stmt, 1),
                    domain: self.read_text(stmt, 2),
                    summary: self.read_text(stmt, 3),
                    detail: self.read_text(stmt, 4),
                    score: 20.0,
                })
            } else {
                None
            };
            (self.api.finalize)(stmt);
            res
        }
    }

    fn fetch_alias(&self, alias_lower: &str) -> Option<DbNode> {
        let sql = CString::new(
            "SELECT n.id, n.title, n.domain, n.summary, n.detail \
             FROM aliases a JOIN nodes n ON n.id = a.node_id \
             WHERE a.alias_lower = ?1 LIMIT 1",
        )
        .unwrap();
        let c_t = CString::new(alias_lower).ok()?;
        let mut stmt: *mut c_void = ptr::null_mut();
        unsafe {
            if (self.api.prepare_v2)(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) != SQLITE_OK {
                return None;
            }
            (self.api.bind_text)(stmt, 1, c_t.as_ptr(), -1, SQLITE_TRANSIENT);
            let res = if (self.api.step)(stmt) == SQLITE_ROW {
                Some(DbNode {
                    id: (self.api.col_int64)(stmt, 0),
                    title: self.read_text(stmt, 1),
                    domain: self.read_text(stmt, 2),
                    summary: self.read_text(stmt, 3),
                    detail: self.read_text(stmt, 4),
                    score: 16.0,
                })
            } else {
                None
            };
            (self.api.finalize)(stmt);
            res
        }
    }

    fn search_fts(&self, fts_query: &str, limit: i64, base_score: f32) -> Vec<DbNode> {
        let sql = CString::new(
            "SELECT n.id, n.title, n.domain, n.summary, n.detail, bm25(nodes_fts) \
             FROM nodes_fts JOIN nodes n ON n.id = nodes_fts.rowid \
             WHERE nodes_fts MATCH ?1 ORDER BY bm25(nodes_fts) LIMIT ?2",
        )
        .unwrap();
        let Ok(c_q) = CString::new(fts_query) else {
            return Vec::new();
        };
        let mut stmt: *mut c_void = ptr::null_mut();
        let mut out = Vec::new();
        unsafe {
            if (self.api.prepare_v2)(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) != SQLITE_OK {
                return out;
            }
            (self.api.bind_text)(stmt, 1, c_q.as_ptr(), -1, SQLITE_TRANSIENT);
            (self.api.bind_int64)(stmt, 2, limit);
            while (self.api.step)(stmt) == SQLITE_ROW {
                let bm = (self.api.col_double)(stmt, 5) as f32; // negative = better in FTS5
                out.push(DbNode {
                    id: (self.api.col_int64)(stmt, 0),
                    title: self.read_text(stmt, 1),
                    domain: self.read_text(stmt, 2),
                    summary: self.read_text(stmt, 3),
                    detail: self.read_text(stmt, 4),
                    score: base_score + (-bm).clamp(0.0, 8.0) * 0.5,
                });
            }
            (self.api.finalize)(stmt);
        }
        out
    }

    /// 1-hop semantic graph expansion from seed node IDs (used during System 2 grounding escalation!).
    pub fn expand_neighbors(&self, seed_ids: &[i64], limit: i64) -> Vec<DbNode> {
        let sql = CString::new(
            "SELECT n.id, n.title, n.domain, n.summary, n.detail, e.weight \
             FROM edges e JOIN nodes n ON n.id = e.dst \
             WHERE e.src = ?1 ORDER BY e.weight DESC LIMIT ?2",
        )
        .unwrap();
        let mut out = Vec::new();
        let mut seen: HashSet<i64> = seed_ids.iter().copied().collect();
        for &sid in seed_ids.iter().take(2) {
            let mut stmt: *mut c_void = ptr::null_mut();
            unsafe {
                if (self.api.prepare_v2)(self.db, sql.as_ptr(), -1, &mut stmt, ptr::null_mut()) != SQLITE_OK {
                    continue;
                }
                (self.api.bind_int64)(stmt, 1, sid);
                (self.api.bind_int64)(stmt, 2, limit);
                while (self.api.step)(stmt) == SQLITE_ROW {
                    let nid = (self.api.col_int64)(stmt, 0);
                    if seen.insert(nid) {
                        let w = (self.api.col_double)(stmt, 5) as f32;
                        out.push(DbNode {
                            id: nid,
                            title: self.read_text(stmt, 1),
                            domain: self.read_text(stmt, 2),
                            summary: self.read_text(stmt, 3),
                            detail: self.read_text(stmt, 4),
                            score: 3.0 + w,
                        });
                    }
                }
                (self.api.finalize)(stmt);
            }
        }
        out
    }

    pub fn query_facts(&self, query: &str, max_nodes: usize, escalate_graph: bool) -> DbRetrieval {
        let q_toks = tokenize_clean(query);
        let mut nodes: Vec<DbNode> = Vec::new();
        let mut seen: HashSet<i64> = HashSet::new();

        // 1. Exact phrase & bigram title/alias match
        if !q_toks.is_empty() {
            let phrase = q_toks.join(" ");
            if let Some(n) = self.fetch_exact_title(&phrase).or_else(|| self.fetch_alias(&phrase)) {
                if seen.insert(n.id) { nodes.push(n); }
            }
            for win in q_toks.windows(2) {
                let bg = format!("{} {}", win[0], win[1]);
                if let Some(n) = self.fetch_exact_title(&bg).or_else(|| self.fetch_alias(&bg)) {
                    if seen.insert(n.id) { nodes.push(n); }
                }
            }
            // Prioritize explicit capitalized entities (e.g. "Sun", "DNA", "Marie") + longest tokens
            for ent in extract_salient_entities(query) {
                if let Some(n) = self.fetch_exact_title(&ent).or_else(|| self.fetch_alias(&ent)) {
                    if seen.insert(n.id) { nodes.push(n); }
                }
            }
            let mut by_len = q_toks.clone();
            by_len.sort_by(|a, b| b.len().cmp(&a.len()));
            for tok in by_len.iter().take(6) {
                if tok.len() >= 3 {
                    if let Some(n) = self.fetch_exact_title(tok).or_else(|| self.fetch_alias(tok)) {
                        if seen.insert(n.id) { nodes.push(n); }
                    }
                }
            }
        }

        // 2. FTS5 Porter BM25 search (AND first for precision, then OR fallback)
        if !q_toks.is_empty() {
            let safe_toks: Vec<String> = q_toks
                .iter()
                .take(6)
                .map(|t| format!("\"{}\"", t.replace('"', "")))
                .collect();
            let and_q = safe_toks.join(" AND ");
            for n in self.search_fts(&and_q, max_nodes as i64, 6.0) {
                if seen.insert(n.id) { nodes.push(n); }
            }
            if nodes.len() < max_nodes {
                let or_q = safe_toks.join(" OR ");
                for n in self.search_fts(&or_q, max_nodes as i64, 3.0) {
                    if seen.insert(n.id) { nodes.push(n); }
                }
            }
        }

        // 3. Optional 1-hop graph expansion for System 2 escalation
        if escalate_graph && !nodes.is_empty() {
            let seeds: Vec<i64> = nodes.iter().take(2).map(|n| n.id).collect();
            for nb in self.expand_neighbors(&seeds, 3) {
                if seen.insert(nb.id) { nodes.push(nb); }
            }
        }

        nodes.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
        nodes.truncate(max_nodes);

        // Compute unknown_ratio: fraction of salient query tokens absent from retrieved titles + summaries
        let corpus_lower = nodes
            .iter()
            .map(|n| format!("{} {} {}", n.title, n.summary, n.detail))
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        let mut unknown = 0usize;
        for tok in &q_toks {
            if !corpus_lower.contains(tok.as_str()) {
                unknown += 1;
            }
        }
        let unknown_ratio = if q_toks.is_empty() {
            1.0
        } else {
            (unknown as f32) / (q_toks.len() as f32)
        };

        // Check whether EVERY salient proper noun / year / rare entity in the query exists in retrieved evidence
        let mut missing_entities = Vec::new();
        for ent in extract_salient_entities(query) {
            if !corpus_lower.contains(&ent) {
                missing_entities.push(ent);
            }
        }

        // Extract clean, deduplicated grounded sentences across top retrieved nodes
        let mut sentences = Vec::new();
        let mut seen_s = HashSet::new();
        for n in &nodes {
            let combined = if n.detail.is_empty() {
                n.summary.clone()
            } else {
                format!("{} {}", n.summary, n.detail)
            };
            let mut per_node = 0usize;
            for s in split_sentences(&combined) {
                let key = s.to_ascii_lowercase();
                if seen_s.insert(key) {
                    sentences.push((n.id, n.title.clone(), s, n.score));
                    per_node += 1;
                    if per_node >= 4 || sentences.len() >= 12 {
                        break;
                    }
                }
            }
            if sentences.len() >= 12 {
                break;
            }
        }

        DbRetrieval {
            nodes,
            sentences,
            query_tokens: q_toks,
            unknown_ratio,
            missing_entities,
            total_nodes: self.total_nodes,
        }
    }
}

impl Drop for RustVitaDb {
    fn drop(&mut self) {
        if !self.db.is_null() {
            unsafe {
                (self.api.close)(self.db);
            }
            self.db = ptr::null_mut();
        }
    }
}
