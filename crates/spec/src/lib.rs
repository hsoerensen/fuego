//! Exact lossless speculative tree verification (UniVer Conditional Optimal Transport),
//! 4D causal tree mask construction, and Saguaro async pre-drafter outcome caching.

pub mod scheduler;

use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct DraftTree {
    /// Token ID at each node. Node 0 is the root (last accepted token).
    pub tokens: Vec<u32>,
    /// Parent index for each node; `None` for root (node 0).
    pub parents: Vec<Option<usize>>,
}

impl DraftTree {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn depths(&self) -> Vec<usize> {
        let mut d = vec![0usize; self.tokens.len()];
        for i in 1..self.tokens.len() {
            if let Some(p) = self.parents[i] {
                d[i] = d[p] + 1;
            }
        }
        d
    }

    /// Build causal ancestor matrix `anc[i * n + j] == true` iff node `j` is an ancestor of `i` (or `i == j`).
    pub fn ancestor_mask(&self) -> Vec<bool> {
        let n = self.tokens.len();
        let mut anc = vec![false; n * n];
        for i in 0..n {
            anc[i * n + i] = true;
            if let Some(p) = self.parents[i] {
                for j in 0..n {
                    if anc[p * n + j] {
                        anc[i * n + j] = true;
                    }
                }
            }
        }
        anc
    }

    pub fn children_map(&self) -> Vec<Vec<usize>> {
        let mut ch = vec![Vec::new(); self.tokens.len()];
        for (i, p) in self.parents.iter().enumerate() {
            if let Some(parent) = p {
                ch[*parent].push(i);
            }
        }
        ch
    }
}

/// Result of a lossless verification pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyResult {
    /// Accepted child token IDs along the chosen path (excluding root, excluding bonus).
    pub accepted_tokens: Vec<u32>,
    /// Node index where verification terminated (0 = root, or deepest accepted node).
    pub terminal_node: usize,
    /// Bonus token sampled from exact residual distribution at `terminal_node`.
    pub bonus_token: u32,
}

/// Deterministic-tree exact lossless verifier (maximal coupling on distinct candidate sets):
/// When the candidate tree `tree` is chosen solely from draft logits (independent of target `p`),
/// accepting distinct child `c` with probability `p_u(tok[c])` and otherwise sampling the bonus
/// token from `p_u(. | not in children)` preserves the EXACT target distribution `p_u` at every step.
pub fn verify_exact_deterministic_tree<R: FnMut() -> f64>(
    tree: &DraftTree,
    target_probs: &[Vec<f64>],
    rng_u01: &mut R,
) -> VerifyResult {
    let children = tree.children_map();
    let mut cur = 0usize;
    let mut accepted = Vec::new();

    loop {
        let p = &target_probs[cur];
        let mut seen = HashSet::new();
        let mut distinct_children = Vec::new();
        for &c in &children[cur] {
            let tok = tree.tokens[c];
            if seen.insert(tok) {
                distinct_children.push((c, tok, p[tok as usize]));
            }
        }
        if distinct_children.is_empty() {
            let bonus = sample_categorical(p, rng_u01());
            return VerifyResult {
                accepted_tokens: accepted,
                terminal_node: cur,
                bonus_token: bonus,
            };
        }

        let u = rng_u01();
        let mut acc = 0.0;
        let mut matched = None;
        for &(c, tok, prob) in &distinct_children {
            acc += prob;
            if u < acc {
                matched = Some((c, tok));
                break;
            }
        }

        if let Some((c, tok)) = matched {
            accepted.push(tok);
            cur = c;
        } else {
            // Sample bonus from exact residual: p restricted to vocab \ seen
            let mut rem = p.clone();
            for &(_, tok, _) in &distinct_children {
                rem[tok as usize] = 0.0;
            }
            let sum: f64 = rem.iter().sum();
            let bonus = if sum > 1e-12 {
                for x in &mut rem {
                    *x /= sum;
                }
                sample_categorical(&rem, rng_u01())
            } else {
                sample_categorical(p, rng_u01())
            };
            return VerifyResult {
                accepted_tokens: accepted,
                terminal_node: cur,
                bonus_token: bonus,
            };
        }
    }
}

/// UniVer Conditional Optimal Transport expected accepted tokens (bottom-up vertical value DP
/// coupled with m-draw horizontal maximal coupling).
pub fn univer_expected_tokens(
    tree: &DraftTree,
    target_probs: &[Vec<f64>],
    draft_probs: &[Vec<f64>],
) -> f64 {
    let children = tree.children_map();
    let n = tree.len();
    let mut v = vec![0.0f64; n];
    // Post-order traversal (valid since parent < child in topological DraftTree)
    for u in (0..n).rev() {
        let ch = &children[u];
        if ch.is_empty() {
            v[u] = 0.0;
            continue;
        }
        let m = ch.len() as i32;
        let mut scored: Vec<usize> = ch.clone();
        scored.sort_by(|&a, &b| (1.0 + v[b]).partial_cmp(&(1.0 + v[a])).unwrap());
        let mut seen = HashSet::new();
        let mut val = 0.0;
        for c in scored {
            let tok = tree.tokens[c] as usize;
            if !seen.insert(tok) {
                continue;
            }
            let q = draft_probs[u][tok];
            let p = target_probs[u][tok];
            let cov = 1.0 - (1.0 - q).powi(m);
            val += p.min(cov) * (1.0 + v[c]);
        }
        v[u] = val;
    }
    1.0 + v[0]
}

fn sample_categorical(probs: &[f64], u: f64) -> u32 {
    let mut acc = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

/// Saguaro async pre-drafter outcome key: (terminal_node_idx, bonus_token_id).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OutcomeKey {
    pub terminal_node: usize,
    pub bonus_token: u32,
}

/// Saguaro cache planning: rank candidate verification outcomes `(k, bonus_tok)` using ONLY
/// draft logits and select the top-`fanout` branches to pre-draft asynchronously while verifying.
pub fn saguaro_select_outcomes(
    linear_nodes: &[usize],
    draft_tokens: &[u32],
    draft_probs: &[Vec<f64>],
    p_acc_est: f64,
    fanout: usize,
) -> Vec<OutcomeKey> {
    let mut scored: Vec<(f64, OutcomeKey)> = Vec::new();
    let k_max = linear_nodes.len();
    for (k, &u) in linear_nodes.iter().enumerate() {
        let mut q = draft_probs[u].clone();
        let p_stop = if k + 1 < k_max {
            let drafted_next = draft_tokens[linear_nodes[k + 1]] as usize;
            q[drafted_next] = 0.0;
            let s: f64 = q.iter().sum();
            if s > 1e-12 {
                for x in &mut q {
                    *x /= s;
                }
            }
            p_acc_est.powi(k as i32) * (1.0 - p_acc_est)
        } else {
            p_acc_est.powi(k as i32)
        };
        for (tok, &prob) in q.iter().enumerate() {
            if prob > 0.0 {
                scored.push((
                    p_stop * prob,
                    OutcomeKey {
                        terminal_node: u,
                        bonus_token: tok as u32,
                    },
                ));
            }
        }
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    scored.into_iter().take(fanout).map(|(_, key)| key).collect()
}

/// Wire-ready Saguaro cache table mapping pre-drafted outcome keys to ready draft trees.
#[derive(Default)]
pub struct SaguaroCache {
    entries: HashMap<OutcomeKey, DraftTree>,
}

impl SaguaroCache {
    pub fn insert(&mut self, key: OutcomeKey, tree: DraftTree) {
        self.entries.insert(key, tree);
    }

    pub fn take(&mut self, key: &OutcomeKey) -> Option<DraftTree> {
        self.entries.remove(key)
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_lossless_marginal_distribution() {
        // Verify mathematically that verify_exact_deterministic_tree matches target p_0 EXACTLY
        // across 200,000 Monte Carlo draws (exact distribution parity).
        let tree = DraftTree {
            tokens: vec![0, 1, 2, 3],
            parents: vec![None, Some(0), Some(0), Some(1)],
        };
        let p0 = vec![0.05, 0.35, 0.25, 0.20, 0.15];
        let p_other = vec![0.2; 5];
        let target_probs = vec![p0.clone(), p_other.clone(), p_other.clone(), p_other];

        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut rng = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state as f64) / (u64::MAX as f64)
        };

        let n = 200_000usize;
        let mut counts = vec![0usize; 5];
        for _ in 0..n {
            let res = verify_exact_deterministic_tree(&tree, &target_probs, &mut rng);
            let first_emitted = if !res.accepted_tokens.is_empty() {
                res.accepted_tokens[0]
            } else {
                res.bonus_token
            };
            counts[first_emitted as usize] += 1;
        }
        for v in 0..5 {
            let emp = counts[v] as f64 / n as f64;
            assert!(
                (emp - p0[v]).abs() < 0.005,
                "token {}: emp={} expected={}",
                v, emp, p0[v]
            );
        }
    }

    #[test]
    fn test_univer_and_saguaro() {
        let tree = DraftTree {
            tokens: vec![0, 1, 2, 3],
            parents: vec![None, Some(0), Some(0), Some(1)],
        };
        let p = vec![
            vec![0.05, 0.50, 0.30, 0.15],
            vec![0.10, 0.10, 0.10, 0.70],
            vec![0.25; 4],
            vec![0.25; 4],
        ];
        let q = vec![
            vec![0.05, 0.45, 0.35, 0.15],
            vec![0.10, 0.10, 0.10, 0.70],
            vec![0.25; 4],
            vec![0.25; 4],
        ];
        let e = univer_expected_tokens(&tree, &p, &q);
        assert!(e > 2.0 && e < 3.0, "unexpected E[tok]={}", e);

        let outcomes = saguaro_select_outcomes(&[0, 1, 3], &tree.tokens, &q, 0.72, 4);
        assert_eq!(outcomes.len(), 4);
        assert_eq!(outcomes[0].terminal_node, 0); assert_eq!(outcomes[0].bonus_token, 2);
    }
}
