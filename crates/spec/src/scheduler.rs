//! SpecSched: Agent-Aware Critical-Path Speculation Scheduler (`arXiv:2612.19820` inspired).
//!
//! Dynamically splits a fixed target verification budget (`budget = 16` tokens per forward pass)
//! across `C` active concurrent agent requests (`1..=8`):
//! - Critical-path / latency-sensitive agent receives a DFlash2 speculative block (`k_spec` tokens)
//!   packed at indices `0..k_spec` of the batch.
//! - Remaining `C - 1` active background agents piggyback 1 token each in the EXACT SAME 30B weight pass!
//! - When `C == 1`, the sole request gets the full `T = 16` DFlash2 block.

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AgentPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3,
}

impl AgentPriority {
    pub fn parse_str(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "critical" | "urgent" | "interactive" => Self::Critical,
            "high" => Self::High,
            "low" | "background" | "batch" => Self::Low,
            _ => Self::Normal,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ActiveSeqMeta {
    pub slot_id: usize,
    pub priority: AgentPriority,
    pub remaining_est: usize,
    pub tokens_generated: usize,
    pub waited_steps: usize,
    pub use_spec: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepPlan {
    /// Optional slot chosen to receive DFlash2 speculation in this step (`k_spec` tokens at batch indices `0..k_spec`).
    pub spec_slot: Option<usize>,
    /// Number of tokens allocated to `spec_slot` (anchor + `k_spec - 1` drafted tokens; max 16).
    pub spec_width: usize,
    /// Other active slots advancing 1 AR token each in the same forward pass.
    pub piggyback_slots: Vec<usize>,
}

/// Choose the optimal token budget allocation for the next forward pass across all active requests.
/// Maximizes critical-path progress (SpecSched) while keeping aggregate batch throughput high and starvation-free.
pub fn plan_spec_step(active: &[ActiveSeqMeta], token_budget: usize) -> StepPlan {
    if active.is_empty() {
        return StepPlan {
            spec_slot: None,
            spec_width: 0,
            piggyback_slots: Vec::new(),
        };
    }

    if active.len() == 1 {
        let s = &active[0];
        if s.use_spec && token_budget >= 2 {
            return StepPlan {
                spec_slot: Some(s.slot_id),
                spec_width: token_budget.min(16),
                piggyback_slots: Vec::new(),
            };
        }
        return StepPlan {
            spec_slot: None,
            spec_width: 0,
            piggyback_slots: vec![s.slot_id],
        };
    }

    // Score each spec-eligible sequence:
    // 1. Higher explicit AgentPriority (Critical > High > Normal > Low) wins first.
    // 2. Among equal priority, Shortest-Remaining-Processing-Time (SRPT) reduces workflow makespan!
    // 3. Anti-starvation aging bonus so no normal sequence waits forever.
    let best_spec = active
        .iter()
        .filter(|s| s.use_spec)
        .max_by(|a, b| {
            let score = |x: &ActiveSeqMeta| -> (u8, usize, usize) {
                let prio = x.priority as u8;
                // Prefer fewer remaining tokens (SRPT) + mild aging
                let srpt = 100_000usize.saturating_sub(x.remaining_est) + x.waited_steps * 4;
                (prio, srpt, x.slot_id)
            };
            score(a).cmp(&score(b))
        });

    let Some(winner) = best_spec else {
        return StepPlan {
            spec_slot: None,
            spec_width: 0,
            piggyback_slots: active.iter().take(token_budget).map(|s| s.slot_id).collect(),
        };
    };

    let others: Vec<usize> = active
        .iter()
        .filter(|s| s.slot_id != winner.slot_id)
        .take(token_budget.saturating_sub(2))
        .map(|s| s.slot_id)
        .collect();

    // Allocate all remaining budget in the T=16 pass to the critical-path winner!
    // e.g. C=4 -> winner gets k=13 spec tokens + 3 piggyback AR tokens = 16 total in ONE weight read!
    // e.g. C=8 -> winner gets k=9 spec tokens + 7 piggyback AR tokens = 16 total in ONE weight read!
    let spec_width = token_budget.saturating_sub(others.len()).clamp(2, 16);

    StepPlan {
        spec_slot: Some(winner.slot_id),
        spec_width,
        piggyback_slots: others,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_specsched_critical_path_wins_and_piggybacks() {
        let seqs = vec![
            ActiveSeqMeta { slot_id: 0, priority: AgentPriority::Low, remaining_est: 200, tokens_generated: 10, waited_steps: 0, use_spec: true },
            ActiveSeqMeta { slot_id: 1, priority: AgentPriority::Critical, remaining_est: 150, tokens_generated: 5, waited_steps: 0, use_spec: true },
            ActiveSeqMeta { slot_id: 2, priority: AgentPriority::Normal, remaining_est: 100, tokens_generated: 20, waited_steps: 0, use_spec: true },
            ActiveSeqMeta { slot_id: 3, priority: AgentPriority::Normal, remaining_est: 250, tokens_generated: 0, waited_steps: 0, use_spec: true },
        ];
        let plan = plan_spec_step(&seqs, 16);
        assert_eq!(plan.spec_slot, Some(1));
        assert_eq!(plan.spec_width, 13);
        assert_eq!(plan.piggyback_slots, vec![0, 2, 3]);
    }

    #[test]
    fn test_specsched_srpt_tiebreak() {
        let seqs = vec![
            ActiveSeqMeta { slot_id: 0, priority: AgentPriority::Normal, remaining_est: 300, tokens_generated: 0, waited_steps: 0, use_spec: true },
            ActiveSeqMeta { slot_id: 1, priority: AgentPriority::Normal, remaining_est: 40, tokens_generated: 50, waited_steps: 0, use_spec: true },
        ];
        let plan = plan_spec_step(&seqs, 16);
        assert_eq!(plan.spec_slot, Some(1));
        assert_eq!(plan.spec_width, 15);
        assert_eq!(plan.piggyback_slots, vec![0]);
    }
}
