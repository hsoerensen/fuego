//! The parts of a prompt pass, product by product: a dense weight multiplies the rows of every piece before the next
//! weight is read, so that it can still be in the GPU's cache for the later pieces. The calls and their bytes are
//! those of one piece after another; only the order differs. After `Drama3Runner::join_prompts` one BF16 product takes the
//! rows of all pieces.

use super::*;

impl Drama3Batch {
    /// One dense product for the rows of each piece, one after another. cuBLASLt rounds by the number of rows, so each
    /// piece has its own product, and gets the numbers it gets alone. Joined products round the same for every number of
    /// rows; the FP32 ones are never joined, because the algorithm for many rows is less precise there.
    fn dense(&self, w: &DeviceBuf, x: *const c_void, y: *mut c_void, f32_out: bool, (m, k): (usize, usize), parts: &[usize]) {
        let (r, out) = (&self.runner, m * if f32_out { 4 } else { 2 });
        if r.products.joined && !f32_out {
            return r.products.linear(w, x, y, m, k, parts.iter().sum());
        }
        parts.iter().fold(0, |first, &n| {
            let (x, y) = (past(x as *mut c_void, first * k * 2), past(y, first * out));
            if f32_out { r.linear_f32(w, x, y, m, k, n) } else { r.products.linear(w, x, y, m, k, n) }
            first + n
        });
    }

    /// `Drama3Runner::swiglu` for all pieces.
    fn joined_swiglu(&self, m: &SwiGlu, x: *const c_void, y: *mut c_void, parts: &[usize]) {
        let (r, s, n) = (&self.runner, &self.runner.s, parts.iter().sum::<usize>());
        self.dense(&m.gate, x, s.wide_a.ptr, false, (m.width, H), parts);
        self.dense(&m.up, x, s.wide_b.ptr, false, (m.width, H), parts);
        unsafe { spark_launch_swiglu(s.wide_a.ptr, s.wide_b.ptr, s.wide_a.ptr, (n * m.width) as i32, r.stream) };
        self.dense(&m.down, s.wide_a.ptr, y, false, (H, m.width), parts);
    }

    /// `Drama3Runner::full_attention` for all pieces; those without a place have left. `share` runs for each
    /// piece after its attention, before that of the next one.
    #[allow(clippy::too_many_arguments)]
    fn joined_attention(
        &self, a: &FullAttention, index: usize, rope: &DeviceBuf, (stride, gate, interleaved): (i32, i32, bool),
        places: &[Option<(*mut c_void, *const i32)>], share: &dyn Fn(usize), h: *mut c_void, parts: &[usize],
    ) {
        let (r, s, n, cache) = (&self.runner, &self.runner.s, parts.iter().sum::<usize>(), self.runner.max_seq * KV_ROW);
        self.dense(&a.proj, s.normed.ptr, s.wide_a.ptr, false, (PROJ, H), parts);
        let mut first = 0;
        for (i, (place, &rows)) in places.iter().zip(parts).enumerate() {
            let (proj, out) = (at(&s.wide_a, first * PROJ * 2), at(&s.wide_b, first * ATTN * 2));
            first += rows;
            let Some((kv, pos)) = *place else {
                clear_later(r, out, rows * ATTN * 2);
                continue;
            };
            let (k, v) = (past(kv, 2 * index * cache), past(kv, (2 * index + 1) * cache));
            unsafe {
                fuego_launch_d3_qk_norm_rope(
                    proj, a.q_norm.ptr, a.k_norm.ptr, rope.ptr as *const f32, k, v, pos, rows as i32, stride, interleaved as i32, r.cfg.eps, r.stream,
                );
                fuego_launch_d3_attention(proj, k, v, out, pos, rows as i32, stride, gate, r.stream);
            }
            share(i);
        }
        self.dense(&a.o, s.wide_b.ptr, s.out.ptr, false, (H, ATTN), parts);
        r.add(h, &s.out, n);
    }

    /// The part of layer `pass.next`.
    pub(super) fn joined_layer(&self, kind: usize, pass: &PromptPass, layer: &Layer, place: &dyn Fn(usize, &Piece) -> Place) {
        let (r, s, x, l) = (&self.runner, &self.runner.s, self.prompts[kind].x.ptr, pass.next);
        let parts = pass.shared();
        let linear = r.cfg.linear_layers[..l].iter().filter(|&&l| l).count();
        let n: usize = parts.iter().sum();
        let (joined, single) = pass.pieces.split_at(parts.len());
        let caches = 2 * (l - linear)..2 * (l - linear) + 2;
        if n > 0 {
            r.rms_norm(x, &layer.attn_norm, s.normed.ptr, n);
            match &layer.attn {
                Attention::Linear(a) => {
                    let nx = s.normed.ptr;
                    self.dense(&a.qkv, nx, s.wide_a.ptr, false, (LINEAR_QKV, H), &parts);
                    self.dense(&a.a, nx, s.small_a.ptr, false, (LINEAR_HEADS, H), &parts);
                    self.dense(&a.b, nx, s.small_b.ptr, false, (LINEAR_HEADS, H), &parts);
                    // In order: the text of a line goes on from the state its voice leaves.
                    for (i, p) in joined.iter().enumerate() {
                        let row = |b: &DeviceBuf, width: usize| at(b, p.first * width * 2);
                        if p.gone {
                            clear_later(r, row(&s.wide_c, LINEAR_V), p.rows * LINEAR_V * 2);
                            continue;
                        }
                        let to = place(i, p);
                        let (state, conv) = (past(to.linear, linear * GDN_STATE), past(to.conv, linear * CONV_STATE));
                        unsafe {
                            fuego_launch_d3_conv(row(&s.wide_a, LINEAR_QKV), a.conv.ptr, conv, row(&s.wide_b, LINEAR_QKV), p.rows as i32, r.stream);
                            fuego_launch_d3_gdn(
                                row(&s.wide_b, LINEAR_QKV), row(&s.small_b, LINEAR_HEADS), row(&s.small_a, LINEAR_HEADS), a.a_log.ptr, a.dt_bias.ptr,
                                state as *mut f32, row(&s.wide_c, LINEAR_V), p.rows as i32, r.stream,
                            );
                        }
                        self.share_linear(p, linear);
                    }
                    self.dense(&a.z, nx, s.wide_a.ptr, false, (LINEAR_V, H), &parts);
                    unsafe { fuego_launch_d3_gated_norm(s.wide_c.ptr, s.wide_a.ptr, a.norm.ptr, s.wide_b.ptr, n as i32, r.cfg.eps, r.stream) };
                    self.dense(&a.o, s.wide_b.ptr, s.out.ptr, false, (H, LINEAR_V), &parts);
                    r.add(x, &s.out, n);
                }
                Attention::Full(a) => {
                    let places: Vec<_> = joined.iter().enumerate().map(|(i, p)| (!p.gone).then(|| { let to = place(i, p); (to.kv, to.pos) })).collect();
                    self.joined_attention(a, l - linear, &r.text_rope, TEXT_LAYOUT, &places, &|i| self.share_caches(&joined[i], caches.clone()), x, &parts);
                }
            }
            let e = &layer.experts;
            r.rms_norm(x, &layer.mlp_norm, s.normed.ptr, n);
            self.dense(&e.router, s.normed.ptr, s.router.ptr, true, (EXPERTS, H), &parts);
            r.routed_experts(e, n);
            self.joined_swiglu(&e.shared, s.normed.ptr, s.wide_c.ptr, &parts);
            self.dense(&e.shared_gate, s.normed.ptr, s.small_a.ptr, true, (1, H), &parts);
            r.expert_sum(n);
            r.add(x, &s.out, n);
        }
        // Single rows have the packed products, which do not depend on the others.
        for (i, p) in single.iter().enumerate().filter(|(_, p)| !p.gone) {
            let h = self.prompt_row(kind, p);
            r.attention_block(&place(parts.len() + i, p), l, (linear, l - linear), h, h, 1);
            match &layer.attn {
                Attention::Linear(_) => self.share_linear(p, linear),
                Attention::Full(_) => self.share_caches(p, caches.clone()),
            }
            r.expert_block(l, h, h, 1);
        }
        if l + 1 == r.layers.len() {
            r.rms_norm(x, &r.norm, x, pass.rows());
        }
    }

    /// The towers of all pieces, in the place of the first one.
    pub(super) fn joined_towers(&self, kind: usize, pass: &PromptPass, place: &dyn Fn(usize, &Piece) -> Place) {
        let (r, s, tx) = (&self.runner, &self.runner.s, self.runner.s.tower_x.ptr);
        let pieces: Vec<(usize, &Piece)> = pass.pieces.iter().enumerate().filter(|(_, p)| !p.gone).collect();
        let parts: Vec<usize> = pieces.iter().map(|(_, p)| p.rows - p.skip).collect();
        let firsts: Vec<usize> = parts.iter().scan(0, |sum, n| { let first = *sum; *sum += n; Some(first) }).collect();
        let n: usize = parts.iter().sum();
        for ((_, p), (&first, &rows)) in pieces.iter().zip(firsts.iter().zip(&parts)) {
            let (last, row, from) = (at(&self.hidden, p.slot * H * 2), self.prompt_row(kind, p), past(tx, first * H * 2));
            if p.skip == 0 {
                r.copy(from, last, H * 2);
            }
            let own = 1 - p.skip;
            r.copy(past(from, own * H * 2), row, (rows - own) * H * 2);
            // At once, because the texts of the lines of a voice, which come later, begin with it.
            for slot in p.lines() {
                r.copy(at(&self.hidden, slot * H * 2), past(row, (p.rows - 1) * H * 2), H * 2);
            }
            if let Some(voice) = &p.voice {
                r.copy(voice.hidden.ptr, last, H * 2);
            }
            let extra = at(&s.tower_extra, first * H * 2);
            unsafe { fuego_launch_d3_shared_input(self.prompt_frame(kind, p, p.skip), r.books.ptr, extra, rows as i32, r.cfg.semantic_begin, r.stream) };
        }
        let places: Vec<_> = pieces.iter().map(|&(i, p)| { let to = place(i, p); Some((to.kv, to.tower_pos)) }).collect();
        let full = r.cfg.linear_layers.iter().filter(|&&l| !l).count();
        for (i, l) in r.tower.iter().enumerate() {
            let col = 1 + i.saturating_sub(SHARED_LAYERS);
            for ((_, p), (&first, &rows)) in pieces.iter().zip(firsts.iter().zip(&parts)) {
                let extra = if i == 0 { at(&s.tower_extra, first * H * 2) as *const c_void } else { std::ptr::null() };
                let (labels, out) = (self.prompt_frame(kind, p, p.skip + 1), at(&s.tower_e, first * H * 2));
                unsafe { fuego_launch_d3_tower_embed(labels, l.codes.ptr, extra, out, rows as i32, col as i32, r.cfg.semantic_begin, r.stream) };
            }
            r.rms_norm(s.tower_e.ptr, &l.code_norm, s.normed.ptr, n);
            r.rms_norm(tx, &l.hidden_norm, s.out.ptr, n);
            unsafe { fuego_launch_d3_concat(s.normed.ptr, s.out.ptr, s.wide_a.ptr, n as i32, r.stream) };
            self.dense(&l.mix, s.wide_a.ptr, tx, false, (H, 2 * H), &parts);
            r.rms_norm(tx, &l.attn_norm, s.normed.ptr, n);
            self.joined_attention(&l.attn, full + i, &r.tower_rope, TOWER_LAYOUT, &places, &|k| self.share_caches(pieces[k].1, 2 * (full + i)..2 * (full + i) + 2), tx, &parts);
            if i + 1 == TOWER_LAYERS {
                break; // Prompts need only the keys and values of the last layer. Nobody reads its output.
            }
            r.rms_norm(tx, &l.mlp_norm, s.normed.ptr, n);
            self.joined_swiglu(&l.mlp, s.normed.ptr, s.out.ptr, &parts);
            r.add(tx, &s.out, n);
            r.rms_norm(tx, &l.out_norm, tx, n);
        }
    }
}

/// Zeros in the order of the runner's stream, for the rows of a line that has left.
fn clear_later(r: &Drama3Runner, ptr: *mut c_void, bytes: usize) {
    let rc = unsafe { fuego_codec_clear(ptr, bytes as i64, r.stream) };
    assert_eq!(rc, 0, "cudaMemsetAsync failed: {rc}");
}
