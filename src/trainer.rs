use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::f64::consts::PI;
use std::time::Instant;

const MAX_INPUT_BYTES: usize = 256 * 1024;
const MAX_MLP_ROWS: usize = 4096;
const MAX_MLP_FEATURES: usize = 256;
const MAX_MLP_CLASSES: usize = 64;
const MAX_GEN_TOKENS: usize = 4096;
const LN_EPS: f64 = 1e-5;
const ADAM_BETA1: f64 = 0.9;
const ADAM_BETA2: f64 = 0.999;
const ADAM_EPS: f64 = 1e-8;
const GRAD_CLIP_NORM: f64 = 1.0;

pub const TINYGPT_FORMAT: &str = "neuralforge-tinygpt-v1";
pub const MLP_FORMAT: &str = "neuralforge-mlp-v1";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct GptConfig {
    pub dim: usize,
    pub layers: usize,
    pub heads: usize,
    pub block_size: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub val_split: f64,
    pub seed: u64,
    pub warmup_steps: usize,
}

impl Default for GptConfig {
    fn default() -> Self {
        Self {
            dim: 48,
            layers: 2,
            heads: 4,
            block_size: 48,
            steps: 120,
            batch_size: 8,
            lr: 0.005,
            weight_decay: 0.01,
            val_split: 0.1,
            seed: 42,
            warmup_steps: 10,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct MlpConfig {
    pub hidden_dims: Vec<usize>,
    pub activation: String,
    pub task: String,
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub weight_decay: f64,
    pub val_split: f64,
    pub seed: u64,
}

impl Default for MlpConfig {
    fn default() -> Self {
        Self {
            hidden_dims: vec![32, 16],
            activation: "gelu".to_string(),
            task: "regression".to_string(),
            steps: 150,
            batch_size: 16,
            lr: 0.01,
            weight_decay: 0.001,
            val_split: 0.2,
            seed: 42,
        }
    }
}

struct Rng64(u64);

impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        (self.next_u64() % (upper as u64)) as usize
    }

    fn normal(&mut self, std: f64) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        z * std
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LinearWeights {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f64>,
    b: Vec<f64>,
}

impl LinearWeights {
    fn new_normal(in_dim: usize, out_dim: usize, std: f64, rng: &mut Rng64) -> Self {
        let w = (0..in_dim * out_dim).map(|_| rng.normal(std)).collect();
        let b = vec![0.0; out_dim];
        Self {
            in_dim,
            out_dim,
            w,
            b,
        }
    }

    fn validate(&self, expected_in: usize, expected_out: usize, label: &str) -> Result<(), String> {
        if self.in_dim != expected_in || self.out_dim != expected_out {
            return Err(format!("{label}: unexpected linear shape"));
        }
        if self.w.len() != expected_in * expected_out || self.b.len() != expected_out {
            return Err(format!("{label}: weight buffer length mismatch"));
        }
        if !self.w.iter().chain(self.b.iter()).all(|x| x.is_finite()) {
            return Err(format!("{label}: non-finite weight"));
        }
        Ok(())
    }
}

struct LinearGrad {
    dw: Vec<f64>,
    db: Vec<f64>,
    mw: Vec<f64>,
    vw: Vec<f64>,
    mb: Vec<f64>,
    vb: Vec<f64>,
}

impl LinearGrad {
    fn new(in_dim: usize, out_dim: usize) -> Self {
        let n_w = in_dim * out_dim;
        Self {
            dw: vec![0.0; n_w],
            db: vec![0.0; out_dim],
            mw: vec![0.0; n_w],
            vw: vec![0.0; n_w],
            mb: vec![0.0; out_dim],
            vb: vec![0.0; out_dim],
        }
    }

    fn grad_sq(&self) -> f64 {
        sum_sq(&self.dw) + sum_sq(&self.db)
    }

    fn scale_grad(&mut self, factor: f64) {
        scale_slice(&mut self.dw, factor);
        scale_slice(&mut self.db, factor);
    }

    fn zero_grad(&mut self) {
        self.dw.fill(0.0);
        self.db.fill(0.0);
    }

    fn step_adamw(&mut self, weights: &mut LinearWeights, lr: f64, wd: f64, bc1: f64, bc2: f64) {
        adamw_update_slice(
            &mut weights.w,
            &mut self.dw,
            &mut self.mw,
            &mut self.vw,
            lr,
            wd,
            bc1,
            bc2,
        );
        adamw_update_slice(
            &mut weights.b,
            &mut self.db,
            &mut self.mb,
            &mut self.vb,
            lr,
            0.0,
            bc1,
            bc2,
        );
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LayerNormWeights {
    gamma: Vec<f64>,
    beta: Vec<f64>,
}

impl LayerNormWeights {
    fn new(dim: usize) -> Self {
        Self {
            gamma: vec![1.0; dim],
            beta: vec![0.0; dim],
        }
    }

    fn validate(&self, dim: usize, label: &str) -> Result<(), String> {
        if self.gamma.len() != dim || self.beta.len() != dim {
            return Err(format!("{label}: LayerNorm length mismatch"));
        }
        if !self
            .gamma
            .iter()
            .chain(self.beta.iter())
            .all(|x| x.is_finite())
        {
            return Err(format!("{label}: non-finite LayerNorm parameter"));
        }
        Ok(())
    }
}

struct LayerNormGrad {
    dgamma: Vec<f64>,
    dbeta: Vec<f64>,
    mgamma: Vec<f64>,
    vgamma: Vec<f64>,
    mbeta: Vec<f64>,
    vbeta: Vec<f64>,
}

impl LayerNormGrad {
    fn new(dim: usize) -> Self {
        Self {
            dgamma: vec![0.0; dim],
            dbeta: vec![0.0; dim],
            mgamma: vec![0.0; dim],
            vgamma: vec![0.0; dim],
            mbeta: vec![0.0; dim],
            vbeta: vec![0.0; dim],
        }
    }

    fn grad_sq(&self) -> f64 {
        sum_sq(&self.dgamma) + sum_sq(&self.dbeta)
    }

    fn scale_grad(&mut self, factor: f64) {
        scale_slice(&mut self.dgamma, factor);
        scale_slice(&mut self.dbeta, factor);
    }

    fn zero_grad(&mut self) {
        self.dgamma.fill(0.0);
        self.dbeta.fill(0.0);
    }

    fn step_adamw(&mut self, weights: &mut LayerNormWeights, lr: f64, bc1: f64, bc2: f64) {
        adamw_update_slice(
            &mut weights.gamma,
            &mut self.dgamma,
            &mut self.mgamma,
            &mut self.vgamma,
            lr,
            0.0,
            bc1,
            bc2,
        );
        adamw_update_slice(
            &mut weights.beta,
            &mut self.dbeta,
            &mut self.mbeta,
            &mut self.vbeta,
            lr,
            0.0,
            bc1,
            bc2,
        );
    }
}

struct ArrayGrad {
    grad: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl ArrayGrad {
    fn new(len: usize) -> Self {
        Self {
            grad: vec![0.0; len],
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    fn grad_sq(&self) -> f64 {
        sum_sq(&self.grad)
    }

    fn scale_grad(&mut self, factor: f64) {
        scale_slice(&mut self.grad, factor);
    }

    fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    fn step_adamw(&mut self, data: &mut [f64], lr: f64, wd: f64, bc1: f64, bc2: f64) {
        adamw_update_slice(
            data,
            &mut self.grad,
            &mut self.m,
            &mut self.v,
            lr,
            wd,
            bc1,
            bc2,
        );
    }
}

fn sum_sq(xs: &[f64]) -> f64 {
    xs.iter().map(|&x| x * x).sum()
}

fn scale_slice(xs: &mut [f64], factor: f64) {
    for x in xs {
        *x *= factor;
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw_update_slice(
    w: &mut [f64],
    g: &mut [f64],
    m: &mut [f64],
    v: &mut [f64],
    lr: f64,
    wd: f64,
    bc1: f64,
    bc2: f64,
) {
    for i in 0..w.len() {
        let gi = g[i];
        if wd > 0.0 {
            w[i] -= lr * wd * w[i];
        }
        m[i] = ADAM_BETA1 * m[i] + (1.0 - ADAM_BETA1) * gi;
        v[i] = ADAM_BETA2 * v[i] + (1.0 - ADAM_BETA2) * gi * gi;
        let m_hat = m[i] / bc1;
        let v_hat = v[i] / bc2;
        w[i] -= lr * m_hat / (v_hat.sqrt() + ADAM_EPS);
        g[i] = 0.0;
    }
}

fn scheduled_lr(base_lr: f64, step: usize, total_steps: usize, warmup_steps: usize) -> f64 {
    let eff_warmup = warmup_steps.min(total_steps);
    if eff_warmup > 0 && step <= eff_warmup {
        base_lr * (step as f64) / (eff_warmup as f64)
    } else if total_steps <= eff_warmup {
        base_lr
    } else {
        let progress = (step - eff_warmup) as f64 / (total_steps - eff_warmup) as f64;
        let min_lr = base_lr * 0.1;
        min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (PI * progress).cos())
    }
}

fn linear_forward(x: &[f64], lin: &LinearWeights, n: usize, out: &mut [f64]) {
    let in_d = lin.in_dim;
    let out_d = lin.out_dim;
    for row in 0..n {
        let x_row = &x[row * in_d..(row + 1) * in_d];
        let y_row = &mut out[row * out_d..(row + 1) * out_d];
        y_row.copy_from_slice(&lin.b);
        for (i, &xi) in x_row.iter().enumerate() {
            let w_row = &lin.w[i * out_d..(i + 1) * out_d];
            for (y_val, &w_val) in y_row.iter_mut().zip(w_row.iter()) {
                *y_val += xi * w_val;
            }
        }
    }
}

fn linear_backward(
    x: &[f64],
    lin: &LinearWeights,
    dy: &[f64],
    n: usize,
    dx: &mut [f64],
    grad: &mut LinearGrad,
) {
    let in_d = lin.in_dim;
    let out_d = lin.out_dim;
    for row in 0..n {
        let x_row = &x[row * in_d..(row + 1) * in_d];
        let dy_row = &dy[row * out_d..(row + 1) * out_d];
        let dx_row = &mut dx[row * in_d..(row + 1) * in_d];

        for (db_val, &dy_val) in grad.db.iter_mut().zip(dy_row.iter()) {
            *db_val += dy_val;
        }
        for (i, &xi) in x_row.iter().enumerate() {
            let w_row = &lin.w[i * out_d..(i + 1) * out_d];
            let dw_row = &mut grad.dw[i * out_d..(i + 1) * out_d];
            let mut acc = 0.0;
            for ((dw_val, &w_val), &dy_val) in
                dw_row.iter_mut().zip(w_row.iter()).zip(dy_row.iter())
            {
                acc += dy_val * w_val;
                *dw_val += xi * dy_val;
            }
            dx_row[i] += acc;
        }
    }
}

fn layernorm_forward(
    x: &[f64],
    ln: &LayerNormWeights,
    n: usize,
    dim: usize,
    out: &mut [f64],
    x_hat: &mut [f64],
    inv_std: &mut [f64],
) {
    let d_f = dim as f64;
    for row in 0..n {
        let x_row = &x[row * dim..(row + 1) * dim];
        let out_row = &mut out[row * dim..(row + 1) * dim];
        let xh_row = &mut x_hat[row * dim..(row + 1) * dim];

        let mean = x_row.iter().sum::<f64>() / d_f;
        let var = x_row
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / d_f;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        inv_std[row] = inv;

        for i in 0..dim {
            let xh = (x_row[i] - mean) * inv;
            xh_row[i] = xh;
            out_row[i] = ln.gamma[i] * xh + ln.beta[i];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn layernorm_backward(
    dy: &[f64],
    x_hat: &[f64],
    inv_std: &[f64],
    ln: &LayerNormWeights,
    n: usize,
    dim: usize,
    dx: &mut [f64],
    grad: &mut LayerNormGrad,
) {
    let d_f = dim as f64;
    for row in 0..n {
        let dy_row = &dy[row * dim..(row + 1) * dim];
        let xh_row = &x_hat[row * dim..(row + 1) * dim];
        let dx_row = &mut dx[row * dim..(row + 1) * dim];
        let inv = inv_std[row];

        let mut sum1 = 0.0;
        let mut sum2 = 0.0;
        for i in 0..dim {
            let dy_i = dy_row[i];
            let xh_i = xh_row[i];
            grad.dbeta[i] += dy_i;
            grad.dgamma[i] += dy_i * xh_i;
            let dxh = dy_i * ln.gamma[i];
            sum1 += dxh;
            sum2 += dxh * xh_i;
        }
        let scale = inv / d_f;
        for i in 0..dim {
            let dxh = dy_row[i] * ln.gamma[i];
            dx_row[i] += scale * (d_f * dxh - sum1 - xh_row[i] * sum2);
        }
    }
}

fn gelu_scalar(x: f64) -> f64 {
    let k = (2.0 / PI).sqrt();
    let u = k * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

fn gelu_grad_scalar(x: f64) -> f64 {
    let k = (2.0 / PI).sqrt();
    let x2 = x * x;
    let u = k * (x + 0.044715 * x * x2);
    let t = u.tanh();
    let du = k * (1.0 + 3.0 * 0.044715 * x2);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
}

fn softmax_cross_entropy(
    logits: &[f64],
    targets: &[usize],
    n: usize,
    vocab: usize,
    mut dlogits: Option<&mut [f64]>,
) -> f64 {
    let inv_n = 1.0 / (n as f64);
    let mut total_loss = 0.0;
    let mut probs = vec![0.0; vocab];
    for row in 0..n {
        let row_logits = &logits[row * vocab..(row + 1) * vocab];
        let target = targets[row];
        let max_l = row_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum_exp = 0.0;
        for (p, &l) in probs.iter_mut().zip(row_logits.iter()) {
            let e = (l - max_l).exp();
            *p = e;
            sum_exp += e;
        }
        let log_z = max_l + sum_exp.ln();
        total_loss += log_z - row_logits[target];
        if let Some(ref mut dl) = dlogits {
            let dl_row = &mut dl[row * vocab..(row + 1) * vocab];
            let inv_sum = 1.0 / sum_exp;
            for (v, (out, &p)) in dl_row.iter_mut().zip(probs.iter()).enumerate() {
                let prob = p * inv_sum;
                let ind = if v == target { 1.0 } else { 0.0 };
                *out = (prob - ind) * inv_n;
            }
        }
    }
    total_loss * inv_n
}

fn check_finite(val: f64, label: &str) -> Result<f64, String> {
    if val.is_finite() {
        Ok(val)
    } else {
        Err(format!("{label} produced non-finite value"))
    }
}

// ============================================================================
// TinyGPT: Autoregressive Transformer Language Model
// ============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GptBlockWeights {
    ln1: LayerNormWeights,
    wq: LinearWeights,
    wk: LinearWeights,
    wv: LinearWeights,
    wo: LinearWeights,
    ln2: LayerNormWeights,
    w1: LinearWeights,
    w2: LinearWeights,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GptWeights {
    tok_emb: Vec<f64>,
    pos_emb: Vec<f64>,
    blocks: Vec<GptBlockWeights>,
    ln_f: LayerNormWeights,
    w_lm: LinearWeights,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct GptCheckpoint {
    format: String,
    config: GptConfig,
    vocab: Vec<u8>,
    weights: GptWeights,
}

struct GptBlockGrad {
    ln1: LayerNormGrad,
    wq: LinearGrad,
    wk: LinearGrad,
    wv: LinearGrad,
    wo: LinearGrad,
    ln2: LayerNormGrad,
    w1: LinearGrad,
    w2: LinearGrad,
}

struct GptTrainGrad {
    tok_emb: ArrayGrad,
    pos_emb: ArrayGrad,
    blocks: Vec<GptBlockGrad>,
    ln_f: LayerNormGrad,
    w_lm: LinearGrad,
}

struct GptBlockCache {
    ln1_out: Vec<f64>,
    ln1_xhat: Vec<f64>,
    ln1_inv_std: Vec<f64>,
    q: Vec<f64>,
    k: Vec<f64>,
    v: Vec<f64>,
    probs: Vec<f64>,
    ctx: Vec<f64>,
    ln2_out: Vec<f64>,
    ln2_xhat: Vec<f64>,
    ln2_inv_std: Vec<f64>,
    pre_gelu: Vec<f64>,
    act: Vec<f64>,
}

struct GptForwardCache {
    blocks: Vec<GptBlockCache>,
    ln_f_out: Vec<f64>,
    ln_f_xhat: Vec<f64>,
    ln_f_inv_std: Vec<f64>,
    logits: Vec<f64>,
}

impl GptWeights {
    fn new(vocab_size: usize, cfg: &GptConfig, rng: &mut Rng64) -> Self {
        let dim = cfg.dim;
        let mlp_dim = 4 * dim;
        let std = 0.02;
        let res_std = std / (2.0 * cfg.layers as f64).sqrt();

        let tok_emb = (0..vocab_size * dim).map(|_| rng.normal(std)).collect();
        let pos_emb = (0..cfg.block_size * dim).map(|_| rng.normal(std)).collect();

        let mut blocks = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            blocks.push(GptBlockWeights {
                ln1: LayerNormWeights::new(dim),
                wq: LinearWeights::new_normal(dim, dim, std, rng),
                wk: LinearWeights::new_normal(dim, dim, std, rng),
                wv: LinearWeights::new_normal(dim, dim, std, rng),
                wo: LinearWeights::new_normal(dim, dim, res_std, rng),
                ln2: LayerNormWeights::new(dim),
                w1: LinearWeights::new_normal(dim, mlp_dim, std, rng),
                w2: LinearWeights::new_normal(mlp_dim, dim, res_std, rng),
            });
        }

        Self {
            tok_emb,
            pos_emb,
            blocks,
            ln_f: LayerNormWeights::new(dim),
            w_lm: LinearWeights::new_normal(dim, vocab_size, std, rng),
        }
    }

    fn param_count(&self) -> usize {
        let mut count = self.tok_emb.len() + self.pos_emb.len();
        for b in &self.blocks {
            count += b.ln1.gamma.len() + b.ln1.beta.len();
            for lin in [&b.wq, &b.wk, &b.wv, &b.wo, &b.w1, &b.w2] {
                count += lin.w.len() + lin.b.len();
            }
            count += b.ln2.gamma.len() + b.ln2.beta.len();
        }
        count += self.ln_f.gamma.len() + self.ln_f.beta.len();
        count += self.w_lm.w.len() + self.w_lm.b.len();
        count
    }

    fn validate(&self, vocab_size: usize, cfg: &GptConfig) -> Result<(), String> {
        let dim = cfg.dim;
        if dim == 0
            || cfg.heads == 0
            || cfg.layers == 0
            || cfg.block_size == 0
            || !dim.is_multiple_of(cfg.heads)
        {
            return Err("invalid GPT checkpoint dimensions".into());
        }
        if self.tok_emb.len() != vocab_size * dim
            || self.pos_emb.len() != cfg.block_size * dim
            || !self
                .tok_emb
                .iter()
                .chain(self.pos_emb.iter())
                .all(|x| x.is_finite())
        {
            return Err("invalid GPT checkpoint embeddings".into());
        }
        if self.blocks.len() != cfg.layers {
            return Err("GPT checkpoint layer count mismatch".into());
        }
        for (idx, b) in self.blocks.iter().enumerate() {
            b.ln1.validate(dim, &format!("block {idx} ln1"))?;
            b.wq.validate(dim, dim, &format!("block {idx} wq"))?;
            b.wk.validate(dim, dim, &format!("block {idx} wk"))?;
            b.wv.validate(dim, dim, &format!("block {idx} wv"))?;
            b.wo.validate(dim, dim, &format!("block {idx} wo"))?;
            b.ln2.validate(dim, &format!("block {idx} ln2"))?;
            b.w1.validate(dim, 4 * dim, &format!("block {idx} w1"))?;
            b.w2.validate(4 * dim, dim, &format!("block {idx} w2"))?;
        }
        self.ln_f.validate(dim, "ln_f")?;
        self.w_lm.validate(dim, vocab_size, "w_lm")?;
        Ok(())
    }

    fn forward_with_cache(
        &self,
        inputs: &[usize],
        batch_size: usize,
        seq_len: usize,
        heads: usize,
        dim: usize,
        vocab_size: usize,
    ) -> GptForwardCache {
        let n = batch_size * seq_len;
        let head_dim = dim / heads;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mlp_dim = 4 * dim;

        let mut h = vec![0.0; n * dim];
        for b in 0..batch_size {
            for t in 0..seq_len {
                let row = b * seq_len + t;
                let tok = inputs[row];
                let tok_slice = &self.tok_emb[tok * dim..(tok + 1) * dim];
                let pos_slice = &self.pos_emb[t * dim..(t + 1) * dim];
                let out_slice = &mut h[row * dim..(row + 1) * dim];
                for d in 0..dim {
                    out_slice[d] = tok_slice[d] + pos_slice[d];
                }
            }
        }

        let mut block_caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let mut ln1_out = vec![0.0; n * dim];
            let mut ln1_xhat = vec![0.0; n * dim];
            let mut ln1_inv_std = vec![0.0; n];
            layernorm_forward(
                &h,
                &blk.ln1,
                n,
                dim,
                &mut ln1_out,
                &mut ln1_xhat,
                &mut ln1_inv_std,
            );

            let mut q = vec![0.0; n * dim];
            let mut k = vec![0.0; n * dim];
            let mut v = vec![0.0; n * dim];
            linear_forward(&ln1_out, &blk.wq, n, &mut q);
            linear_forward(&ln1_out, &blk.wk, n, &mut k);
            linear_forward(&ln1_out, &blk.wv, n, &mut v);

            let mut probs = vec![0.0; batch_size * heads * seq_len * seq_len];
            let mut ctx = vec![0.0; n * dim];
            let mut scores = vec![0.0; seq_len];

            for b in 0..batch_size {
                for hd in 0..heads {
                    let hd_off = hd * head_dim;
                    for t in 0..seq_len {
                        let q_base = (b * seq_len + t) * dim + hd_off;
                        let mut max_s = f64::NEG_INFINITY;
                        for (s, sc) in scores.iter_mut().enumerate().take(t + 1) {
                            let k_base = (b * seq_len + s) * dim + hd_off;
                            let mut dot = 0.0;
                            for d in 0..head_dim {
                                dot += q[q_base + d] * k[k_base + d];
                            }
                            let val = dot * scale;
                            *sc = val;
                            if val > max_s {
                                max_s = val;
                            }
                        }
                        let mut sum_exp = 0.0;
                        let prob_base = ((b * heads + hd) * seq_len + t) * seq_len;
                        for s in 0..=t {
                            let e = (scores[s] - max_s).exp();
                            probs[prob_base + s] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        for p in &mut probs[prob_base..=prob_base + t] {
                            *p *= inv_sum;
                        }
                        let ctx_base = (b * seq_len + t) * dim + hd_off;
                        for s in 0..=t {
                            let p = probs[prob_base + s];
                            let v_base = (b * seq_len + s) * dim + hd_off;
                            for d in 0..head_dim {
                                ctx[ctx_base + d] += p * v[v_base + d];
                            }
                        }
                    }
                }
            }

            let mut attn_out = vec![0.0; n * dim];
            linear_forward(&ctx, &blk.wo, n, &mut attn_out);

            let mut h_mid = vec![0.0; n * dim];
            for i in 0..n * dim {
                h_mid[i] = h[i] + attn_out[i];
            }

            let mut ln2_out = vec![0.0; n * dim];
            let mut ln2_xhat = vec![0.0; n * dim];
            let mut ln2_inv_std = vec![0.0; n];
            layernorm_forward(
                &h_mid,
                &blk.ln2,
                n,
                dim,
                &mut ln2_out,
                &mut ln2_xhat,
                &mut ln2_inv_std,
            );

            let mut pre_gelu = vec![0.0; n * mlp_dim];
            linear_forward(&ln2_out, &blk.w1, n, &mut pre_gelu);
            let act: Vec<f64> = pre_gelu.iter().map(|&x| gelu_scalar(x)).collect();
            let mut mlp_out = vec![0.0; n * dim];
            linear_forward(&act, &blk.w2, n, &mut mlp_out);

            for i in 0..n * dim {
                h[i] = h_mid[i] + mlp_out[i];
            }

            block_caches.push(GptBlockCache {
                ln1_out,
                ln1_xhat,
                ln1_inv_std,
                q,
                k,
                v,
                probs,
                ctx,
                ln2_out,
                ln2_xhat,
                ln2_inv_std,
                pre_gelu,
                act,
            });
        }

        let mut ln_f_out = vec![0.0; n * dim];
        let mut ln_f_xhat = vec![0.0; n * dim];
        let mut ln_f_inv_std = vec![0.0; n];
        layernorm_forward(
            &h,
            &self.ln_f,
            n,
            dim,
            &mut ln_f_out,
            &mut ln_f_xhat,
            &mut ln_f_inv_std,
        );

        let mut logits = vec![0.0; n * vocab_size];
        linear_forward(&ln_f_out, &self.w_lm, n, &mut logits);

        GptForwardCache {
            blocks: block_caches,
            ln_f_out,
            ln_f_xhat,
            ln_f_inv_std,
            logits,
        }
    }
}

impl GptTrainGrad {
    fn new(vocab_size: usize, cfg: &GptConfig) -> Self {
        let dim = cfg.dim;
        let mlp_dim = 4 * dim;
        let mut blocks = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            blocks.push(GptBlockGrad {
                ln1: LayerNormGrad::new(dim),
                wq: LinearGrad::new(dim, dim),
                wk: LinearGrad::new(dim, dim),
                wv: LinearGrad::new(dim, dim),
                wo: LinearGrad::new(dim, dim),
                ln2: LayerNormGrad::new(dim),
                w1: LinearGrad::new(dim, mlp_dim),
                w2: LinearGrad::new(mlp_dim, dim),
            });
        }
        Self {
            tok_emb: ArrayGrad::new(vocab_size * dim),
            pos_emb: ArrayGrad::new(cfg.block_size * dim),
            blocks,
            ln_f: LayerNormGrad::new(dim),
            w_lm: LinearGrad::new(dim, vocab_size),
        }
    }

    fn zero_all(&mut self) {
        self.tok_emb.zero_grad();
        self.pos_emb.zero_grad();
        for b in &mut self.blocks {
            b.ln1.zero_grad();
            b.wq.zero_grad();
            b.wk.zero_grad();
            b.wv.zero_grad();
            b.wo.zero_grad();
            b.ln2.zero_grad();
            b.w1.zero_grad();
            b.w2.zero_grad();
        }
        self.ln_f.zero_grad();
        self.w_lm.zero_grad();
    }

    fn clip_grad_norm(&mut self, max_norm: f64) -> Result<(), String> {
        let mut total_sq = self.tok_emb.grad_sq() + self.pos_emb.grad_sq();
        for b in &self.blocks {
            total_sq += b.ln1.grad_sq()
                + b.wq.grad_sq()
                + b.wk.grad_sq()
                + b.wv.grad_sq()
                + b.wo.grad_sq()
                + b.ln2.grad_sq()
                + b.w1.grad_sq()
                + b.w2.grad_sq();
        }
        total_sq += self.ln_f.grad_sq() + self.w_lm.grad_sq();
        let norm = check_finite(total_sq.sqrt(), "GPT gradient norm")?;
        if norm > max_norm {
            let factor = max_norm / norm;
            self.tok_emb.scale_grad(factor);
            self.pos_emb.scale_grad(factor);
            for b in &mut self.blocks {
                b.ln1.scale_grad(factor);
                b.wq.scale_grad(factor);
                b.wk.scale_grad(factor);
                b.wv.scale_grad(factor);
                b.wo.scale_grad(factor);
                b.ln2.scale_grad(factor);
                b.w1.scale_grad(factor);
                b.w2.scale_grad(factor);
            }
            self.ln_f.scale_grad(factor);
            self.w_lm.scale_grad(factor);
        }
        Ok(())
    }

    fn step_adamw(&mut self, weights: &mut GptWeights, lr: f64, wd: f64, step: usize) {
        let bc1 = 1.0 - ADAM_BETA1.powi(step as i32);
        let bc2 = 1.0 - ADAM_BETA2.powi(step as i32);
        self.tok_emb
            .step_adamw(&mut weights.tok_emb, lr, wd, bc1, bc2);
        self.pos_emb
            .step_adamw(&mut weights.pos_emb, lr, wd, bc1, bc2);
        for (bg, bw) in self.blocks.iter_mut().zip(weights.blocks.iter_mut()) {
            bg.ln1.step_adamw(&mut bw.ln1, lr, bc1, bc2);
            bg.wq.step_adamw(&mut bw.wq, lr, wd, bc1, bc2);
            bg.wk.step_adamw(&mut bw.wk, lr, wd, bc1, bc2);
            bg.wv.step_adamw(&mut bw.wv, lr, wd, bc1, bc2);
            bg.wo.step_adamw(&mut bw.wo, lr, wd, bc1, bc2);
            bg.ln2.step_adamw(&mut bw.ln2, lr, bc1, bc2);
            bg.w1.step_adamw(&mut bw.w1, lr, wd, bc1, bc2);
            bg.w2.step_adamw(&mut bw.w2, lr, wd, bc1, bc2);
        }
        self.ln_f.step_adamw(&mut weights.ln_f, lr, bc1, bc2);
        self.w_lm.step_adamw(&mut weights.w_lm, lr, wd, bc1, bc2);
    }
}

#[allow(clippy::too_many_arguments)]
fn gpt_forward_backward(
    weights: &GptWeights,
    grads: &mut GptTrainGrad,
    inputs: &[usize],
    targets: &[usize],
    batch_size: usize,
    seq_len: usize,
    heads: usize,
    dim: usize,
    vocab_size: usize,
) -> f64 {
    grads.zero_all();
    let cache = weights.forward_with_cache(inputs, batch_size, seq_len, heads, dim, vocab_size);
    let n = batch_size * seq_len;
    let head_dim = dim / heads;
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mlp_dim = 4 * dim;

    let mut d_logits = vec![0.0; n * vocab_size];
    let loss = softmax_cross_entropy(&cache.logits, targets, n, vocab_size, Some(&mut d_logits));

    let mut d_ln_f_out = vec![0.0; n * dim];
    linear_backward(
        &cache.ln_f_out,
        &weights.w_lm,
        &d_logits,
        n,
        &mut d_ln_f_out,
        &mut grads.w_lm,
    );

    let mut dh = vec![0.0; n * dim];
    layernorm_backward(
        &d_ln_f_out,
        &cache.ln_f_xhat,
        &cache.ln_f_inv_std,
        &weights.ln_f,
        n,
        dim,
        &mut dh,
        &mut grads.ln_f,
    );

    for l in (0..weights.blocks.len()).rev() {
        let blk = &weights.blocks[l];
        let bc = &cache.blocks[l];
        let bg = &mut grads.blocks[l];

        let mut d_act = vec![0.0; n * mlp_dim];
        linear_backward(&bc.act, &blk.w2, &dh, n, &mut d_act, &mut bg.w2);

        let mut d_pre_gelu = vec![0.0; n * mlp_dim];
        for i in 0..n * mlp_dim {
            d_pre_gelu[i] = d_act[i] * gelu_grad_scalar(bc.pre_gelu[i]);
        }

        let mut d_ln2_out = vec![0.0; n * dim];
        linear_backward(
            &bc.ln2_out,
            &blk.w1,
            &d_pre_gelu,
            n,
            &mut d_ln2_out,
            &mut bg.w1,
        );

        let mut d_h_mid = dh;
        layernorm_backward(
            &d_ln2_out,
            &bc.ln2_xhat,
            &bc.ln2_inv_std,
            &blk.ln2,
            n,
            dim,
            &mut d_h_mid,
            &mut bg.ln2,
        );

        let mut d_ctx = vec![0.0; n * dim];
        linear_backward(&bc.ctx, &blk.wo, &d_h_mid, n, &mut d_ctx, &mut bg.wo);

        let mut d_q = vec![0.0; n * dim];
        let mut d_k = vec![0.0; n * dim];
        let mut d_v = vec![0.0; n * dim];
        let mut d_probs = vec![0.0; seq_len];

        for b in 0..batch_size {
            for hd in 0..heads {
                let hd_off = hd * head_dim;
                for t in 0..seq_len {
                    let d_ctx_base = (b * seq_len + t) * dim + hd_off;
                    let prob_base = ((b * heads + hd) * seq_len + t) * seq_len;

                    let mut dot_p = 0.0;
                    for (s, dp) in d_probs.iter_mut().enumerate().take(t + 1) {
                        let p = bc.probs[prob_base + s];
                        let v_base = (b * seq_len + s) * dim + hd_off;
                        let mut d_prob = 0.0;
                        for d in 0..head_dim {
                            let dc = d_ctx[d_ctx_base + d];
                            d_prob += dc * bc.v[v_base + d];
                            d_v[v_base + d] += p * dc;
                        }
                        *dp = d_prob;
                        dot_p += p * d_prob;
                    }

                    let q_base = (b * seq_len + t) * dim + hd_off;
                    for (s, &dp) in d_probs.iter().enumerate().take(t + 1) {
                        let p = bc.probs[prob_base + s];
                        let d_score = p * (dp - dot_p);
                        let k_base = (b * seq_len + s) * dim + hd_off;
                        for d in 0..head_dim {
                            d_q[q_base + d] += scale * d_score * bc.k[k_base + d];
                            d_k[k_base + d] += scale * d_score * bc.q[q_base + d];
                        }
                    }
                }
            }
        }

        let mut d_ln1_out = vec![0.0; n * dim];
        linear_backward(&bc.ln1_out, &blk.wq, &d_q, n, &mut d_ln1_out, &mut bg.wq);
        linear_backward(&bc.ln1_out, &blk.wk, &d_k, n, &mut d_ln1_out, &mut bg.wk);
        linear_backward(&bc.ln1_out, &blk.wv, &d_v, n, &mut d_ln1_out, &mut bg.wv);

        let mut d_h_in = d_h_mid;
        layernorm_backward(
            &d_ln1_out,
            &bc.ln1_xhat,
            &bc.ln1_inv_std,
            &blk.ln1,
            n,
            dim,
            &mut d_h_in,
            &mut bg.ln1,
        );
        dh = d_h_in;
    }

    for b in 0..batch_size {
        for t in 0..seq_len {
            let row = b * seq_len + t;
            let tok = inputs[row];
            let dh_row = &dh[row * dim..(row + 1) * dim];
            let d_tok = &mut grads.tok_emb.grad[tok * dim..(tok + 1) * dim];
            let d_pos = &mut grads.pos_emb.grad[t * dim..(t + 1) * dim];
            for d in 0..dim {
                d_tok[d] += dh_row[d];
                d_pos[d] += dh_row[d];
            }
        }
    }

    loss
}

fn validate_gpt_config(cfg: &GptConfig) -> Result<(), String> {
    if !(16..=256).contains(&cfg.dim) {
        return Err("dim must be between 16 and 256".into());
    }
    if !(1..=6).contains(&cfg.layers) {
        return Err("layers must be between 1 and 6".into());
    }
    if !(1..=8).contains(&cfg.heads) {
        return Err("heads must be between 1 and 8".into());
    }
    if !cfg.dim.is_multiple_of(cfg.heads) {
        return Err("dim must be divisible by heads".into());
    }
    if !(8..=256).contains(&cfg.block_size) {
        return Err("block_size must be between 8 and 256".into());
    }
    if !(1..=2000).contains(&cfg.steps) {
        return Err("steps must be between 1 and 2000".into());
    }
    if !(1..=32).contains(&cfg.batch_size) {
        return Err("batch_size must be between 1 and 32".into());
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 || cfg.lr > 1.0 {
        return Err("lr must be finite in (0, 1.0]".into());
    }
    if !cfg.weight_decay.is_finite() || cfg.weight_decay < 0.0 || cfg.weight_decay > 1.0 {
        return Err("weight_decay must be finite in [0.0, 1.0]".into());
    }
    if !cfg.val_split.is_finite() || cfg.val_split < 0.0 || cfg.val_split > 0.5 {
        return Err("val_split must be finite in [0.0, 0.5]".into());
    }
    Ok(())
}

fn build_byte_vocab(bytes: &[u8]) -> (Vec<u8>, [Option<usize>; 256]) {
    let mut present = [false; 256];
    for &b in bytes {
        present[b as usize] = true;
    }
    let mut vocab = Vec::new();
    let mut map = [None; 256];
    for (byte_val, &is_present) in present.iter().enumerate() {
        if is_present {
            map[byte_val] = Some(vocab.len());
            vocab.push(byte_val as u8);
        }
    }
    (vocab, map)
}

fn build_vocab_lookup(vocab: &[u8]) -> Result<[Option<usize>; 256], String> {
    if vocab.is_empty() || vocab.len() > 256 {
        return Err("invalid GPT checkpoint vocabulary".into());
    }
    let mut map = [None; 256];
    for (idx, &b) in vocab.iter().enumerate() {
        if map[b as usize].is_some() {
            return Err("duplicate byte in GPT checkpoint vocabulary".into());
        }
        map[b as usize] = Some(idx);
    }
    Ok(map)
}

fn encode_with_lookup(bytes: &[u8], lookup: &[Option<usize>; 256]) -> Vec<usize> {
    let mut ids: Vec<usize> = bytes.iter().filter_map(|&b| lookup[b as usize]).collect();
    if ids.is_empty() {
        ids.push(0);
    }
    ids
}

fn sample_gpt_batch(
    tokens: &[usize],
    batch_size: usize,
    seq_len: usize,
    rng: &mut Rng64,
    inputs: &mut Vec<usize>,
    targets: &mut Vec<usize>,
) {
    inputs.clear();
    targets.clear();
    let max_start = tokens.len() - seq_len;
    for _ in 0..batch_size {
        let start = rng.next_usize(max_start);
        inputs.extend_from_slice(&tokens[start..start + seq_len]);
        targets.extend_from_slice(&tokens[start + 1..start + seq_len + 1]);
    }
}

fn eval_gpt_loss(
    weights: &GptWeights,
    tokens: &[usize],
    seq_len: usize,
    heads: usize,
    dim: usize,
    vocab_size: usize,
) -> f64 {
    let max_start = tokens.len() - seq_len;
    let eval_batches = max_start.min(8);
    let stride = (max_start / eval_batches).max(1);
    let mut inputs = Vec::with_capacity(eval_batches * seq_len);
    let mut targets = Vec::with_capacity(eval_batches * seq_len);
    let mut count = 0usize;
    let mut pos = 0usize;
    while pos < max_start && count < eval_batches {
        inputs.extend_from_slice(&tokens[pos..pos + seq_len]);
        targets.extend_from_slice(&tokens[pos + 1..pos + seq_len + 1]);
        count += 1;
        pos += stride;
    }
    let cache = weights.forward_with_cache(&inputs, count, seq_len, heads, dim, vocab_size);
    softmax_cross_entropy(&cache.logits, &targets, count * seq_len, vocab_size, None)
}

fn sample_next_token(logits: &[f64], temperature: f64, top_k: usize, rng: &mut Rng64) -> usize {
    if logits.len() == 1 {
        return 0;
    }
    if temperature <= 1e-6 {
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_idx = i;
            }
        }
        return best_idx;
    }

    let k = if top_k == 0 || top_k >= logits.len() {
        logits.len()
    } else {
        top_k
    };

    let mut pairs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| (i, l / temperature))
        .collect();

    if k < pairs.len() {
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }

    let max_l = pairs.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for p in &mut pairs {
        p.1 = (p.1 - max_l).exp();
        sum += p.1;
    }
    let r = rng.next_f64() * sum;
    let mut acc = 0.0;
    for &(idx, prob) in &pairs {
        acc += prob;
        if acc >= r {
            return idx;
        }
    }
    pairs.last().map(|p| p.0).unwrap_or(0)
}

pub fn train_gpt(text: &str, cfg: &GptConfig) -> Result<Value, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!("input exceeds maximum of {MAX_INPUT_BYTES} bytes"));
    }
    validate_gpt_config(cfg)?;

    let raw_bytes = text.as_bytes();
    if raw_bytes.len() < 5 {
        return Err("training text must be at least 5 bytes".into());
    }

    let (vocab, lookup) = build_byte_vocab(raw_bytes);
    let vocab_size = vocab.len();
    let all_tokens = encode_with_lookup(raw_bytes, &lookup);

    let (train_tokens, val_tokens) = if cfg.val_split > 0.0 && all_tokens.len() >= 10 {
        let max_train = all_tokens.len() - 2;
        let split = ((all_tokens.len() as f64) * (1.0 - cfg.val_split)).round() as usize;
        let split = split.clamp(5, max_train);
        (&all_tokens[..split], Some(&all_tokens[split..]))
    } else {
        (&all_tokens[..], None)
    };

    let eff_block = cfg.block_size.min(train_tokens.len() - 1);
    if eff_block < 4 {
        return Err("training split too short: need at least 5 tokens".into());
    }

    let mut eff_cfg = cfg.clone();
    eff_cfg.block_size = eff_block;

    let mut rng = Rng64::new(cfg.seed);
    let mut weights = GptWeights::new(vocab_size, &eff_cfg, &mut rng);
    let mut grads = GptTrainGrad::new(vocab_size, &eff_cfg);
    let params = weights.param_count();

    let started = Instant::now();
    let eval_every = (cfg.steps / 20).max(1);
    let mut trajectory = Vec::new();

    let mut best_step = 1usize;
    let mut best_val_loss: Option<f64> = None;
    let mut best_train_loss = f64::INFINITY;
    let mut best_weights = weights.clone();
    let mut final_loss = 0.0;
    let mut final_val_loss: Option<f64> = None;

    let mut batch_in = Vec::with_capacity(cfg.batch_size * eff_block);
    let mut batch_tgt = Vec::with_capacity(cfg.batch_size * eff_block);

    for step in 1..=cfg.steps {
        sample_gpt_batch(
            train_tokens,
            cfg.batch_size,
            eff_block,
            &mut rng,
            &mut batch_in,
            &mut batch_tgt,
        );
        let loss = gpt_forward_backward(
            &weights,
            &mut grads,
            &batch_in,
            &batch_tgt,
            cfg.batch_size,
            eff_block,
            cfg.heads,
            cfg.dim,
            vocab_size,
        );
        let loss = check_finite(loss, "TinyGPT training loss")?;
        final_loss = loss;

        grads.clip_grad_norm(GRAD_CLIP_NORM)?;
        let lr = scheduled_lr(cfg.lr, step, cfg.steps, cfg.warmup_steps);
        grads.step_adamw(&mut weights, lr, cfg.weight_decay, step);

        let should_eval = step == 1 || step == cfg.steps || step.is_multiple_of(eval_every);
        if should_eval {
            let val_loss = val_tokens.and_then(|vt| {
                if vt.len() >= 2 {
                    let val_block = eff_block.min(vt.len() - 1);
                    Some(eval_gpt_loss(
                        &weights, vt, val_block, cfg.heads, cfg.dim, vocab_size,
                    ))
                } else {
                    None
                }
            });
            if let Some(vl) = val_loss {
                check_finite(vl, "TinyGPT validation loss")?;
                final_val_loss = Some(vl);
                if best_val_loss.is_none_or(|b| vl < b) {
                    best_val_loss = Some(vl);
                    best_step = step;
                    best_weights = weights.clone();
                }
            } else if step == 1 || loss < best_train_loss {
                best_train_loss = loss;
                best_step = step;
                best_weights = weights.clone();
            }
            trajectory.push(json!({
                "step": step,
                "loss": loss,
                "val_loss": val_loss,
                "lr": lr,
            }));
        }
    }

    let elapsed_secs = started.elapsed().as_secs_f64().max(1e-6);
    let total_tokens = (cfg.steps * cfg.batch_size * eff_block) as f64;
    let tok_per_sec = check_finite(total_tokens / elapsed_secs, "tok_per_sec")?;
    let perplexity = check_finite(final_loss.min(20.0).exp(), "perplexity")?;
    let val_perplexity = final_val_loss
        .map(|vl| check_finite(vl.min(20.0).exp(), "val_perplexity"))
        .transpose()?;

    let checkpoint_struct = GptCheckpoint {
        format: TINYGPT_FORMAT.to_string(),
        config: eff_cfg,
        vocab,
        weights: best_weights,
    };
    let checkpoint = serde_json::to_value(&checkpoint_struct)
        .map_err(|e| format!("failed to serialize checkpoint: {e}"))?;

    let mut prompt_end = text.len().min(8);
    while prompt_end > 0 && !text.is_char_boundary(prompt_end) {
        prompt_end -= 1;
    }
    let sample_prompt = &text[..prompt_end];
    let sample_output = generate_gpt_stream(
        &checkpoint,
        sample_prompt,
        64,
        0.8,
        16.min(vocab_size),
        cfg.seed.wrapping_add(1),
        &mut |_| true,
    )?;

    Ok(json!({
        "kind": "gpt-training",
        "params": params,
        "vocab_size": vocab_size,
        "effective_block_size": eff_block,
        "steps": cfg.steps,
        "best_step": best_step,
        "final_loss": final_loss,
        "final_val_loss": final_val_loss,
        "best_val_loss": best_val_loss,
        "perplexity": perplexity,
        "val_perplexity": val_perplexity,
        "tok_per_sec": tok_per_sec,
        "elapsed_ms": elapsed_secs * 1000.0,
        "trajectory": trajectory,
        "sample_output": sample_output,
        "checkpoint": checkpoint,
    }))
}

fn parse_gpt_checkpoint(
    checkpoint: &Value,
) -> Result<(GptCheckpoint, [Option<usize>; 256]), String> {
    let ckpt: GptCheckpoint = serde_json::from_value(checkpoint.clone())
        .map_err(|e| format!("invalid TinyGPT checkpoint: {e}"))?;
    if ckpt.format != TINYGPT_FORMAT {
        return Err(format!("unsupported checkpoint format '{}'", ckpt.format));
    }
    let lookup = build_vocab_lookup(&ckpt.vocab)?;
    ckpt.weights.validate(ckpt.vocab.len(), &ckpt.config)?;
    Ok((ckpt, lookup))
}

fn flush_valid_utf8(
    pending: &mut Vec<u8>,
    force_lossy: bool,
    out: &mut String,
    on_piece: &mut dyn FnMut(&str) -> bool,
) -> bool {
    loop {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                if s.is_empty() {
                    return true;
                }
                out.push_str(s);
                let cont = on_piece(s);
                pending.clear();
                return cont;
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    let s = std::str::from_utf8(&pending[..valid_len]).unwrap_or("");
                    out.push_str(s);
                    let cont = on_piece(s);
                    pending.drain(..valid_len);
                    if !cont {
                        return false;
                    }
                    continue;
                }
                if let Some(bad_len) = err.error_len() {
                    let rep = "\u{FFFD}";
                    out.push_str(rep);
                    let cont = on_piece(rep);
                    pending.drain(..bad_len);
                    if !cont {
                        return false;
                    }
                    continue;
                }
                if force_lossy && !pending.is_empty() {
                    let lossy = String::from_utf8_lossy(pending).into_owned();
                    out.push_str(&lossy);
                    let cont = on_piece(&lossy);
                    pending.clear();
                    return cont;
                }
                return true;
            }
        }
    }
}

pub fn generate_gpt_stream(
    checkpoint: &Value,
    prompt: &str,
    max_tokens: usize,
    temperature: f64,
    top_k: usize,
    seed: u64,
    on_piece: &mut dyn FnMut(&str) -> bool,
) -> Result<String, String> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("temperature must be finite and >= 0.0".into());
    }
    let (ckpt, lookup) = parse_gpt_checkpoint(checkpoint)?;
    if max_tokens == 0 {
        return Ok(String::new());
    }
    let eff_max = max_tokens.min(MAX_GEN_TOKENS);
    let block_size = ckpt.config.block_size;
    let vocab_size = ckpt.vocab.len();

    let mut ctx = encode_with_lookup(prompt.as_bytes(), &lookup);
    if ctx.len() > block_size {
        ctx.drain(..ctx.len() - block_size);
    }

    let mut rng = Rng64::new(seed);
    let mut pending_bytes = Vec::new();
    let mut generated = String::new();

    for _ in 0..eff_max {
        let seq_len = ctx.len();
        let cache = ckpt.weights.forward_with_cache(
            &ctx,
            1,
            seq_len,
            ckpt.config.heads,
            ckpt.config.dim,
            vocab_size,
        );
        let last_logits = &cache.logits[(seq_len - 1) * vocab_size..seq_len * vocab_size];
        let next_tok = sample_next_token(last_logits, temperature, top_k, &mut rng);

        if ctx.len() == block_size {
            ctx.remove(0);
        }
        ctx.push(next_tok);

        pending_bytes.push(ckpt.vocab[next_tok]);
        if !flush_valid_utf8(&mut pending_bytes, false, &mut generated, on_piece) {
            return Ok(generated);
        }
    }

    flush_valid_utf8(&mut pending_bytes, true, &mut generated, on_piece);
    Ok(generated)
}

pub fn embed_gpt(checkpoint: &Value, text: &str) -> Result<Vec<f32>, String> {
    let (ckpt, lookup) = parse_gpt_checkpoint(checkpoint)?;
    let tokens = encode_with_lookup(text.as_bytes(), &lookup);
    let block_size = ckpt.config.block_size;
    let dim = ckpt.config.dim;
    let vocab_size = ckpt.vocab.len();

    let mut pooled = vec![0.0_f64; dim];
    let mut count = 0usize;

    for chunk in tokens.chunks(block_size) {
        let seq_len = chunk.len();
        let cache =
            ckpt.weights
                .forward_with_cache(chunk, 1, seq_len, ckpt.config.heads, dim, vocab_size);
        for t in 0..seq_len {
            let row = &cache.ln_f_out[t * dim..(t + 1) * dim];
            for (acc, &v) in pooled.iter_mut().zip(row.iter()) {
                *acc += v;
            }
            count += 1;
        }
    }

    if count > 0 {
        let inv_count = 1.0 / (count as f64);
        for v in &mut pooled {
            *v *= inv_count;
        }
    }

    let norm = sum_sq(&pooled).sqrt();
    let mut out = Vec::with_capacity(dim);
    if norm > 1e-12 && norm.is_finite() {
        for v in pooled {
            out.push((v / norm) as f32);
        }
    } else {
        out.resize(dim, 0.0_f32);
        if !out.is_empty() {
            out[0] = 1.0_f32;
        }
    }
    Ok(out)
}

// ============================================================================
// MLP: Multi-Layer Perceptron for Tabular Classification / Regression
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Activation {
    Relu,
    Gelu,
    Tanh,
    Sigmoid,
}

impl Activation {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "relu" => Ok(Self::Relu),
            "gelu" => Ok(Self::Gelu),
            "tanh" => Ok(Self::Tanh),
            "sigmoid" => Ok(Self::Sigmoid),
            _ => Err("activation must be one of relu, gelu, tanh, sigmoid".into()),
        }
    }

    fn forward(self, x: f64) -> f64 {
        match self {
            Self::Relu => x.max(0.0),
            Self::Gelu => gelu_scalar(x),
            Self::Tanh => x.tanh(),
            Self::Sigmoid => {
                if x >= 0.0 {
                    1.0 / (1.0 + (-x).exp())
                } else {
                    let ex = x.exp();
                    ex / (1.0 + ex)
                }
            }
        }
    }

    fn grad(self, pre: f64, post: f64) -> f64 {
        match self {
            Self::Relu => {
                if pre > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Gelu => gelu_grad_scalar(pre),
            Self::Tanh => 1.0 - post * post,
            Self::Sigmoid => post * (1.0 - post),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MlpTask {
    Regression,
    Classification,
}

impl MlpTask {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "regression" => Ok(Self::Regression),
            "classification" => Ok(Self::Classification),
            _ => Err("task must be regression or classification".into()),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct MlpCheckpoint {
    format: String,
    config: MlpConfig,
    input_dim: usize,
    output_dim: usize,
    feature_mean: Vec<f64>,
    feature_std: Vec<f64>,
    class_values: Option<Vec<Value>>,
    weights: Vec<LinearWeights>,
}

struct MlpRow {
    x: Vec<f64>,
    y_reg: f64,
    y_cls: usize,
}

struct MlpForwardCache {
    inputs: Vec<Vec<f64>>,
    pre_acts: Vec<Vec<f64>>,
    post_acts: Vec<Vec<f64>>,
    output: Vec<f64>,
}

fn validate_mlp_config(cfg: &MlpConfig) -> Result<(Activation, MlpTask), String> {
    if cfg.hidden_dims.len() > 4 {
        return Err("hidden_dims supports at most 4 hidden layers".into());
    }
    for &w in &cfg.hidden_dims {
        if !(1..=256).contains(&w) {
            return Err("hidden layer widths must be between 1 and 256".into());
        }
    }
    let act = Activation::parse(&cfg.activation)?;
    let task = MlpTask::parse(&cfg.task)?;
    if !(1..=2000).contains(&cfg.steps) {
        return Err("steps must be between 1 and 2000".into());
    }
    if !(1..=128).contains(&cfg.batch_size) {
        return Err("batch_size must be between 1 and 128".into());
    }
    if !cfg.lr.is_finite() || cfg.lr <= 0.0 || cfg.lr > 1.0 {
        return Err("lr must be finite in (0, 1.0]".into());
    }
    if !cfg.weight_decay.is_finite() || cfg.weight_decay < 0.0 || cfg.weight_decay > 1.0 {
        return Err("weight_decay must be finite in [0.0, 1.0]".into());
    }
    if !cfg.val_split.is_finite() || cfg.val_split < 0.0 || cfg.val_split > 0.5 {
        return Err("val_split must be finite in [0.0, 0.5]".into());
    }
    Ok((act, task))
}

type ParsedMlpDataset = (Vec<MlpRow>, usize, usize, Option<Vec<Value>>);

fn parse_mlp_dataset(text: &str, task: MlpTask) -> Result<ParsedMlpDataset, String> {
    struct RawRow {
        x: Vec<f64>,
        y_val: Value,
    }

    let mut raw_rows = Vec::new();
    let mut input_dim: Option<usize> = None;

    for (line_idx, raw) in text.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if raw_rows.len() >= MAX_MLP_ROWS {
            return Err(format!("dataset exceeds maximum of {MAX_MLP_ROWS} rows"));
        }
        let line_no = line_idx + 1;
        let obj: Value =
            serde_json::from_str(trimmed).map_err(|_| format!("line {line_no}: invalid JSON"))?;
        let map = obj
            .as_object()
            .ok_or_else(|| format!("line {line_no}: expected JSON object"))?;
        let x_arr = map
            .get("x")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("line {line_no}: missing 'x' array"))?;
        if x_arr.is_empty() || x_arr.len() > MAX_MLP_FEATURES {
            return Err(format!(
                "line {line_no}: feature count must be in 1..={MAX_MLP_FEATURES}"
            ));
        }
        match input_dim {
            Some(d) if d != x_arr.len() => {
                return Err(format!("line {line_no}: inconsistent feature dimension"));
            }
            None => input_dim = Some(x_arr.len()),
            _ => {}
        }
        let mut x = Vec::with_capacity(x_arr.len());
        for v in x_arr {
            let num = v
                .as_f64()
                .filter(|f| f.is_finite())
                .ok_or_else(|| format!("line {line_no}: 'x' elements must be finite numbers"))?;
            x.push(num);
        }
        let y_val = map
            .get("y")
            .cloned()
            .ok_or_else(|| format!("line {line_no}: missing 'y' target"))?;
        raw_rows.push(RawRow { x, y_val });
    }

    if raw_rows.len() < 2 {
        return Err("dataset must contain at least 2 rows".into());
    }
    let dim = input_dim.unwrap();

    match task {
        MlpTask::Regression => {
            let mut rows = Vec::with_capacity(raw_rows.len());
            for (idx, r) in raw_rows.into_iter().enumerate() {
                let y = r.y_val.as_f64().filter(|f| f.is_finite()).ok_or_else(|| {
                    format!("row {}: regression 'y' must be finite number", idx + 1)
                })?;
                rows.push(MlpRow {
                    x: r.x,
                    y_reg: y,
                    y_cls: 0,
                });
            }
            Ok((rows, dim, 1, None))
        }
        MlpTask::Classification => {
            let mut keys: Vec<(String, Value)> = Vec::new();
            let mut row_keys: Vec<String> = Vec::with_capacity(raw_rows.len());
            for (idx, r) in raw_rows.iter().enumerate() {
                let key = if let Some(b) = r.y_val.as_bool() {
                    format!("i:{}", usize::from(b))
                } else if let Some(i) = r.y_val.as_i64() {
                    format!("i:{i:020}")
                } else if let Some(f) = r
                    .y_val
                    .as_f64()
                    .filter(|v| v.is_finite() && v.fract() == 0.0)
                {
                    format!("i:{:020}", f as i64)
                } else if let Some(s) = r.y_val.as_str() {
                    format!("s:{s}")
                } else {
                    return Err(format!(
                        "row {}: classification 'y' must be integer, bool, or string",
                        idx + 1
                    ));
                };
                if !keys.iter().any(|(k, _)| k == &key) {
                    let norm_val = if let Some(b) = r.y_val.as_bool() {
                        json!(usize::from(b))
                    } else if let Some(f) = r
                        .y_val
                        .as_f64()
                        .filter(|v| v.is_finite() && v.fract() == 0.0)
                    {
                        json!(f as i64)
                    } else {
                        r.y_val.clone()
                    };
                    keys.push((key.clone(), norm_val));
                }
                row_keys.push(key);
            }
            keys.sort_by(|a, b| a.0.cmp(&b.0));
            if keys.len() < 2 {
                return Err("classification requires at least 2 distinct classes".into());
            }
            if keys.len() > MAX_MLP_CLASSES {
                return Err(format!(
                    "classification supports at most {MAX_MLP_CLASSES} classes"
                ));
            }
            let class_values: Vec<Value> = keys.iter().map(|(_, v)| v.clone()).collect();
            let mut rows = Vec::with_capacity(raw_rows.len());
            for (r, key) in raw_rows.into_iter().zip(row_keys) {
                let cls_idx = keys.iter().position(|(k, _)| k == &key).unwrap();
                rows.push(MlpRow {
                    x: r.x,
                    y_reg: 0.0,
                    y_cls: cls_idx,
                });
            }
            let num_classes = class_values.len();
            Ok((rows, dim, num_classes, Some(class_values)))
        }
    }
}

fn init_mlp_weights(
    input_dim: usize,
    hidden_dims: &[usize],
    output_dim: usize,
    act: Activation,
    rng: &mut Rng64,
) -> Vec<LinearWeights> {
    let mut dims = Vec::with_capacity(hidden_dims.len() + 2);
    dims.push(input_dim);
    dims.extend_from_slice(hidden_dims);
    dims.push(output_dim);

    let mut layers = Vec::with_capacity(dims.len() - 1);
    for idx in 0..dims.len() - 1 {
        let in_d = dims[idx];
        let out_d = dims[idx + 1];
        let is_hidden = idx < dims.len() - 2;
        let std = if is_hidden && matches!(act, Activation::Relu | Activation::Gelu) {
            (2.0 / (in_d as f64)).sqrt()
        } else {
            (1.0 / (in_d as f64)).sqrt()
        };
        layers.push(LinearWeights::new_normal(in_d, out_d, std, rng));
    }
    layers
}

fn mlp_forward_with_cache(
    weights: &[LinearWeights],
    x: &[f64],
    n: usize,
    act: Activation,
) -> MlpForwardCache {
    let num_layers = weights.len();
    let mut inputs = Vec::with_capacity(num_layers);
    let mut pre_acts = Vec::with_capacity(num_layers.saturating_sub(1));
    let mut post_acts = Vec::with_capacity(num_layers.saturating_sub(1));

    let mut curr = x.to_vec();
    for (idx, lin) in weights.iter().enumerate() {
        inputs.push(curr.clone());
        let mut next = vec![0.0; n * lin.out_dim];
        linear_forward(&curr, lin, n, &mut next);
        if idx + 1 < num_layers {
            pre_acts.push(next.clone());
            for v in &mut next {
                *v = act.forward(*v);
            }
            post_acts.push(next.clone());
        }
        curr = next;
    }

    MlpForwardCache {
        inputs,
        pre_acts,
        post_acts,
        output: curr,
    }
}

#[allow(clippy::too_many_arguments)]
fn mlp_forward_backward(
    weights: &[LinearWeights],
    grads: &mut [LinearGrad],
    x: &[f64],
    y_reg: &[f64],
    y_cls: &[usize],
    n: usize,
    act: Activation,
    task: MlpTask,
) -> f64 {
    for g in grads.iter_mut() {
        g.zero_grad();
    }
    let cache = mlp_forward_with_cache(weights, x, n, act);
    let out_dim = weights.last().map(|l| l.out_dim).unwrap_or(1);

    let mut d_curr = vec![0.0; cache.output.len()];
    let loss = match task {
        MlpTask::Regression => {
            let inv_n = 1.0 / (n as f64);
            let mut sum_sq_err = 0.0;
            for i in 0..n {
                let diff = cache.output[i] - y_reg[i];
                sum_sq_err += diff * diff;
                d_curr[i] = 2.0 * diff * inv_n;
            }
            sum_sq_err * inv_n
        }
        MlpTask::Classification => {
            softmax_cross_entropy(&cache.output, y_cls, n, out_dim, Some(&mut d_curr))
        }
    };

    for idx in (0..weights.len()).rev() {
        let lin = &weights[idx];
        let mut dx = vec![0.0; n * lin.in_dim];
        linear_backward(
            &cache.inputs[idx],
            lin,
            &d_curr,
            n,
            &mut dx,
            &mut grads[idx],
        );
        if idx > 0 {
            let pre = &cache.pre_acts[idx - 1];
            let post = &cache.post_acts[idx - 1];
            for i in 0..dx.len() {
                dx[i] *= act.grad(pre[i], post[i]);
            }
        }
        d_curr = dx;
    }

    loss
}

fn standardize_rows(
    rows: &[MlpRow],
    train_indices: &[usize],
    dim: usize,
) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let mut mean = vec![0.0; dim];
    let n_train = train_indices.len() as f64;
    for &idx in train_indices {
        for (m, &xi) in mean.iter_mut().zip(rows[idx].x.iter()) {
            *m += xi;
        }
    }
    for m in &mut mean {
        *m /= n_train;
    }

    let mut var = vec![0.0; dim];
    for &idx in train_indices {
        for (v, (&xi, &m)) in var.iter_mut().zip(rows[idx].x.iter().zip(mean.iter())) {
            let d = xi - m;
            *v += d * d;
        }
    }
    let std: Vec<f64> = var
        .into_iter()
        .map(|v| {
            let s = (v / n_train).sqrt();
            if s < 1e-12 { 1.0 } else { s }
        })
        .collect();

    let standardized = rows
        .iter()
        .map(|r| {
            r.x.iter()
                .zip(mean.iter().zip(std.iter()))
                .map(|(&xi, (&m, &s))| (xi - m) / s)
                .collect()
        })
        .collect();

    (mean, std, standardized)
}

fn eval_mlp(
    weights: &[LinearWeights],
    rows: &[MlpRow],
    std_x: &[Vec<f64>],
    indices: &[usize],
    input_dim: usize,
    act: Activation,
    task: MlpTask,
) -> (f64, Option<f64>) {
    let n = indices.len();
    let mut x = Vec::with_capacity(n * input_dim);
    let mut y_cls = Vec::with_capacity(n);
    let mut y_reg = Vec::with_capacity(n);
    for &idx in indices {
        x.extend_from_slice(&std_x[idx]);
        y_cls.push(rows[idx].y_cls);
        y_reg.push(rows[idx].y_reg);
    }
    let cache = mlp_forward_with_cache(weights, &x, n, act);
    let out_dim = weights.last().map(|l| l.out_dim).unwrap_or(1);

    match task {
        MlpTask::Regression => {
            let mse = cache
                .output
                .iter()
                .zip(y_reg.iter())
                .map(|(&p, &t)| {
                    let d = p - t;
                    d * d
                })
                .sum::<f64>()
                / (n as f64);
            (mse, None)
        }
        MlpTask::Classification => {
            let ce = softmax_cross_entropy(&cache.output, &y_cls, n, out_dim, None);
            let mut correct = 0usize;
            for i in 0..n {
                let row_logits = &cache.output[i * out_dim..(i + 1) * out_dim];
                let mut best_c = 0usize;
                let mut best_v = f64::NEG_INFINITY;
                for (c, &v) in row_logits.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_c = c;
                    }
                }
                if best_c == y_cls[i] {
                    correct += 1;
                }
            }
            (ce, Some(correct as f64 / n as f64))
        }
    }
}

pub fn train_mlp(text: &str, cfg: &MlpConfig) -> Result<Value, String> {
    if text.len() > MAX_INPUT_BYTES {
        return Err(format!("input exceeds maximum of {MAX_INPUT_BYTES} bytes"));
    }
    let (act, task) = validate_mlp_config(cfg)?;
    let (rows, input_dim, output_dim, class_values) = parse_mlp_dataset(text, task)?;

    let mut rng = Rng64::new(cfg.seed);
    let mut perm: Vec<usize> = (0..rows.len()).collect();
    for i in (1..perm.len()).rev() {
        let j = rng.next_usize(i + 1);
        perm.swap(i, j);
    }

    let (train_idx, val_idx) = if cfg.val_split > 0.0 && rows.len() >= 4 {
        let val_count = ((rows.len() as f64) * cfg.val_split).round().max(1.0) as usize;
        let val_count = val_count.min(rows.len() - 2);
        let split = rows.len() - val_count;
        (perm[..split].to_vec(), perm[split..].to_vec())
    } else {
        (perm, Vec::new())
    };

    let (feature_mean, feature_std, std_x) = standardize_rows(&rows, &train_idx, input_dim);
    let mut weights = init_mlp_weights(input_dim, &cfg.hidden_dims, output_dim, act, &mut rng);
    let mut grads: Vec<LinearGrad> = weights
        .iter()
        .map(|l| LinearGrad::new(l.in_dim, l.out_dim))
        .collect();
    let params: usize = weights.iter().map(|l| l.w.len() + l.b.len()).sum();

    let eff_batch = cfg.batch_size.min(train_idx.len());
    let eval_every = (cfg.steps / 20).max(1);
    let warmup = (cfg.steps / 10).min(10);

    let mut trajectory = Vec::new();
    let mut best_step = 1usize;
    let mut best_val_loss: Option<f64> = None;
    let mut best_train_loss = f64::INFINITY;
    let mut best_weights = weights.clone();
    let mut final_loss = 0.0;
    let mut final_val_loss: Option<f64> = None;
    let mut final_val_acc: Option<f64> = None;

    let mut batch_x = Vec::with_capacity(eff_batch * input_dim);
    let mut batch_y_reg = Vec::with_capacity(eff_batch);
    let mut batch_y_cls = Vec::with_capacity(eff_batch);

    for step in 1..=cfg.steps {
        batch_x.clear();
        batch_y_reg.clear();
        batch_y_cls.clear();
        for _ in 0..eff_batch {
            let pick = train_idx[rng.next_usize(train_idx.len())];
            batch_x.extend_from_slice(&std_x[pick]);
            batch_y_reg.push(rows[pick].y_reg);
            batch_y_cls.push(rows[pick].y_cls);
        }

        let loss = mlp_forward_backward(
            &weights,
            &mut grads,
            &batch_x,
            &batch_y_reg,
            &batch_y_cls,
            eff_batch,
            act,
            task,
        );
        let loss = check_finite(loss, "MLP training loss")?;
        final_loss = loss;

        let total_sq: f64 = grads.iter().map(LinearGrad::grad_sq).sum();
        let norm = check_finite(total_sq.sqrt(), "MLP gradient norm")?;
        if norm > GRAD_CLIP_NORM {
            let factor = GRAD_CLIP_NORM / norm;
            for g in &mut grads {
                g.scale_grad(factor);
            }
        }

        let lr = scheduled_lr(cfg.lr, step, cfg.steps, warmup);
        let bc1 = 1.0 - ADAM_BETA1.powi(step as i32);
        let bc2 = 1.0 - ADAM_BETA2.powi(step as i32);
        for (g, w) in grads.iter_mut().zip(weights.iter_mut()) {
            g.step_adamw(w, lr, cfg.weight_decay, bc1, bc2);
        }

        if step == 1 || step == cfg.steps || step.is_multiple_of(eval_every) {
            let (val_loss, val_acc) = if !val_idx.is_empty() {
                let (vl, va) = eval_mlp(&weights, &rows, &std_x, &val_idx, input_dim, act, task);
                check_finite(vl, "MLP validation loss")?;
                final_val_loss = Some(vl);
                final_val_acc = va;
                if best_val_loss.is_none_or(|b| vl < b) {
                    best_val_loss = Some(vl);
                    best_step = step;
                    best_weights = weights.clone();
                }
                (Some(vl), va)
            } else {
                if step == 1 || loss < best_train_loss {
                    best_train_loss = loss;
                    best_step = step;
                    best_weights = weights.clone();
                }
                (None, None)
            };

            trajectory.push(json!({
                "step": step,
                "loss": loss,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }));
        }
    }

    let best_val_acc = if !val_idx.is_empty() {
        eval_mlp(&best_weights, &rows, &std_x, &val_idx, input_dim, act, task).1
    } else {
        None
    };

    let checkpoint_struct = MlpCheckpoint {
        format: MLP_FORMAT.to_string(),
        config: cfg.clone(),
        input_dim,
        output_dim,
        feature_mean,
        feature_std,
        class_values,
        weights: best_weights,
    };
    let checkpoint = serde_json::to_value(&checkpoint_struct)
        .map_err(|e| format!("failed to serialize MLP checkpoint: {e}"))?;

    Ok(json!({
        "kind": "mlp-training",
        "task": cfg.task,
        "activation": cfg.activation,
        "input_dim": input_dim,
        "output_dim": output_dim,
        "train_rows": train_idx.len(),
        "val_rows": val_idx.len(),
        "params": params,
        "best_step": best_step,
        "final_loss": final_loss,
        "final_val_loss": final_val_loss,
        "best_val_loss": best_val_loss,
        "val_accuracy": best_val_acc.or(final_val_acc),
        "trajectory": trajectory,
        "checkpoint": checkpoint,
    }))
}

#[allow(dead_code)]
pub fn predict_mlp(checkpoint: &Value, x: &[f64]) -> Result<Value, String> {
    let ckpt: MlpCheckpoint = serde_json::from_value(checkpoint.clone())
        .map_err(|e| format!("invalid MLP checkpoint: {e}"))?;
    if ckpt.format != MLP_FORMAT {
        return Err(format!("unsupported checkpoint format '{}'", ckpt.format));
    }
    if x.len() != ckpt.input_dim {
        return Err(format!(
            "expected {} features, got {}",
            ckpt.input_dim,
            x.len()
        ));
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err("input features must be finite numbers".into());
    }
    if ckpt.feature_mean.len() != ckpt.input_dim
        || ckpt.feature_std.len() != ckpt.input_dim
        || !ckpt
            .feature_mean
            .iter()
            .chain(ckpt.feature_std.iter())
            .all(|v| v.is_finite())
    {
        return Err("invalid feature standardization parameters in checkpoint".into());
    }

    let act = Activation::parse(&ckpt.config.activation)?;
    let task = MlpTask::parse(&ckpt.config.task)?;
    if ckpt.weights.is_empty() {
        return Err("MLP checkpoint has no layers".into());
    }
    let mut expected_in = ckpt.input_dim;
    for (idx, lin) in ckpt.weights.iter().enumerate() {
        let expected_out = if idx + 1 == ckpt.weights.len() {
            ckpt.output_dim
        } else {
            lin.out_dim
        };
        lin.validate(expected_in, expected_out, &format!("mlp layer {idx}"))?;
        expected_in = lin.out_dim;
    }

    let std_x: Vec<f64> = x
        .iter()
        .zip(ckpt.feature_mean.iter().zip(ckpt.feature_std.iter()))
        .map(|(&xi, (&m, &s))| {
            let denom = if s.abs() < 1e-12 { 1.0 } else { s };
            (xi - m) / denom
        })
        .collect();

    let cache = mlp_forward_with_cache(&ckpt.weights, &std_x, 1, act);
    match task {
        MlpTask::Regression => {
            let pred = check_finite(cache.output[0], "MLP prediction")?;
            Ok(json!({
                "task": "regression",
                "prediction": pred,
            }))
        }
        MlpTask::Classification => {
            let max_l = cache
                .output
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut probs: Vec<f64> = cache.output.iter().map(|&l| (l - max_l).exp()).collect();
            let sum: f64 = probs.iter().sum();
            let mut best_idx = 0usize;
            let mut best_prob = f64::NEG_INFINITY;
            for (idx, p) in probs.iter_mut().enumerate() {
                *p /= sum;
                if *p > best_prob {
                    best_prob = *p;
                    best_idx = idx;
                }
            }
            let predicted_class = ckpt
                .class_values
                .as_ref()
                .and_then(|vals| vals.get(best_idx))
                .cloned()
                .unwrap_or_else(|| json!(best_idx));
            Ok(json!({
                "task": "classification",
                "predicted_class": predicted_class,
                "predicted_index": best_idx,
                "probabilities": probs,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_grad_close(ana: f64, fd: f64, label: &str) {
        let abs_err = (ana - fd).abs();
        let denom = ana.abs().max(fd.abs()).max(1e-8);
        let rel_err = abs_err / denom;
        assert!(
            abs_err < 1e-6 || rel_err < 1e-4,
            "{label}: analytical={ana}, finite_diff={fd}, abs_err={abs_err}, rel_err={rel_err}"
        );
    }

    fn check_slice_fd<F>(params: &mut [f64], grads: &[f64], eval_loss: &mut F, label: &str)
    where
        F: FnMut(&[f64]) -> f64,
    {
        let eps = 1e-6;
        for i in 0..params.len() {
            let orig = params[i];
            params[i] = orig + eps;
            let lp = eval_loss(params);
            params[i] = orig - eps;
            let lm = eval_loss(params);
            params[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            assert_grad_close(grads[i], fd, &format!("{label}[{i}]"));
        }
    }

    #[test]
    fn gpt_finite_difference_gradient_check() {
        let cfg = GptConfig {
            dim: 4,
            layers: 2,
            heads: 2,
            block_size: 4,
            steps: 1,
            batch_size: 2,
            lr: 0.01,
            weight_decay: 0.0,
            val_split: 0.0,
            seed: 7,
            warmup_steps: 0,
        };
        let vocab_size = 5;
        let mut rng = Rng64::new(cfg.seed);
        let mut weights = GptWeights::new(vocab_size, &cfg, &mut rng);
        // Perturb LN gammas away from uniform 1.0 to exercise non-trivial LN gradients
        for b in &mut weights.blocks {
            for g in &mut b.ln1.gamma {
                *g += rng.normal(0.2);
            }
            for g in &mut b.ln2.gamma {
                *g += rng.normal(0.2);
            }
        }
        for g in &mut weights.ln_f.gamma {
            *g += rng.normal(0.2);
        }

        let mut grads = GptTrainGrad::new(vocab_size, &cfg);
        let inputs = vec![0, 1, 2, 2, 3, 4];
        let targets = vec![1, 2, 3, 3, 4, 0];
        let batch_size = 2;
        let seq_len = 3;

        let _loss = gpt_forward_backward(
            &weights, &mut grads, &inputs, &targets, batch_size, seq_len, cfg.heads, cfg.dim,
            vocab_size,
        );

        let eval_fn = |w: &GptWeights| {
            let c =
                w.forward_with_cache(&inputs, batch_size, seq_len, cfg.heads, cfg.dim, vocab_size);
            softmax_cross_entropy(&c.logits, &targets, batch_size * seq_len, vocab_size, None)
        };

        let eps = 1e-6;
        macro_rules! check_gpt_field {
            ($grad:expr, $label:expr, $($field:tt)+) => {{
                let len = weights.$($field)+.len();
                for i in 0..len {
                    let orig = weights.$($field)+[i];
                    weights.$($field)+[i] = orig + eps;
                    let lp = eval_fn(&weights);
                    weights.$($field)+[i] = orig - eps;
                    let lm = eval_fn(&weights);
                    weights.$($field)+[i] = orig;
                    assert_grad_close(
                        $grad[i],
                        (lp - lm) / (2.0 * eps),
                        &format!("{}[{i}]", $label),
                    );
                }
            }};
        }

        check_gpt_field!(grads.tok_emb.grad, "tok_emb", tok_emb);
        check_gpt_field!(grads.pos_emb.grad, "pos_emb", pos_emb);
        for l in 0..cfg.layers {
            check_gpt_field!(
                grads.blocks[l].ln1.dgamma,
                format!("L{l}.ln1.gamma"),
                blocks[l].ln1.gamma
            );
            check_gpt_field!(
                grads.blocks[l].ln1.dbeta,
                format!("L{l}.ln1.beta"),
                blocks[l].ln1.beta
            );
            check_gpt_field!(grads.blocks[l].wq.dw, format!("L{l}.wq.w"), blocks[l].wq.w);
            check_gpt_field!(grads.blocks[l].wq.db, format!("L{l}.wq.b"), blocks[l].wq.b);
            check_gpt_field!(grads.blocks[l].wk.dw, format!("L{l}.wk.w"), blocks[l].wk.w);
            check_gpt_field!(grads.blocks[l].wk.db, format!("L{l}.wk.b"), blocks[l].wk.b);
            check_gpt_field!(grads.blocks[l].wv.dw, format!("L{l}.wv.w"), blocks[l].wv.w);
            check_gpt_field!(grads.blocks[l].wv.db, format!("L{l}.wv.b"), blocks[l].wv.b);
            check_gpt_field!(grads.blocks[l].wo.dw, format!("L{l}.wo.w"), blocks[l].wo.w);
            check_gpt_field!(grads.blocks[l].wo.db, format!("L{l}.wo.b"), blocks[l].wo.b);
            check_gpt_field!(
                grads.blocks[l].ln2.dgamma,
                format!("L{l}.ln2.gamma"),
                blocks[l].ln2.gamma
            );
            check_gpt_field!(
                grads.blocks[l].ln2.dbeta,
                format!("L{l}.ln2.beta"),
                blocks[l].ln2.beta
            );
            check_gpt_field!(grads.blocks[l].w1.dw, format!("L{l}.w1.w"), blocks[l].w1.w);
            check_gpt_field!(grads.blocks[l].w1.db, format!("L{l}.w1.b"), blocks[l].w1.b);
            check_gpt_field!(grads.blocks[l].w2.dw, format!("L{l}.w2.w"), blocks[l].w2.w);
            check_gpt_field!(grads.blocks[l].w2.db, format!("L{l}.w2.b"), blocks[l].w2.b);
        }
        check_gpt_field!(grads.ln_f.dgamma, "ln_f.gamma", ln_f.gamma);
        check_gpt_field!(grads.ln_f.dbeta, "ln_f.beta", ln_f.beta);
        check_gpt_field!(grads.w_lm.dw, "w_lm.w", w_lm.w);
        check_gpt_field!(grads.w_lm.db, "w_lm.b", w_lm.b);
    }

    #[test]
    fn mlp_finite_difference_gradient_check() {
        for act_name in ["gelu", "tanh", "sigmoid", "relu"] {
            let act = Activation::parse(act_name).unwrap();
            let mut rng = Rng64::new(123);
            let weights = init_mlp_weights(3, &[5, 4], 1, act, &mut rng);
            let mut grads: Vec<LinearGrad> = weights
                .iter()
                .map(|l| LinearGrad::new(l.in_dim, l.out_dim))
                .collect();
            let x = vec![0.4, -0.7, 1.1, -0.5, 0.9, -0.3];
            let y_reg = vec![1.25, -0.65];
            let y_cls = vec![0, 0];

            mlp_forward_backward(
                &weights,
                &mut grads,
                &x,
                &y_reg,
                &y_cls,
                2,
                act,
                MlpTask::Regression,
            );

            for l in 0..weights.len() {
                let mut w_copy = weights[l].w.clone();
                check_slice_fd(
                    &mut w_copy,
                    &grads[l].dw,
                    &mut |w_slice| {
                        let mut tmp = weights.clone();
                        tmp[l].w.copy_from_slice(w_slice);
                        let c = mlp_forward_with_cache(&tmp, &x, 2, act);
                        ((c.output[0] - y_reg[0]).powi(2) + (c.output[1] - y_reg[1]).powi(2)) * 0.5
                    },
                    &format!("reg.{act_name}.L{l}.w"),
                );
                let mut b_copy = weights[l].b.clone();
                check_slice_fd(
                    &mut b_copy,
                    &grads[l].db,
                    &mut |b_slice| {
                        let mut tmp = weights.clone();
                        tmp[l].b.copy_from_slice(b_slice);
                        let c = mlp_forward_with_cache(&tmp, &x, 2, act);
                        ((c.output[0] - y_reg[0]).powi(2) + (c.output[1] - y_reg[1]).powi(2)) * 0.5
                    },
                    &format!("reg.{act_name}.L{l}.b"),
                );
            }
        }

        // Classification softmax cross-entropy check
        let act = Activation::Tanh;
        let mut rng = Rng64::new(99);
        let weights = init_mlp_weights(3, &[6, 4], 3, act, &mut rng);
        let mut grads: Vec<LinearGrad> = weights
            .iter()
            .map(|l| LinearGrad::new(l.in_dim, l.out_dim))
            .collect();
        let x = vec![0.2, -0.8, 0.5, -1.1, 0.6, 0.3, 0.7, 0.1, -0.4];
        let y_cls = vec![0, 2, 1];
        let y_reg = vec![0.0, 0.0, 0.0];

        mlp_forward_backward(
            &weights,
            &mut grads,
            &x,
            &y_reg,
            &y_cls,
            3,
            act,
            MlpTask::Classification,
        );

        let eps = 1e-6;
        for l in 0..weights.len() {
            let mut tmp = weights.clone();
            for i in 0..tmp[l].w.len() {
                let orig = tmp[l].w[i];
                tmp[l].w[i] = orig + eps;
                let lp = softmax_cross_entropy(
                    &mlp_forward_with_cache(&tmp, &x, 3, act).output,
                    &y_cls,
                    3,
                    3,
                    None,
                );
                tmp[l].w[i] = orig - eps;
                let lm = softmax_cross_entropy(
                    &mlp_forward_with_cache(&tmp, &x, 3, act).output,
                    &y_cls,
                    3,
                    3,
                    None,
                );
                tmp[l].w[i] = orig;
                assert_grad_close(
                    grads[l].dw[i],
                    (lp - lm) / (2.0 * eps),
                    &format!("cls.L{l}.w[{i}]"),
                );
            }
            for i in 0..tmp[l].b.len() {
                let orig = tmp[l].b[i];
                tmp[l].b[i] = orig + eps;
                let lp = softmax_cross_entropy(
                    &mlp_forward_with_cache(&tmp, &x, 3, act).output,
                    &y_cls,
                    3,
                    3,
                    None,
                );
                tmp[l].b[i] = orig - eps;
                let lm = softmax_cross_entropy(
                    &mlp_forward_with_cache(&tmp, &x, 3, act).output,
                    &y_cls,
                    3,
                    3,
                    None,
                );
                tmp[l].b[i] = orig;
                assert_grad_close(
                    grads[l].db[i],
                    (lp - lm) / (2.0 * eps),
                    &format!("cls.L{l}.b[{i}]"),
                );
            }
        }
    }

    #[test]
    fn gpt_end_to_end_training_stream_and_embed() {
        let corpus = "alpha beta gamma! alpha beta gamma! ".repeat(14);
        let cfg = GptConfig {
            dim: 16,
            layers: 1,
            heads: 2,
            block_size: 16,
            steps: 140,
            batch_size: 4,
            lr: 0.02,
            weight_decay: 0.0,
            val_split: 0.1,
            seed: 42,
            warmup_steps: 5,
        };
        let res = train_gpt(&corpus, &cfg).expect("train_gpt should succeed");
        assert_eq!(res["kind"], "gpt-training");
        let traj = res["trajectory"].as_array().unwrap();
        let initial_loss = traj.first().unwrap()["loss"].as_f64().unwrap();
        let final_loss = res["final_loss"].as_f64().unwrap();
        assert!(
            final_loss < initial_loss * 0.4,
            "expected substantial loss reduction: initial={initial_loss}, final={final_loss}"
        );

        let ckpt = &res["checkpoint"];
        assert_eq!(ckpt["format"], TINYGPT_FORMAT);

        let mut chunks = Vec::new();
        let generated = generate_gpt_stream(ckpt, "alpha ", 24, 0.0, 4, 7, &mut |piece| {
            chunks.push(piece.to_string());
            true
        })
        .expect("generate_gpt_stream should succeed");
        assert!(!chunks.is_empty());
        assert_eq!(chunks.concat(), generated);
        assert!(
            generated.starts_with("beta"),
            "expected greedy continuation starting with 'beta', got '{generated}'"
        );

        // Early stop via callback
        let mut count = 0usize;
        let stopped = generate_gpt_stream(ckpt, "alpha ", 24, 0.0, 4, 7, &mut |_| {
            count += 1;
            count < 3
        })
        .expect("early stop should succeed");
        assert_eq!(stopped.chars().count(), 3);

        // Embeddings unit-norm and distinctness
        let emb_a = embed_gpt(ckpt, "alpha beta").expect("embed_gpt A");
        let emb_a2 = embed_gpt(ckpt, "alpha beta").expect("embed_gpt A2");
        let emb_b = embed_gpt(ckpt, "gamma!").expect("embed_gpt B");
        assert_eq!(emb_a.len(), cfg.dim);
        let norm: f32 = emb_a.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
        assert_eq!(emb_a, emb_a2);
        assert_ne!(emb_a, emb_b);
    }

    #[test]
    fn mlp_xor_and_regression_convergence() {
        // Non-linear XOR dataset (40 rows)
        let mut xor_lines = String::new();
        for i in 0..40 {
            let a = (i % 2) as f64;
            let b = ((i / 2) % 2) as f64;
            let y = ((i % 2) ^ ((i / 2) % 2)) as u64;
            let jitter = ((i as f64) * 0.003) - 0.06;
            xor_lines.push_str(&format!(
                "{{\"x\":[{},{}],\"y\":{}}}\n",
                a + jitter,
                b - jitter,
                y
            ));
        }

        let cls_cfg = MlpConfig {
            hidden_dims: vec![16, 8],
            activation: "gelu".to_string(),
            task: "classification".to_string(),
            steps: 220,
            batch_size: 16,
            lr: 0.03,
            weight_decay: 0.0,
            val_split: 0.2,
            seed: 42,
        };
        let cls_res = train_mlp(&xor_lines, &cls_cfg).expect("train_mlp classification");
        assert_eq!(cls_res["kind"], "mlp-training");
        let val_acc = cls_res["val_accuracy"].as_f64().unwrap();
        assert!(
            val_acc >= 0.9,
            "expected XOR accuracy >= 0.9, got {val_acc}"
        );

        let ckpt = &cls_res["checkpoint"];
        assert_eq!(ckpt["format"], MLP_FORMAT);
        assert_eq!(
            predict_mlp(ckpt, &[0.0, 0.0]).unwrap()["predicted_class"],
            0
        );
        assert_eq!(
            predict_mlp(ckpt, &[1.0, 1.0]).unwrap()["predicted_class"],
            0
        );
        assert_eq!(
            predict_mlp(ckpt, &[0.0, 1.0]).unwrap()["predicted_class"],
            1
        );
        assert_eq!(
            predict_mlp(ckpt, &[1.0, 0.0]).unwrap()["predicted_class"],
            1
        );

        // Regression dataset: y = 2.0 * x0 - 3.0 * x1 + 1.0
        let mut reg_lines = String::new();
        for i in 0..48 {
            let x0 = ((i % 7) as f64 - 3.0) * 0.5;
            let x1 = ((i / 7) as f64 - 3.0) * 0.5;
            let y = 2.0 * x0 - 3.0 * x1 + 1.0;
            reg_lines.push_str(&format!("{{\"x\":[{x0},{x1}],\"y\":{y}}}\n"));
        }
        let reg_cfg = MlpConfig {
            hidden_dims: vec![16],
            activation: "tanh".to_string(),
            task: "regression".to_string(),
            steps: 200,
            batch_size: 16,
            lr: 0.03,
            weight_decay: 0.0,
            val_split: 0.2,
            seed: 7,
        };
        let reg_res = train_mlp(&reg_lines, &reg_cfg).expect("train_mlp regression");
        let traj = reg_res["trajectory"].as_array().unwrap();
        let initial_loss = traj.first().unwrap()["loss"].as_f64().unwrap();
        let final_loss = reg_res["final_loss"].as_f64().unwrap();
        assert!(final_loss < initial_loss * 0.2);

        let pred = predict_mlp(&reg_res["checkpoint"], &[1.0, -1.0]).unwrap()["prediction"]
            .as_f64()
            .unwrap();
        assert!((pred - 6.0).abs() < 1.0, "expected ~6.0, got {pred}");
    }

    #[test]
    fn validation_and_error_paths() {
        assert!(train_gpt("abc", &GptConfig::default()).is_err());
        let bad_heads = GptConfig {
            dim: 16,
            heads: 3,
            ..GptConfig::default()
        };
        assert!(train_gpt("hello world test", &bad_heads).is_err());
        assert!(predict_mlp(&json!({"format": "wrong"}), &[1.0]).is_err());
        assert!(
            generate_gpt_stream(&json!({"format": "wrong"}), "a", 4, 0.5, 2, 1, &mut |_| {
                true
            })
            .is_err()
        );
    }
}
