"""
MSIA Phase 2 PoC -- Selective Copy Task (Hard Mode)
===================================================
Changes from Phase 1b:
  - Phase 2: cascade structure surface
    (structure depends on content_gate output)
  - legacy cumulative structure surface replaced with cascade_structure
  - duplicate structure-side content detector removed
  - legacy scan-only diagnostic removed from model registry
  - msia3_detach added as detached cascade ablation

Changes from Phase 1:
  - msia3_sfmx removed (softmax(log(s)) = L1 normalization, mathematically
    equivalent, invalid as independent ablation)
  - Checkpoint save/load added
  - --nl flag added (encoder layer count control, Experiment B: nl=0)
  - --experiment flag: train / intervention / ood
  - Experiment A (intervention): manipulate trained model's attention at
    inference time to test causal necessity
  - Experiment B (encoder weakening): nl=0, full load on cross-attention
  - Experiment C (ood): train L=20 -> eval L=40/80 for generalization test
  - Default seeds=3

Models (Phase 2):
  baseline : softmax multi-head cross-attention (O(L^2), reference)
  single   : low-rank bilinear, 1 surface only (blunt single-surface ablation)
  msia2    : content gate x bilinear (2 surfaces)
  msia3    : content gate x bilinear x cascade_structure (3 surfaces)
  msia3_sum: content gate + bilinear + cascade_structure (additive control)
  msia3_detach: msia3 with content_gate detached before cascade_structure

Phase 1 PoC: msia_poc.py (v1)
Phase 1b PoC: msia_poc_phase1b.py (v1b)
Phase 2 PoC: msia_poc_phase2.py (v2)

Usage:
  # Experiment B: encoder weakening bridge sweep (all models, 3 seeds)
  python msia_poc_phase2.py --nl 2 --seeds 3 --save_checkpoint
  python msia_poc_phase2.py --nl 1 --seeds 3 --save_checkpoint
  python msia_poc_phase2.py --nl 0 --seeds 3 --save_checkpoint

  # Experiment A: attention intervention (checkpoint required)
  python msia_poc_phase2.py --experiment train --save_checkpoint
  python msia_poc_phase2.py --experiment intervention --load_checkpoint checkpoints_v2/

  # Experiment C: OOD long sequences
  python msia_poc_phase2.py --experiment train --save_checkpoint
  python msia_poc_phase2.py --experiment ood --load_checkpoint checkpoints_v2/ --eval_lengths 40,80

  # Single model
  python msia_poc_phase2.py --model msia3 --nl 0

Hardware: RTX 5070 (12GB), VRAM 1-2GB
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math, time, argparse, json, os

VERSION = "2"

# -- Vocabulary ----------------------------------------------
N_DIGITS = 10
N_LETTERS = 26
SEP, SOS, EOS, PAD = 36, 37, 38, 39
VOCAB = 40
EPS = 1e-6


def tok_str(t):
    """Token ID -> human-readable string (for debug)."""
    if t < N_DIGITS:
        return str(t)
    if t < N_DIGITS + N_LETTERS:
        return chr(ord('A') + t - N_DIGITS)
    return {SEP: '|', SOS: '>', EOS: '.', PAD: '_'}.get(t, '?')


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def attention_entropy(score):
    p = score.clamp_min(EPS)
    return -(p * p.log()).sum(dim=-1).mean()


def mean_std(values):
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(var)


# -- Data Generation -----------------------------------------
def make_batch(B, L, N, device):
    """
    Selective Copy task.
    Copy N digits from L tokens in order of appearance.
    L and N are arguments so OOD eval can use different values from training.
    """
    src = torch.zeros(B, L + 1, dtype=torch.long, device=device)
    tgt_in = torch.zeros(B, N + 1, dtype=torch.long, device=device)
    tgt_out = torch.zeros(B, N + 1, dtype=torch.long, device=device)
    pos_out = torch.zeros(B, N, dtype=torch.long, device=device)
    for b in range(B):
        pos = torch.randperm(L, device=device)[:N].sort().values
        pos_out[b] = pos
        src[b, :L] = torch.randint(N_DIGITS, N_DIGITS + N_LETTERS, (L,), device=device)
        digits = torch.randint(0, N_DIGITS, (N,), device=device)
        src[b, pos] = digits
        src[b, L] = SEP
        tgt_in[b, 0] = SOS
        tgt_in[b, 1:] = digits
        tgt_out[b, :N] = digits
        tgt_out[b, N] = EOS
    return src, tgt_in, tgt_out, pos_out


# -- Sinusoidal Positional Encoding --------------------------
class PE(nn.Module):
    def __init__(self, d, maxlen=256):  # maxlen enlarged for OOD L=80+
        super().__init__()
        p = torch.zeros(maxlen, d)
        i = torch.arange(maxlen).unsqueeze(1).float()
        w = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        p[:, 0::2] = torch.sin(i * w)
        p[:, 1::2] = torch.cos(i * w)
        self.register_buffer('pe', p.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


# -- Shared Encoder (standard self-attention, shared by all models) --
class EncLayer(nn.Module):
    def __init__(self, d, nh, dff, drop):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, nh, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Linear(dff, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h, _ = self.sa(x, x, x)
        x = self.n1(x + self.drop(h))
        return self.n2(x + self.drop(self.ff(x)))


class Encoder(nn.Module):
    def __init__(self, d, nh, dff, nl, drop):
        super().__init__()
        self.layers = nn.ModuleList([EncLayer(d, nh, dff, drop) for _ in range(nl)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# ================================================================
# Cross-Attention Variants (this is the only experimental variable)
# ================================================================

def apply_intervention(score, intervention, pos_out=None, src=None):
    """
    Manipulate attention weights at inference time.
    score: (B, Lq, Lk) -- normalized attention weights
    intervention: dict with 'mode' key
      - 'mask_correct': zero out correct source positions, renormalize
      - 'random': replace with random weights
      - 'uniform': replace with uniform distribution
    pos_out: (B, N) -- correct source positions (for mask_correct)
    src: optional source token tensor; may also be provided in intervention['src']
    """
    mode = intervention['mode']
    if mode == 'uniform':
        Lk = score.size(-1)
        return torch.ones_like(score) / Lk
    elif mode == 'random':
        r = torch.rand_like(score)
        return r / r.sum(dim=-1, keepdim=True)
    elif mode == 'mask_correct':
        assert pos_out is not None, "mask_correct requires pos_out"
        src_seq = src if src is not None else intervention.get('src')
        assert src_seq is not None, "mask_correct requires src"
        masked = score.clone()
        B, Lq, Lk = score.shape
        N = pos_out.size(1)
        if src_seq.size(0) != B or src_seq.size(1) < Lk:
            raise ValueError("mask_correct src shape does not match score")
        src_seq = src_seq[:, :Lk]
        # mask every source position carrying the target digit value
        for b in range(B):
            for i in range(min(Lq, N)):
                target_digit = src_seq[b, pos_out[b, i]]
                masked[b, i, src_seq[b] == target_digit] = 0.0
        s = masked.sum(dim=-1, keepdim=True).clamp_min(EPS)
        return masked / s
    else:
        raise ValueError(f"Unknown intervention mode: {mode}")


class StdCrossAttn(nn.Module):
    """
    Baseline: softmax multi-head cross-attention.
    Uses explicit QKV projections (for intervention support).
    """
    def __init__(self, d, nh):
        super().__init__()
        assert d % nh == 0
        self.nh = nh
        self.dk = d // nh
        self.Wq = nn.Linear(d, d)
        self.Wk = nn.Linear(d, d)
        self.Wv = nn.Linear(d, d)
        self.Wo = nn.Linear(d, d)
        self.scale = self.dk ** -0.5

    def forward(self, query, kv, return_diagnostics=False, intervention=None,
                pos_out=None):
        B, Lq, D = query.shape
        Lk = kv.size(1)
        # multi-head projections
        q = self.Wq(query).view(B, Lq, self.nh, self.dk).transpose(1, 2)
        k = self.Wk(kv).view(B, Lk, self.nh, self.dk).transpose(1, 2)
        v = self.Wv(kv).view(B, Lk, self.nh, self.dk).transpose(1, 2)
        # (B, nh, Lq, dk) @ (B, nh, dk, Lk) -> (B, nh, Lq, Lk)
        attn = F.softmax(q @ k.transpose(-1, -2) * self.scale, dim=-1)
        # head-averaged score for diagnostics
        score = attn.mean(dim=1)  # (B, Lq, Lk)
        if intervention is not None:
            attn = attn.clone()
            # Apply intervention per head to preserve multi-head structure.
            for h in range(self.nh):
                attn[:, h, :, :] = apply_intervention(
                    attn[:, h, :, :], intervention, pos_out)
        out = attn @ v  # (B, nh, Lq, dk)
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        out = self.Wo(out)
        if return_diagnostics or intervention is not None:
            return dict(out=out, score=score, entropy=attention_entropy(score),
                        surfaces=[], surface_names=[])
        return out


class MSIACrossAttn(nn.Module):
    """
    Multi-Surface Intersection Attention (Phase 2).
    Always uses L1 normalization (msia3_sfmx retired in Phase 1).
    Phase 2 uses a cascade structure surface: content_gate defines the
    candidate map, and structure navigates that candidate space.
    Intervention parameter added (Experiment A: causal verification).
    """
    def __init__(self, d, n_surfaces=3, rank=8, combine='product',
                 structure_mode='cumsum', detach_structure=False):
        super().__init__()
        if combine not in ('product', 'sum'):
            raise ValueError(f"unknown combine: {combine}")
        if structure_mode != 'cumsum':
            raise ValueError(f"unknown structure_mode: {structure_mode}")
        self.ns = n_surfaces
        self.combine = combine
        self.structure_mode = structure_mode
        self.detach_structure = detach_structure
        self.use_s1 = n_surfaces >= 2
        self.use_s2 = n_surfaces >= 1
        self.use_s3 = n_surfaces >= 3
        self.Wv = nn.Linear(d, d)
        self.Wo = nn.Linear(d, d)
        if self.use_s1 or self.use_s3:
            self.cg = nn.Sequential(
                nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, 1))
        if self.use_s2:
            self.Wq = nn.Linear(d, rank, bias=False)
            self.Wk = nn.Linear(d, rank, bias=False)
            self.lr_scale = rank ** -0.5
        if self.use_s3:
            self.mu_proj = nn.Linear(d, 1)
            self.tau_proj = nn.Linear(d, 1)

    def _structure_surface(self, query, candidate_map):
        """
        Navigate candidate space defined by content_gate.
        candidate_map: (B, Lk, 1) sigmoid output from content_gate.
        """
        cum = torch.cumsum(candidate_map.squeeze(-1), dim=1)
        mu = F.softplus(self.mu_proj(query)).squeeze(-1) + 1.0
        tau = F.softplus(self.tau_proj(query)).squeeze(-1) + 0.1
        diff = cum.unsqueeze(1) - mu.unsqueeze(-1)
        return torch.exp(-diff.pow(2) / (2 * tau.unsqueeze(-1).pow(2)))

    def _combine(self, surfaces):
        if self.combine == 'sum':
            return torch.stack(surfaces, dim=0).sum(dim=0)
        score = surfaces[0]
        for surface in surfaces[1:]:
            score = score * surface
        return score

    def forward(self, query, kv, return_diagnostics=False, intervention=None,
                pos_out=None):
        B, Lq, D = query.shape
        v = self.Wv(kv)
        surfaces = []
        surface_names = []

        cg = None
        if self.use_s1 or self.use_s3:
            cg = torch.sigmoid(self.cg(kv))

        if self.use_s2:
            q_lr = self.Wq(query)
            k_lr = self.Wk(kv)
            s2 = torch.sigmoid(q_lr @ k_lr.transpose(-1, -2) * self.lr_scale)
            surfaces.append(s2)
            surface_names.append('bilinear')
        if self.use_s1:
            s1 = cg.transpose(1, 2).expand(B, Lq, -1)
            surfaces.append(s1)
            surface_names.append('content_gate')
        if self.use_s3:
            cg_for_structure = cg.detach() if self.detach_structure else cg
            surfaces.append(self._structure_surface(query, cg_for_structure))
            surface_names.append('cascade_structure')

        raw_score = self._combine(surfaces)
        # Always L1 normalization
        score = raw_score.clamp_min(EPS)
        score = score / score.sum(dim=-1, keepdim=True)

        if intervention is not None:
            score = apply_intervention(score, intervention, pos_out)

        out = self.Wo(score @ v)
        if return_diagnostics or intervention is not None:
            return dict(out=out, score=score, entropy=attention_entropy(score),
                        surfaces=surfaces, surface_names=surface_names)
        return out


# -- Full Model ----------------------------------------------
class Model(nn.Module):
    def __init__(self, kind, d=128, nh=4, dff=256, nl=2, drop=0.1,
                 n_surfaces=3, rank=8, combine='product',
                 structure_mode='cumsum', detach_structure=False):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, d)
        self.pe = PE(d)
        self.enc = Encoder(d, nh, dff, nl, drop)
        if kind == 'baseline':
            self.xattn = StdCrossAttn(d, nh)
        else:
            self.xattn = MSIACrossAttn(d, n_surfaces=n_surfaces, rank=rank,
                                       combine=combine,
                                       structure_mode=structure_mode,
                                       detach_structure=detach_structure)
        self.ff = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Linear(dff, d))
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)
        self.proj = nn.Linear(d, VOCAB)

    def forward(self, src, tgt_in, return_diagnostics=False,
                intervention=None, pos_out=None):
        enc = self.enc(self.pe(self.emb(src)))
        dec = self.pe(self.emb(tgt_in))
        if return_diagnostics or intervention is not None:
            diag = self.xattn(dec, enc, return_diagnostics=True,
                              intervention=intervention, pos_out=pos_out)
            xout = diag['out']
            diag = {k: v for k, v in diag.items() if k != 'out'}
        else:
            xout = self.xattn(dec, enc)
            diag = None
        dec = self.ln1(dec + self.drop(xout))
        dec = self.ln2(dec + self.drop(self.ff(dec)))
        logits = self.proj(dec)
        if return_diagnostics or intervention is not None:
            return logits, diag
        return logits


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -- Evaluation ----------------------------------------------
def evaluate_accuracy(model, L, N, B, dev, n_batches=20):
    """L, N as args so OOD eval can use different values from training."""
    model.eval()
    ct, tt, cs, ts = 0, 0, 0, 0
    with torch.no_grad():
        for _ in range(n_batches):
            src, ti, to, _ = make_batch(B, L, N, dev)
            pred = model(src, ti).argmax(-1)
            ct += (pred == to).sum().item()
            tt += to.numel()
            cs += (pred == to).all(-1).sum().item()
            ts += B
    return ct / tt, cs / ts


def diagnose_attention(model, L, N, B, dev, n_batches=20):
    model.eval()
    mass_sum, entropy_sum, top1_sum, n_items = 0.0, 0.0, 0.0, 0
    surface_sums, surface_mins, surface_maxs, surface_counts = [], [], [], []
    with torch.no_grad():
        for _ in range(n_batches):
            src, ti, _, pos = make_batch(B, L, N, dev)
            _, diag = model(src, ti, return_diagnostics=True)
            score = diag['score'][:, :N, :]
            mass = score.gather(-1, pos.unsqueeze(-1)).squeeze(-1)
            top1 = score.argmax(dim=-1)
            count = B * N
            mass_sum += mass.sum().item()
            entropy_sum += attention_entropy(score).item() * count
            top1_sum += (top1 == pos).sum().item()
            n_items += count

            for i, surface in enumerate(diag['surfaces']):
                s = surface[:, :N, :]
                while len(surface_sums) <= i:
                    surface_sums.append(0.0)
                    surface_mins.append(float('inf'))
                    surface_maxs.append(float('-inf'))
                    surface_counts.append(0)
                surface_sums[i] += s.sum().item()
                surface_mins[i] = min(surface_mins[i], s.min().item())
                surface_maxs[i] = max(surface_maxs[i], s.max().item())
                surface_counts[i] += s.numel()

    surfaces = []
    for i, total in enumerate(surface_sums):
        name = diag.get('surface_names', [])[i] if i < len(diag.get('surface_names', [])) else str(i)
        surfaces.append(dict(index=i, name=name, mean=total / surface_counts[i],
                             min=surface_mins[i], max=surface_maxs[i]))
    if n_items == 0:
        return dict(correct_pos_mass=0.0, entropy=0.0,
                    top1_pos_acc=0.0, surfaces=surfaces)
    return dict(correct_pos_mass=mass_sum / n_items,
                entropy=entropy_sum / n_items,
                top1_pos_acc=top1_sum / n_items,
                surfaces=surfaces)


def evaluate_intervention(model, L, N, B, dev, mode, n_batches=20):
    """
    Experiment A: manipulate attention at inference, observe accuracy change.
    mode: 'mask_correct' / 'random' / 'uniform'
    """
    model.eval()
    ct, tt, cs, ts = 0, 0, 0, 0
    with torch.no_grad():
        for _ in range(n_batches):
            src, ti, to, pos = make_batch(B, L, N, dev)
            intervention = {'mode': mode, 'src': src}
            logits, _ = model(src, ti, return_diagnostics=True,
                              intervention=intervention, pos_out=pos)
            pred = logits.argmax(-1)
            ct += (pred == to).sum().item()
            tt += to.numel()
            cs += (pred == to).all(-1).sum().item()
            ts += B
    return dict(mode=mode, tok_acc=ct / tt, seq_acc=cs / ts)


# -- Training ------------------------------------------------
def run_train(name, kind, n_surfaces, cfg, dev, combine='product',
              structure_mode='cumsum', detach_structure=False,
              seed=0, save_checkpoint=False, ckpt_dir='checkpoints_v2'):
    set_seed(seed)
    m = Model(kind, d=cfg['d'], nh=cfg['nh'], dff=cfg['dff'], nl=cfg['nl'],
              drop=cfg['drop'], n_surfaces=n_surfaces, rank=cfg['rank'],
              combine=combine, structure_mode=structure_mode,
              detach_structure=detach_structure).to(dev)
    npar = count_params(m)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg['lr'])

    print(f"\n{'=' * 64}")
    print(f" {name} (v{VERSION})")
    print(f" params: {npar:,}  |  kind: {kind}  |  surfaces: "
          f"{n_surfaces if kind != 'baseline' else 'N/A (softmax)'}  |  "
          f"combine: {combine}  |  structure: {structure_mode}  |  "
          f"detach_structure: {detach_structure}  |  nl: {cfg['nl']}  |  "
          f"seed: {seed}")
    print(f"{'=' * 64}")

    t0 = time.time()
    ta, sa, best_seq = 0.0, 0.0, 0.0
    history = []

    for step in range(1, cfg['steps'] + 1):
        m.train()
        src, ti, to, _ = make_batch(cfg['B'], cfg['L'], cfg['N'], dev)
        logits = m(src, ti)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB), to.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()

        if step % cfg['ev'] == 0:
            ta, sa = evaluate_accuracy(m, cfg['L'], cfg['N'], cfg['B'], dev)
            best_seq = max(best_seq, sa)
            el = time.time() - t0
            print(f"  step {step:5d} | loss {loss.item():.4f} | "
                  f"tok {ta:.4f} | seq {sa:.4f} | best_seq {best_seq:.4f} | "
                  f"{el:.1f}s")
            history.append(dict(step=step, loss=loss.item(),
                                tok_acc=ta, seq_acc=sa))

    if not history:
        ta, sa = evaluate_accuracy(m, cfg['L'], cfg['N'], cfg['B'], dev)
        best_seq = max(best_seq, sa)
        history.append(dict(step=cfg['steps'], loss=0.0,
                            tok_acc=ta, seq_acc=sa))

    diagnostics = diagnose_attention(m, cfg['L'], cfg['N'], cfg['B'], dev)
    print(f"  attention | mass {diagnostics['correct_pos_mass']:.4f} | "
          f"entropy {diagnostics['entropy']:.4f} | "
          f"top1_pos {diagnostics['top1_pos_acc']:.4f}")

    # -- Sample predictions --
    m.eval()
    with torch.no_grad():
        src, ti, to, _ = make_batch(4, cfg['L'], cfg['N'], dev)
        pred = m(src, ti).argmax(-1)
        print(f"\n  Sample predictions:")
        for b in range(min(4, src.size(0))):
            s = ''.join(tok_str(t.item()) for t in src[b])
            p = ''.join(tok_str(t.item()) for t in pred[b])
            g = ''.join(tok_str(t.item()) for t in to[b])
            print(f"    src: {s}  pred: {p}  gold: {g}  "
                  f"{'OK' if p == g else 'NG'}")

    # -- Checkpoint save --
    if save_checkpoint:
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir,
                                 f"{name}_nl{cfg['nl']}_seed{seed}.pt")
        torch.save({
            'model_state_dict': m.state_dict(),
            'name': name, 'kind': kind, 'n_surfaces': n_surfaces,
            'combine': combine, 'structure_mode': structure_mode,
            'detach_structure': detach_structure, 'seed': seed, 'cfg': cfg,
            'tok_acc': ta, 'seq_acc': sa, 'best_seq': best_seq,
            'attention': diagnostics,
        }, ckpt_path)
        print(f"  checkpoint saved: {ckpt_path}")

    return dict(name=name, seed=seed, params=npar, kind=kind,
                n_surfaces=n_surfaces, combine=combine,
                structure_mode=structure_mode,
                detach_structure=detach_structure,
                tok_acc=ta, seq_acc=sa, best_seq=best_seq,
                attention=diagnostics, time=time.time() - t0,
                history=history, nl=cfg['nl'])


# -- Model Registry (Phase 2) --------------------------------
MODELS = {
    'baseline':  ('baseline', 0),
    'single':    ('msia',     1),
    'msia2':     ('msia',     2),
    'msia3':     ('msia',     3),
    'msia3_sum': ('msia',     3),
    'msia3_detach': ('msia',  3),
}

MODEL_OPTIONS = {
    'msia3_sum': dict(combine='sum'),
    'msia3_detach': dict(detach_structure=True),
}

ALL_MODELS = ['baseline', 'single', 'msia2', 'msia3', 'msia3_sum',
              'msia3_detach']


def get_model_spec(name):
    kind, ns = MODELS[name]
    opts = dict(combine='product', structure_mode='cumsum',
                detach_structure=False)
    opts.update(MODEL_OPTIONS.get(name, {}))
    return kind, ns, opts


def load_checkpoint_model(ckpt_path, cfg, dev):
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    name = ckpt.get('name')
    if name not in MODELS:
        print(f"\n  ERROR: unknown model name in checkpoint: {name} ({ckpt_path})")
        return None

    saved_cfg = ckpt.get('cfg')
    if not isinstance(saved_cfg, dict):
        print(f"\n  ERROR: checkpoint has no valid cfg: {ckpt_path}")
        return None

    required_keys = ('d', 'nh', 'dff', 'nl', 'drop', 'rank')
    missing = [key for key in required_keys if key not in saved_cfg]
    if missing:
        print(f"\n  ERROR: checkpoint cfg missing keys {missing}: {ckpt_path}")
        return None

    reg_kind, reg_ns, reg_opts = get_model_spec(name)
    reg_combine = reg_opts.get('combine', 'product')
    reg_structure_mode = reg_opts.get('structure_mode', 'cumsum')
    reg_detach_structure = reg_opts.get('detach_structure', False)
    saved_kind = ckpt.get('kind', reg_kind)
    saved_ns = ckpt.get('n_surfaces', reg_ns)
    saved_combine = ckpt.get('combine', reg_combine)
    saved_structure_mode = ckpt.get('structure_mode', reg_structure_mode)
    saved_detach_structure = ckpt.get('detach_structure',
                                      reg_detach_structure)
    saved_spec = (saved_kind, saved_ns, saved_combine, saved_structure_mode,
                  saved_detach_structure)
    reg_spec = (reg_kind, reg_ns, reg_combine, reg_structure_mode,
                reg_detach_structure)
    if saved_spec != reg_spec:
        print(f"    WARNING: checkpoint spec differs from registry for {name}; "
              "using checkpoint spec")

    for key in ('d', 'nh', 'rank'):
        if key in cfg and saved_cfg[key] != cfg[key]:
            print(f"    WARNING: checkpoint cfg['{key}']={saved_cfg[key]} "
                  f"differs from current cfg['{key}']={cfg[key]}; "
                  "using checkpoint value")

    m = Model(saved_kind, d=saved_cfg['d'], nh=saved_cfg['nh'],
              dff=saved_cfg['dff'], nl=saved_cfg['nl'],
              drop=saved_cfg['drop'], n_surfaces=saved_ns,
              rank=saved_cfg['rank'], combine=saved_combine,
              structure_mode=saved_structure_mode,
              detach_structure=saved_detach_structure).to(dev)
    m.load_state_dict(ckpt['model_state_dict'])
    return ckpt, name, saved_cfg, m


# -- Experiment A: Intervention ------------------------------
def run_intervention(ckpt_dir, cfg, dev):
    """Load trained checkpoints, manipulate attention for causal verification."""
    print(f"\n{'#' * 64}")
    print(f" EXPERIMENT A: Attention Intervention (Causal Verification)")
    print(f"{'#' * 64}")

    ckpt_files = [f for f in os.listdir(ckpt_dir) if f.endswith('.pt')]
    if not ckpt_files:
        print(f"  ERROR: no checkpoints found in {ckpt_dir}")
        return []

    results = []
    modes = ['mask_correct', 'random', 'uniform']
    for ckpt_file in sorted(ckpt_files):
        ckpt_path = os.path.join(ckpt_dir, ckpt_file)
        loaded = load_checkpoint_model(ckpt_path, cfg, dev)
        if loaded is None:
            continue
        ckpt, name, saved_cfg, m = loaded
        print(f"\n  {name} (seed={ckpt['seed']}, nl={saved_cfg['nl']})")
        print(f"    original: seq {ckpt['seq_acc']:.4f}")

        for mode in modes:
            r = evaluate_intervention(m, saved_cfg['L'], saved_cfg['N'],
                                      saved_cfg['B'], dev, mode)
            print(f"    {mode:<15} | tok {r['tok_acc']:.4f} | seq {r['seq_acc']:.4f}")
            results.append(dict(
                name=name, seed=ckpt['seed'], nl=saved_cfg['nl'],
                original_seq=ckpt['seq_acc'],
                intervention_mode=mode,
                tok_acc=r['tok_acc'], seq_acc=r['seq_acc'],
                delta_seq=r['seq_acc'] - ckpt['seq_acc'],
            ))
    return results


# -- Experiment C: OOD ---------------------------------------
def run_ood(ckpt_dir, eval_lengths, cfg, dev):
    """Load trained checkpoints, evaluate on out-of-distribution lengths."""
    print(f"\n{'#' * 64}")
    print(f" EXPERIMENT C: OOD Long Sequence (Generalization Test)")
    print(f" eval_lengths: {eval_lengths}")
    print(f"{'#' * 64}")

    ckpt_files = [f for f in os.listdir(ckpt_dir) if f.endswith('.pt')]
    if not ckpt_files:
        print(f"  ERROR: no checkpoints found in {ckpt_dir}")
        return []

    results = []
    for ckpt_file in sorted(ckpt_files):
        ckpt_path = os.path.join(ckpt_dir, ckpt_file)
        loaded = load_checkpoint_model(ckpt_path, cfg, dev)
        if loaded is None:
            continue
        ckpt, name, saved_cfg, m = loaded
        print(f"\n  {name} (seed={ckpt['seed']}, nl={saved_cfg['nl']})")
        print(f"    train L={saved_cfg['L']} N={saved_cfg['N']}: "
              f"seq {ckpt['seq_acc']:.4f}")

        for L_test in eval_lengths:
            eval_cases = [
                ('fixed_N', saved_cfg['N']),
                ('proportional_N', L_test // 4),
            ]
            for condition, N_test in eval_cases:
                if N_test > L_test:
                    print(f"    ERROR: skip {condition} L={L_test} N={N_test} "
                          "(N must be <= L)")
                    continue
                ta, sa = evaluate_accuracy(m, L_test, N_test, saved_cfg['B'], dev)
                diag = diagnose_attention(m, L_test, N_test, saved_cfg['B'], dev)
                print(f"    test  {condition:<14} L={L_test} N={N_test}: "
                      f"seq {sa:.4f} | mass {diag['correct_pos_mass']:.4f} | "
                      f"entropy {diag['entropy']:.4f}")
                results.append(dict(
                    name=name, seed=ckpt['seed'], nl=saved_cfg['nl'],
                    condition=condition,
                    train_L=saved_cfg['L'], train_N=saved_cfg['N'],
                    test_L=L_test, test_N=N_test,
                    tok_acc=ta, seq_acc=sa, attention=diag,
                ))
    return results


# -- Summary -------------------------------------------------
def summarize_results(results):
    summary = []
    for name in MODELS:
        rows = [r for r in results if r['name'] == name]
        if not rows:
            continue
        item = dict(name=name, params=rows[0]['params'], nl=rows[0].get('nl'))
        for key in ('tok_acc', 'seq_acc', 'best_seq', 'time'):
            mean, std = mean_std([r[key] for r in rows])
            item[f'{key}_mean'] = mean
            item[f'{key}_std'] = std
        for key in ('correct_pos_mass', 'entropy', 'top1_pos_acc'):
            mean, std = mean_std([r['attention'][key] for r in rows])
            item[f'attn_{key}_mean'] = mean
            item[f'attn_{key}_std'] = std
        summary.append(item)
    return summary


def print_summary(summary):
    print(f"\n{'=' * 80}")
    print(f" RESULTS SUMMARY (v{VERSION})")
    print(f"{'=' * 80}")
    hdr = (f"{'Model':<12} {'Params':>10} {'Tok Acc':>17} {'Seq Acc':>17} "
           f"{'Best Seq':>17} {'Mass':>17} {'Entropy':>17}")
    print(f" {hdr}")
    print(f" {'-' * len(hdr)}")
    for r in summary:
        print(f" {r['name']:<12} {r['params']:>10,} "
              f"{r['tok_acc_mean']:>7.4f}+/-{r['tok_acc_std']:<7.4f} "
              f"{r['seq_acc_mean']:>7.4f}+/-{r['seq_acc_std']:<7.4f} "
              f"{r['best_seq_mean']:>7.4f}+/-{r['best_seq_std']:<7.4f} "
              f"{r['attn_correct_pos_mass_mean']:>7.4f}+/-"
              f"{r['attn_correct_pos_mass_std']:<7.4f} "
              f"{r['attn_entropy_mean']:>7.4f}+/-"
              f"{r['attn_entropy_std']:<7.4f}")


# -- Main ----------------------------------------------------
def main():
    pa = argparse.ArgumentParser(
        description=f'MSIA Phase 2 PoC (v{VERSION})')
    pa.add_argument('--experiment', choices=['train', 'intervention', 'ood'],
                    default='train',
                    help='Experiment mode: train, intervention (Exp A), ood (Exp C)')
    pa.add_argument('--model', choices=['all'] + list(MODELS), default='all')
    pa.add_argument('--steps', type=int, default=5000)
    pa.add_argument('--nl', type=int, default=2,
                    help='Number of encoder layers (Experiment B: nl=0)')
    pa.add_argument('--seq_len', type=int, default=20)
    pa.add_argument('--n_tgt', type=int, default=5)
    pa.add_argument('--batch', type=int, default=128)
    pa.add_argument('--rank', type=int, default=8)
    pa.add_argument('--d_model', type=int, default=128)
    pa.add_argument('--eval_every', type=int, default=500)
    pa.add_argument('--device', default=None)
    pa.add_argument('--seed', type=int, default=0)
    pa.add_argument('--seeds', type=int, default=3,
                    help='Number of seeds to run (default 3)')
    pa.add_argument('--save_checkpoint', action='store_true',
                    help='Save checkpoint after training')
    pa.add_argument('--load_checkpoint', type=str, default=None,
                    help='Checkpoint directory to load (for intervention/ood)')
    pa.add_argument('--eval_lengths', type=str, default='40,80',
                    help='OOD eval sequence lengths (comma-separated)')
    a = pa.parse_args()

    if a.n_tgt > a.seq_len:
        print("ERROR: n_tgt must be <= seq_len")
        return
    if a.seq_len + 1 > 256:
        print("ERROR: seq_len must be <= 255 (PE maxlen=256)")
        return

    dev = torch.device(a.device if a.device else
                       ('cuda' if torch.cuda.is_available() else 'cpu'))
    cfg = dict(d=a.d_model, nh=4, dff=a.d_model * 2, nl=a.nl, drop=0.1,
               rank=a.rank, L=a.seq_len, N=a.n_tgt, B=a.batch,
               lr=3e-4, steps=a.steps, ev=a.eval_every, evb=20)

    print(f"MSIA Phase 2 PoC (v{VERSION})")
    print(f"Device: {dev}")
    print(f"Experiment: {a.experiment}")
    print(f"Task: selective copy  L={cfg['L']}  N={cfg['N']}")
    print(f"Config: d={cfg['d']}  rank={cfg['rank']}  nl={cfg['nl']}  "
          f"steps={cfg['steps']}  batch={cfg['B']}  "
          f"seed={a.seed}  seeds={a.seeds}")

    # -- Experiment routing --
    if a.experiment == 'intervention':
        if a.load_checkpoint is None:
            print("ERROR: --load_checkpoint required for intervention experiment")
            return
        results = run_intervention(a.load_checkpoint, cfg, dev)
        out_path = f'msia_phase2_intervention_results.json'
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nIntervention results saved to {out_path}")
        return

    if a.experiment == 'ood':
        if a.load_checkpoint is None:
            print("ERROR: --load_checkpoint required for ood experiment")
            return
        eval_lengths = [int(x) for x in a.eval_lengths.split(',')]
        if any(L + 1 > 256 for L in eval_lengths):
            print("ERROR: eval_lengths must be <= 255 (PE maxlen=256)")
            return
        results = run_ood(a.load_checkpoint, eval_lengths, cfg, dev)
        out_path = f'msia_phase2_ood_results.json'
        with open(out_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nOOD results saved to {out_path}")
        return

    # -- Experiment train (default) --
    todo = ALL_MODELS if a.model == 'all' else [a.model]
    results = []
    for seed in range(a.seed, a.seed + a.seeds):
        for name in todo:
            kind, ns, opts = get_model_spec(name)
            results.append(run_train(
                name, kind, ns, cfg, dev, seed=seed,
                save_checkpoint=a.save_checkpoint, **opts))

    summary = summarize_results(results)
    print_summary(summary)

    # -- Save JSON --
    out_path = f'msia_phase2_nl{cfg["nl"]}_results.json'
    serializable = dict(version=VERSION, config=cfg,
                        seed=a.seed, seeds=a.seeds,
                        runs=results, summary=summary)
    with open(out_path, 'w') as f:
        json.dump(serializable, f, indent=2, default=str)
    print(f"\nResults saved to {out_path}")


if __name__ == '__main__':
    main()
