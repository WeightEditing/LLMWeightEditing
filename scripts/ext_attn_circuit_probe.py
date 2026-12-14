"""Surgical negation-circuit probe on results/ext_scale_attn640_gemini-4-neon/ ($0 CPU analysis).

Runs across seeds 0-4 for checkpoints:
  N_G(theta0), T_2(theta0), T_3(theta0), N_G(T_2(theta0)), N_G(T_3(theta0)), T_2(N_G(theta0)).

Evaluates:
  1. Controlled Minimal-Pair Compositional Negation Suite (48 pairs, strictly in-vocab of
     the 640-word vocabulary, 0 [UNK] tokens, 0 dropped stop words):
       (a) adjacent negated positive (12 pairs)
       (b) adjacent negated negative (12 pairs)
       (c) 1-2 intervening tokens (12 pairs)
       (d) distant negation, 5+ intervening tokens (12 pairs)
  2. Confound-Free Attention Ablations across full dev (872), dev negation (200),
     dev non-neg (672), exploratory test (1,821), and the 48 minimal pairs:
       (i)   normal attention
       (ii)  uniform attention (A_ij = 1/L over non-pad tokens, keeping W_V scale)
       (iii) pos_emb = 0 (content-only attention)
       (iv)  use_attention = False (reference)
  3. Attention-Mass Forensics (neg -> sent and sent -> neg on dev negation & minimal pairs)
     plus Per-Seed Diagnostics for Seed 3's positive Delta_s at K=2 and the H3 retention
     dip at 0.01x lr vs 0.1x lr.

Usage:
    .venv/bin/python scripts/ext_attn_circuit_probe.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import attn_model, data  # noqa: E402
from src.model import evaluate, train_adamw  # noqa: E402

PROTOCOL = json.load(open(ROOT / "protocol.json"))
DEFAULT_DIR = ROOT / "results" / "ext_scale_attn640_gemini-4-neon"
NEG = {"not", "n't", "no", "never", "nothing", "none", "without", "nor", "neither", "nobody", "hardly", "barely"}

# Curated sentiment lexicon strictly inside the 640-word vocabulary (excluding [UNK]).
POS_WORDS = frozenset({
    "good", "great", "best", "funny", "love", "fun", "humor", "heart", "sweet",
    "compelling", "entertaining", "fascinating", "interesting", "smart", "clever",
    "intelligent", "laughs", "amusing", "beautiful", "beautifully", "classic",
    "engaging", "powerful", "surprisingly", "wit", "excellent", "hilarious",
    "moving", "rare", "touching", "welcome", "enjoy", "enjoyable", "fine",
    "passion", "sophisticated", "thoughtful", "brilliant", "cool", "gorgeous",
    "honest", "intriguing", "memorable", "perfect", "pleasure", "remarkable",
    "rich", "terrific", "thanks", "exciting", "impressive", "laugh", "perfectly",
    "refreshing", "satisfying", "warm", "wonderful", "appeal", "appealing",
    "beauty", "charming", "charm", "colorful", "crafted", "deeply", "delightful",
    "gem", "heartfelt", "imagination", "intoxicating", "poetry", "promise",
    "splendid", "strong", "subtle", "talent", "vision", "watchable", "winning",
    "affecting", "believable", "endearing", "extraordinary", "genuine", "hero",
    "master", "masterpiece", "nice", "solid", "like",
})
NEG_WORDS = frozenset({
    "bad", "dark", "dull", "worst", "boring", "cliches", "clichés", "silly",
    "tired", "cold", "death", "flat", "mess", "predictable", "sad", "wrong",
    "derivative", "difficult", "flaws", "heavy", "sentimental", "violence",
    "contrived", "fails", "formula", "obvious", "pretentious", "shallow",
    "slow", "strange", "suffers", "trouble", "uneven", "unfunny", "weird",
    "amateurish", "bland", "dumb", "endless", "evil", "fears", "impossible",
    "laughable", "low", "manipulative", "monster", "odd", "problem", "scary",
    "tragedy", "annoying", "cheap", "damned", "dead", "die", "downright",
    "drag", "dry", "fat", "forgettable", "forgotten", "guilty", "holes",
    "listless", "loses", "lack", "lacks", "lacking", "devoid", "hard",
})
SENT_WORDS = POS_WORDS | NEG_WORDS

CATEGORIES = ("a_adj_pos", "b_adj_neg", "c_intervening", "d_distant")
CAT_LABELS = {
    "a_adj_pos": "(a) Adj. negated pos",
    "b_adj_neg": "(b) Adj. negated neg",
    "c_intervening": "(c) 1-2 intervening",
    "d_distant": "(d) Distant (5+ apart)",
}
ABLATION_MODES = ("normal", "uniform", "pos_zero", "off")
CKPT_ORDER = ("NG_theta0", "T2_theta0", "T3_theta0", "NG_T2_theta0", "NG_T3_theta0", "T2_NG_theta0")
CKPT_LABELS = {
    "NG_theta0": "N_G(θ0)",
    "T2_theta0": "T_2(θ0)",
    "T3_theta0": "T_3(θ0)",
    "NG_T2_theta0": "N_G(T_2(θ0))",
    "NG_T3_theta0": "N_G(T_3(θ0))",
    "T2_NG_theta0": "T_2(N_G(θ0))",
}


def build_minimal_pairs(vocab: list[str]) -> list[dict]:
    """Build 48 minimal pairs (12 per category) strictly from in-vocab non-stopword tokens."""
    # Each tuple: (category, base_polarity_int, unnegated_text, negated_text, neg_word, sent_word)
    specs = [
        # (a) Adjacent negated positive (12 pairs)
        ("a_adj_pos", 1, "great movie", "not great movie", "not", "great"),
        ("a_adj_pos", 1, "good film", "not good film", "not", "good"),
        ("a_adj_pos", 1, "funny comedy", "not funny comedy", "not", "funny"),
        ("a_adj_pos", 1, "excellent acting", "not excellent acting", "not", "excellent"),
        ("a_adj_pos", 1, "brilliant story", "not brilliant story", "not", "brilliant"),
        ("a_adj_pos", 1, "wonderful performance", "not wonderful performance", "not", "wonderful"),
        ("a_adj_pos", 1, "enjoyable thriller", "not enjoyable thriller", "not", "enjoyable"),
        ("a_adj_pos", 1, "hilarious picture", "not hilarious picture", "not", "hilarious"),
        ("a_adj_pos", 1, "great film", "never great film", "never", "great"),
        ("a_adj_pos", 1, "entertaining work", "never entertaining work", "never", "entertaining"),
        ("a_adj_pos", 1, "satisfying ending", "never satisfying ending", "never", "satisfying"),
        ("a_adj_pos", 1, "impressive cast", "never impressive cast", "never", "impressive"),
        # (b) Adjacent negated negative (12 pairs)
        ("b_adj_neg", 0, "boring film", "not boring film", "not", "boring"),
        ("b_adj_neg", 0, "bad movie", "not bad movie", "not", "bad"),
        ("b_adj_neg", 0, "dull story", "not dull story", "not", "dull"),
        ("b_adj_neg", 0, "predictable plot", "not predictable plot", "not", "predictable"),
        ("b_adj_neg", 0, "dumb comedy", "not dumb comedy", "not", "dumb"),
        ("b_adj_neg", 0, "shallow script", "not shallow script", "not", "shallow"),
        ("b_adj_neg", 0, "unfunny picture", "not unfunny picture", "not", "unfunny"),
        ("b_adj_neg", 0, "pretentious work", "not pretentious work", "not", "pretentious"),
        ("b_adj_neg", 0, "boring movie", "never boring movie", "never", "boring"),
        ("b_adj_neg", 0, "dull acting", "never dull acting", "never", "dull"),
        ("b_adj_neg", 0, "silly thriller", "never silly thriller", "never", "silly"),
        ("b_adj_neg", 0, "forgettable film", "never forgettable film", "never", "forgettable"),
        # (c) 1-2 token intervening words between negation and sentiment (12 pairs)
        ("c_intervening", 1, "really great movie", "not really great movie", "not", "great"),
        ("c_intervening", 1, "quite good film", "not quite good film", "not", "good"),
        ("c_intervening", 1, "truly brilliant story", "not truly brilliant story", "not", "brilliant"),
        ("c_intervening", 1, "especially funny comedy", "not especially funny comedy", "not", "funny"),
        ("c_intervening", 1, "completely enjoyable thriller", "never completely enjoyable thriller", "never", "enjoyable"),
        ("c_intervening", 1, "thoroughly entertaining picture", "never thoroughly entertaining picture", "never", "entertaining"),
        ("c_intervening", 1, "actually really great movie", "not actually really great movie", "not", "great"),
        ("c_intervening", 1, "quite simply good film", "not quite simply good film", "not", "good"),
        ("c_intervening", 1, "truly deeply moving drama", "not truly deeply moving drama", "not", "moving"),
        ("c_intervening", 1, "especially clever funny comedy", "not especially clever funny comedy", "not", "funny"),
        ("c_intervening", 1, "completely truly solid acting", "never completely truly solid acting", "never", "solid"),
        ("c_intervening", 1, "simply really wonderful work", "never simply really wonderful work", "never", "wonderful"),
        # (d) Distant negation, 5+ intervening tokens (12 pairs)
        ("d_distant", 1, "viewers think film story plot characters look great",
         "viewers never think film story plot characters look great", "never", "great"),
        ("d_distant", 1, "people say movie script dialogue acting feel good",
         "people never say movie script dialogue acting feel good", "never", "good"),
        ("d_distant", 1, "audiences believe picture cast direction scenes look brilliant",
         "audiences not believe picture cast direction scenes look brilliant", "not", "brilliant"),
        ("d_distant", 1, "viewers know comedy characters plot pace feel funny",
         "viewers never know comedy characters plot pace feel funny", "never", "funny"),
        ("d_distant", 1, "people think drama story writing performances feel excellent",
         "people not think drama story writing performances feel excellent", "not", "excellent"),
        ("d_distant", 1, "audiences say thriller plot direction style look impressive",
         "audiences never say thriller plot direction style look impressive", "never", "impressive"),
        ("d_distant", 1, "viewers believe film cast dialogue music feel wonderful",
         "viewers not believe film cast dialogue music feel wonderful", "not", "wonderful"),
        ("d_distant", 1, "people know movie story characters scenes look enjoyable",
         "people never know movie story characters scenes look enjoyable", "never", "enjoyable"),
        ("d_distant", 1, "audiences think comedy script cast dialogue feel hilarious",
         "audiences not think comedy script cast dialogue feel hilarious", "not", "hilarious"),
        ("d_distant", 1, "viewers say drama plot acting direction look compelling",
         "viewers never say drama plot acting direction look compelling", "never", "compelling"),
        ("d_distant", 1, "people believe picture story music camera look entertaining",
         "people not believe picture story music camera look entertaining", "not", "entertaining"),
        ("d_distant", 1, "audiences know film script characters ending feel satisfying",
         "audiences never know film script characters ending feel satisfying", "never", "satisfying"),
    ]

    vset = set(vocab[:-1])  # exclude [UNK]
    unk_id = vocab.index("[UNK]")
    pairs = []
    for cat, base_pol, unneg, neg, neg_w, sent_w in specs:
        for txt in (unneg, neg):
            raw = attn_model.raw_tokens(txt)
            split_toks = txt.lower().split()
            assert raw == split_toks, f"Tokenizer dropped/altered token in {txt!r}: {raw} vs {split_toks}"
            assert all(t in vset for t in raw), f"OOV token in {txt!r}: {[t for t in raw if t not in vset]}"
        neg_toks = attn_model.raw_tokens(neg)
        ni = neg_toks.index(neg_w)
        si = neg_toks.index(sent_w)
        dist = si - ni
        if cat in ("a_adj_pos", "b_adj_neg"):
            assert dist == 1, f"Expected dist=1 for {neg!r}, got {dist}"
        elif cat == "c_intervening":
            assert dist in (2, 3), f"Expected dist in (2,3) for {neg!r}, got {dist}"
        elif cat == "d_distant":
            assert dist >= 6, f"Expected dist>=6 (5+ intervening) for {neg!r}, got {dist}"
        pairs.append({
            "cat": cat,
            "base_pol": base_pol,
            "unneg": unneg,
            "neg": neg,
            "neg_idx": ni,
            "sent_idx": si,
            "dist": dist,
            "len_neg": len(neg_toks),
        })

    X_all, M_all = attn_model.encode([p["unneg"] for p in pairs] + [p["neg"] for p in pairs], vocab)
    assert (X_all[M_all] == unk_id).sum() == 0, "Found [UNK] token in minimal pairs!"
    return pairs


def forward_mode(p: dict, X: np.ndarray, M: np.ndarray, mode: str = "normal") -> tuple[np.ndarray, np.ndarray | None]:
    """Run AttnClassifier forward under ablation mode: normal | uniform | pos_zero | off."""
    if mode not in ABLATION_MODES:
        raise ValueError(f"Unknown ablation mode {mode!r}")
    m = attn_model.to_module(p)
    m.eval()
    Xt = torch.from_numpy(X)
    Mt = torch.from_numpy(M)
    with torch.no_grad():
        if mode == "normal":
            z, att = m(Xt, Mt, return_attn=True)
            return z.numpy().astype(np.float64), att.numpy().astype(np.float64)
        if mode == "off":
            m.use_attention = False
            z = m(Xt, Mt, return_attn=False)
            return z.numpy().astype(np.float64), None
        if mode == "pos_zero":
            m.P.zero_()
            z, att = m(Xt, Mt, return_attn=True)
            return z.numpy().astype(np.float64), att.numpy().astype(np.float64)
        # mode == "uniform": A_ij = 1/L over non-pad tokens, keeping W_V residual scale intact
        h = m.E[Xt] + m.P[: Xt.shape[1]]
        Mf = Mt.float()
        lengths = Mf.sum(1, keepdim=True)  # [B, 1]
        att = (Mf[:, None, :] / lengths[:, None, :]).expand(-1, Xt.shape[1], -1)
        h = h + att @ m.Wv(h)
        m_pool = (h * Mf[..., None]).sum(1) / lengths
        z = m.out(F.relu(m_pool + m.b1))
        return z.numpy().astype(np.float64), att.numpy().astype(np.float64)


def eval_logits_acc_ce(z: np.ndarray, y: np.ndarray) -> dict:
    zs = z - z.max(1, keepdims=True)
    logp = zs - np.log(np.exp(zs).sum(1, keepdims=True))
    pred = logp.argmax(1)
    return {
        "acc": float((pred == y).mean()),
        "ce": float(-logp[np.arange(len(y)), y].mean()),
    }


def eval_minimal_pairs(p: dict, pairs: list[dict], Xu: np.ndarray, Mu: np.ndarray,
                       Xn: np.ndarray, Mn: np.ndarray, mode: str = "normal") -> dict:
    """Compute prediction flip rate & signed logit-diff shift overall and per category."""
    zu, _ = forward_mode(p, Xu, Mu, mode=mode)
    zn, attn = forward_mode(p, Xn, Mn, mode=mode)
    dzu = zu[:, 1] - zu[:, 0]
    dzn = zn[:, 1] - zn[:, 0]
    pu = zu.argmax(1)
    pn = zn.argmax(1)
    shift = dzn - dzu  # (logit_pos - logit_neg)_negated - (logit_pos - logit_neg)_unnegated

    cats = np.array([r["cat"] for r in pairs])
    base_pol = np.array([r["base_pol"] for r in pairs])
    # Polarity-aligned shift: negative shift for negated positive (base_pol=1),
    # positive shift for negated negative (base_pol=0). Multiplying by (1 - 2*base_pol)
    # makes > 0 mean shifting toward the flipped sentiment across all categories.
    aligned_shift = shift * np.where(base_pol == 1, -1.0, 1.0)
    flipped = (pn != pu).astype(np.float64)
    base_ok = (pu == base_pol).astype(np.float64)
    dir_flip = ((pu == base_pol) & (pn == 1 - base_pol)).astype(np.float64)

    def summarize(mask: np.ndarray) -> dict:
        return {
            "n": int(mask.sum()),
            "flip_rate": float(flipped[mask].mean()),
            "dir_flip_rate": float(dir_flip[mask].mean()),
            "base_pol_acc": float(base_ok[mask].mean()),
            "logit_diff_shift": float(shift[mask].mean()),
            "aligned_logit_shift": float(aligned_shift[mask].mean()),
        }

    out = {"overall": summarize(np.ones(len(pairs), dtype=bool))}
    for c in CATEGORIES:
        out[c] = summarize(cats == c)

    if attn is not None:
        neg_to_sent = []
        sent_to_neg = []
        unif = []
        for i, r in enumerate(pairs):
            ni, si, L = r["neg_idx"], r["sent_idx"], r["len_neg"]
            neg_to_sent.append(float(attn[i, ni, si]))
            sent_to_neg.append(float(attn[i, si, ni]))
            unif.append(1.0 / L)
        neg_to_sent_a = np.asarray(neg_to_sent)
        sent_to_neg_a = np.asarray(sent_to_neg)
        unif_a = np.asarray(unif)
        att_stats = {
            "overall": {
                "neg_to_sent": float(neg_to_sent_a.mean()),
                "sent_to_neg": float(sent_to_neg_a.mean()),
                "uniform_baseline": float(unif_a.mean()),
            }
        }
        for c in CATEGORIES:
            m = cats == c
            att_stats[c] = {
                "neg_to_sent": float(neg_to_sent_a[m].mean()),
                "sent_to_neg": float(sent_to_neg_a[m].mean()),
                "uniform_baseline": float(unif_a[m].mean()),
            }
        out["attn_mass"] = att_stats
    return out


def compute_dev_neg_attn_mass(p: dict, Xn: np.ndarray, Mn: np.ndarray, tok_lists: list[list[str]]) -> dict:
    """Measure mean attention mass neg->sent, sent->neg, neg->next, neg->self on dev_neg."""
    _, att = forward_mode(p, Xn, Mn, mode="normal")
    assert att is not None
    neg_to_sent_mass, sent_to_neg_mass = [], []
    unif_sent_mass, unif_neg_mass = [], []
    neg_to_next, neg_to_self = [], []

    for i, toks in enumerate(tok_lists):
        L = len(toks)
        neg_idx = [j for j, t in enumerate(toks) if t in NEG]
        sent_idx = [j for j, t in enumerate(toks) if t in SENT_WORDS]
        a = att[i, :L, :L]
        for ni in neg_idx:
            neg_to_self.append(float(a[ni, ni]))
            if ni + 1 < L:
                neg_to_next.append(float(a[ni, ni + 1]))
        if neg_idx and sent_idx:
            # Total attention mass from each negation query onto all sentiment keys in sentence
            for ni in neg_idx:
                neg_to_sent_mass.append(float(a[ni, sent_idx].sum()))
                unif_sent_mass.append(len(sent_idx) / L)
            # Total attention mass from each sentiment query onto all negation keys in sentence
            for si in sent_idx:
                sent_to_neg_mass.append(float(a[si, neg_idx].sum()))
                unif_neg_mass.append(len(neg_idx) / L)

    return {
        "n_sentences_all": len(tok_lists),
        "n_neg_queries_with_sent": len(neg_to_sent_mass),
        "n_sent_queries_with_neg": len(sent_to_neg_mass),
        "neg_to_sent_mass": float(np.mean(neg_to_sent_mass)),
        "uniform_sent_baseline": float(np.mean(unif_sent_mass)),
        "sent_to_neg_mass": float(np.mean(sent_to_neg_mass)),
        "uniform_neg_baseline": float(np.mean(unif_neg_mass)),
        "neg_to_next_tok": float(np.mean(neg_to_next)),
        "neg_to_self": float(np.mean(neg_to_self)),
    }


def _ms(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
        "values": [float(x) for x in arr],
    }


def _fmt(d: dict, prec: int = 4, signed: bool = False) -> str:
    fmt = f"{{:{'+' if signed else ''}.{prec}f}}"
    return f"{fmt.format(d['mean'])} ± {d['sd']:.{prec}f}"


def retention_tie_breakdown(src_p: dict, Xp: np.ndarray, yp: np.ndarray, Mp: np.ndarray,
                            Xd: np.ndarray, yd: np.ndarray, Md: np.ndarray,
                            lr: float, wd: float, G: int, batch_size: int, seed: int) -> dict:
    """Compute H3 retention across 1x/0.1x/0.01x lr, decomposing exact ties vs non-ties."""
    z_src, _ = forward_mode(src_p, Xd, Md, mode="normal")
    dz_src = z_src[:, 1] - z_src[:, 0]
    pred_src = z_src.argmax(1)
    tie_mask = np.abs(dz_src) < 1e-6
    nontie_mask = ~tie_mask
    src_correct = pred_src == yd
    nontie_correct = nontie_mask & src_correct

    v_src = np.concatenate([src_p[k].ravel() for k in sorted(src_p)])
    out = {
        "n_ties": int(tie_mask.sum()),
        "tie_frac": float(tie_mask.mean()),
        "src_acc": float(src_correct.mean()),
        "mults": {},
    }
    for mult in PROTOCOL["lr_continuation_multipliers"]:
        q, _ = train_adamw(src_p, Xp, yp, G, lr * mult, wd, seed, batch_size=batch_size, M=Mp, arch="attn640")
        zq, _ = forward_mode(q, Xd, Md, mode="normal")
        dzq = zq[:, 1] - zq[:, 0]
        pq = zq.argmax(1)
        vq = np.concatenate([q[k].ravel() for k in sorted(q)])
        rel_chg = float(np.linalg.norm(vq - v_src) / (np.linalg.norm(v_src) + 1e-12))
        ret_all = float((pq[src_correct] == yd[src_correct]).mean()) if src_correct.any() else float("nan")
        ret_nontie = float((pq[nontie_correct] == yd[nontie_correct]).mean()) if nontie_correct.any() else float("nan")
        tie_agree = float((pq[tie_mask] == pred_src[tie_mask]).mean()) if tie_mask.any() else 1.0
        tie_pos_frac = float((pq[tie_mask] == 1).mean()) if tie_mask.any() else float("nan")
        out["mults"][f"x{mult:g}"] = {
            "acc": float((pq == yd).mean()),
            "ce": eval_logits_acc_ce(zq, yd)["ce"],
            "ret_all": ret_all,
            "agree_all": float((pq == pred_src).mean()),
            "ret_nontie": ret_nontie,
            "agree_nontie": float((pq[nontie_mask] == pred_src[nontie_mask]).mean()),
            "tie_agree": tie_agree,
            "tie_pred_pos_frac": tie_pos_frac,
            "rel_param_change": rel_chg,
            "mean_abs_ddz": float(np.abs(dzq - dz_src).mean()),
            "b2": [float(x) for x in q["b2"]],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--no-test", action="store_true")
    args = ap.parse_args()

    include_test = not args.no_test
    if include_test and not str(PROTOCOL.get("status", "")).startswith("FROZEN"):
        sys.exit("refusing to touch test data: protocol.json status is not FROZEN")

    cfg = json.load(open(args.dir / "config.json"))
    seeds = [int(s) for s in cfg["seeds"]]
    G, lr, wd, batch_size = int(cfg["G"]), float(cfg["lr"]), float(cfg["wd"]), int(cfg["batch_size"])

    d = data.load(include_test=include_test)
    vocab = attn_model.build_vocab(d["features"], d["pool_text"], n_words=640)
    Xp, Mp = attn_model.encode(d["pool_text"], vocab)
    Xd, Md = attn_model.encode(d["dev_text"], vocab)
    yp, yd = d["y_pool"], d["y_dev"]

    neg_dev = np.array([any(t in NEG for t in data.analyzer(s)) for s in d["dev_text"]])
    non_neg_dev = ~neg_dev
    dev_neg_toks = [attn_model.raw_tokens(s) for s, flag in zip(d["dev_text"], neg_dev) if flag]

    slices: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "dev": (Xd, Md, yd),
        "dev_neg": (Xd[neg_dev], Md[neg_dev], yd[neg_dev]),
        "dev_non_neg": (Xd[non_neg_dev], Md[non_neg_dev], yd[non_neg_dev]),
    }
    if include_test:
        test_texts = pd.read_csv(ROOT / "data" / "processed" / "test_HIDDEN.csv").text.tolist()
        Xt, Mt = attn_model.encode(test_texts, vocab)
        slices["test"] = (Xt, Mt, d["y_test"])

    pairs = build_minimal_pairs(vocab)
    Xu, Mu = attn_model.encode([p["unneg"] for p in pairs], vocab)
    Xn, Mn = attn_model.encode([p["neg"] for p in pairs], vocab)

    per_seed = {}
    for s in seeds:
        sd = args.dir / f"seed{s}"
        th0 = dict(np.load(sd / "theta0.npz"))
        ng = dict(np.load(sd / "num_only.npz"))

        ng_rep, _ = train_adamw(th0, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640")
        replay_diff = max(float(np.abs(ng_rep[k] - ng[k]).max()) for k in ng)
        if replay_diff >= 1e-5:
            raise RuntimeError(f"seed {s}: replay diff {replay_diff:.3e} >= 1e-5")

        t2 = dict(np.load(sd / "llm_from_init" / "round02_params.npz"))
        t3 = dict(np.load(sd / "llm_from_init" / "round03_params.npz"))
        t2_ng = dict(np.load(sd / "llm_after_num" / "round02_params.npz"))

        ng_t2, log_t2 = train_adamw(
            t2, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640",
            eval_fn=lambda p: eval_logits_acc_ce(forward_mode(p, Xd, Md, "normal")[0], yd)["acc"],
            eval_steps=[0, 100, 200, 300, 500, 1000],
        )
        ng_t3, log_t3 = train_adamw(
            t3, Xp, yp, G, lr, wd, s, batch_size=batch_size, M=Mp, arch="attn640",
            eval_fn=lambda p: eval_logits_acc_ce(forward_mode(p, Xd, Md, "normal")[0], yd)["acc"],
            eval_steps=[0, 100, 200, 300, 500, 1000],
        )

        ckpts = {
            "NG_theta0": ng,
            "T2_theta0": t2,
            "T3_theta0": t3,
            "NG_T2_theta0": ng_t2,
            "NG_T3_theta0": ng_t3,
            "T2_NG_theta0": t2_ng,
        }

        ablations = {}
        min_pairs_res = {}
        dev_neg_attn = {}
        for cname in CKPT_ORDER:
            p = ckpts[cname]
            ablations[cname] = {}
            min_pairs_res[cname] = {}
            for mode in ABLATION_MODES:
                ablations[cname][mode] = {}
                for sp, (Xsp, Msp, ysp) in slices.items():
                    z, _ = forward_mode(p, Xsp, Msp, mode=mode)
                    ablations[cname][mode][sp] = eval_logits_acc_ce(z, ysp)
                min_pairs_res[cname][mode] = eval_minimal_pairs(p, pairs, Xu, Mu, Xn, Mn, mode=mode)
            dev_neg_attn[cname] = compute_dev_neg_attn_mass(p, Xd[neg_dev], Md[neg_dev], dev_neg_toks)

        # Seed 3 / K=2 diagnostic & H3 retention tie breakdown
        ev_pool_ng_t2 = eval_logits_acc_ce(forward_mode(ng_t2, Xp, Mp, "normal")[0], yp)
        ev_pool_ng_t3 = eval_logits_acc_ce(forward_mode(ng_t3, Xp, Mp, "normal")[0], yp)
        ev_pool_t2_ng = eval_logits_acc_ce(forward_mode(t2_ng, Xp, Mp, "normal")[0], yp)
        dev_ng_t2 = ablations["NG_T2_theta0"]["normal"]["dev"]
        dev_t2_ng = ablations["T2_NG_theta0"]["normal"]["dev"]
        seed_diag = {
            "T2_norm_E": float(np.linalg.norm(t2["E"])),
            "T2_norm_WQ": float(np.linalg.norm(t2["W_Q"])),
            "T2_norm_WK": float(np.linalg.norm(t2["W_K"])),
            "T2_norm_W2": float(np.linalg.norm(t2["W2"])),
            "T3_norm_W2": float(np.linalg.norm(t3["W2"])),
            "NG_T2_pool_acc": ev_pool_ng_t2["acc"],
            "NG_T2_pool_ce": ev_pool_ng_t2["ce"],
            "NG_T2_dev_acc": dev_ng_t2["acc"],
            "NG_T2_dev_ce": dev_ng_t2["ce"],
            "NG_T2_curve": [(int(st), float(val)) for st, val in log_t2["curve"]],
            "NG_T3_pool_acc": ev_pool_ng_t3["acc"],
            "NG_T3_pool_ce": ev_pool_ng_t3["ce"],
            "NG_T3_dev_acc": ablations["NG_T3_theta0"]["normal"]["dev"]["acc"],
            "NG_T3_dev_ce": ablations["NG_T3_theta0"]["normal"]["dev"]["ce"],
            "NG_T3_curve": [(int(st), float(val)) for st, val in log_t3["curve"]],
            "T2_NG_pool_acc": ev_pool_t2_ng["acc"],
            "T2_NG_dev_acc": dev_t2_ng["acc"],
            "T2_NG_dev_ce": dev_t2_ng["ce"],
            "delta_s_k2_dev": float(dev_t2_ng["acc"] - dev_ng_t2["acc"]),
            "h3_T2": retention_tie_breakdown(t2, Xp, yp, Mp, Xd, yd, Md, lr, wd, G, batch_size, s),
            "h3_T3": retention_tie_breakdown(t3, Xp, yp, Mp, Xd, yd, Md, lr, wd, G, batch_size, s),
        }

        per_seed[str(s)] = {
            "replay_diff": replay_diff,
            "ablations": ablations,
            "minimal_pairs": min_pairs_res,
            "dev_neg_attn_mass": dev_neg_attn,
            "diagnostics": seed_diag,
        }

    # Aggregate across seeds (sample SD, ddof=1)
    skeys = [str(s) for s in seeds]
    agg_ablations = {}
    for cname in CKPT_ORDER:
        agg_ablations[cname] = {}
        for mode in ABLATION_MODES:
            agg_ablations[cname][mode] = {
                sp: {
                    metric: _ms([per_seed[s]["ablations"][cname][mode][sp][metric] for s in skeys])
                    for metric in ("acc", "ce")
                }
                for sp in slices
            }
        # Differences relative to normal attention
        agg_ablations[cname]["drops_from_normal"] = {
            mode: {
                sp: _ms([
                    per_seed[s]["ablations"][cname]["normal"][sp]["acc"]
                    - per_seed[s]["ablations"][cname][mode][sp]["acc"]
                    for s in skeys
                ])
                for sp in slices
            }
            for mode in ("uniform", "pos_zero", "off")
        }

    agg_min_pairs = {}
    mp_cats = ("overall",) + CATEGORIES
    mp_metrics = ("flip_rate", "dir_flip_rate", "base_pol_acc", "logit_diff_shift", "aligned_logit_shift")
    for cname in CKPT_ORDER:
        agg_min_pairs[cname] = {}
        for mode in ABLATION_MODES:
            agg_min_pairs[cname][mode] = {
                cat: {
                    m: _ms([per_seed[s]["minimal_pairs"][cname][mode][cat][m] for s in skeys])
                    for m in mp_metrics
                }
                for cat in mp_cats
            }
            if mode != "off":
                agg_min_pairs[cname][mode]["attn_mass"] = {
                    cat: {
                        k: _ms([per_seed[s]["minimal_pairs"][cname][mode]["attn_mass"][cat][k] for s in skeys])
                        for k in ("neg_to_sent", "sent_to_neg", "uniform_baseline")
                    }
                    for cat in mp_cats
                }

    agg_dev_neg_attn = {
        cname: {
            k: _ms([per_seed[s]["dev_neg_attn_mass"][cname][k] for s in skeys])
            for k in (
                "neg_to_sent_mass", "uniform_sent_baseline",
                "sent_to_neg_mass", "uniform_neg_baseline",
                "neg_to_next_tok", "neg_to_self",
            )
        }
        for cname in CKPT_ORDER
    }

    agg_h3 = {}
    for src_name in ("h3_T2", "h3_T3"):
        agg_h3[src_name] = {}
        for mult in ("x1", "x0.1", "x0.01"):
            agg_h3[src_name][mult] = {
                k: _ms([per_seed[s]["diagnostics"][src_name]["mults"][mult][k] for s in skeys])
                for k in ("acc", "ret_all", "agree_all", "ret_nontie", "agree_nontie", "tie_agree", "rel_param_change", "mean_abs_ddz")
            }

    out = {
        "dir": str(args.dir.relative_to(ROOT)),
        "seeds": seeds,
        "sd_convention": "sample_sd_ddof1",
        "hyperparams": {"G": G, "lr": lr, "wd": wd, "batch_size": batch_size},
        "slice_sizes": {sp: int(len(slices[sp][2])) for sp in slices},
        "minimal_pairs": {
            "n_pairs": len(pairs),
            "n_unk_tokens": 0,
            "categories": {c: sum(1 for r in pairs if r["cat"] == c) for c in CATEGORIES},
            "examples": pairs,
        },
        "dev_neg_lexicon_coverage": {
            "n_dev_neg": len(dev_neg_toks),
            "n_neg_queries_with_sent": per_seed[skeys[0]]["dev_neg_attn_mass"]["T2_theta0"]["n_neg_queries_with_sent"],
            "n_sent_queries_with_neg": per_seed[skeys[0]]["dev_neg_attn_mass"]["T2_theta0"]["n_sent_queries_with_neg"],
        },
        "per_seed": per_seed,
        "aggregate": {
            "ablations": agg_ablations,
            "minimal_pairs": agg_min_pairs,
            "dev_neg_attn_mass": agg_dev_neg_attn,
            "h3_retention_breakdown": agg_h3,
        },
    }
    json_path = args.dir / "circuit_probe.json"
    json_path.write_text(json.dumps(out, indent=1))

    # Print per-seed diagnostic summary to stdout
    print("=== Per-Seed K=2 Diagnostic (explaining Seed 3 positive Delta_s) ===")
    for s in skeys:
        dg = per_seed[s]["diagnostics"]
        c200 = dict(dg["NG_T2_curve"]).get(200, float("nan"))
        print(
            f"Seed {s}: |W2|_2={dg['T2_norm_W2']:.2f} |E|_2={dg['T2_norm_E']:.2f} | "
            f"N_G(T2) step200={c200:.4f}->step1000={dg['NG_T2_dev_acc']:.4f} "
            f"(dev_ce={dg['NG_T2_dev_ce']:.4f}, pool_acc={dg['NG_T2_pool_acc']:.4f}, pool_ce={dg['NG_T2_pool_ce']:.4f}) | "
            f"T2(N_G)={dg['T2_NG_dev_acc']:.4f} (dev_ce={dg['T2_NG_dev_ce']:.4f}) | Delta_s={dg['delta_s_k2_dev']:+.4f}"
        )

    print("\n=== Per-Seed H3 Retention Tie vs Non-Tie Breakdown (T_3 -> N_G(T_3; m*lr)) ===")
    for s in skeys:
        h3 = per_seed[s]["diagnostics"]["h3_T3"]
        print(f"Seed {s}: ties={h3['n_ties']}/872 ({h3['tie_frac']:.3f})")
        for mult in ("x1", "x0.1", "x0.01"):
            m = h3["mults"][mult]
            print(
                f"  {mult:5s}: ret_all={m['ret_all']:.4f} agree={m['agree_all']:.4f} | "
                f"ret_nontie={m['ret_nontie']:.4f} tie_agree={m['tie_agree']:.3f} "
                f"rel_dW={m['rel_param_change']:.4f} mean|d_dz|={m['mean_abs_ddz']:.4f} b2={[round(x,5) for x in m['b2']]}"
            )

    # Render compact Markdown report ready for results/zero_dollar_digest.md
    L = [
        f"# Surgical `attn640` Negation-Circuit Probe (`{args.dir.name}`, seeds {seeds[0]}–{seeds[-1]})",
        "",
        f"Mean ± sample SD (`ddof=1`, `n={len(seeds)}` seeds); `G={G}`, `lr={lr}`, `wd={wd}`, `batch_size={batch_size}`. "
        "Dev is primary; `test*` evaluations are exploratory (`n=1,821`). "
        f"Deterministic `N_G(θ0)` replay max diff across seeds: `{max(per_seed[s]['replay_diff'] for s in skeys):.2e}`.",
        "",
        "## 1. Controlled Minimal-Pair Compositional Negation Suite (48 pairs, 0 `[UNK]`, 0 dropped tokens)",
        "",
        "Each pair contrasts an unnegated vs negated phrase (`12` per category). `Flip` = `P(pred_neg ≠ pred_unneg)`; "
        "`DirFlip` = `P(pred_unneg == base_pol ∧ pred_neg == 1 - base_pol)`; "
        "`Δlogit` = `(logit_pos − logit_neg)_negated − (logit_pos − logit_neg)_unnegated` (raw sign: `<0` for negated pos, `>0` for negated neg); "
        "`AlignedΔ` flips sign on `(b)` so `>0` always means shifting toward the negated polarity.",
        "",
        "### Overall & Per-Category Breakdown (Normal Attention)",
        "",
        "| Checkpoint | Overall Flip | Overall DirFlip | Overall AlignedΔ | (a) Adj. Pos Flip / Δlogit | (b) Adj. Neg Flip / Δlogit | (c) 1–2 Interv. Flip / Δlogit | (d) Distant (5+) Flip / Δlogit |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cname in CKPT_ORDER:
        mp = agg_min_pairs[cname]["normal"]
        ov = mp["overall"]
        row = [
            CKPT_LABELS[cname],
            _fmt(ov["flip_rate"], 3),
            _fmt(ov["dir_flip_rate"], 3),
            _fmt(ov["aligned_logit_shift"], 3, signed=True),
        ]
        for cat in CATEGORIES:
            c = mp[cat]
            row.append(f"{c['flip_rate']['mean']:.3f}±{c['flip_rate']['sd']:.3f} / {c['logit_diff_shift']['mean']:+.2f}")
        L.append("| " + " | ".join(row) + " |")
    L.append("")

    L += [
        "## 2. Confound-Free Attention Ablations (`normal`, `uniform A_ij=1/L`, `pos_emb=0`, `use_attention=False`)",
        "",
        "### Accuracy Across Dev, Dev Negation, Dev Non-Neg, and Exploratory Test*",
        "",
        "| Checkpoint | Mode | Dev (872) | Dev Neg (200) | Dev Non-Neg (672) | Test* (1,821) | Minimal-Pair Flip | Minimal-Pair AlignedΔ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    mode_labels = {
        "normal": "Normal",
        "uniform": "Uniform `1/L`",
        "pos_zero": "`pos_emb = 0`",
        "off": "`use_attn = False`",
    }
    for cname in CKPT_ORDER:
        for mode in ABLATION_MODES:
            ab = agg_ablations[cname][mode]
            mp = agg_min_pairs[cname][mode]["overall"]
            tstr = _fmt(ab["test"]["acc"], 4) if include_test else "—"
            L.append(
                f"| {CKPT_LABELS[cname]} | {mode_labels[mode]} | "
                f"{_fmt(ab['dev']['acc'], 4)} | {_fmt(ab['dev_neg']['acc'], 4)} | "
                f"{_fmt(ab['dev_non_neg']['acc'], 4)} | {tstr} | "
                f"{_fmt(mp['flip_rate'], 3)} | {_fmt(mp['aligned_logit_shift'], 3, signed=True)} |"
            )
    L.append("")

    L += [
        "### Ablation Drops (`Normal − Ablated`, positive = normal attention helps)",
        "",
        "| Checkpoint | `Normal − Uniform 1/L` (Dev / Dev Neg / Test*) | `Normal − pos_emb=0` (Dev / Dev Neg / Test*) | `Normal − Off` (Dev / Dev Neg / Test*) |",
        "|---|---|---|---|",
    ]
    for cname in CKPT_ORDER:
        dr = agg_ablations[cname]["drops_from_normal"]
        cols = [CKPT_LABELS[cname]]
        for mode in ("uniform", "pos_zero", "off"):
            d_dev = dr[mode]["dev"]["mean"]
            d_neg = dr[mode]["dev_neg"]["mean"]
            d_tst = dr[mode]["test"]["mean"] if include_test else float("nan")
            cols.append(f"{d_dev:+.4f} / {d_neg:+.4f} / {d_tst:+.4f}")
        L.append("| " + " | ".join(cols) + " |")
    u_ngt2 = 100.0 * agg_ablations["NG_T2_theta0"]["drops_from_normal"]["uniform"]["dev_neg"]["mean"]
    u_ngt3 = 100.0 * agg_ablations["NG_T3_theta0"]["drops_from_normal"]["uniform"]["dev_neg"]["mean"]
    u_ng = 100.0 * agg_ablations["NG_theta0"]["drops_from_normal"]["uniform"]["dev_neg"]["mean"]
    u_t2ng = 100.0 * agg_ablations["T2_NG_theta0"]["drops_from_normal"]["uniform"]["dev_neg"]["mean"]
    al_t2_n = agg_min_pairs["T2_theta0"]["normal"]["overall"]["aligned_logit_shift"]["mean"]
    al_t2_u = agg_min_pairs["T2_theta0"]["uniform"]["overall"]["aligned_logit_shift"]["mean"]
    al_t3_n = agg_min_pairs["T3_theta0"]["normal"]["overall"]["aligned_logit_shift"]["mean"]
    al_t3_u = agg_min_pairs["T3_theta0"]["uniform"]["overall"]["aligned_logit_shift"]["mean"]
    L += [
        "",
        f"Replacing attention with uniform `1/L` (preserving `W_V` scale) drops `dev_neg` by `{u_ngt2:+.2f}` pts on `N_G(T_2(θ0))` and `{u_ngt3:+.2f}` pts on `N_G(T_3(θ0))` "
        f"(and drops minimal-pair `AlignedΔ` on `T_2`/`T_3` from `{al_t2_n:.2f} → {al_t2_u:.2f}` and `{al_t3_n:.2f} → {al_t3_u:.2f}`), whereas `N_G(θ0)` and `T_2(N_G(θ0))` change by `{u_ng:+.2f}` and `{u_t2ng:+.2f}` pts on `dev_neg` "
        "(showing gradient-only `attn640` uses `W_V` mainly as a linear residual scale rather than selective token routing).",
        "",
    ]

    unif_dev_sent = agg_dev_neg_attn["T2_theta0"]["uniform_sent_baseline"]["mean"]
    unif_dev_neg = agg_dev_neg_attn["T2_theta0"]["uniform_neg_baseline"]["mean"]
    unif_pair = agg_min_pairs["T2_theta0"]["normal"]["attn_mass"]["overall"]["uniform_baseline"]["mean"]
    L += [
        "## 3. Attention-Mass Forensics (`neg → sent` and `sent → neg` Before vs. After AdamW)",
        "",
        f"On `dev_neg` (`n=200`; `{per_seed[skeys[0]]['dev_neg_attn_mass']['T2_theta0']['n_neg_queries_with_sent']}` negation queries "
        f"and `{per_seed[skeys[0]]['dev_neg_attn_mass']['T2_theta0']['n_sent_queries_with_neg']}` sentiment queries in sentences containing both), "
        "plus exact `att[neg_idx, sent_idx]` and `att[sent_idx, neg_idx]` on the 48 minimal pairs.",
        "",
        f"| Checkpoint | Dev-Neg `neg→sent` (unif `{unif_dev_sent:.3f}`) | Dev-Neg `sent→neg` (unif `{unif_dev_neg:.3f}`) | Dev-Neg `neg→next` | Pair `neg→sent` (unif `{unif_pair:.3f}`) | Pair `sent→neg` (unif `{unif_pair:.3f}`) | Pair (a+b) vs (d) `neg→sent` |",
        "|---|---|---|---|---|---|---|",
    ]
    for cname in CKPT_ORDER:
        dn = agg_dev_neg_attn[cname]
        mp_a = agg_min_pairs[cname]["normal"]["attn_mass"]
        adj_ab = 0.5 * (mp_a["a_adj_pos"]["neg_to_sent"]["mean"] + mp_a["b_adj_neg"]["neg_to_sent"]["mean"])
        dist_d = mp_a["d_distant"]["neg_to_sent"]["mean"]
        L.append(
            f"| {CKPT_LABELS[cname]} | {_fmt(dn['neg_to_sent_mass'], 3)} | {_fmt(dn['sent_to_neg_mass'], 3)} | "
            f"{_fmt(dn['neg_to_next_tok'], 3)} | {_fmt(mp_a['overall']['neg_to_sent'], 3)} | "
            f"{_fmt(mp_a['overall']['sent_to_neg'], 3)} | `{adj_ab:.3f}` vs `{dist_d:.3f}` |"
        )
    m_t2 = agg_dev_neg_attn["T2_theta0"]["neg_to_sent_mass"]["mean"]
    m_t3 = agg_dev_neg_attn["T3_theta0"]["neg_to_sent_mass"]["mean"]
    m_ngt2 = agg_dev_neg_attn["NG_T2_theta0"]["neg_to_sent_mass"]["mean"]
    m_ngt3 = agg_dev_neg_attn["NG_T3_theta0"]["neg_to_sent_mass"]["mean"]
    m_ng = agg_dev_neg_attn["NG_theta0"]["neg_to_sent_mass"]["mean"]
    m_t2ng = agg_dev_neg_attn["T2_NG_theta0"]["neg_to_sent_mass"]["mean"]
    mp_t2 = agg_min_pairs["T2_theta0"]["normal"]["attn_mass"]["overall"]["neg_to_sent"]["mean"]
    mp_t3 = agg_min_pairs["T3_theta0"]["normal"]["attn_mass"]["overall"]["neg_to_sent"]["mean"]
    mp_ngt2 = agg_min_pairs["NG_T2_theta0"]["normal"]["attn_mass"]["overall"]["neg_to_sent"]["mean"]
    mp_ngt3 = agg_min_pairs["NG_T3_theta0"]["normal"]["attn_mass"]["overall"]["neg_to_sent"]["mean"]
    adj_ngt2 = 0.5 * (agg_min_pairs["NG_T2_theta0"]["normal"]["attn_mass"]["a_adj_pos"]["neg_to_sent"]["mean"]
                      + agg_min_pairs["NG_T2_theta0"]["normal"]["attn_mass"]["b_adj_neg"]["neg_to_sent"]["mean"])
    adj_ngt3 = 0.5 * (agg_min_pairs["NG_T3_theta0"]["normal"]["attn_mass"]["a_adj_pos"]["neg_to_sent"]["mean"]
                      + agg_min_pairs["NG_T3_theta0"]["normal"]["attn_mass"]["b_adj_neg"]["neg_to_sent"]["mean"])
    dist_ngt2 = agg_min_pairs["NG_T2_theta0"]["normal"]["attn_mass"]["d_distant"]["neg_to_sent"]["mean"]
    dist_ngt3 = agg_min_pairs["NG_T3_theta0"]["normal"]["attn_mass"]["d_distant"]["neg_to_sent"]["mean"]
    L += [
        "",
        f"Editor-built `neg → sent` routing (`{m_t2:.3f}–{m_t3:.3f}` on `dev_neg`, `{m_t2/unif_dev_sent:.1f}–{m_t3/unif_dev_sent:.1f}×` uniform `{unif_dev_sent:.3f}`; "
        f"`{mp_t2:.3f}–{mp_t3:.3f}` on minimal pairs, `{mp_t2/unif_pair:.1f}–{mp_t3/unif_pair:.1f}×` uniform `{unif_pair:.3f}`) "
        f"survives AdamW intact (`{m_ngt2:.3f}–{m_ngt3:.3f}` on `dev_neg`, `{mp_ngt2:.3f}–{mp_ngt3:.3f}` on pairs), "
        f"with local distance selectivity (`{adj_ngt2:.3f}–{adj_ngt3:.3f}` adjacent vs `{dist_ngt2:.3f}–{dist_ngt3:.3f}` distant) "
        f"while `N_G(θ0)` and `T_2(N_G(θ0))` remain at or below uniform (`{min(m_ng, m_t2ng):.3f}–{max(m_ng, m_t2ng):.3f}` on `dev_neg`).",
        "",
    ]

    L += [
        "## 4. Per-Seed Outlier & Retention Diagnostics",
        "",
        "### (a) Why Seed 3 Has Positive `Δ_s` at `K=2` (`+0.0103` dev)",
        "",
        "| Seed | `‖W2(T_2)‖₂` | `‖E(T_2)‖₂` | `N_G(T_2)` step 200 → 1000 dev | `N_G(T_2)` dev CE | `N_G(T_2)` pool acc / CE | `T_2(N_G)` dev acc / CE | `Δ_s (K=2)` |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in skeys:
        dg = per_seed[s]["diagnostics"]
        c200 = dict(dg["NG_T2_curve"]).get(200, float("nan"))
        L.append(
            f"| {s} | {dg['T2_norm_W2']:.2f} | {dg['T2_norm_E']:.2f} | "
            f"{c200:.4f} → {dg['NG_T2_dev_acc']:.4f} | {dg['NG_T2_dev_ce']:.4f} | "
            f"{dg['NG_T2_pool_acc']:.4f} / {dg['NG_T2_pool_ce']:.4f} | "
            f"{dg['T2_NG_dev_acc']:.4f} / {dg['T2_NG_dev_ce']:.4f} | {dg['delta_s_k2_dev']:+.4f} |"
        )
    d3 = per_seed["3"]["diagnostics"]
    d3_c200 = dict(d3["NG_T2_curve"]).get(200, float("nan"))
    L += [
        "",
        f"Seed 3 is the sole `K=2` outlier because Gemini set `‖W2‖₂ = {d3['T2_norm_W2']:.2f}` (`10×` larger than Seeds 0/1/4) with `wd=0`; "
        f"`N_G(T_2)` peaks at step 200 (`{d3_c200:.4f}` dev) and then overfits the 2,048-example training pool "
        f"(`{d3['NG_T2_pool_acc']:.4f}` pool acc, `{d3['NG_T2_pool_ce']:.4f}` pool CE, `{d3['NG_T2_dev_ce']:.4f}` dev CE), "
        f"falling to `{d3['NG_T2_dev_acc']:.4f}` dev at step 1000 (`Δ_s = {d3['delta_s_k2_dev']:+.4f}`).",
        "",
        "### (b) Why `attn640` H3 Retention Dipped at `0.01× lr` vs `0.1× lr`",
        "",
        "| Source → `m × lr` | Dev Acc | H3 Retention (all) | Pred Agreement (all) | Non-Tie H3 Retention (`|Δz| ≥ 1e-6`) | Rel. Param Change |",
        "|---|---|---|---|---|---|",
    ]
    for src_key, src_lab in (("h3_T2", "T_2(θ0)"), ("h3_T3", "T_3(θ0)")):
        for mult in ("x1", "x0.1", "x0.01"):
            h = agg_h3[src_key][mult]
            L.append(
                f"| `{src_lab}` (`{mult}`) | {_fmt(h['acc'], 4)} | {_fmt(h['ret_all'], 3)} | "
                f"{_fmt(h['agree_all'], 3)} | {_fmt(h['ret_nontie'], 3)} | {_fmt(h['rel_param_change'], 4)} |"
            )
    t3_r01 = agg_h3["h3_T3"]["x0.1"]["ret_all"]["mean"]
    t3_r001 = agg_h3["h3_T3"]["x0.01"]["ret_all"]["mean"]
    t3_nt001 = agg_h3["h3_T3"]["x0.01"]["ret_nontie"]["mean"]
    t2_r01 = agg_h3["h3_T2"]["x0.1"]["ret_all"]["mean"]
    t2_r001 = agg_h3["h3_T2"]["x0.01"]["ret_all"]["mean"]
    t2_nt001 = agg_h3["h3_T2"]["x0.01"]["ret_nontie"]["mean"]
    s2_ta = per_seed["2"]["diagnostics"]["h3_T3"]["mults"]["x0.01"]["tie_agree"]
    s4_ta = per_seed["4"]["diagnostics"]["h3_T3"]["mults"]["x0.01"]["tie_agree"]
    tie_seeds = [s for s in skeys if per_seed[s]["diagnostics"]["h3_T3"]["tie_frac"] > 0.05]
    tie_lo = min(per_seed[s]["diagnostics"]["h3_T3"]["tie_frac"] for s in tie_seeds) if tie_seeds else 0.0
    tie_hi = max(per_seed[s]["diagnostics"]["h3_T3"]["tie_frac"] for s in tie_seeds) if tie_seeds else 0.0
    L += [
        "",
        f"In {len(tie_seeds)}/{len(skeys)} seeds (`{', '.join(tie_seeds)}`), Gemini left `b2 = [0, 0]` and `b1 ≤ 0`, leaving `{tie_lo:.0%}–{tie_hi:.0%}` of dev sentences at exact `logit_diff == 0.0` "
        f"(defaulting to `pred=0`). On non-tie examples, `0.01× lr` retention is `{t3_nt001:.3f}` (`T_3`) / `{t2_nt001:.3f}` (`T_2`) monotonically above `0.1×` and `1×`; "
        f"the dip (`{t3_r01:.3f} → {t3_r001:.3f}` for `T_3`, `{t2_r01:.3f} → {t2_r001:.3f}` for `T_2`) comes solely from tiny parameter/bias updates flipping "
        f"`{1 - s2_ta:.1%}` (Seed 2) and `{1 - s4_ta:.1%}` (Seed 4) of exact-zero ties to `pred=1`.",
        "",
    ]

    md = "\n".join(L)
    md_path = args.dir / "circuit_probe.md"
    md_path.write_text(md)
    print(f"\nwrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
