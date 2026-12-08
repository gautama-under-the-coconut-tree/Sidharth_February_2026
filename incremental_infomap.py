"""
Incremental, sectioned Infomap for binary fitness landscapes.

Idea
----
* The landscape (L loci, 2^L genotypes) is cut into 2^k sections by the top k bits.
* A section is only coarse-grained (Infomap run) when the population simulation
  first reaches it. Results persist in a cache and grow across runs.
* Each section is run with a halo (whole neighbouring sections within h bit-flips of
  the section id) so the artificial reflecting wall sits away from the core nodes.
  Early sections get a bigger halo (h_early); later ones get h_late plus cached
  neighbours as coarse "super-nodes".
* Only core labels are kept. Core nodes that leak a lot of flow across the cut are flagged.
* Fragments from different sections are stitched by a deterministic greedy merge on the
  map equation (no second Infomap run). The merge is recomputed from the fragment table
  each time, so it does not depend on the order sections were reached.
* The final partition is scored with a streaming full-graph map-equation codelength.

"""

import os
import json
import math
import heapq
import hashlib
from dataclasses import dataclass, asdict
from itertools import combinations

import warnings

import numpy as np
import scipy.sparse as sp
from infomap import Infomap

warnings.filterwarnings("ignore", message=".*deprecated.*")   # Infomap 2.x API notices


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def plogp(x):
    return x * math.log2(x) if x > 0 else 0.0


def plogp_arr(x):
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    m = x > 0
    out[m] = x[m] * np.log2(x[m])
    return out


def popcount(x):
    return bin(int(x)).count("1")


def nmi(a, b):
    """Normalised mutual information between two label arrays."""
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    n = len(a)
    if n == 0:
        return float("nan")
    ka, kb = a.max() + 1, b.max() + 1
    joint = np.bincount(a.astype(np.int64) * kb + b, minlength=ka * kb).reshape(ka, kb) / n
    pa, pb = joint.sum(1), joint.sum(0)
    nz = joint > 0
    mi = (joint[nz] * np.log(joint[nz] / (pa[:, None] * pb[None, :])[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    if ha + hb == 0:
        return 1.0
    return 2 * mi / (ha + hb)


def make_fitness(L, seed=42, mean=0.4, sd=0.20, n_smooth=5, alpha=0.2):
    """Same recipe as the original script, without an N x L neighbour table."""
    N = 1 << L
    rng = np.random.default_rng(seed)
    f = rng.normal(mean, sd, N)
    idx = np.arange(N)
    for _ in range(n_smooth):
        acc = np.zeros(N)
        for b in range(L):
            acc += f[idx ^ (1 << b)]
        f = (1 - alpha) * f + alpha * acc / L
    return 0.01 + (f - f.min()) / (f.max() - f.min()) * 0.99


def run_infomap(M, trials, seed):
    """Infomap on a sparse flow matrix (links = flows, self loops included)."""
    M = M.tocoo()
    im = Infomap(two_level=True, flow_model="rawdir",
                 seed=seed, num_trials=trials, silent=True)
    im.add_links(zip(M.row.tolist(), M.col.tolist(), M.data.tolist()))
    im.run()
    mods = im.get_modules(depth_level=1)
    lab = np.array([mods[i] for i in range(M.shape[0])])
    return np.unique(lab, return_inverse=True)[1].astype(np.int64)


# ---------------------------------------------------------------------------
# config and cache
# ---------------------------------------------------------------------------

@dataclass
class Config:
    L: int
    k: int                       # top k bits define a section
    mu: float = 0.7              # mutation rate of the chain Infomap is run on
    leak_quantile: float = 0.9   # flag core nodes above this within-section quantile of cut-leakage
                                 # (None or 1.0 disables flagging)
    h_early: int = 2             # halo (in section-space bit flips) for early sections
    n_early: int = 4             # how many sections count as "early"
    h_late: int = 1
    supernode_radius: int = 2    # cached sections up to this many flips beyond the halo
    infomap_trials: int = 1
    infomap_seed: int = 1


class SectionCache:
    """Persistent fragment table. Everything else is derived from it."""

    def __init__(self, path, cfg, fitness):
        self.path = path
        self.cfg = cfg
        self.N = 1 << cfg.L
        os.makedirs(path, exist_ok=True)

        step = max(1, self.N // 4096)
        fp = hashlib.sha1(fitness[::step].tobytes() + str(float(fitness.sum())).encode()).hexdigest()
        sig = dict(asdict(cfg), fitness_fingerprint=fp)
        sig.pop("h_early"); sig.pop("n_early"); sig.pop("h_late")   # schedule may change
        sig.pop("supernode_radius"); sig.pop("leak_quantile")
        sig["cache_format"] = 2
        sig_file = os.path.join(path, "signature.json")
        if os.path.exists(sig_file):
            with open(sig_file) as fh:
                old = json.load(fh)
            if old != sig:
                raise ValueError("Cache signature mismatch (different L, k, mu, seed or "
                                 "landscape). Use a new cache directory.")
        else:
            with open(sig_file, "w") as fh:
                json.dump(sig, fh)

        lab_file = os.path.join(path, "labels.i32")
        flag_file = os.path.join(path, "flagged.u8")
        fresh = not os.path.exists(lab_file)
        self.labels = np.memmap(lab_file, dtype=np.int32, mode="w+" if fresh else "r+", shape=(self.N,))
        self.flagged = np.memmap(flag_file, dtype=np.uint8, mode="w+" if fresh else "r+", shape=(self.N,))
        if fresh:
            self.labels[:] = -1
            self.flagged[:] = 0

        self.frag_total = np.zeros(0)
        self.frag_f2 = np.zeros(0)                    # sum of f^2 per fragment (coarse fitness)
        self.frag_section = np.zeros(0, dtype=np.int64)
        self.la = np.zeros(0, dtype=np.int64)         # outflow ledger: fragment ...
        self.lb = np.zeros(0, dtype=np.int64)         # ... -> not-yet-processed section ...
        self.lw = np.zeros(0)                         # ... raw flow
        self.ea = np.zeros(0, dtype=np.int64)
        self.eb = np.zeros(0, dtype=np.int64)
        self.ew = np.zeros(0)
        self.done = {}
        self._G = None

        state = os.path.join(path, "state.npz")
        if os.path.exists(state):
            z = np.load(state)
            self.frag_total, self.frag_section = z["frag_total"], z["frag_section"]
            self.frag_f2 = z["frag_f2"]
            self.la, self.lb, self.lw = z["la"], z["lb"], z["lw"]
            self.ea, self.eb, self.ew = z["ea"], z["eb"], z["ew"]
            with open(os.path.join(path, "done.json")) as fh:
                self.done = {int(k): v for k, v in json.load(fh).items()}

    @property
    def n_frag(self):
        return len(self.frag_total)

    def add_fragments(self, totals, f2, section):
        self.frag_total = np.concatenate([self.frag_total, totals])
        self.frag_f2 = np.concatenate([self.frag_f2, f2])
        self.frag_section = np.concatenate([self.frag_section, np.full(len(totals), section, dtype=np.int64)])
        self._G = None

    def add_edges(self, a, b, w):
        self.ea = np.concatenate([self.ea, a])
        self.eb = np.concatenate([self.eb, b])
        self.ew = np.concatenate([self.ew, w])
        self._G = None

    def add_ledger(self, frags, secs, w):
        self.la = np.concatenate([self.la, frags])
        self.lb = np.concatenate([self.lb, secs])
        self.lw = np.concatenate([self.lw, w])

    def get_ledger(self):
        """(fragment, section, raw flow) for flow still heading into UNPROCESSED sections."""
        if len(self.lb) == 0:
            return self.la, self.lb, self.lw
        keep = ~np.isin(self.lb, np.array(list(self.done), dtype=np.int64))
        return self.la[keep], self.lb[keep], self.lw[keep]

    def get_graph(self):
        """Symmetric fragment flow matrix (flow a->b = flow b->a), raw units."""
        if self._G is None:
            n = self.n_frag
            U = sp.coo_matrix((self.ew, (self.ea, self.eb)), shape=(n, n)).tocsr()
            self._G = (U + U.T).tocsr()
        return self._G

    def save(self):
        self.labels.flush()
        self.flagged.flush()
        np.savez(os.path.join(self.path, "state.npz"),
                 frag_total=self.frag_total, frag_f2=self.frag_f2,
                 frag_section=self.frag_section, la=self.la, lb=self.lb, lw=self.lw,
                 ea=self.ea, eb=self.eb, ew=self.ew)
        with open(os.path.join(self.path, "done.json"), "w") as fh:
            json.dump({str(k): v for k, v in self.done.items()}, fh)


# ---------------------------------------------------------------------------
# greedy merge on the map equation (no Infomap involved)
# ---------------------------------------------------------------------------

def greedy_merge(frag_total, G, tol=1e-12):
    """
    Agglomerate fragments, merging a pair only if the map-equation codelength drops.
    Inputs are raw flows; they are normalised by the total here.
    Returns an array mapping fragment -> module id (0..M-1).

    The change from merging modules a and b depends only on p_a, p_b, exit flows q_a, q_b,
    the flow w_ab between them, and the total exit flow Q:
      dL = plogp(Q') - plogp(Q) - 2[plogp(q) - plogp(q_a) - plogp(q_b)]
           + plogp(q+p) - plogp(q_a+p_a) - plogp(q_b+p_b)
      with q = q_a + q_b - 2 w_ab, p = p_a + p_b, Q' = Q - 2 w_ab.
    Q shifts after every merge, so stored deltas can go stale. Each popped pair is
    re-evaluated exactly before it is accepted, so every accepted merge truly lowers
    the codelength; the order of merges is a heuristic.
    """
    n = len(frag_total)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    T = float(frag_total.sum())
    p = frag_total / T
    coo = G.tocoo()
    adj = [dict() for _ in range(n)]
    for a, b, w in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist()):
        if a != b:
            adj[a][b] = adj[a].get(b, 0.0) + w / T
    q = np.array([sum(d.values()) for d in adj])
    Q = float(q.sum())
    parent = np.arange(n)
    alive = np.ones(n, dtype=bool)
    ver = np.zeros(n, dtype=np.int64)

    def delta(a, b, Qc):
        w = adj[a][b]
        qa, qb, pa, pb = q[a], q[b], p[a], p[b]
        qn = qa + qb - 2 * w
        pn = pa + pb
        return (plogp(Qc - 2 * w) - plogp(Qc)
                - 2 * (plogp(qn) - plogp(qa) - plogp(qb))
                + plogp(qn + pn) - plogp(qa + pa) - plogp(qb + pb))

    heap = []
    for a in range(n):
        for b in adj[a]:
            if a < b:
                heap.append((delta(a, b, Q), a, b, 0, 0))
    heapq.heapify(heap)

    while heap:
        d, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or ver[a] != va or ver[b] != vb or b not in adj[a]:
            continue
        d_now = delta(a, b, Q)
        if d_now >= -tol:
            continue
        if heap and d_now > heap[0][0] + 1e-12:
            heapq.heappush(heap, (d_now, a, b, va, vb))
            continue
        # merge b into a
        w_ab = adj[a].pop(b)
        adj[b].pop(a)
        for c, w in adj[b].items():
            adj[a][c] = adj[a].get(c, 0.0) + w
            adj[c][a] = adj[a][c]
            del adj[c][b]
        adj[b] = {}
        p[a] += p[b]
        q[a] = q[a] + q[b] - 2 * w_ab
        Q -= 2 * w_ab
        alive[b] = False
        parent[b] = a
        ver[a] += 1
        for c in adj[a]:
            lo, hi = (a, c) if a < c else (c, a)
            heapq.heappush(heap, (delta(a, c, Q), a, c, ver[a], ver[c]))

    roots = parent.copy()
    while True:                       # follow parent pointers to the root
        nxt = roots[roots]
        if np.array_equal(nxt, roots):
            break
        roots = nxt
    return np.unique(roots, return_inverse=True)[1].astype(np.int64)


# ---------------------------------------------------------------------------
# main manager
# ---------------------------------------------------------------------------

class ReducedModel:
    """Plain container; see IncrementalInfomap.reduced_model."""


class IncrementalInfomap:
    def __init__(self, fitness, cfg, cache_dir):
        assert len(fitness) == 1 << cfg.L
        self.f = np.asarray(fitness, dtype=np.float64)
        self.cfg = cfg
        self.free = cfg.L - cfg.k
        self.c = cfg.mu / cfg.L
        self.cache = SectionCache(cache_dir, cfg, self.f)

    # -- bookkeeping --------------------------------------------------------
    def section_of(self, genotypes):
        return np.asarray(genotypes, dtype=np.int64) >> self.free

    def is_done(self, s):
        return int(s) in self.cache.done

    def _sections_within(self, s, lo, hi):
        out = []
        for d in range(lo, hi + 1):
            for comb in combinations(range(self.cfg.k), d):
                out.append(s ^ sum(1 << i for i in comb))
        return out

    def ensure_sections(self, sections, verbose=True):
        """Process any not-yet-cached sections. Returns the list that was processed."""
        new = []
        for s in dict.fromkeys(int(x) for x in sections):
            if not self.is_done(s):
                self.process_section(s, verbose=verbose)
                new.append(s)
        if new:
            self.cache.save()
        return new

    # -- one section -------------------------------------------------------------
    def process_section(self, s, verbose=True):
        cfg, cache, L = self.cfg, self.cache, self.cfg.L
        free, c = self.free, self.c
        B = 1 << free
        fmask = B - 1
        n_done = len(cache.done)

        # 1. halo schedule: bigger halo for the first few sections
        h = min(cfg.h_early if n_done < cfg.n_early else cfg.h_late, cfg.k)
        halo_secs = self._sections_within(s, 1, h)
        gen_secs = [s] + halo_secs
        off = np.full(1 << cfg.k, -1, dtype=np.int64)
        for pos, sec in enumerate(gen_secs):
            off[sec] = pos * B
        n_geno = len(gen_secs) * B
        node_ids = np.concatenate([(np.int64(sec) << free) + np.arange(B, dtype=np.int64)
                                   for sec in gen_secs])
        f_nodes = self.f[node_ids]
        li = np.arange(n_geno)

        # 2. candidate super-nodes: fragments of cached sections just beyond the halo
        cand_frags = np.zeros(0, dtype=np.int64)
        if cfg.supernode_radius > 0 and cache.done:
            lo, hi = h + 1, h + cfg.supernode_radius
            cand_secs = [t for t in cache.done if lo <= popcount(t ^ s) <= hi]
            if cand_secs:
                cand_frags = np.flatnonzero(np.isin(cache.frag_section, cand_secs))
        supermap = np.full(max(cache.n_frag, 1), -1, dtype=np.int64)
        supermap[cand_frags] = n_geno + np.arange(len(cand_frags))

        # 3. links: genotype-level edges, plus edges into super-nodes
        R, C, W = [], [], []
        for b in range(L):
            nb = node_ids ^ (1 << b)
            w = c * np.minimum(f_nodes, self.f[nb])
            loc = off[nb >> free]
            inside = loc >= 0
            R.append(li[inside])
            C.append(loc[inside] + (nb[inside] & fmask))
            W.append(w[inside])
            if len(cand_frags):
                outside = ~inside
                lab = np.asarray(cache.labels[nb[outside]])
                sm = np.full(len(lab), -1, dtype=np.int64)
                ok = lab >= 0
                sm[ok] = supermap[lab[ok]]
                hit = sm >= 0
                src, dst, ww = li[outside][hit], sm[hit], w[outside][hit]
                R += [src, dst]; C += [dst, src]; W += [ww, ww]
        if len(cand_frags):
            sub = cache.get_graph()[cand_frags][:, cand_frags].tocoo()
            R.append(sub.row + n_geno); C.append(sub.col + n_geno); W.append(sub.data)
        R, C, W = np.concatenate(R), np.concatenate(C), np.concatenate(W)

        # drop super-nodes with no links, re-index the rest
        if len(cand_frags):
            used = np.zeros(len(cand_frags), dtype=bool)
            used[R[R >= n_geno] - n_geno] = True
            keep = np.flatnonzero(used)
            remap = np.full(len(cand_frags), -1, dtype=np.int64)
            remap[keep] = n_geno + np.arange(len(keep))
            m = R >= n_geno; R[m] = remap[R[m] - n_geno]
            m = C >= n_geno; C[m] = remap[C[m] - n_geno]
            sn_flow = cache.frag_total[cand_frags[keep]]
        else:
            keep = np.zeros(0, dtype=np.int64)
            sn_flow = np.zeros(0)
        n_total = n_geno + len(keep)

        # 4. self loops absorb every dropped edge: self = node flow - kept out-flow
        node_flow = np.concatenate([f_nodes, sn_flow])
        out = np.bincount(R, weights=W, minlength=n_total)
        self_w = np.maximum(node_flow - out, 0.0)
        pos = self_w > 0
        R = np.concatenate([R, np.flatnonzero(pos)])
        C = np.concatenate([C, np.flatnonzero(pos)])
        W = np.concatenate([W, self_w[pos]])
        W = W / W.sum()
        M = sp.coo_matrix((W, (R, C)), shape=(n_total, n_total)).tocsr()   # sums duplicates

        # 5. Infomap on core + halo + super-nodes
        mod = run_infomap(M, cfg.infomap_trials, cfg.infomap_seed + s)
        # compact the core labels (module ids also cover halo / super-nodes)
        core_mod = np.unique(mod[:B], return_inverse=True)[1].astype(np.int64)
        nfr = int(core_mod.max()) + 1

        # 6. store core labels only; keep halo labels for the later agreement check
        start = s << free
        frag_ids = cache.n_frag + core_mod
        cache.labels[start:start + B] = frag_ids.astype(np.int32)
        f_core, core_ids = f_nodes[:B], node_ids[:B]
        cache.add_fragments(np.bincount(core_mod, weights=f_core, minlength=nfr),
                            np.bincount(core_mod, weights=f_core ** 2, minlength=nfr), s)
        np.savez_compressed(os.path.join(cache.path, f"halo_{s}.npz"),
                            ids=node_ids[B:n_geno], mod=mod[B:n_geno].astype(np.int32))

        # 7. leakage: fraction of a core node's out-flow that crosses the cut
        out_fixed = np.zeros(B); out_all = np.zeros(B)
        for b in range(L):
            w = c * np.minimum(f_core, self.f[core_ids ^ (1 << b)])
            out_all += w
            if b >= free:
                out_fixed += w
        leak = out_fixed / out_all
        if cfg.leak_quantile is None or cfg.leak_quantile >= 1.0 or cfg.k == 0:
            cache.flagged[start:start + B] = 0
        else:
            cache.flagged[start:start + B] = (leak > np.quantile(leak, cfg.leak_quantile)).astype(np.uint8)

        # 8. fragment-graph edges: within this section and to already-cached sections
        # Also record the outflow ledger: flow from each fragment toward sections that
        # have not been processed yet (these edges are self loops until then).
        key_parts, w_parts, led_key, led_w = [], [], [], []
        nf = cache.n_frag
        nsec = 1 << cfg.k
        for b in range(L):
            nb = core_ids ^ (1 << b)
            labn = np.asarray(cache.labels[nb]).astype(np.int64)
            same = (nb >> free) == s
            w_all = c * np.minimum(f_core, self.f[nb])
            sel = (labn >= 0) & (frag_ids != labn) & ((~same) | (frag_ids < labn))
            a_, b_ = frag_ids[sel], labn[sel]
            key_parts.append(np.minimum(a_, b_) * nf + np.maximum(a_, b_))
            w_parts.append(w_all[sel])
            unp = labn < 0
            led_key.append(frag_ids[unp] * nsec + (nb[unp] >> free))
            led_w.append(w_all[unp])
        keys, ws = np.concatenate(key_parts), np.concatenate(w_parts)
        if len(keys):
            uk, inv = np.unique(keys, return_inverse=True)
            cache.add_edges(uk // nf, uk % nf, np.bincount(inv, weights=ws))
        lk, lws = np.concatenate(led_key), np.concatenate(led_w)
        if len(lk):
            uk, inv = np.unique(lk, return_inverse=True)
            cache.add_ledger(uk // nsec, uk % nsec, np.bincount(inv, weights=lws))

        cache.done[s] = dict(order=n_done, halo=h, n_cached_when_run=n_done,
                             n_supernodes=int(len(keep)), n_frags=nfr,
                             n_flagged=int(cache.flagged[start:start + B].sum()))
        if verbose:
            d = cache.done[s]
            print(f"  section {s:>4}: h={h} nodes={n_total} (super={d['n_supernodes']}) "
                  f"fragments={nfr} flagged={d['n_flagged']}")

    # -- reduced (coarse) dynamical model --------------------------------------
    def reduced_model(self, mu):
        """
        Coarse Markov chain on the PROCESSED region, at mutation rate `mu`.
        Built purely from the cache: module flows come from the fragment graph, and flow
        toward unprocessed sections stays as self loops (reflecting boundary).
        Flows are linear in mu, so one cache built at cfg.mu gives the chain at any mu.
        """
        cache = self.cache
        ver = len(cache.done)
        if getattr(self, "_rm_ver", None) != ver:           # cache grew: drop stale models
            self._rm_ver, self._rm_store, self._fm = ver, {}, self.merge()
        key = round(float(mu), 12)
        if key in self._rm_store:
            return self._rm_store[key]
        fm = self._fm
        K = int(fm.max()) + 1
        T = np.bincount(fm, weights=cache.frag_total, minlength=K)
        F2 = np.bincount(fm, weights=cache.frag_f2, minlength=K)
        Bk = 1 << self.free
        state_of = np.full(cache.N, -1, dtype=np.int64)
        for s in cache.done:
            sl = slice(s * Bk, (s + 1) * Bk)
            state_of[sl] = fm[np.asarray(cache.labels[sl])]
        scale = mu / self.cfg.mu
        G = cache.get_graph().tocoo()
        a, b = fm[G.row], fm[G.col]
        sel = a != b
        E = sp.coo_matrix((G.data[sel], (a[sel], b[sel])), shape=(K, K)).tocsr() * scale
        P = (sp.diags(1.0 / T) @ E).tocsr()
        self_p = 1.0 - np.asarray(P.sum(axis=1)).ravel()
        assert self_p.min() > -1e-9, "coarse chain has a row sum above 1 (is mu > cache mu / ... ?)"
        P = (P + sp.diags(np.maximum(self_p, 0.0))).tocsr()
        la, lb, lw = cache.get_ledger()
        Lm = sp.coo_matrix((lw * scale, (fm[la], lb)), shape=(K, 1 << self.cfg.k)).tocsr()
        Lm = (sp.diags(1.0 / T) @ Lm).tocsr()       # per-generation prob. of entering section t

        rm = ReducedModel()
        rm.K, rm.P, rm.PT = K, P, P.T.tocsr()
        rm.T, rm.f = T, F2 / T
        rm.state_of = state_of
        rm.S = sp.csr_matrix((np.ones(cache.N), (np.arange(cache.N), np.where(state_of < 0, K, state_of))),
                             shape=(cache.N, K + 1))     # last column = "outside" (unprocessed)
        rm.ledger, rm.ledger_T = Lm, Lm.T.tocsr()
        rm.n_sections = len(cache.done)
        self._rm_store[key] = rm
        return rm

    # -- merge, resolve, evaluate ----------------------------------------------
    def merge(self):
        return greedy_merge(self.cache.frag_total, self.cache.get_graph())

    def final_modules(self, resolve=False):
        """
        Genotype -> module array (-1 for genotypes in sections not yet processed).
        Merge is recomputed from the fragment table. If resolve=True, flagged
        (high-leakage) nodes are re-assigned to the module receiving most of their flow.
        Off by default: in the L=13 test it raised the codelength and lowered agreement
        with the full run, because the vote breaks up small modules. Use the flags as a
        diagnostic first (see `last_stats`, `flagged` array), and turn this on only if
        validation says it helps on your landscape.
        """
        cache, B = self.cache, 1 << self.free
        fm = self.merge()
        final = np.full(cache.N, -1, dtype=np.int64)
        for s in cache.done:
            sl = slice(s * B, (s + 1) * B)
            final[sl] = fm[np.asarray(cache.labels[sl])]
        stats = dict(n_active=int((final >= 0).sum()),
                     n_modules=int(len(np.unique(final[final >= 0]))))
        if resolve:
            final, st = self._resolve_flagged(final)
            stats.update(st)
        self.last_stats = stats
        return final

    def _resolve_flagged(self, final):
        flag = np.asarray(self.cache.flagged).astype(bool) & (final >= 0)
        fl = np.flatnonzero(flag)
        stats = dict(n_flagged=len(fl), n_changed=0)
        if len(fl) == 0:
            return final, stats
        M = int(final.max()) + 1
        keys, ws = [], []
        ff = self.f[fl]
        for b in range(self.cfg.L):
            nb = fl ^ (1 << b)
            mn = final[nb]
            ok = (mn >= 0) & (~flag[nb])
            w = self.c * np.minimum(ff, self.f[nb])
            keys.append(np.flatnonzero(ok).astype(np.int64) * M + mn[ok])
            ws.append(w[ok])
        keys, ws = np.concatenate(keys), np.concatenate(ws)
        new = final[fl].copy()
        if len(keys):
            uk, inv = np.unique(keys, return_inverse=True)
            tot = np.bincount(inv, weights=ws)
            node, modc = uk // M, uk % M
            order = np.lexsort((tot, node))          # by node, then by weight
            last = np.r_[node[order][1:] != node[order][:-1], True]
            best = order[last]
            new[node[best]] = modc[best]
        stats["n_changed"] = int((new != final[fl]).sum())
        out = final.copy()
        out[fl] = new
        return out, stats

    def evaluate(self, final):
        """
        Streaming full-graph map-equation codelength (bits) of `final` on the active
        set (union of processed sections; edges to unprocessed sections are dropped).
        """
        cache, B, c = self.cache, 1 << self.free, self.c
        active = final >= 0
        T = self.f[active].sum()
        M = int(final.max()) + 1
        p_m, q_m, H = np.zeros(M), np.zeros(M), 0.0
        for s in cache.done:
            ids = np.arange(s * B, (s + 1) * B, dtype=np.int64)
            fs, md = self.f[ids], final[ids]
            p_m += np.bincount(md, weights=fs / T, minlength=M)
            H += plogp_arr(fs / T).sum()
            for b in range(self.cfg.L):
                nb = ids ^ (1 << b)
                mn = final[nb]
                cut = (mn >= 0) & (mn != md)
                w = c * np.minimum(fs, self.f[nb]) / T
                q_m += np.bincount(md[cut], weights=w[cut], minlength=M)
        Q = q_m.sum()
        return plogp(Q) - 2 * plogp_arr(q_m).sum() - H + plogp_arr(q_m + p_m).sum()

    # -- validation -------------------------------------------------------------
    def halo_agreement(self, t):
        """
        When section t was processed, compare its core fragmentation with how earlier
        sections' halos had labelled the same genotypes. Low NMI near shared boundaries
        means the halo size mattered. Returns {earlier_section: nmi}.
        """
        cache, B = self.cache, 1 << self.free
        out = {}
        core_lab = np.asarray(cache.labels[t * B:(t + 1) * B])
        for s in cache.done:
            if s == t or cache.done[s]["order"] >= cache.done[t]["order"]:
                continue
            fn = os.path.join(cache.path, f"halo_{s}.npz")
            if not os.path.exists(fn):
                continue
            z = np.load(fn)
            sel = (z["ids"] >> self.free) == t
            if sel.sum() == 0:
                continue
            out[s] = nmi(z["mod"][sel], core_lab[z["ids"][sel] - t * B])
        return out


# ---------------------------------------------------------------------------
# simulation hook
# ---------------------------------------------------------------------------

class SectionTrigger:
    """
    Decide when a section counts as "reached". A section qualifies when some genotype in
    it has frequency >= min_freq for `persist` consecutive generations, so a lone
    mutant that dies out does not force a section computation.
    """

    def __init__(self, mgr, min_freq=1e-3, persist=20):
        self.mgr, self.min_freq, self.persist = mgr, min_freq, persist
        self.streak = {}

    def update(self, genotype_ids, freqs):
        ids = np.asarray(genotype_ids, dtype=np.int64)
        secs = self.mgr.section_of(ids)
        hot = set(np.unique(secs[np.asarray(freqs) >= self.min_freq]).tolist())
        for s in list(self.streak):
            if s not in hot:
                del self.streak[s]
        ready = []
        for s in hot:
            self.streak[s] = self.streak.get(s, 0) + 1
            if self.streak[s] >= self.persist and not self.mgr.is_done(s):
                ready.append(s)
        return ready


def run_with_simulation(mgr, simulate, start_genotype, lazy=False, **trigger_kw):
    """
    `simulate(start_genotype)` must yield (genotype_ids, frequencies) once per generation,
    with frequencies as fractions of the population.
    lazy=False: process a section as soon as it triggers (labels available during the run).
    lazy=True : collect triggered sections and process them after the run.
    """
    mgr.ensure_sections([int(mgr.section_of(start_genotype))])
    trig = SectionTrigger(mgr, **trigger_kw)
    pending = []
    for ids, freqs in simulate(start_genotype):
        ready = trig.update(ids, freqs)
        if ready:
            if lazy:
                pending += ready
            else:
                mgr.ensure_sections(ready)
    if lazy:
        mgr.ensure_sections(pending)
    mgr.cache.save()


# ---------------------------------------------------------------------------
# demo / validation at small L
# ---------------------------------------------------------------------------

def demo(L=13, k=4, mu=0.7):
    """Validate the sectioned pipeline against a full Infomap run (call this from Jupyter)."""
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp()
    f = make_fitness(L)

    print("Reference: one section = whole landscape (full Infomap)")
    ref = IncrementalInfomap(f, Config(L=L, k=0, mu=mu), os.path.join(tmp, "ref"))
    ref.ensure_sections([0], verbose=False)
    ref_lab = ref.final_modules(resolve=False)
    ref_cl = ref.evaluate(ref_lab)
    print(f"  modules={len(np.unique(ref_lab))}  codelength={ref_cl:.4f}")

    cfg = Config(L=L, k=k, mu=mu)
    results, mgrs = [], []
    for trial in range(2):
        order = np.random.default_rng(trial).permutation(1 << k)
        print(f"\nIncremental, section order #{trial}")
        mgr = IncrementalInfomap(f, cfg, os.path.join(tmp, f"inc{trial}"))
        mgr.ensure_sections(order)
        lab = mgr.final_modules(resolve=False)
        results.append(lab)
        mgrs.append(mgr)
        print(f"  modules={len(np.unique(lab[lab >= 0]))}  codelength={mgr.evaluate(lab):.4f}  "
              f"(reference {ref_cl:.4f})")
        print(f"  NMI vs full Infomap: {nmi(lab, ref_lab):.3f}   stats: {mgr.last_stats}")
        ag = [np.mean(list(a.values())) for t in mgr.cache.done
              if (a := mgr.halo_agreement(t))]
        if ag:
            print(f"  mean halo-vs-core agreement (NMI): {np.mean(ag):.3f}")

    print(f"\nOrder independence, NMI between the two orders: {nmi(results[0], results[1]):.3f}")

    # release memory-mapped files before deleting (required on Windows)
    for m in [ref] + mgrs:
        del m.cache.labels, m.cache.flagged
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--L", type=int, default=13)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--mu", type=float, default=0.7)
    args, _ = ap.parse_known_args()      # ignores Jupyter's extra "-f kernel.json" argument
    demo(args.L, args.k, args.mu)
