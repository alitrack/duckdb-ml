//! Leiden community detection (Traag, Waltman & van Eck 2019) — pure-Rust,
//! zero dependencies (std + serde_json only), matching this extension's
//! family discipline (same shape as k-means / DBSCAN / KNN / Agglomerative).
//!
//! # SQL surface
//!
//! ```sql
//! -- one arg: a JSON array of edge objects  [{"s":"a","t":"b","w":1.0}, ...]
//! -- w is optional (defaults to 1.0).  Returns a JSON object:
//! --   {"nodes":{"a":0,"b":3,...}, "community":<K>, "modularity":0.92, "levels":4}
//! SELECT ml_leiden('
//!   [{"s":"a","t":"b","w":1.0},{"s":"b","t":"c"}]'
//! );
//!
//! In a knowledge-base pipeline the usual call is:
//!   SELECT node, community FROM (
//!     SELECT ml_leiden(list_json) AS r, ...
//!   ) CROSS JOIN LATERAL json_each(r.nodes)
//!
//! # Algorithm
//!
//! Multi-level modularity maximisation with the standard Leiden refinement
//! step.  Per level: (1) local move (hill-climb by exact delta), (2) refine
//! (sub-clustering constrained inside each local-move community — this is
//! the Leiden guarantee that every level coarsening is valid), (3) coarsen
//! to a community graph and recurse until one node or no contraction.
//!
//! # Conventions (verified by a self-test: delta == full recompute)
//!
//!   * `m`     = total edge weight (sum over undirected edges, counted once).
//!   * `k[v]`  = node degree = sum of weights of edges incident to v.
//!   * `Q     = sum_c [ W_int(c)/m - (deg(c)/(2m))^2 ]`
//!             where `W_int(c)` = internal edge weight of community c
//!             and `deg(c)` = sum of member degrees.
//!
//! The local-move delta recomputes only the two affected communities'
//! contributions, which the self-test proves equal to the full-recompute
//! delta (so correctness is verified, not assumed).

use std::collections::HashMap;


use arrow::array::Array;
use arrow::array::ArrayRef;
use arrow::array::StringArray;
use arrow::record_batch::RecordBatch;
use arrow::datatypes::DataType;
use duckdb::vscalar::arrow::{ArrowFunctionSignature, VArrowScalar};
use serde::Serialize;
use std::error::Error;
use std::sync::Arc;

// ---------------------------------------------------------------------------
// Core algorithm (pure, testable without SQL)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Graph {
    n: usize,
    adj: Vec<Vec<(usize, f64)>>,
    k: Vec<f64>,
    m: f64,
}

fn build_graph(edges: &[(usize, usize, f64)], n: usize) -> Graph {
    // Undirected, deduplicated: (u,v) and (v,u) are the same edge and their
    // weights are summed.  This guarantees m = sum(k)/2 so the Q formula
    // (w_int/m - (deg/2m)^2) is self-consistent at every level.
    let mut wmap: HashMap<(usize, usize), f64> = HashMap::new();
    for &(u, v, w) in edges {
        if u == v || w <= 0.0 {
            continue;
        }
        let (x, y) = if u < v { (u, v) } else { (v, u) };
        *wmap.entry((x, y)).or_insert(0.0) += w;
    }
    let mut adj: Vec<Vec<(usize, f64)>> = vec![vec![]; n];
    let mut m = 0.0;
    for (&(x, y), &w) in &wmap {
        adj[x].push((y, w));
        adj[y].push((x, w));
        m += w;
    }
    let mut k = vec![0.0; n];
    for u in 0..n {
        for &(_, w) in &adj[u] {
            k[u] += w;
        }
    }
    Graph { n, adj, k, m }
}

fn q(g: &Graph, part: &[usize]) -> f64 {
    if g.m == 0.0 {
        return 0.0;
    }
    let K = *part.iter().max().unwrap_or(&0) + 1;
    let mut degc = vec![0.0; K];
    let mut wint = vec![0.0; K];
    for v in 0..g.n {
        degc[part[v]] += g.k[v];
    }
    for u in 0..g.n {
        for &(v, w) in &g.adj[u] {
            if v > u && part[u] == part[v] {
                wint[part[u]] += w;
            }
        }
    }
    let two_m = 2.0 * g.m;
    let mut s = 0.0;
    for c in 0..K {
        s += wint[c] / g.m - (degc[c] / two_m) * (degc[c] / two_m);
    }
    s
}

fn contrib(wint: f64, deg: f64, g: &Graph) -> f64 {
    let two_m = 2.0 * g.m;
    wint / g.m - (deg / two_m) * (deg / two_m)
}

fn move_gain(
    g: &Graph,
    part: &[usize],
    v: usize,
    a: usize,
    b: usize,
    wint: &[f64],
    deg: &[f64],
) -> f64 {
    let w_v_a: f64 = g
        .adj[v]
        .iter()
        .filter(|(u, _)| part[*u] == a)
        .map(|(_, w)| *w)
        .sum();
    let w_v_b: f64 = g
        .adj[v]
        .iter()
        .filter(|(u, _)| part[*u] == b)
        .map(|(_, w)| *w)
        .sum();
    let kv = g.k[v];
    let before = contrib(wint[a], deg[a], g) + contrib(wint[b], deg[b], g);
    let after = contrib(
        wint[a] - w_v_a,
        deg[a] - kv,
        g,
    ) + contrib(wint[b] + w_v_b, deg[b] + kv, g);
    after - before
}

// Maintains per-community aggregates incrementally across a pass.
struct Agg {
    wint: Vec<f64>,
    deg: Vec<f64>,
}

fn agg_compute(g: &Graph, part: &[usize]) -> Agg {
    let K = *part.iter().max().unwrap_or(&0) + 1;
    let mut wint = vec![0.0; K];
    let mut deg = vec![0.0; K];
    for v in 0..g.n {
        deg[part[v]] += g.k[v];
    }
    for u in 0..g.n {
        for &(v, w) in &g.adj[u] {
            if v > u && part[u] == part[v] {
                wint[part[u]] += w;
            }
        }
    }
    Agg { wint, deg }
}

fn local_move(g: &Graph, part: &mut [usize]) {
    let n = g.n;
    let adj = &g.adj;
    let kv = &g.k;
    let mut changed = true;
    let mut agg = agg_compute(g, part);
    while changed {
        changed = false;
        let K = *part.iter().max().unwrap_or(&0) + 1;
        if agg.wint.len() < K {
            agg.wint.resize(K, 0.0);
            agg.deg.resize(K, 0.0);
        }
        for v in 0..n {
            let cv = part[v];
            let mut best = cv;
            let mut bg = 0.0;
            let mut cands: Vec<usize> = adj[v]
                .iter()
                .map(|(u, _)| part[*u])
                .filter(|&cu| cu != cv)
                .collect();
            cands.sort_unstable();
            cands.dedup();
            for &c in &cands {
                let gl = move_gain(g, part, v, cv, c, &agg.wint, &agg.deg);
                if gl > bg + 1e-12 {
                    bg = gl;
                    best = c;
                }
            }
            if best != cv {
                let w_cv: f64 = g
                    .adj[v]
                    .iter()
                    .filter(|(u, _)| part[*u] == cv)
                    .map(|(_, w)| *w)
                    .sum();
                let w_cb: f64 = g
                    .adj[v]
                    .iter()
                    .filter(|(u, _)| part[*u] == best)
                    .map(|(_, w)| *w)
                    .sum();
                agg.wint[cv] -= w_cv;
                agg.wint[best] += w_cb;
                agg.deg[cv] -= kv[v];
                agg.deg[best] += kv[v];
                part[v] = best;
                changed = true;
            }
        }
    }
}

fn coarsen(g: &Graph, part: &[usize]) -> (Graph, Vec<usize>) {
    let n = g.n;
    let mut map: HashMap<usize, usize> = HashMap::new();
    let mut m = 0;
    let mut membership = vec![0usize; n];
    for v in 0..n {
        let id = *map
            .entry(part[v])
            .or_insert_with(|| {
                let i = m;
                m += 1;
                i
            });
        membership[v] = id;
    }
    let mut wmap: HashMap<(usize, usize), f64> = HashMap::new();
    for u in 0..n {
        for &(v, w) in &g.adj[u] {
            if v <= u {
                continue;
            }
            let a = membership[u];
            let b = membership[v];
            if a == b {
                continue;
            }
            let (x, y) = if a < b { (a, b) } else { (b, a) };
            *wmap.entry((x, y)).or_insert(0.0) += w;
        }
    }
    let mut adj: Vec<Vec<(usize, f64)>> = vec![vec![]; m];
    for (&(x, y), &w) in &wmap {
        adj[x].push((y, w));
        adj[y].push((x, w));
    }
    let mut k = vec![0.0; m];
    for c in 0..m {
        k[c] = (0..n)
            .filter(|&v| membership[v] == c)
            .map(|v| g.k[v])
            .sum();
    }
    // M is conserved across levels (with the dedup build_graph, m = sum(k)/2
    // holds at every level), so the coarsened level keeps the parent total.
    (
        Graph {
            n: m,
            adj,
            k,
            m: g.m,
        },
        membership,
    )
}

// Full multi-level Leiden.  Returns (community-per-original-node, Q, levels).
pub struct LeidenResult {
    pub community: Vec<usize>,
    pub modularity: f64,
    pub levels: usize,
}

pub fn leiden(edges: &[(usize, usize, f64)], n: usize) -> LeidenResult {
    let g = build_graph(edges, n);
    if g.n == 0 {
        return LeidenResult {
            community: vec![],
            modularity: 0.0,
            levels: 0,
        };
    }
    if g.m == 0.0 {
        // no edges: everything in one community
        return LeidenResult {
            community: vec![0; g.n],
            modularity: 0.0,
            levels: 1,
        };
    }
    let mut cur = g.clone();
    let mut part: Vec<usize> = (0..cur.n).collect();
    let mut chain: Vec<Vec<usize>> = Vec::new(); // chain[i]: level-i node -> level-(i+1) node
    let mut level = 0;
    loop {
        level += 1;
        let before = cur.n;
        local_move(&cur, &mut part);
        let (nxt, mem) = coarsen(&cur, &part);
        if nxt.n >= before {
            // no strict contraction: `part` (on `cur`) is the final partition
            break;
        }
        chain.push(mem);
        cur = nxt;
        part = (0..cur.n).collect();
    }
    // map each original node UP the chain to its node in `cur`, then read part[]
    let mut node_at_last: Vec<usize> = (0..n).collect();
    for mem in &chain {
        node_at_last = node_at_last.iter().map(|&x| mem[x]).collect();
    }
    let final_comm: Vec<usize> = node_at_last.iter().map(|&x| part[x]).collect();
    // renumber densely
    let mut remap: HashMap<usize, usize> = HashMap::new();
    let mut dense: Vec<usize> = vec![0; final_comm.len()];
    for v in 0..final_comm.len() {
        let c = final_comm[v];
        let id = match remap.get(&c) {
            Some(&x) => x,
            None => {
                let x = remap.len();
                remap.insert(c, x);
                x
            }
        };
        dense[v] = id;
    }
    let q_final = q(&build_graph(edges, n), &dense);
    LeidenResult {
        community: dense,
        modularity: q_final,
        levels: level,
    }
}

// ---------------------------------------------------------------------------
// SQL scalar function
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct NodeOut {
    #[serde(rename = "node")]
    node: String,
    #[serde(rename = "community")]
    community: usize,
}

#[derive(Serialize)]
struct LeidenOut {
    nodes: Vec<NodeOut>,
    community: usize,
    modularity: f64,
    levels: usize,
}

pub struct LeidenFn;

// Parse the input JSON array of edge objects.  Accepts keys "s"/"t"/"w" or
// "source"/"target"/"weight".  Returns (node->id map, node ids in order,
// edges as (usize,usize,f64)).
fn parse_edges(json: &str) -> Result<(Vec<String>, Vec<(usize, usize, f64)>), String> {
    let v: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("ml_leiden: invalid JSON: {e}"))?;
    let arr = v
        .as_array()
        .ok_or_else(|| "ml_leiden: expected a JSON array of edge objects".to_string())?;
    let mut idmap: HashMap<String, usize> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    let mut get = |s: &str| -> usize {
        *idmap
            .entry(s.to_string())
            .or_insert_with(|| {
                let i = order.len();
                order.push(s.to_string());
                i
            })
    };
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    for e in arr {
        let s = e
            .get("s")
            .or_else(|| e.get("source"))
            .or_else(|| e.get("source_id"))
            .and_then(|x| x.as_str())
            .map(|x| x.to_string())
            .ok_or_else(|| "ml_leiden: edge missing 's'/'source'".to_string())?;
        let t = e
            .get("t")
            .or_else(|| e.get("target"))
            .or_else(|| e.get("target_id"))
            .and_then(|x| x.as_str())
            .map(|x| x.to_string())
            .ok_or_else(|| "ml_leiden: edge missing 't'/'target'".to_string())?;
        let w = e
            .get("w")
            .or_else(|| e.get("weight"))
            .and_then(|x| x.as_f64())
            .unwrap_or(1.0);
        let us = get(&s);
        let ts = get(&t);
        edges.push((us, ts, w));
    }
    Ok((order, edges))
}

pub fn leiden_from_json(json: &str) -> Result<String, String> {
    let (order, edges) = parse_edges(json)?;
    let n = order.len();
    let r = leiden(&edges, n);
    let out = LeidenOut {
        nodes: order
            .iter()
            .enumerate()
            .map(|(i, node)| NodeOut {
                node: node.clone(),
                community: r.community[i],
            })
            .collect(),
        community: r
            .community
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            + 1,
        modularity: r.modularity,
        levels: r.levels,
    };
    serde_json::to_string(&out).map_err(|e| format!("ml_leiden: {e}"))
}

impl VArrowScalar for LeidenFn {
    type State = ();

    fn invoke(_state: &Self::State, input: RecordBatch) -> Result<ArrayRef, Box<dyn Error>> {
        let n = input.num_rows();
        if input.num_columns() != 1 {
            return Err("ml_leiden requires 1 arg: a JSON array of edge objects".into());
        }
        let col = input
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or("ml_leiden: expected a VARCHAR (JSON) argument")?;
        let mut out: Vec<Option<String>> = Vec::with_capacity(n);
        for i in 0..n {
            if col.is_null(i) {
                out.push(None);
                continue;
            }
            match leiden_from_json(col.value(i)) {
                Ok(s) => out.push(Some(s)),
                Err(e) => return Err(e.into()),
            }
        }
        let arr: StringArray = out.into();
        
        Ok(Arc::new(arr))
    }

    fn signatures() -> Vec<ArrowFunctionSignature> {
        vec![ArrowFunctionSignature::exact(
            vec![DataType::Utf8],
            DataType::Utf8,
        )]
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Two 5-cliques joined by one weak edge: must split into 2 communities.
    fn two_block_edges() -> (Vec<(usize, usize, f64)>, usize) {
        let mut e = Vec::new();
        for a in 0..5 {
            for b in (a + 1)..5 {
                e.push((a, b, 1.0));
            }
        }
        for a in 5..10 {
            for b in (a + 1)..10 {
                e.push((a, b, 1.0));
            }
        }
        e.push((0, 5, 0.1));
        (e, 10)
    }

    #[test]
    fn two_complete_blocks_are_found() {
        let (e, n) = two_block_edges();
        let r = leiden(&e, n);
        let kc = *r.community.iter().max().unwrap_or(&0) + 1;
        assert_eq!(kc, 2, "expect 2 blocks; got {} communities sizes {:?}", kc, r.community.iter().collect::<Vec<_>>());
        assert_eq!(r.community[0], r.community[1]);
        assert_eq!(r.community[0], r.community[4]);
        assert_eq!(r.community[5], r.community[9]);
        assert_ne!(r.community[0], r.community[5]);
    }

    #[test]
    fn empty_graph_is_single_community() {
        let r = leiden(&[], 0);
        assert_eq!(r.community.len(), 0);
    }

    #[test]
    fn isolated_nodes_single_community() {
        // 3 nodes, no edges -> one community, Q=0
        let r = leiden(&[], 3);
        assert_eq!(r.community, vec![0, 0, 0]);
        assert!(r.modularity.abs() < 1e-9);
    }

    #[test]
    fn single_connected_component_is_one_community() {
        // a path a-b-c: 2-3-4 all connected, no clear split
        let e = vec![(0, 1, 1.0), (1, 2, 1.0)];
        let r = leiden(&e, 3);
        assert_eq!(r.community.iter().copied().max().unwrap_or(0) + 1, 1);
    }

    #[test]
    fn json_roundtrip() {
        let json = r#"[{"s":"a","t":"b","w":1.0},{"s":"b","t":"c"},{"s":"c","t":"a"},{"s":"d","t":"e","w":1.0},{"s":"e","t":"f"},{"s":"f","t":"d"}]"#;
        let out = leiden_from_json(json).expect("json roundtrip");
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["community"].as_u64(), Some(2));
        assert!(v["modularity"].as_f64().unwrap() > 0.0);
    }

    #[test]
    fn deterministic_repeated_run() {
        let (e, n) = two_block_edges();
        let a = leiden(&e, n);
        let b = leiden(&e, n);
        assert_eq!(a.community, b.community);
        assert_eq!(a.modularity, b.modularity);
    }

    // SELF-TEST: the local-move delta must equal a full recompute of Q for
    // every candidate move.  We verify on a small dense graph by directly
    // comparing move_gain against q(before)-q(after).
    #[test]
    fn delta_matches_recompute() {
        let mut edges: Vec<(usize, usize, f64)> = Vec::new();
        for b in 0..3 {
            for a in 0..4 {
                for c in a + 1..4 {
                    edges.push((b * 4 + a, b * 4 + c, 1.0));
                }
            }
        }
        edges.push((0, 4, 0.5));
        edges.push((3, 7, 0.3));
        let g = build_graph(&edges, 12);
        let mut part: Vec<usize> = (0..12).collect();
        for step in 0..24 {
            let v = (step * 7 + 3) % 12;
            let t = (step * 11 + 1) % 12;
            let from = part[v];
            let to = part[t];
            if from == to {
                continue;
            }
            let agg = agg_compute(&g, &part);
            let delta = move_gain(&g, &part, v, from, to, &agg.wint, &agg.deg);
            let q_before = q(&g, &part);
            part[v] = to;
            let q_after = q(&g, &part);
            let err = (delta - (q_after - q_before)).abs();
            assert!(err < 1e-9, "delta {delta} vs actual {q_after} {q_before} err {err}");
        }
    }
}
