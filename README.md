# Confidence-Gated Routing Architecture for Enterprise Text-to-SQL

A Coarse-to-Fine schema pruning and deterministic economic routing engine that solves LLM context saturation and blind schema pruning failures in massive enterprise databases (hundreds of tables, 800+ columns).

---

## 🎯 The Core Problem & Solution

Enterprise databases cannot fit into standard LLM context windows without triggering **attention dilution**, **excessive inference latency**, and **hallucinations**. 

Current Text-to-SQL frameworks suffer from **"blind" schema pruning**:
- **BM25 only:** Misses semantic synonyms (e.g., fails to match `"churn"` to `"cancellation_date"`).
- **Black-box LLM prompts:** Guess required tables without mathematical confidence metrics or topological validation.
- **Fractured handoffs:** If a pruning step misses a single intermediate foreign key bridge table (e.g. `orders` between `users` and `products`), downstream SQL generation accuracy drops to **0%**.

### The Solution: Confidence-Gated Routing Matrix

This architecture implements a deterministic gatekeeper before SQL generation:
1. Filters massive schemas down to minimal, connected candidate subgraphs.
2. Calculates **Subgraph Margin** ($\Delta = S_1 - S_2$) across competing join paths.
3. **High Margin ($\Delta \ge \tau$):** Confident in a single join path $\rightarrow$ routes pruned schema directly to **DecoSearch**.
4. **Low Margin ($\Delta < \tau$):** Competing interpretations detected $\rightarrow$ freezes SQL generation and routes to **Spider-Agent** for interactive clarification.

```
                  ┌──────────────────────────────────────────────┐
                  │       Natural Language User Query            │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
           ┌────────────────────────────────────────────────────────────┐
           │        COMPONENT 1: THE CONFIDENCE-GATED PRUNER            │
           │                                                            │
           │  [Step 1] Macro-Retrieval: Parallel Hybrid Search          │
           │           (BM25 + Dense + RRF + Dynamic Knee Cutoff)       │
           │                             │                              │
           │                             ▼                              │
           │  [Step 2] Graph Topology: FK Expansion                     │
           │           (KMB 2-Approximation Steiner Tree with w=1)      │
           │                             │                              │
           │                             ▼                              │
           │  [Step 2.5] Micro-Retrieval: Intra-Table Column Pruning    │
           │           (Structural Key Immunity: PK & FK Never Pruned)  │
           │           (Dynamic Threshold > 0.30 & Miniaturized Template)
           │                             │                              │
           │                             ▼                              │
           │  [Step 3] Precision Scoring: Cross-Encoder Reranking       │
           │           (Calibrated Scoring on Miniaturized Templates)   │
           │                             │                              │
           │                             ▼                              │
           │  [Step 4] Decision Math: Subgraph Margin (Δ = S1 - S2)     │
           └─────────────────────────────┬──────────────────────────────┘
                                         │
                        Is Subgraph Margin High (Δ >= τ)?
                                         │
                        ┌────────────────┴────────────────┐
                 YES    ▼                          NO     ▼
         ┌────────────────────────┐              ┌────────────────────────┐
         │      DecoSearch        │              │      Spider-Agent      │
         │ (Specialized Generator)│              │(Interactive Recovery)  │
         └────────────────────────┘              └────────────────────────┘
```

---

## 🔬 Component 1: Architectural Improvements & Safety Nets

### 1. Macro-Retrieval (Finding the Right Tables)
- **Parallel Hybrid Search (Not Sequential):** Runs BM25 (sparse) and Dense Bi-Encoder (semantic) concurrently across the entire database, merging rankings via Reciprocal Rank Fusion (RRF):
  $$RRF(d) = \sum_{m \in \{\text{sparse}, \text{dense}\}} \frac{w_m}{k + r_m(d)} \quad (k=60)$$
- **Dynamic "Knee-Finding" Cutoff (No Static $k$):** Calculates the discrete first derivative of the score distribution ($\Delta_i = s_i - s_{i+1}$) and perpendicular chord distance. Truncates the candidate pool where scores mathematically plummet, ensuring we never artificially sever a required table just because it ranked 51st.

### 2. Graph Topology (Preserving the Joins)
- **Foreign Key (FK) Expansion (Steiner Tree):** Parses schema foreign keys to prevent fractured schemas. If `Table A` and `Table C` are retrieved, but can only be joined through `Table B`, `Table B` is automatically injected into the candidate pool.
- **Kou-Markowsky-Berman (KMB) 2-Approximation for Real-Time Execution:** Exact Steiner Tree computation is NP-hard. We implement the KMB Minimum Spanning Tree approximation on the metric closure, guaranteeing polynomial-time ($O(V \log V)$) execution ($< 1$ ms on enterprise schemas).
- **Uniform Edge Weights ($w=1$):** Assigns a weight of exactly $1$ to every Foreign Key edge. This mathematically forces the algorithm to find the schema subgraph requiring the absolute minimum number of SQL `JOIN` clauses.

### 3. Micro-Retrieval (Pruning the Columns - Step 2.5)
- **Intra-Table Column Pruning:** Cross-Encoders have a strict 512-token limit and cannot ingest tables with 100+ columns. We compute vector similarity at the *column* level to strip out irrelevant attributes before re-ranking.
- **Structural Immunity for Keys:** Primary Keys (PK) and Foreign Keys (FK) can **never** be pruned. This guarantees the miniaturized tables retain 100% of their join topology.
- **Dynamic Column Thresholds (No Static $c$):** Rather than keeping an arbitrary Top-4 columns, retains all non-key columns that pass a cosine similarity threshold ($\text{sim} > 0.30$).
- **Miniaturized Serialization Templates:** Replaces raw SQL DDL with compact representations that highlight graph links and eliminate token clutter:
  ```
  Table: [Name] | PK: [Keys] | FK: [Keys] | Relevant Columns: [Cols]
  ```

### 4. The Decision Math (The Routing Gate)
- **Subgraph Margin (Not Table Variance):** Evaluates competing topological clusters (subgraphs) rather than individual tables, eliminating false negatives on valid multi-table `JOIN` queries.
- **The Margin Calculation ($\Delta = S_1 - S_2$):** Isolates the exact decision boundary between the Top-1 Subgraph ($S_1$) and the Runner-Up Subgraph ($S_2$), preventing distortion from the long tail of low-scoring tables:
  $$\Delta = Score(S_1) - Score(S_2)$$
  - $\Delta \ge \tau$: System is confident in a single join path $\rightarrow$ Route to **DecoSearch**.
  - $\Delta < \tau$: Ambiguity detected between competing join paths (e.g. `user_payments` vs `user_subscriptions`) $\rightarrow$ Freeze generation and route to **Spider-Agent**.

---

## 📂 Project Structure

```
TextToSQL-BEproj/
├── pyproject.toml                         # Project package specification
├── requirements.txt                      # Dependencies
├── README.md                             # Architecture documentation
├── src/
│   └── confidence_pruner/
│       ├── __init__.py                   # Top-level exports
│       ├── types.py                      # ColumnPruningResult, PruningResult, RoutingDecision
│       ├── pipeline.py                   # ConfidenceGatedPruner orchestrator
│       ├── schema/
│       │   ├── models.py                 # DatabaseSchema, TableMetadata, ColumnMetadata
│       │   └── loader.py                 # Enterprise JSON & Spider/BIRD format loader
│       ├── search/
│       │   ├── bm25_retriever.py         # BM25 sparse retrieval
│       │   ├── dense_retriever.py        # Dense Bi-Encoders (BGE-M3, OpenAI, Fast)
│       │   └── hybrid_fusion.py          # RRF with Dynamic Knee Cutoff
│       ├── graph/
│       │   ├── kmb_steiner.py            # KMB 2-approximation Steiner Tree (w=1)
│       │   ├── fk_graph.py               # Schema FK Graph with uniform weights
│       │   └── subgraphs.py              # Competing join path cluster extractor
│       ├── pruning/
│       │   └── column_pruner.py          # Step 2.5: Intra-table column pruner (PK/FK immunity)
│       ├── reranker/
│       │   └── cross_encoder.py          # Calibrated Cross-Encoder on Miniaturized Templates
│       └── gate/
│           └── variance_gate.py          # Subgraph Margin Calculation (Delta = S1 - S2)
├── tests/                                # 26 unit & integration tests (100% passing)
│   ├── test_knee_cutoff.py               # Dynamic knee cutoff tests
│   ├── test_kmb_steiner.py               # KMB Steiner tree tests
│   ├── test_column_pruning.py            # Key immunity & dynamic column pruning tests
│   ├── test_subgraph_variance.py         # Subgraph margin & routing tests
│   └── ...
└── examples/
    ├── enterprise_schema.json            # 14-table realistic enterprise ERP/CRM schema
    └── demo_run.py                       # Interactive CLI demonstration
```

---

## 🚀 Quickstart & Demo

### 1. Run the Test Suite
```bash
PYTHONPATH=src pytest -v
# 26 passed in 0.27s
```

### 2. Run the Interactive Demonstration
```bash
PYTHONPATH=src python examples/demo_run.py
```
Demonstrates:
- **Scenario 1:** High Subgraph Margin ($\Delta = 0.740 \ge 0.18$) $\rightarrow$ Routed directly to **DecoSearch**.
- **Scenario 2:** Low Subgraph Margin ($\Delta = 0.004 < 0.18$, ambiguity between `user_payments` and `user_subscriptions`) $\rightarrow$ Frozen & Routed to **Spider-Agent**.
- **Scenario 3:** Failsafe FK Expansion via KMB Steiner Tree injecting `orders` and `order_items` between `users` and `products`.
