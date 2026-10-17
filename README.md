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
2. Calculates **Subgraph Variance** ($\Delta$) across competing join paths.
3. **High Variance ($\Delta \ge \tau$):** Confident in a single join path $\rightarrow$ routes pruned schema directly to **DecoSearch**.
4. **Low Variance ($\Delta < \tau$):** Competing interpretations detected $\rightarrow$ freezes SQL generation and routes to **Spider-Agent** for interactive clarification.

```
                  ┌──────────────────────────────────────────────┐
                  │       Natural Language User Query            │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
           ┌────────────────────────────────────────────────────────────┐
           │        COMPONENT 1: THE CONFIDENCE-GATED PRUNER            │
           │                                                            │
           │  [Step 1] Parallel Hybrid Search (BM25 + Dense + RRF)      │
           │                             │                              │
           │                             ▼                              │
           │  [Step 2] Foreign Key Expansion (Steiner Tree / Bridges)   │
           │                             │                              │
           │                             ▼                              │
           │  [Step 3] Cross-Encoder Reranking (Calibrated Scoring)     │
           │                             │                              │
           │                             ▼                              │
           │  [Step 4] Subgraph Variance Calculation (Routing Gate)     │
           └─────────────────────────────┬──────────────────────────────┘
                                         │
                        Is Subgraph Variance High (Δ >= τ)?
                                         │
                        ┌────────────────┴────────────────┐
                 YES    ▼                          NO     ▼
         ┌────────────────────────┐              ┌────────────────────────┐
         │      DecoSearch        │              │      Spider-Agent      │
         │ (Specialized Generator)│              │(Interactive Recovery)  │
         └────────────────────────┘              └────────────────────────┘
```

---

## 🔬 Component 1: The Confidence-Gated Pruner

### Step 1: Parallel Hybrid Search (The Wide Net)
Queries the database schema simultaneously across dual channels:
- **Sparse Retrieval (BM25):** Matches exact keywords, camelCase/snake_case tokens, and specific column identifiers (e.g., `client_id`).
- **Dense Bi-Encoder:** Embeds query and table documents (`BAAI/bge-m3`, `text-embedding-3-small`, or zero-dependency semantic embedder) to capture semantic synonyms (`churn` $\leftrightarrow$ `cancellation`).
- **Reciprocal Rank Fusion (RRF):**
  $$RRF(d) = \sum_{m \in \{\text{sparse}, \text{dense}\}} \frac{w_m}{k + r_m(d)}$$
  where $k=60$ standard smoothing constant and $r_m(d)$ is the 1-indexed rank.

### Step 2: Foreign Key (FK) Expansion (The Failsafe)
Builds a topological graph $G = (V, E)$ where nodes are tables and edges are foreign keys:
- For any candidate tables $u, v \in C$ retrieved in Step 1 that lack a direct link, calculates shortest join paths and solves the **Steiner Tree Problem** across connected components.
- If `Table A` and `Table C` can only be joined via `Table B`, `Table B` is **automatically injected** as an FK bridge table.
- **Guarantee:** Downstream generators never receive fractured, unjoinable schema fragments.

### Step 3: Cross-Encoder Re-ranking (The Precision Scorer)
Candidate pairs `(query, table_schema)` are scored using token-aware cross-attention (e.g., `BAAI/bge-reranker-large`):
- Outputs logits calibrated into rigorous probabilities $s(T) \in [0.0, 1.0]$ via Sigmoid scaling:
  $$\sigma(z) = \frac{1}{1 + e^{-z / T}}$$
- Injected bridge tables retain structural relevance based on their neighboring terminal endpoints.

### Step 4: Subgraph Variance Calculation (The Routing Gate)
Candidate tables are grouped into candidate join hypotheses / subgraphs $\{S_1, S_2, \dots, S_m\}$ based on foreign key topology:
- Each candidate subgraph $S_i$ is scored by its aggregate relevance:
  $$Score(S_i) = 0.6 \cdot \mu(S_i) + 0.4 \cdot \max_{T \in S_i} s(T)$$
- Top candidate $S_1$ and runner-up candidate $S_2$ are evaluated for **Confidence Gap** $\Delta$:
  $$\Delta = Score(S_1) - Score(S_2)$$
- **Routing Decision Rule:**
  - $\Delta \ge \tau$: System is confident $\rightarrow$ Route to **DecoSearch**.
  - $\Delta < \tau$: Ambiguity between competing join paths $\rightarrow$ Freeze generation and route to **Spider-Agent**.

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
│       ├── types.py                      # Pydantic models, RoutingDecision enum
│       ├── pipeline.py                   # ConfidenceGatedPruner orchestrator
│       ├── schema/
│       │   ├── __init__.py
│       │   ├── models.py                 # DatabaseSchema, TableMetadata, ColumnMetadata
│       │   └── loader.py                 # Enterprise JSON & Spider/BIRD format loader
│       ├── search/
│       │   ├── __init__.py
│       │   ├── bm25_retriever.py         # BM25 sparse retrieval
│       │   ├── dense_retriever.py        # Dense Bi-Encoders (BGE-M3, OpenAI, Fast)
│       │   └── hybrid_fusion.py          # Reciprocal Rank Fusion (RRF)
│       ├── graph/
│       │   ├── __init__.py
│       │   ├── fk_graph.py               # NetworkX schema graph, Steiner tree expansion
│       │   └── subgraphs.py              # Competing join path cluster extractor
│       ├── reranker/
│       │   ├── __init__.py
│       │   └── cross_encoder.py          # Calibrated Cross-Encoder table scoring
│       └── gate/
│           ├── __init__.py
│           └── variance_gate.py          # Subgraph variance evaluation & decision logic
├── tests/
│   ├── test_schema.py                    # Schema models and Spider format loader tests
│   ├── test_hybrid_search.py             # BM25, semantic embeddings, RRF tests
│   ├── test_fk_expansion.py              # Steiner tree & bridge injection tests
│   ├── test_cross_encoder.py             # Calibrated cross-encoder scoring tests
│   ├── test_subgraph_variance.py         # Variance threshold & routing logic tests
│   └── test_end_to_end_pruner.py         # Full pipeline integration tests
└── examples/
    ├── enterprise_schema.json            # 14-table realistic enterprise ERP/CRM schema
    └── demo_run.py                       # Interactive CLI demonstration
```

---

## 🚀 Quickstart & Demo

### 1. Installation
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Demo
```bash
PYTHONPATH=src python examples/demo_run.py
```

### 3. Run the Test Suite
```bash
PYTHONPATH=src pytest -v
```
All 17 unit and integration tests pass in $< 0.3$s.

---

## 📊 Demo Execution Output

```
================================================================================
 Scenario 1: High Subgraph Variance (Single clear join path)
================================================================================
Query: "Find the total invoice amounts and renewal dates for all enterprise subscription plans"

[Step 1: Hybrid Search]
  Fused Candidates (RRF): invoices, plans, user_subscriptions, user_profiles, user_payments, orders
[Step 2: Foreign Key Expansion]
  Injected Bridge Tables: users
[Step 3: Cross-Encoder Precision Scoring]
  - invoices               score: 0.9862
  - plans                  score: 0.9495
  - user_subscriptions     score: 0.9741
[Step 4: Subgraph Variance & Routing Gate]
  Candidate Subgraphs Found: 4
    Cluster 1: (users - user_subscriptions) <-> (user_subscriptions - plans) <-> (user_subscriptions - invoices) -> Score: 0.9090
    Cluster 2: (user_payments - users) -> Score: 0.4696

  Confidence Gap:    0.4394
  Subgraph Variance: 0.0387

  >>> ROUTING DECISION: [DecoSearch]
  Reason: High Subgraph Variance detected (gap=0.439 >= 0.18). System is mathematically confident in primary join path.
```
