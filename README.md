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

## 🏛️ Component 2: DecoSearch (SQLite Execution Layer)

For queries routed to **DecoSearch** ($\Delta \ge \tau$), Component 2 executes a zero-shot, complexity-gated SQL generation pipeline integrated with Python's native `sqlite3` connector for sub-millisecond local execution verification (matching Spider and BIRD benchmark requirements).

### 1. Context Ingestion & Dynamic SQLite DDL Prompt Construction
- **Input:** User natural language query + winning Subgraph $S_1$ from Component 1 (including Steiner Tree bridge tables, surviving Step 2.5 columns, and LSH-matched cell values).
- **Action:** Serializes the pruned schema into clean SQLite-dialect Partial DDL, strictly omitting columns pruned in Component 1 to prevent attention dilution and hallucinated joins.

### 2. The LLM Judger (Complexity Routing)
- **Role:** Evaluates whether the query is structurally flat (single table, basic filtering, 1-hop join) or structurally deep (multi-hop joins, nested subqueries, conflicting aggregation grains).
- **Execution:** Zero-shot prompt with greedy decoding ($T=0$) via `openai/gpt-oss-20b` into strict JSON `{"needs_decomposition": true/false, "reasoning": "..."}`.
- **Routing:**
  - `needs_decomposition: false` $\rightarrow$ Route to **Branch A** (Single-Pass Direct Generation).
  - `needs_decomposition: true` $\rightarrow$ Route to **Branch B** (DAG Decomposition).

### 3. Branch A: Single-Pass Direct Generation (No Best-of-N)
- **Generation:** Single-shot generation via `openai/gpt-oss-20b` ($T=0$) with SQLite dialect rules (case-insensitivity via `LOWER()`/`LIKE`, explicit `JOIN ... ON`).
- **Immediate Verification:** Immediately executed against the local `.sqlite` benchmark database.
- **Zero-Retry Triage:**
  - **Pass:** `cursor.execute(query)` runs cleanly without error $\rightarrow$ Exit directly and return results in < 1 ms.
  - **Fail:** Throws database engine error (`no such column`, syntax error) $\rightarrow$ Zero direct retries; immediately escalate query to **Branch B** (DAG Decomposer).

### 4. Branch B: DAG Decomposition (Structured Reasoning)
- **Role:** Handles queries flagged as complex by the Judger or failed by Branch A's SQLite triage.
- **Mechanism:** Reasoning model `qwen/qwen3.8-27b` decomposes natural language logic into an atomic Directed Acyclic Graph (DAG) with mandatory identifier passing (`@[node_id]`).
- **CTE Assembly:** Compiles DAG nodes into cohesive SQLite Common Table Expressions (CTEs):
  - **Node 1 (Base Filter):** Intermediate virtual table for entities and date ranges.
  - **Node 2 (Aggregation/Join):** Aggregate target metrics over filtered records.
  - **Node 0 (Root Final Projection):** Final SELECT combining CTEs and constraints.

### 5. Local Execution & Topology Refiner Loop
- **Environment:** Built-in `sqlite3` connector against local benchmark `.sqlite` database files.
- **Verification & Traceback Interception:** Executes DAG query against SQLite. If an engine error occurs, intercepts the raw traceback (e.g. `sqlite3.OperationalError`).
- **Budget Cap:** Hard termination cap of **2 refinement iterations**.
- **Spider-Agent Escalation:** If execution still fails after 2 repairs, halts and escalates to **Spider-Agent**, locking and preserving the exact $S_1$ subgraph tables without restarting schema retrieval.

---

## 📂 Project Structure

```
TextToSQL-BEproj/
├── pyproject.toml                         # Project package specification
├── requirements.txt                      # Dependencies (numpy, pydantic, rank-bm25, groq)
├── README.md                             # Architecture documentation
├── src/
│   ├── confidence_pruner/                # COMPONENT 1: Confidence-Gated Schema Pruner
│   │   ├── types.py                      # ColumnPruningResult, PruningResult, SubgraphCluster
│   │   ├── pipeline.py                   # ConfidenceGatedPruner orchestrator
│   │   ├── schema/                       # DatabaseSchema, TableMetadata, ColumnMetadata
│   │   ├── search/                       # BM25, Dense Bi-Encoders, RRF with Dynamic Knee Cutoff
│   │   ├── graph/                        # KMB 2-approximation Steiner Tree (w=1), FK Graph
│   │   ├── pruning/                      # Step 2.5: Intra-table column pruner (PK/FK immunity)
│   │   ├── reranker/                     # Cross-Encoder on Miniaturized Templates (<512 tokens)
│   │   └── gate/                         # Subgraph Margin Calculation (Delta = S1 - S2)
│   └── decosearch/                       # COMPONENT 2: DecoSearch Generation Layer
│       ├── types.py                      # JudgerResult, ExecutionResult, DAGGraph, DecoSearchResult
│       ├── client.py                     # Groq API wrapper (openai/gpt-oss-20b & qwen/qwen3.8-27b)
│       ├── executor.py                   # Local SQLite execution harness (sqlite3)
│       ├── judger.py                     # Stage 2: LLM Judger complexity router
│       ├── branch_a.py                   # Stage 3: Fast single-pass direct SQL generation & triage
│       ├── branch_b.py                   # Stage 4: DAG decomposition & CTE assembly
│       ├── refiner.py                    # Stage 5: Topology & SQL Refiner (max 2 iterations cap)
│       ├── pipeline.py                   # DecoSearchPipeline orchestrator
│       └── prompts/                      # Zero-shot prompts (ddl, judger, generator, decomposer, refiner)
├── tests/                                # 42 unit & integration tests (100% passing)
│   ├── test_decosearch_executor.py       # SQLite execution & error handling tests
│   ├── test_decosearch_serializer.py     # SQLite partial DDL serialization tests
│   ├── test_decosearch_dag.py            # DAG topological sort & cycle detection tests
│   ├── test_decosearch_pipeline_unit.py  # Branch routing, triage & refiner budget cap tests
│   ├── test_decosearch_live_groq.py      # Live Groq API tests with local SQLite execution
│   └── ...                               # Component 1 unit & integration tests
└── examples/
    ├── enterprise_schema.json            # 14-table realistic enterprise ERP/CRM schema
    ├── enterprise.sqlite                 # Local benchmark SQLite database
    ├── create_enterprise_sqlite.py       # Database generator script
    └── demo_run.py                       # Interactive CLI demonstration (C1 + C2 end-to-end)
```

---

## 🚀 Quickstart & Demo

### 1. Run the Complete Test Suite
```bash
PYTHONPATH=src pytest tests/ -v
# 42 passed in 11.29s
```

### 2. Run the Interactive Demonstration
```bash
PYTHONPATH=src python examples/demo_run.py
```
Demonstrates:
- **Scenario 1:** High Subgraph Margin ($\Delta = 0.642 \ge 0.18$) $\rightarrow$ Routed to **DecoSearch** $\rightarrow$ LLM Judger selects **Branch A** $\rightarrow$ Generates SQLite query $\rightarrow$ Verified on local SQLite in **0.47 ms**!
- **Scenario 2:** Low Subgraph Margin ($\Delta = 0.003 < 0.18$, ambiguity between `customer_churn_logs` and `user_payments`) $\rightarrow$ Frozen & Routed to **Spider-Agent**.
- **Scenario 3:** Failsafe FK Expansion via KMB Steiner Tree injecting `orders` and `order_items` between `users` and `products`.
