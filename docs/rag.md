# 🔬 Ultimate RAG Techniques Benchmark Project (Local-First Edition)

## The Vision

This is a **RAG Laboratory** — a unified framework where every retrieval strategy is a pluggable module, evaluated on the same dataset with the same metrics, running entirely on local hardware. This benchmark will explicitly demonstrate the tradeoff between retrieval quality and local VRAM constraints.

---

## High-Level Architecture

```text
┌─────────────────────────────────────────────────────────┐
│              UNIFIED LOCAL-RAG BENCHMARK                │
├──────────┬──────────────┬───────────┬───────────────────┤
│  INGEST  │  RETRIEVAL   │ GENERATION│   EVALUATION      │
│  LAYER   │  STRATEGIES  │  LAYER    │   FRAMEWORK       │
│          │  (Pluggable) │ (Local)   │  (Local Judge)    │
│ - Chunk  │ - Naive      │ - Ollama  │ - Relevance       │
│ - Embed  │ - Hybrid     │ - vLLM    │ - Faithfulness    │
│ - Index  │ - Graph      │           │ - VRAM Peak       │
│ - LocalDB│ - Agentic    │           │ - Latency         │
└──────────┴──────────────┴───────────┴───────────────────┘
```

---

## Phase-by-Phase Plan

### **PHASE 0: Foundation & Local Infrastructure (Week 1-2)**

```text
Goal: Build the local scaffolding and hardware monitors
```

**Tasks:**
* Set up project structure with deterministic package management (uv/Poetry).
* Select evaluation datasets: HotpotQA, FinanceBench, and Meta CRAG.
* Build the **evaluation harness** FIRST.
    * Configure RAGAS to use a local judge (e.g., Qwen 3 Coder 30B) instead of OpenAI.
    * Add **latency**, **token cost**, and **retrieval precision/recall @k**.
    * **Crucial Addition:** Implement a GPU monitor to track peak VRAM usage during retrieval and generation.
* Set up **config-driven pipeline** (YAML/JSON per experiment).

**Tech:** Python, Pydantic, RAGAS (Local config), Docker Compose.

---

### **PHASE 1: Baseline Retrievers (Week 2-3)**

```text
Goal: Nail the fundamentals, establish baselines
```

| # | Technique | What to Implement | Index/Tool |
| :--- | :--- | :--- | :--- |
| 1 | **Naive Vector Search** | Basic embed → cosine similarity | Milvus (FLAT) via Docker |
| 2 | **BM25 / Sparse Search** | Traditional keyword search | Meilisearch via Docker |
| 3 | **Hybrid Search** | Dense + Sparse with fusion | Milvus + Meilisearch, RRF fusion |
| 4 | **Different Chunking** | Fixed / Recursive / Semantic chunking | LangChain splitters + semantic-chunkers |
| 5 | **Different Embeddings** | Compare local embedding models | BGE-M3, GTE-Large |

**Key Learning:** You'll see that chunking strategy and embedding model choice often matter MORE than fancy retrieval.

---

### **PHASE 2: Index-Level Optimizations (Week 3-4)**

```text
Goal: Understand how vector index types affect speed/accuracy tradeoff
```

| # | Technique | What It Does | Implementation |
| :--- | :--- | :--- | :--- |
| 6 | **IVF_FLAT** | Inverted file index — clusters vectors | Milvus `IVF_FLAT` |
| 7 | **IVF_PQ** | + Product Quantization (compressed) | Milvus `IVF_PQ` |
| 8 | **HNSW** | Graph-based ANN (best recall usually) | Milvus `HNSW` |
| 9 | **SCANN** | Google's ANN approach | Milvus `SCANN` |
| 10 | **DiskANN** | Billion-scale, SSD-based | Milvus `DiskANN` |

**Benchmark Matrix:**
Measure Recall@10, Query latency (p50, p95, p99), Index build time, Memory usage, and QPS. Show the **Pareto curve** of recall vs latency.

---

### **PHASE 3: Advanced Retrieval Strategies (Week 4-6)**

```text
Goal: This is where it gets interesting
```

| # | Technique | Description | Tools |
| :--- | :--- | :--- | :--- |
| 11 | **Reranking** | Two-stage: retrieve many → rerank top | FlashRank, BGE-Reranker |
| 12 | **HyDE** | LLM generates fake answer, embed that | Local LLM + BGE |
| 13 | **Multi-Query** | LLM generates multiple query variations | LangChain MultiQueryRetriever |
| 14 | **Parent-Child** | Small chunks for retrieval, return parent context | LangChain ParentDocumentRetriever |
| 15 | **Sentence Window** | Retrieve sentence, expand window for context | LlamaIndex SentenceWindowRetriever |
| 16 | **Contextual Retrieval** | Prepend context to chunks before embedding | Custom |
| 17 | **ColBERT (Late Interaction)** | Token-level similarity instead of single vector | RAGatouille / ColBERT |
| 18 | **Fusion Retrieval** | Multiple queries + RRF | Custom implementation |

---

### **PHASE 4: Knowledge Graph RAG (Week 6-8)**

```text
Goal: This is the crown jewel — most complex piece
```

| # | Technique | Description | Tools |
| :--- | :--- | :--- | :--- |
| 19 | **Naive GraphRAG** | Extract entities/relations → store in graph → traverse | Neo4j + Local LLM extraction |
| 20 | **Microsoft GraphRAG** | Community detection, summarization hierarchies | `graphrag` library (Local config) |
| 21 | **Graph + Vector Hybrid** | Use KG for structure, vectors for semantics | Neo4j + Milvus |
| 22 | **LightRAG** | Lightweight alternative to MS GraphRAG | `lightrag` library |
| 23 | **RAPTOR** | Recursive tree of summaries (hierarchical) | Custom or LlamaIndex |

**Hardware Note:** Phase 4 is highly VRAM intensive. You will need to carefully batch community summarization to avoid OOM crashes on a 12GB VRAM GPU.

---

### **PHASE 5: Agentic & Advanced Patterns (Week 8-10)**

```text
Goal: Move beyond static retrieval
```

| # | Technique | Description | Tools |
| :--- | :--- | :--- | :--- |
| 24 | **Self-RAG** | LLM decides when to retrieve, critiques own output | Custom with reflection prompts |
| 25 | **Corrective RAG (CRAG)** | Evaluate retrieval quality → fallback search | LangGraph |
| 26 | **Adaptive RAG** | Route query to appropriate strategy | LangGraph router |
| 27 | **Agentic RAG** | Full agent with tools: search, calculate, lookup | LangGraph / CrewAI |
| 28 | **Iterative RAG** | Decompose → retrieve → synthesize → repeat | Custom chain |

---

### **PHASE 6: Evaluation & Analysis (Week 10-12)**

```text
Goal: Make it all meaningful with rigorous comparison
```

**Deliverables:**
* Comprehensive comparison table (all 28 techniques).
* Radar charts per technique (quality vs speed vs VRAM footprint).
* **Decision tree**: "Which RAG technique should you use when?"
* Failure analysis: Where does each technique break?

---

## Recommended Project Structure

```text
rag-benchmark/
├── configs/
│   ├── base_config.yaml         # VRAM limits, Docker DB endpoints
│   ├── model_params.yaml        # GGUF quantization levels
│   └── experiments/             # 28 YAML config files
├── data/                        # Added to .gitignore
│   ├── raw/
│   └── ground_truth/
├── docker/
│   ├── milvus/
│   ├── neo4j/
│   └── meilisearch/
├── models/                      # Added to .gitignore (Symlinks to weights)
│   ├── llms/
│   ├── embeddings/
│   └── rerankers/
├── scripts/
│   ├── download_models.py       # HF Hub / Ollama pull scripts
│   └── setup_infra.sh
├── src/rag_lab/
│   ├── core/                    # Base classes
│   ├── inference/               # Ollama/vLLM wrappers for memory mgmt
│   ├── ingestion/               # Local chunkers and embedders
│   ├── retrievers/              # 28 implementations
│   └── evaluation/              # Local RAGAS wrappers and metrics
├── docker-compose.yml           # Local DB orchestration
└── pyproject.toml
```

---

## Tech Stack

**Storage & Search:**
* Milvus → Vector DB via Docker.
* Neo4j → Knowledge Graph via Docker.
* Meilisearch → Sparse search / BM25.
* Redis → Local Caching.

**Embeddings & Rerankers:**
* BGE-M3 (Provides both dense and sparse embeddings).
* GTE-Large.
* FlashRank (Ultra-lightweight local reranker).

**LLMs (Local Only):**
* **Primary Generator/Judge:** Qwen 3 Coder 30B (Quantized heavily to fit 12GB VRAM constraints).
* **Alternative/Fast Generator:** DeepSeek Coder V2 Lite.

---

## Pro Tips From Experience

1.  **VRAM Orchestration is Key:** You cannot run Qwen 3 Coder 30B, BGE-M3, and a heavy reranker in 12GB VRAM simultaneously. Your Python code must dynamically load the embedder, process vectors, *unload* it, and then load the LLM for generation.
2.  **Build evaluation FIRST.** If you can't measure it, you can't compare it.
3.  **Version everything.** Each experiment should produce a timestamped result JSON.
4.  **BGE-M3 is your secret weapon** — it produces dense AND sparse embeddings in one model, making hybrid search trivial.
5.  **Don't build everything from scratch.** Use Microsoft's `graphrag` library, use `ragatouille` for ColBERT.