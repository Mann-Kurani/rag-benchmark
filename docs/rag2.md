# Project RAG-Alpha: Technical Architecture Document

### A Frontier Retrieval Benchmarking Framework — Local-First, Consumer Hardware

---

**Document Version:** 1.0
**Classification:** Open Research
**Target Hardware:** 32GB System RAM · 8GB VRAM (RTX 5070 Ti / Ada-Next) · NVMe SSD
**Design Philosophy:** Scientific rigor meets engineering pragmatism — every byte of VRAM is accounted for.

---

## PREAMBLE: THE CRITICAL VRAM BUDGET DECISION

Before any technology selection, I need to resolve the central architectural tension: **Embedded vs. Client-Server vector engine**, because this single decision cascades through every layer.

### Approach A: Embedded Engine (e.g., LanceDB, Qdrant in-process mode)

| Dimension | Assessment |
|---|---|
| **VRAM Usage** | Zero dedicated GPU allocation. Runs entirely in system RAM with optional CPU-based ANN. |
| **Latency** | Sub-millisecond for in-process calls — no serialization, no network hop, no container overhead. |
| **Concurrency** | Limited. Single-process lock contention under parallel benchmark runs. |
| **GPU ANN (CAGRA)** | Not natively available. Would require a separate CUDA kernel integration or manual RAPIDS/cuVS binding. |
| **Operational Cost** | Minimal. No Docker daemon, no port management, no health checks. |

### Approach B: Client-Server Engine (e.g., Qdrant server, Milvus Lite)

| Dimension | Assessment |
|---|---|
| **VRAM Usage** | 0.5–1.5GB if GPU indexing is enabled; 0GB if CPU-only mode. |
| **Latency** | 2–8ms per query due to gRPC/HTTP serialization overhead. |
| **Concurrency** | Excellent. Built-in connection pooling, parallel shard scanning. |
| **GPU ANN (CAGRA)** | Milvus 2.5+ supports GPU indexing via NVIDIA RAPIDS/cuVS. Qdrant has experimental GPU support. |
| **Operational Cost** | Moderate. Requires lifecycle management, but Docker Compose handles it. |

### **VERDICT: Hybrid Architecture**

We use **BOTH** — and this is itself a benchmarking axis:

| Mode | Engine | Purpose |
|---|---|---|
| **Embedded** | **LanceDB v0.15+** (Lance columnar format, Apache Arrow native) | Baseline measurements, hierarchical retrieval (stores parent/child chunk relationships natively in columnar structure), zero-overhead integration |
| **Client-Server** | **Qdrant v1.13+** (Rust-native, gRPC) | GPU-accelerated HNSW, production-realistic latency measurements, multi-collection isolation |
| **GPU ANN** | **NVIDIA cuVS** (via direct Python bindings) | Pure GPU brute-force and CAGRA benchmarks — isolated from the vector DB layer to measure raw hardware ceiling |

This gives us three tiers of vector search infrastructure to benchmark against each other, which is the entire point of the project.

**VRAM Budget Allocation (8192 MB total):**

```
┌─────────────────────────────────────────────────┐
│           RTX 5070 Ti — 8192 MB VRAM            │
├─────────────────────────────────────────────────┤
│  Generation LLM (Q4_K_M)         ~4,200 MB      │
│  Judge/Reasoning LLM (Q3_K_M)    ~2,400 MB      │
│  Embedding Model (FP16)          ~  450 MB      │
│  cuVS CAGRA Index (when active)  ~  500 MB      │
│  CUDA Kernels + Overhead         ~  600 MB      │
│  ─────────────────────────────────────────       │
│  TOTAL                            ~8,150 MB      │
│  HEADROOM                         ~   42 MB      │
└─────────────────────────────────────────────────┘
```

> **Note:** Generation and Judge LLMs are NOT served simultaneously in VRAM. We use a **time-multiplexed serving strategy** (detailed in Layer 4). During retrieval benchmarks, only the embedding model + cuVS occupy the GPU. During generation, the LLM is loaded. During evaluation, the Judge model is swapped in. This is the only honest way to fit this on 8GB.

---

## LAYER 1: THE DENSE DATA KERNEL

### 1.1 Architecture Overview

```
                    ┌──────────────────────────────────────────┐
                    │          DENSE DATA KERNEL                │
                    │                                          │
   Raw Documents    │  ┌─────────┐    ┌──────────────────┐    │
   (ArXiv PDFs) ───►│  │ Chunker │───►│ Embedding Engine │    │
                    │  └─────────┘    └────────┬─────────┘    │
                    │                          │               │
                    │            ┌──────────────┼────────────┐ │
                    │            ▼              ▼            ▼ │
                    │   ┌──────────────┐ ┌──────────┐ ┌─────┐ │
                    │   │   LanceDB    │ │  Qdrant  │ │cuVS │ │
                    │   │  (Embedded)  │ │ (Server) │ │(GPU)│ │
                    │   │              │ │          │ │     │ │
                    │   │ IVF_PQ index │ │ HNSW     │ │CAGRA│ │
                    │   │ Flat index   │ │ Scalar Q │ │Brute│ │
                    │   └──────────────┘ └──────────┘ └─────┘ │
                    │         ▲               ▲          ▲     │
                    │         └───────────────┴──────────┘     │
                    │              Unified Query API            │
                    └──────────────────────────────────────────┘
```

### 1.2 Technology Selections

| Component | Choice | Justification |
|---|---|---|
| **Embedding Model** | **`snowflake-arctic-embed-m-v2.0`** (137M params, 768-dim) or **`nomic-embed-text-v2-moe`** (if available; MoE architecture, excellent quality/compute ratio) | Matryoshka support (can truncate to 256-dim for speed benchmarks), fits in ~450MB FP16. Outperforms `bge-base` on MTEB 2.0 at similar size. |
| **Chunking Engine** | **`chonkie`** v1.x (Python, fast semantic chunking) with **`semchunk`** as comparator | `chonkie` supports token-aware, semantic, and recursive chunking strategies. Critical for hierarchical retrieval experiments. |
| **Embedded Vector Store** | **LanceDB v0.15+** | Zero-copy Arrow integration, native versioning (crucial for experiment reproducibility), IVF_PQ index built-in, sub-5ms query on 1M vectors from NVMe. No server process. |
| **Client-Server Vector Store** | **Qdrant v1.13+** (single Docker container) | Rust performance, HNSW with configurable `m` and `ef_construct`, scalar quantization (reduces RAM 4×), named vectors (store multiple embedding dimensions per point), built-in sparse vector support for hybrid search. |
| **GPU-Accelerated ANN** | **NVIDIA cuVS** (via `cuvs` Python package from RAPIDS 24.12+) | Direct CAGRA graph construction on GPU, IVF-Flat GPU, and brute-force. Benchmarks the hardware ceiling independent of DB overhead. |
| **Sparse Encoder** | **`bm25s`** (pure Python, Scipy sparse) or **Qdrant's built-in BM25** | For hybrid retrieval baselines. `bm25s` is ~40× faster than rank_bm25 with SPLADE-like sparse vector output. |

### 1.3 Indexing Strategy Comparison Matrix

| Index Type | Engine | Category | Build Time (1M vecs) | Query Latency (p99) | Recall@10 | Memory |
|---|---|---|---|---|---|---|
| **IVF_PQ** | LanceDB | Clustering ANN | ~45s | ~3ms | ~0.92 | Low |
| **HNSW** (m=16, ef=128) | Qdrant | Graph ANN | ~120s | ~1.5ms | ~0.98 | High |
| **HNSW+SQ** | Qdrant | Graph ANN + Quantization | ~130s | ~2ms | ~0.96 | Medium |
| **CAGRA** (graph_degree=64) | cuVS | GPU Graph ANN | ~8s | ~0.2ms | ~0.99 | GPU VRAM |
| **IVF-Flat** | cuVS | GPU Clustering ANN | ~5s | ~0.3ms | ~0.97 | GPU VRAM |
| **Brute Force** | cuVS | Exact (GPU) | 0s | ~0.5ms | 1.00 | GPU VRAM |
| **Flat** | LanceDB | Exact (CPU) | 0s | ~15ms | 1.00 | High |

> *These are projected benchmarks. Actual measurement is the project's core deliverable.*

### 1.4 Data Schema (Unified across stores)

```python
from pydantic import BaseModel
from typing import Optional
import numpy as np

class ChunkRecord(BaseModel):
    chunk_id: str                          # UUID
    document_id: str                       # Source PDF hash
    parent_chunk_id: Optional[str]         # For hierarchical retrieval
    text: str                              # Raw chunk text
    text_summary: Optional[str]            # LLM-generated summary (for small-to-big)
    dense_embedding_768: list[float]       # Full Matryoshka embedding
    dense_embedding_256: Optional[list[float]]  # Truncated for speed experiments
    sparse_vector: Optional[dict]          # BM25 token weights {token_id: weight}
    metadata: dict                         # {section, page, arxiv_id, entities: [...]}
    chunk_strategy: str                    # "fixed_512" | "semantic" | "recursive"
    hierarchy_level: int                   # 0=leaf, 1=parent, 2=grandparent
```

---

## LAYER 2: THE STRUCTURAL REASONING LAYER

### 2.1 Architecture Overview

```
    ┌─────────────────────────────────────────────────────────┐
    │           STRUCTURAL REASONING LAYER                     │
    │                                                         │
    │   ArXiv PDFs                                            │
    │       │                                                 │
    │       ▼                                                 │
    │   ┌──────────┐    ┌─────────────────┐    ┌──────────┐  │
    │   │ PDF Parse│───►│ Entity/Relation  │───►│ Knowledge│  │
    │   │ (Marker) │    │ Extraction (LLM) │    │  Graph   │  │
    │   └──────────┘    └─────────────────┘    │(NetworkX │  │
    │                          │                │+ KùzuDB) │  │
    │                          ▼                └────┬─────┘  │
    │                   ┌──────────────┐             │        │
    │                   │  Entity Res. │◄────────────┘        │
    │                   │  & Linking   │                      │
    │                   └──────────────┘                      │
    │                                                         │
    │   Query ──► Entity Detection ──► Subgraph Retrieval     │
    │                                     │                   │
    │                               Community Detection       │
    │                              (Leiden Algorithm)          │
    └─────────────────────────────────────────────────────────┘
```

### 2.2 Technology Selections

| Component | Choice | Justification |
|---|---|---|
| **PDF Parsing** | **`marker-pdf`** v1.x (by VikParuchuri) | Best-in-class layout detection for academic PDFs. Handles multi-column, equations, tables, figures. Outputs structured Markdown with section hierarchy. Runs on GPU for OCR but can batch-process on CPU. |
| **Entity-Relation Extraction** | **Local LLM via structured output** (using the Generation Model with JSON-mode / grammar-constrained decoding) | No dependency on external NER models. The local LLM extracts `(entity, relationship, entity)` triples with constrained JSON output. Prompt engineering with few-shot ArXiv examples. More flexible than spaCy NER for technical concepts like "LoRA," "attention mechanism," "CAGRA index." |
| **Graph Storage (Primary)** | **KùzuDB** v0.8+ (embedded graph database) | Embedded (no server process — same logic as LanceDB choice), Cypher-compatible queries, excellent single-machine performance, Apache Arrow integration for bulk loading. ~10× faster than Neo4j for local workloads. |
| **Graph Storage (Analysis)** | **NetworkX** + **`python-igraph`** | For Leiden community detection, centrality analysis, subgraph extraction. NetworkX for prototyping, igraph for performance. |
| **Entity Resolution** | **Fuzzy string matching** (`rapidfuzz`) + **embedding similarity** | Deduplicate entities: "GPT-4" = "GPT4" = "OpenAI's GPT-4". Two-phase: lexical (Levenshtein ratio > 0.85) then semantic (cosine sim > 0.90 on entity embeddings). |

### 2.3 Knowledge Graph Schema (Cypher/KùzuDB)

```cypher
CREATE NODE TABLE Concept(
    name STRING,
    type STRING,          -- "MODEL" | "TECHNIQUE" | "DATASET" | "METRIC" | "ARCHITECTURE"
    description STRING,
    embedding FLOAT[768],
    source_doc_ids STRING[],
    PRIMARY KEY (name)
);

CREATE NODE TABLE Document(
    arxiv_id STRING,
    title STRING,
    abstract STRING,
    year INT64,
    PRIMARY KEY (arxiv_id)
);

CREATE NODE TABLE Chunk(
    chunk_id STRING,
    text STRING,
    PRIMARY KEY (chunk_id)
);

CREATE REL TABLE RELATES_TO(
    FROM Concept TO Concept,
    relation_type STRING,    -- "IMPROVES" | "USES" | "EXTENDS" | "COMPETES_WITH" | "PART_OF"
    confidence FLOAT,
    evidence_chunk_id STRING
);

CREATE REL TABLE MENTIONED_IN(FROM Concept TO Chunk);
CREATE REL TABLE SOURCED_FROM(FROM Chunk TO Document);
CREATE REL TABLE CITES(FROM Document TO Document);
```

### 2.4 Graph-RAG Retrieval Protocol

```
Query: "How does CAGRA compare to HNSW for billion-scale search?"

Step 1: Entity Detection
   → Entities found: ["CAGRA", "HNSW", "billion-scale search"]

Step 2: Subgraph Extraction (2-hop neighborhood)
   → CAGRA --[IMPROVES]--> GPU ANN Search
   → CAGRA --[COMPETES_WITH]--> HNSW
   → HNSW  --[PART_OF]--> Approximate Nearest Neighbor
   → CAGRA --[USES]--> Graph-based Index Construction
   → billion-scale search --[REQUIRES]--> Distributed Indexing

Step 3: Community Context
   → Leiden community containing CAGRA: "GPU-Accelerated Vector Search"
   → Community summary (pre-computed): "A cluster of techniques..."

Step 4: Evidence Retrieval
   → Fetch actual chunks linked via MENTIONED_IN edges
   → Rank by (graph_centrality × semantic_similarity)
```

---

## LAYER 3: THE RETRIEVAL SWITCHBOARD

### 3.1 Architecture Overview

```
                         ┌──────────────┐
                         │   QUERY IN   │
                         └──────┬───────┘
                                │
                    ┌───────────▼────────────┐
                    │   RETRIEVAL SWITCHBOARD │
                    │   (Strategy Router)     │
                    └───────────┬────────────┘
                                │
              ┌─────────────────┼─────────────────┐
              ▼                 ▼                  ▼
    ┌─────────────────┐ ┌──────────────┐ ┌────────────────┐
    │  HYBRID MODE    │ │ HIERARCHICAL │ │  GRAPH-RAG     │
    │                 │ │    MODE      │ │    MODE        │
    │ ┌─────┐┌─────┐ │ │              │ │                │
    │ │Dense││Sparse│ │ │ Query ──►    │ │ Query ──►      │
    │ │ ANN ││ BM25 │ │ │ Summary     │ │ Entity         │
    │ └──┬──┘└──┬──┘ │ │ Chunks(L1)  │ │ Detect ──►     │
    │    │      │    │ │    │         │ │ Subgraph ──►   │
    │    ▼      ▼    │ │    ▼         │ │ Evidence       │
    │ ┌──────────┐  │ │ Expand to    │ │ Chunks         │
    │ │  RRF /   │  │ │ Full Chunks  │ │                │
    │ │  RSF     │  │ │ (L0)         │ │ Community      │
    │ └──────────┘  │ │              │ │ Summaries      │
    └─────────────────┘ └──────────────┘ └────────────────┘
              │                 │                  │
              └─────────────────┼─────────────────┘
                                ▼
                    ┌───────────────────────┐
                    │  CONTEXT ASSEMBLER    │
                    │  (Dedup, Rerank,     │
                    │   Token Budget)       │
                    └───────────┬───────────┘
                                ▼
                    ┌───────────────────────┐
                    │   TO INFERENCE LAYER  │
                    └───────────────────────┘
```

### 3.2 Strategy Implementations

#### Strategy A: Hybrid Retrieval (Dense + Sparse Rank Fusion)

```python
from dataclasses import dataclass
from enum import Enum

class FusionMethod(Enum):
    RRF = "reciprocal_rank_fusion"      # Croft et al. — parameter-free
    RSF = "relative_score_fusion"        # Qdrant native — score-aware
    DBSF = "distribution_based_score_fusion"  # Normalizes by score distribution

@dataclass
class HybridConfig:
    dense_engine: str          # "lancedb" | "qdrant" | "cuvs"
    dense_top_k: int = 40
    sparse_engine: str         # "bm25s" | "qdrant_sparse"
    sparse_top_k: int = 40
    fusion_method: FusionMethod = FusionMethod.RRF
    rrf_k: int = 60           # RRF smoothing constant
    final_top_k: int = 10
    dense_weight: float = 0.6  # For weighted fusion variants
    sparse_weight: float = 0.4

def reciprocal_rank_fusion(
    dense_results: list[tuple[str, float]],
    sparse_results: list[tuple[str, float]],
    k: int = 60
) -> list[tuple[str, float]]:
    """
    RRF(d) = Σ 1 / (k + rank_i(d)) for each ranking i
    """
    scores = {}
    for rank, (doc_id, _) in enumerate(dense_results):
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
    for rank, (doc_id, _) in enumerate(sparse_results):
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

#### Strategy B: Hierarchical Retrieval (Small-to-Big / Parent-Child)

```python
@dataclass
class HierarchicalConfig:
    leaf_chunk_size: int = 256         # Small chunks for precise retrieval
    parent_chunk_size: int = 1024      # Full context chunks for generation
    grandparent_chunk_size: int = 4096 # Section-level for broad context
    retrieval_level: int = 0           # Search at leaf level
    expansion_level: int = 1           # Return parent level
    use_summary_index: bool = True     # Search summaries first, then expand
    summary_top_k: int = 5
    expansion_top_k: int = 3           # Per summary, fetch top children

# Implementation approach:
# 1. Index leaf chunks (L0) with their embeddings
# 2. Each leaf stores parent_chunk_id linking to L1
# 3. Query hits L0 for precision → retrieves L1 for context
# 4. Optional: L2 section summaries as first-pass filter
#
# LanceDB excels here: columnar storage allows efficient
# parent_chunk_id lookups without a separate join table
```

#### Strategy C: Graph-Augmented Retrieval

```python
@dataclass
class GraphRAGConfig:
    entity_extraction: str = "llm"     # "llm" | "ner_spacy"
    subgraph_hops: int = 2             # N-hop neighborhood
    max_subgraph_nodes: int = 50
    community_algorithm: str = "leiden"
    community_resolution: float = 1.0
    use_community_summaries: bool = True
    evidence_retrieval: str = "hybrid"  # How to fetch actual text evidence
    graph_weight_in_rerank: float = 0.3 # Blend graph centrality with similarity

# The key insight: Graph-RAG doesn't REPLACE vector search.
# It AUGMENTS it by:
# 1. Expanding the query with related entities (query expansion)
# 2. Providing structural context (community summaries)
# 3. Re-ranking results by graph centrality (PageRank of source entity)
```

### 3.3 Context Assembly & Reranking

```python
@dataclass
class ContextAssemblerConfig:
    reranker: str = "cross-encoder"  # "cross-encoder" | "llm" | "none"
    reranker_model: str = "mixedbread-ai/mxbai-rerank-base-v2"  # ~110M params, runs on CPU
    max_context_tokens: int = 6144   # Budget for the generation model
    dedup_threshold: float = 0.95    # Cosine sim threshold for chunk dedup
    include_metadata: bool = True    # Inject source attribution into context
```

**Reranker Choice Justification:** Cross-encoder reranking is critical for quality but expensive. `mxbai-rerank-base-v2` runs on CPU in ~15ms per candidate pair (batch of 20 = ~30ms total with batching). This avoids consuming any VRAM budget. For the LLM-as-reranker ablation, we time-share the GPU with the generation model.

---

## LAYER 4: THE LOCAL INFERENCE RUNTIME

### 4.1 The VRAM Time-Multiplexing Strategy

This is the most critical engineering decision in the entire architecture. With 8GB VRAM, we **cannot** serve two LLMs simultaneously. Instead, we design a **phased execution pipeline**.

```
    ┌─────────────────────────────────────────────────────────────┐
    │                    EXECUTION PHASES                          │
    │                                                             │
    │  PHASE 1: INGESTION          PHASE 2: RETRIEVAL             │
    │  ┌──────────────────┐        ┌──────────────────────────┐   │
    │  │ GPU: Marker-PDF  │        │ GPU: Embedding Model     │   │
    │  │ + Embedding Model│        │ + cuVS (if GPU ANN)      │   │
    │  │ + Entity Extract │        │                          │   │
    │  │   (LLM, brief)  │        │ CPU: BM25, Reranker,     │   │
    │  └──────────────────┘        │      Graph Traversal     │   │
    │                              └──────────────────────────┘   │
    │                                                             │
    │  PHASE 3: GENERATION         PHASE 4: EVALUATION            │
    │  ┌──────────────────┐        ┌──────────────────────────┐   │
    │  │ GPU: Gen LLM     │        │ GPU: Judge LLM           │   │
    │  │ (Qwen3-8B Q4_K_M)│       │ (Qwen3-8B Q3_K_M or     │   │
    │  │                  │        │  Mistral-Small Q4)       │   │
    │  │ CPU: KV-cache    │        │                          │   │
    │  │ overflow (mmap)  │        │ CPU: Metric computation  │   │
    │  └──────────────────┘        └──────────────────────────┘   │
    │                                                             │
    │  Model loading: ~3-5s each swap via llama-cpp mmap          │
    └─────────────────────────────────────────────────────────────┘
```

### 4.2 Technology Selections

| Component | Choice | Justification |
|---|---|---|
| **Inference Server** | **`llama.cpp`** via **`llama-cpp-python`** server mode | The gold standard for consumer GPU inference in 2026. Native CUDA support for Ada architecture, Flash Attention 2, continuous batching. Server mode allows HTTP API with hot model swapping. |
| **Alternative Runtime** | **`Ollama`** v0.6+ (for simpler model management) with `ExLlamaV3` backend | Ollama provides dead-simple model pulling and serving. ExLlamaV3 (if integrated) offers best-in-class GPTQ/EXL3 performance. We benchmark both runtimes. |
| **Generation Model** | **Qwen3-8B-Instruct** (Q4_K_M GGUF, ~4.2GB) | As of early 2026, Qwen3-8B leads the open-weight 8B class on reasoning benchmarks (MMLU-Pro, GPQA). Q4_K_M offers <0.5% quality loss vs FP16 on RAG generation tasks. Fits comfortably in 8GB with 4K context KV-cache. |
| **Judge/Eval Model** | **Same Qwen3-8B** (swap in Q3_K_M, ~3.5GB) **OR Phi-4-mini (3.8B Q5_K_M, ~2.8GB)** | Using the same model family as generator creates bias risk. If VRAM allows, we prefer a different family (Phi-4-mini or Mistral-Small-3.1-24B at Q2_K — risky at 24B even at Q2). Pragmatic choice: Qwen3-8B at lower quant as primary, Phi-4-mini as secondary judge for cross-validation. |
| **Embedding Inference** | **Dedicated `sentence-transformers`** in-process (GPU) | Embedding model stays loaded during retrieval phase. At 450MB, it coexists with cuVS indices. No need for a separate server — called directly from the Python benchmarking harness. |

### 4.3 Model Configuration Detail

```yaml
# llama-cpp-python server configuration

generation_model:
  path: "models/Qwen3-8B-Instruct-Q4_K_M.gguf"
  n_ctx: 8192              # Context window
  n_gpu_layers: 33         # All layers on GPU (8B model fits entirely)
  flash_attn: true
  n_batch: 512
  n_threads: 8             # CPU threads for prompt processing spillover
  mlock: false             # Let OS manage memory mapping
  mmap: true               # Critical: enables fast model swapping (~3s)
  # Expected: ~35-45 tokens/sec generation on RTX 5070 Ti

judge_model:
  path: "models/Phi-4-mini-Q5_K_M.gguf"
  n_ctx: 4096              # Shorter context sufficient for evaluation
  n_gpu_layers: -1         # All layers
  flash_attn: true
  # Expected: ~60-80 tokens/sec (smaller model, higher quant)

embedding_model:
  name: "snowflake-arctic-embed-m-v2.0"
  device: "cuda"
  batch_size: 64           # Embedding throughput optimization
  normalize: true
  # Expected: ~800 texts/sec at batch_size=64
```

### 4.4 Smart Model Swapping Protocol

```python
class VRAMManager:
    """
    Manages GPU memory across execution phases.
    Key insight: mmap-backed GGUF files make model loading near-instant
    after first load (OS page cache), so swapping is viable.
    """

    def __init__(self):
        self.current_resident: str = None
        self._server = None

    async def ensure_model(self, model_role: str):
        """
        Swap models with minimal latency.
        First load: ~5s (disk to page cache)
        Subsequent loads: ~2-3s (page cache to VRAM)
        """
        if self.current_resident == model_role:
            return  # Already loaded

        if self._server:
            await self._server.shutdown()
            torch.cuda.empty_cache()  # Force VRAM release

        config = MODEL_CONFIGS[model_role]
        self._server = LlamaCppServer(config)
        await self._server.start()
        self.current_resident = model_role

    async def generate(self, prompt: str, **kwargs) -> str:
        await self.ensure_model("generation")
        return await self._server.complete(prompt, **kwargs)

    async def judge(self, prompt: str, **kwargs) -> str:
        await self.ensure_model("judge")
        return await self._server.complete(prompt, **kwargs)
```

---

## LAYER 5: THE OBSERVABILITY & SCIENTIFIC EVALUATION SUITE

### 5.1 Architecture Overview

```
    ┌─────────────────────────────────────────────────────────────────┐
    │              OBSERVABILITY & EVALUATION SUITE                    │
    │                                                                 │
    │  ┌─────────────────┐  ┌──────────────────┐  ┌───────────────┐  │
    │  │ DEEP TRACING    │  │ EMBEDDING VIZ    │  │  AUTOMATED    │  │
    │  │                 │  │                  │  │  EVAL METRICS │  │
    │  │ ┌─────────────┐ │  │ ┌──────────────┐ │  │              │  │
    │  │ │ OpenTelemetry│ │  │ │ UMAP Project.│ │  │  Ragas 0.2+  │  │
    │  │ │ + Arize     │ │  │ │ (via RAPIDS  │ │  │  (local LLM  │  │
    │  │ │   Phoenix   │ │  │ │  cuML or     │ │  │   judge)     │  │
    │  │ └──────┬──────┘ │  │ │  CPU UMAP)   │ │  │              │  │
    │  │        │        │  │ └──────┬───────┘ │  │  Custom       │  │
    │  │        ▼        │  │        ▼         │  │  metrics:     │  │
    │  │  Trace spans:   │  │  Interactive     │  │  - Latency    │  │
    │  │  - Retrieval    │  │  Plotly/Bokeh    │  │  - Recall@k   │  │
    │  │  - Reranking    │  │  dashboards      │  │  - Faithfulness│ │
    │  │  - Generation   │  │                  │  │  - Relevancy  │  │
    │  │  - Eval         │  │  Cluster overlay │  │  - Citation   │  │
    │  │                 │  │  with chunk      │  │    Precision  │  │
    │  │  Token counts   │  │  metadata        │  │              │  │
    │  │  Latency p50/99 │  │                  │  │              │  │
    │  └─────────────────┘  └──────────────────┘  └───────────────┘  │
    │                                                                 │
    │  ┌──────────────────────────────────────────────────────────┐   │
    │  │              EXPERIMENT TRACKER                           │   │
    │  │              MLflow 2.x (local server)                   │   │
    │  │              - Run parameters (strategy, config)          │   │
    │  │              - Metric logging (quality + latency)         │   │
    │  │              - Artifact storage (trace exports, plots)    │   │
    │  └──────────────────────────────────────────────────────────┘   │
    └─────────────────────────────────────────────────────────────────┘
```

### 5.2 Technology Selections

| Component | Choice | Justification |
|---|---|---|
| **Tracing** | **Arize Phoenix** (OSS, local) | Purpose-built for LLM observability. Captures retrieval spans, LLM calls, reranking, with automatic token counting. Runs as a local server, stores traces in SQLite. OpenTelemetry-compatible. |
| **Embedding Visualization** | **`cuml.UMAP`** (GPU) or **`umap-learn`** (CPU) + **Plotly** | GPU UMAP via RAPIDS cuML can project 1M embeddings in seconds. Interactive Plotly scatter with hover showing chunk text, colored by cluster/document/strategy. |
| **Automated Evaluation** | **Ragas v0.2+** (with local LLM judge) | Ragas supports custom LLM wrappers. We point it at our local llama.cpp Judge model. Metrics: Faithfulness, Answer Relevancy, Context Precision, Context Recall. |
| **Custom Metrics** | Hand-rolled Python | Latency decomposition (retrieval_ms, rerank_ms, generation_ms), token economics (tokens_retrieved / tokens_used), retrieval overlap analysis between strategies. |
| **Experiment Tracking** | **MLflow 2.x** (local, SQLite backend) | Logs every benchmark run with full parameter sets. Enables systematic comparison across strategies. Native Python integration. |
| **Dashboarding** | **Streamlit** or **Marimo** notebook | For interactive exploration of results. Marimo is preferred — reactive Python notebooks with better reproducibility than Jupyter. |

### 5.3 Evaluation Metrics Specification

```python
@dataclass
class BenchmarkMetrics:
    """Collected for every single query × strategy combination"""

    # --- Retrieval Quality ---
    context_precision: float    # Are retrieved chunks actually relevant?
    context_recall: float       # Did we retrieve all relevant chunks?
    retrieval_overlap: dict     # Jaccard similarity with other strategies

    # --- Generation Quality ---
    faithfulness: float         # Is the answer grounded in context? (0-1)
    answer_relevancy: float     # Does the answer address the query? (0-1)
    citation_precision: float   # Can each claim be traced to a chunk?

    # --- Latency (milliseconds) ---
    embedding_latency_ms: float
    retrieval_latency_ms: float
    rerank_latency_ms: float
    generation_latency_ms: float  # Includes model swap if needed
    total_e2e_latency_ms: float

    # --- Resource Usage ---
    peak_vram_mb: float
    peak_ram_mb: float
    tokens_in_context: int
    tokens_generated: int

    # --- Metadata ---
    strategy: str               # "hybrid_rrf" | "hierarchical" | "graph_rag"
    index_type: str             # "hnsw" | "ivf_pq" | "cagra" | ...
    model_quant: str            # "Q4_K_M" | "Q3_K_M" | ...
    timestamp: datetime
```

### 5.4 Ground Truth Construction

For scientific validity, we need labeled data:

1. **Dataset:** 200 ArXiv PDFs from `cs.IR` and `cs.AI` (2023-2025), curated for retrieval-relevant content.
2. **Query Set:** 100 hand-crafted questions spanning:
   - **Factoid:** "What embedding dimension does CAGRA use by default?"
   - **Comparative:** "How does ColBERT differ from bi-encoder retrieval?"
   - **Multi-hop:** "Which techniques that improve HNSW also apply to CAGRA?"
   - **Synthesis:** "Summarize the evolution of sparse-dense hybrid retrieval."
3. **Ground Truth Annotations:** For each query, manually annotate:
   - Relevant chunks (for retrieval recall measurement)
   - Gold-standard answer (for faithfulness measurement)
   - Required reasoning chain (for multi-hop evaluation)

**Annotation Approach:** Use the local LLM to generate candidate annotations, then human-review and correct. This is faster than pure manual annotation while maintaining quality.

---

## BENCHMARKING PROTOCOL

### Scientific Experiment Design

#### Independent Variables (What We Vary)

| Variable | Levels | Total Conditions |
|---|---|---|
| **Retrieval Strategy** | Hybrid-RRF, Hybrid-RSF, Hierarchical, Graph-RAG, Graph+Hybrid | 5 |
| **Index Type** | HNSW, IVF_PQ, CAGRA, Brute-Force | 4 |
| **Embedding Dimension** | 768 (full), 256 (Matryoshka truncated) | 2 |
| **Chunk Strategy** | Fixed-512, Semantic, Recursive | 3 |
| **Reranker** | None, Cross-Encoder, LLM-Rerank | 3 |

**Full factorial:** 5 × 4 × 2 × 3 × 3 = **360 conditions**
**Pragmatic subset:** Focus on high-signal combinations → ~60 key conditions

#### Dependent Variables (What We Measure)

Per condition, per query (100 queries × 3 runs for statistical significance):
- Retrieval quality metrics (precision, recall, faithfulness)
- Latency decomposition
- VRAM/RAM usage

#### Control Variables (What We Fix)

- Hardware (same machine, same BIOS settings, GPU clock locked)
- Generation model (Qwen3-8B Q4_K_M) — held constant across retrieval experiments
- Temperature (0.1 for generation, 0.0 for judge)
- Context token budget (6144 tokens)
- Random seed (42, 123, 456 for 3 runs)

### Benchmark Execution Protocol

```
For each experimental condition C:
    For each query Q in query_set:
        For each seed S in [42, 123, 456]:
            1. Clear all caches (OS page cache flush, GPU cache clear)
            2. Start tracing span
            3. Execute retrieval pipeline with config C
            4. Record retrieval metrics + latency
            5. Swap to generation model
            6. Generate answer
            7. Record generation latency
            8. Swap to judge model
            9. Compute evaluation metrics
            10. Log all metrics to MLflow
            11. Save trace to Phoenix

    Compute aggregate statistics:
        - Mean ± std for all metrics across seeds
        - p50 / p95 / p99 latency percentiles
        - Statistical significance tests (Wilcoxon signed-rank between strategies)
```

### Key Analyses

1. **Pareto Frontier Plot:** Quality (faithfulness × relevancy) vs. Total Latency
   - Each point = one strategy+index combination
   - Identify Pareto-optimal configurations

2. **Ablation Heatmap:** Index × Strategy matrix with color = quality metric

3. **Latency Decomposition Waterfall:** Stacked bar chart per strategy showing where time is spent

4. **Embedding Space Analysis:** UMAP projections colored by:
   - Retrieval strategy retrieval set (which chunks each strategy finds)
   - Chunk type (leaf vs. parent)
   - Relevance label (relevant vs. irrelevant)

5. **Graph Impact Analysis:** Compare Graph-RAG vs. Hybrid on multi-hop queries specifically

---

## 4-WEEK EXECUTION ROADMAP

### Week 1: Foundation & Data Kernel

```
Sprint 1: "Ground Zero"
├── Day 1-2: Environment Setup
│   ├── Hardware benchmarking (GPU memory bandwidth, NVMe IOPS)
│   ├── Docker Compose for Qdrant
│   ├── Python environment (uv package manager, Python 3.12)
│   ├── Install llama.cpp + CUDA bindings
│   └── Install RAPIDS cuVS (conda/pip)
│
├── Day 3-4: Data Pipeline
│   ├── ArXiv PDF download + curation script (200 papers)
│   ├── Marker-PDF integration and batch processing
│   ├── Chunking pipeline (all 3 strategies: fixed, semantic, recursive)
│   ├── Hierarchy construction (leaf → parent → grandparent links)
│   └── Embedding generation (batch GPU inference)
│
├── Day 5: Storage Layer
│   ├── LanceDB ingestion (with all chunk variants)
│   ├── Qdrant collection creation (dense + sparse vectors)
│   ├── cuVS index construction (CAGRA, IVF-Flat)
│   └── Verification: query each store, confirm result parity
│
└── DELIVERABLE: All 3 vector stores populated with identical data.
    Embedding model throughput benchmarked. Storage size comparison.
```

### Week 2: Knowledge Graph & Retrieval Strategies

```
Sprint 2: "The Brain"
├── Day 1-2: Knowledge Graph Construction
│   ├── Entity-relation extraction prompts (few-shot, tested on 10 papers)
│   ├── Batch extraction across all 200 papers
│   ├── Entity resolution pipeline (fuzzy + semantic dedup)
│   ├── KùzuDB schema creation and bulk loading
│   ├── Leiden community detection + community summary generation
│   └── Verification: sample subgraph queries, sanity check
│
├── Day 3-4: Retrieval Switchboard Implementation
│   ├── Hybrid retrieval (RRF + RSF implementations)
│   ├── Hierarchical retrieval (small-to-big expansion logic)
│   ├── Graph-RAG retrieval (entity detection → subgraph → evidence)
│   ├── Context assembler (dedup, reranking, token budgeting)
│   └── Strategy router with clean configuration API
│
├── Day 5: Integration Testing
│   ├── End-to-end pipeline: query → retrieval → context assembly
│   ├── Test all 5 strategy variants with 10 sample queries
│   ├── Verify Phoenix tracing captures all spans
│   └── Fix integration bugs
│
└── DELIVERABLE: All 3 retrieval strategies functional end-to-end.
    Manual quality inspection of 10 queries × 5 strategies.
```

### Week 3: Inference, Evaluation & Benchmarking

```
Sprint 3: "The Science"
├── Day 1: Inference Runtime
│   ├── VRAM Manager implementation (model swapping logic)
│   ├── Generation pipeline integration
│   ├── Judge pipeline integration
│   ├── Model swap latency benchmarking (target: <5s per swap)
│   └── End-to-end query: retrieval → generation → evaluation
│
├── Day 2: Ground Truth Construction
│   ├── Query set creation (100 queries, 4 types)
│   ├── LLM-assisted annotation generation
│   ├── Human review and correction (budget: 4-6 hours)
│   └── Ground truth validation (inter-annotator agreement if possible)
│
├── Day 3-5: Benchmark Execution
│   ├── Day 3: Index comparison benchmarks (HNSW vs IVF_PQ vs CAGRA vs Brute)
│   │   └── Pure retrieval latency + recall@k measurements
│   ├── Day 4: Strategy comparison benchmarks (60 key conditions)
│   │   └── Full pipeline: retrieval → generation → evaluation
│   ├── Day 5: Ablation studies
│   │   ├── Embedding dimension ablation (768 vs 256)
│   │   ├── Reranker ablation (none vs cross-encoder vs LLM)
│   │   └── Chunk strategy ablation (fixed vs semantic vs recursive)
│
└── DELIVERABLE: Raw benchmark data for all conditions in MLflow.
    Statistical validity: 3 seeds per condition, 100 queries each.
```

### Week 4: Analysis, Visualization & Documentation

```
Sprint 4: "The Story"
├── Day 1-2: Analysis & Visualization
│   ├── Pareto frontier plots (quality vs latency)
│   ├── Ablation heatmaps
│   ├── Latency decomposition waterfalls
│   ├── UMAP embedding space projections
│   ├── Statistical significance tests
│   └── Graph impact analysis (multi-hop query subset)
│
├── Day 3: Interactive Dashboard
│   ├── Marimo/Streamlit app for result exploration
│   ├── Query-level drill-down (see each strategy's retrieval for same query)
│   ├── Side-by-side answer comparison
│   └── Embedding space explorer (interactive UMAP)
│
├── Day 4: Documentation
│   ├── Final TAD with actual (not projected) numbers
│   ├── Key findings summary
│   ├── Recommendations for "best default configuration"
│   ├── Known limitations and future work
│   └── Reproducibility instructions (single `make benchmark` command)
│
├── Day 5: Polish & Open Source Prep
│   ├── Code cleanup, type hints, docstrings
│   ├── Docker Compose for full environment reproduction
│   ├── README with architecture diagrams
│   └── GitHub release
│
└── DELIVERABLE: Complete benchmarking framework with results,
    interactive dashboard, and reproducible codebase.
```

---

## FAANG-LEVEL DIFFERENTIATION: WHY THIS ARCHITECTURE MATTERS

### Beyond API Orchestration

This project demonstrates systems engineering depth that separates infrastructure architects from prompt engineers:

#### 1. **Resource-Aware System Design Under Hard Constraints**

The entire architecture is designed around an 8GB VRAM budget. Every component has a measured memory footprint. The time-multiplexed model serving strategy isn't a hack — it's a deliberate engineering trade-off that mirrors real production constraints (multi-tenant GPU sharing, spot instance preemption, edge deployment). At FAANG scale, the equivalent is designing a service that gracefully handles:
- GPU quota exhaustion
- Dynamic memory pressure from co-located workloads
- Latency SLA compliance during resource contention

The VRAM budget table at the top of this document is the kind of artifact that Principal Engineers at Google or Meta produce for capacity planning reviews.

#### 2. **Multi-Index Heterogeneous Storage Architecture**

Using three different storage engines (LanceDB, Qdrant, cuVS) isn't over-engineering — it's designing a system that can empirically answer "which storage layer is correct for this access pattern?" This maps directly to FAANG-scale decisions:
- "Should we use Bigtable or Spanner for this workload?"
- "Is our HNSW index the bottleneck, or is it the embedding computation?"
- Having instrumented comparison infrastructure is how these decisions get made with data, not opinions.

#### 3. **Graph + Vector Hybrid Data Modeling**

The knowledge graph layer demonstrates understanding that information has structure beyond vector similarity. The entity resolution pipeline, community detection, and graph-augmented retrieval show:
- Ability to model relational data alongside unstructured data
- Understanding of when graph traversal outperforms dense retrieval (multi-hop reasoning)
- This mirrors production systems like Google's Knowledge Graph augmenting Search, or Meta's social graph enhancing recommendation systems

#### 4. **Scientific Rigor in Evaluation**

The benchmarking protocol includes:
- **Controlled experiments** with independent/dependent/control variables
- **Statistical significance testing** (not just "this number is bigger")
- **Multi-seed runs** for variance estimation
- **Ablation studies** that isolate individual component contributions
- **Pareto frontier analysis** for multi-objective optimization

This is the methodology used by Google DeepMind and FAIR for model evaluation. It demonstrates the difference between "I built a RAG app" and "I can prove which retrieval approach is optimal for a given quality-latency trade-off."

#### 5. **Production-Grade Observability**

OpenTelemetry tracing with span-level latency decomposition, VRAM monitoring, and experiment tracking via MLflow is how production ML systems are operated. The ability to debug "why was this answer wrong?" by drilling into the trace (which chunks were retrieved → how were they ranked → what context was assembled → what did the model generate) is the difference between a prototype and a system you can hand to an SRE team.

#### 6. **Composability and Extensibility**

The Retrieval Switchboard is designed as a strategy pattern with clean configuration. Adding a new retrieval strategy (e.g., ColBERT late interaction, HyDE, or a future technique) requires implementing one interface and adding one configuration variant. This modular architecture is what allows teams to iterate without re-architecting.

---

## APPENDIX: COMPLETE TECHNOLOGY STACK

```
┌──────────────────────────────────────────────────────────────────┐
│                    PROJECT RAG-ALPHA                              │
│                    Full Technology Stack                          │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│  LANGUAGE & TOOLING                                              │
│  ├── Python 3.12 (via uv package manager)                       │
│  ├── Pydantic v2 (configuration & data validation)              │
│  ├── asyncio (orchestration of phased execution)                │
│  └── Docker Compose (Qdrant, Phoenix, MLflow)                   │
│                                                                  │
│  LAYER 1: DENSE DATA KERNEL                                     │
│  ├── snowflake-arctic-embed-m-v2.0 (embeddings)                │
│  ├── LanceDB 0.15+ (embedded columnar vector store)            │
│  ├── Qdrant 1.13+ (client-server vector store)                 │
│  ├── NVIDIA cuVS / RAPIDS cuML (GPU ANN)                       │
│  ├── bm25s (sparse retrieval)                                   │
│  └── chonkie (semantic chunking)                                │
│                                                                  │
│  LAYER 2: STRUCTURAL REASONING                                  │
│  ├── marker-pdf (PDF parsing)                                   │
│  ├── KùzuDB 0.8+ (embedded graph database)                     │
│  ├── NetworkX + python-igraph (graph algorithms)                │
│  ├── rapidfuzz (entity resolution)                              │
│  └── Leiden algorithm via leidenalg (community detection)       │
│                                                                  │
│  LAYER 3: RETRIEVAL SWITCHBOARD                                 │
│  ├── Custom Python orchestrator (strategy pattern)              │
│  └── mxbai-rerank-base-v2 (cross-encoder reranker, CPU)        │
│                                                                  │
│  LAYER 4: LOCAL INFERENCE                                       │
│  ├── llama.cpp + llama-cpp-python (inference server)            │
│  ├── Qwen3-8B-Instruct Q4_K_M (generation)                     │
│  ├── Phi-4-mini Q5_K_M (judge/evaluation)                      │
│  └── Custom VRAMManager (time-multiplexed serving)              │
│                                                                  │
│  LAYER 5: OBSERVABILITY & EVALUATION                            │
│  ├── Arize Phoenix (LLM tracing & observability)               │
│  ├── Ragas 0.2+ (automated RAG evaluation)                     │
│  ├── MLflow 2.x (experiment tracking)                           │
│  ├── UMAP (embedding projection, GPU or CPU)                   │
│  ├── Plotly (interactive visualization)                         │
│  └── Marimo (reactive notebooks / dashboard)                    │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

**End of Technical Architecture Document**

*This document is a living specification. Actual benchmark numbers will replace projected values during Week 3 execution. All technology choices are subject to revision based on empirical performance data — that's the entire point of the framework.*