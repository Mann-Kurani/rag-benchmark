### **Milestone 1: The Scaffolding & Infrastructure (Weeks 1-2)**
*The goal here is strictly about setting up the environment. Do not write any machine learning code yet. Get the databases running and the configurations set.*

1. **`pyproject.toml`**: Initialize your deterministic Python environment. Add your base dependencies: `langchain-core`, `pymilvus`, `neo4j`, `ollama`, and `datasets`.
2. **`docker-compose.yml`**: Write the orchestration file to spin up Milvus Standalone (for vectors) and Meilisearch (for BM25). 
3. **`scripts/setup_infra.sh`**: Write a simple bash script that pulls the required Docker images and verifies the ports are responding.
4. **`configs/base_config.yaml`**: Define your global variables.
    * Database ports (e.g., Milvus on 19530).
    * Local paths for data storage.
    * **Hardware boundaries:** Explicitly define your VRAM budget (12GB) and system RAM limits.

### **Milestone 2: The Core Inference & Ingestion Engine (Weeks 2-3)**
*This is where you handle the local execution logic. You need a rock-solid way to load models, process text, and, crucially, free up memory.*

1. **`src/rag_lab/core/base_inference.py`**: Create the abstract base class that defines how your system talks to an LLM. 
2. **`src/rag_lab/inference/ollama_wrapper.py`**: Implement the wrapper specifically for your setup. Since Qwen 3 Coder 30B is a massive model, your wrapper needs logic to ensure it unloads from the GPU when not actively generating text, preventing Out-Of-Memory (OOM) crashes.
3. **`scripts/download_models.py`**: Write the automation to pull BGE-M3 (for embeddings) and FlashRank via the HuggingFace Hub, saving them to your `models/` directory. 
4. **`src/rag_lab/ingestion/local_embedders.py`**: Write the logic to batch process your dataset (HotpotQA or FinanceBench) through BGE-M3 and insert the vectors into Milvus. 

### **Milestone 3: Building the Retrievers (Weeks 4-6)**
*Now you populate the core logic. Each technique gets its own file and inherits from the same base class.*

1. **`src/rag_lab/core/base_retriever.py`**: Define `def index()` and `def retrieve()`. Every file below must strictly follow this contract.
2. **`src/rag_lab/retrievers/vector_search.py`**: Implement the basic Milvus cosine similarity search. 
3. **`src/rag_lab/retrievers/bm25_search.py`**: Implement the keyword search using Meilisearch.
4. **`src/rag_lab/retrievers/hybrid_search.py`**: Combine the two above using Reciprocal Rank Fusion (RRF). 
5. **`configs/experiments/01_naive_vector.yaml` through `03_hybrid.yaml`**: Create the specific configuration files that point to these new retriever classes.

### **Milestone 4: GraphRAG & Complex Logic (Weeks 7-9)**
*This is the most compute-intensive phase. You are moving from semantic search to relational search.*

1. **`docker-compose.yml` (Update)**: Add Neo4j to your Docker orchestration.
2. **`src/rag_lab/retrievers/graph_rag.py`**: Implement the entity extraction prompts using your local LLM, construct the triples, and write the Cypher queries to insert them into Neo4j.
3. **`src/rag_lab/retrievers/agentic_rag.py`**: Utilize LangGraph to build a multi-step routing system (e.g., checking if a query needs the vector database or the graph database). 
4. **`configs/experiments/19_naive_graphrag.yaml`**: Set up the config. *Note: Watch your token limits here, as graph extraction requires heavy context windows.*

### **Milestone 5: The Local Evaluation Harness (Weeks 10-12)**
*If you can't measure it, you can't compare it. This is where you prove which technique actually works best on your hardware.*

1. **`src/rag_lab/evaluation/ragas_eval.py`**: Configure the RAGAS framework. You will need to write a custom override so RAGAS uses your local Qwen 3 Coder 30B as the "judge" instead of calling the OpenAI API.
2. **`src/rag_lab/utils/gpu_monitor.py`**: Write a background utility using `pynvml` to log peak VRAM usage during retrieval and generation. 
3. **`scripts/run_experiment.py`**: Build the master script. It should take a YAML config, run the questions through the selected retriever, generate the answers, pass them to the evaluation harness, and dump a final JSON scorecard into `data/results/`.
4. **`scripts/generate_report.py`**: Write the final script that parses all those JSON scorecards and generates your radar charts and Pareto curves (Quality vs. VRAM).

---

### 💡 The "VRAM Handoff" Rule
Because you are running entirely locally, you must enforce a strict sequence in your `run_experiment.py` pipeline:
1. Load Embedding Model -> Embed Query -> Search Milvus -> **Unload Embedding Model**.
2. **Load LLM into VRAM** -> Generate Answer -> **Unload LLM**.

If you try to keep the embedding model, the reranker, and the 30B LLM in memory simultaneously, the pipeline will instantly crash.

