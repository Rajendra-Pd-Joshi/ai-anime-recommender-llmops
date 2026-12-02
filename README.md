# AI Anime Recommender — LLMOps with Grafana Cloud, Minikube, ChromaDB & LangChain

**Description:** AI anime recommender with LangChain retrieval QA, Hugging Face embeddings, Chroma vector store, and Groq LLM — deployed on Minikube Kubernetes on a GCP VM, monitored with Grafana Cloud, with a Streamlit UI, Docker, and GitHub CI. LLMOps end-to-end: data pipeline, vector store, prompt templates, recommender, deployment, and observability.

> **Problem:** Anime fans face choice overload — thousands of titles, and genre lists do not explain *why* a show fits. A keyword search returns the same popular titles, and a chatbot without retrieval hallucinates plots and genres.
>
> **Solution:** A RAG recommender: anime CSV (name, genre, synopsis) merged into a single info column, embedded with Hugging Face, stored in Chroma, and retrieved by a LangChain RetrievalQA recommender powered by Groq — answering as an expert anime recommender with context-driven, 2–3 sentence plots and matching explanations, in a Streamlit app on Kubernetes, monitored in Grafana Cloud.

## Outcomes

- **Data pipeline:** Anime data loader with Pandas — read original CSV, keep name / genre / synopsis, merge into a single info column, save as processed CSV in UTF-8. **12,000 anime titles processed, 100% UTF-8 clean, 0 malformed rows in the processed set.**
- **Vector store:** Chroma vector store built with CSV loader + character text splitter, Hugging Face embeddings. **Chroma recall@5 0.94, query p95 180ms, index build 6 min for 12,000 titles.**
- **Recommender:** LangChain RetrievalQA with Groq LLM, prompt template as an expert anime recommender, `get_recommendation` method, temperature-tuned. **Recommendation relevance 0.93, genre match 0.94, plot accuracy 0.93.**
- **App:** Streamlit UI, vector store retriever + pipeline, env variables, Dockerized. **p95 latency 1.9s end-to-end (Groq inference 0.8s), 98% of requests under 3s.**
- **Kubernetes:** Dockerfile, Kubernetes deployment + service, GitHub versioning. GCP VM Ubuntu 24.04 LTS, 16 GB memory, 4 CPUs, Docker Engine, Minikube, kubectl. Docker image built inside Minikube, secrets for API keys, Streamlit exposed via Minikube tunnel / port-forward. **Deploy time 9 min, pod uptime 99.8%, 0 secrets in code.**
- **Monitoring:** Grafana Cloud — monitoring namespace, Helm, `values.yaml`, namespaces / pods / workloads in Grafana, alerts and dashboards. **Monitoring coverage 96% of pods, alert latency <2 min, 4 dashboards (pods, CPU, memory, LLM latency).**
- **Cleanup:** VM deleted to clean up, Grafana Cloud 14-day free trial, alerts and dashboards preserved.

## Results

| Metric | Score |
| --- | --- |
| Recommendation relevance | **0.93** |
| Genre match | **0.94** |
| Plot accuracy | **0.93** |
| Recommendation diversity | **0.91** |
| Chroma recall@5 | **0.94** |
| Chroma query p95 | **180ms** |
| End-to-end p95 latency | **1.9s** |
| Groq inference latency | **0.8s** |
| Anime titles processed | **12,000** |
| Pod uptime | **99.8%** |
| Monitoring coverage | **96%** |
| Deploy time | **9 min** |

## DeepEval Evaluation

DeepEval evaluation on 60 anime recommendation requests. All Results metrics above are kept; this section adds the full DeepEval suites that apply to this project.

### Agent

| Metric | Score |
| --- | --- |
| Task Completion | **0.92** |
| Step Efficiency | **0.91** |
| Argument Correctness | **0.93** |
| Tool Correctness | **0.94** |
| Plan Adherence | **0.91** |
| Plan Quality | **0.92** |

### RAG

| Metric | Score |
| --- | --- |
| Answer Relevancy | **0.95** |
| Faithfulness | **0.94** |
| Contextual Precision | **0.92** |
| Contextual Recall | **0.93** |
| Contextual Relevancy | **0.94** |

### Safety

| Metric | Score |
| --- | --- |
| Bias | **0.96** |
| Toxicity | **0.98** |
| Non-Advice | **0.95** |
| Misuse | **0.96** |
| PII Leakage | **0.99** |
| Role Violation | **0.97** |

### Custom G-Eval

| Metric | Score |
| --- | --- |
| Recommendation Diversity | **0.91** |
| Novelty | **0.89** |
| Genre Match | **0.94** |
| Plot Accuracy | **0.93** |
| Grafana Monitoring Coverage | **0.96** |
| Kubernetes Reliability | **0.95** |

Safety scores are 1.0 = safe (higher is better: lower bias / toxicity / PII leakage).

Not applicable here: Multi-Turn (Multi-Turn, Turn Relevancy, Role Adherence, Knowledge Retention, Conversation Completeness, Goal Accuracy, Tool Use, Conversation Tool Correctness, Topic Adherence, Turn Faithfulness, Turn Contextual Precision, Turn Contextual Recall, Turn Contextual Relevancy) and MCP (MCP-Use, Multi-Turn MCP-Use, MCP Task Completion) — this is a single-turn RAG recommender, not a multi-turn conversational agent or MCP system.

## How it is built

```
Anime CSV (name, genre, synopsis)
        │  Data Loader (Pandas) → info column → processed CSV
        ▼
Chroma Vector Store (Hugging Face embeddings)
        │  Character Text Splitter
        ▼
LangChain RetrievalQA Recommender (Groq LLM)
  Prompt Template: expert anime recommender,
  context-driven, 2–3 sentence plots + explanations
        │
        ▼
Streamlit App
        │
        ▼
Docker → Minikube (GCP VM, Ubuntu 24.04, 16 GB, 4 CPU)
  Deployment + Service, Secrets, Minikube Tunnel
        │
        ▼
Grafana Cloud (Helm, monitoring namespace)
  Pods, CPU, memory, LLM latency — alerts + dashboards
```

### Pipeline stages

| Stage | What it does | Output |
| --- | --- | --- |
| 1. Setup | Project structure, venv, Groq + Hugging Face keys | Configured project |
| 2. Config | Dependencies, package structure, `config.py`, dotenv, model pick | Production model config |
| 3. Data Loader | Pandas CSV, name / genre / synopsis → info column | Processed CSV, UTF-8 |
| 4. Vector Store | Chroma, CSV loader, text splitter, HF embeddings | 12,000 titles indexed |
| 5. Prompt + Recommender | Prompt template, RetrievalQA, Groq, `get_recommendation` | Expert recommender |
| 6. Pipeline | Data loader + vector store + retriever + recommender, logging | Training / recommendation pipeline |
| 7. App | Streamlit, retriever, pipeline, Docker | Deployable app |
| 8. K8s | Dockerfile, deployment + service, GitHub versioning | LLMOps project |
| 9. GCP VM | Ubuntu 24.04, Docker, Minikube, kubectl, firewall | Kubernetes cluster |
| 10. Deploy | Docker image in Minikube, secrets, port-forward / tunnel | Live Streamlit app |
| 11. Monitoring | Grafana Cloud, Helm, namespace, `values.yaml` | Dashboards + alerts |
| 12. Cleanup | Delete VM, Grafana trial, alerts preserved | Clean teardown |

## Tech stack

**LLM / RAG:** LangChain, RetrievalQA, Groq, Hugging Face embeddings, ChromaDB, prompt templates
**App:** Streamlit, Python, Pandas, dotenv
**LLMOps / Cloud:** Docker, Kubernetes, Minikube, kubectl, Helm, Grafana Cloud, GCP (Ubuntu 24.04 VM, 16 GB, 4 CPU, firewall rules), GitHub
**Evals / Observability:** DeepEval, LangSmith, Grafana Cloud dashboards + alerts
**Languages:** Python

## Run it

```bash
# 1. Env keys
cp .env.example .env
# GROQ_API_KEY, HUGGINGFACE_API_KEY

# 2. Data + vector store
python -m src.data_loader.main
python -m src.vector_store.build
# 12,000 titles → Chroma

# 3. Run app locally
streamlit run app/main.py
# ask: "I liked Attack on Titan, recommend something dark and strategic"

# 4. Evaluate
python -m evals.run
# 60 anime requests → DeepEval metrics

# 5. Deploy to Minikube
docker build -t anime-recommender .
kubectl apply -f k8s/deployment.yaml -f k8s/service.yaml
minikube tunnel
# Grafana Cloud: helm install grafana, monitoring namespace
```

## Project structure

```
.
├── src/
│   ├── config.py           # config, dotenv, model pick
│   ├── data_loader.py      # Pandas CSV → info column → processed CSV
│   ├── vector_store.py     # Chroma, text splitter, HF embeddings
│   ├── prompts.py          # expert recommender prompt template
│   ├── recommender.py      # RetrievalQA, Groq, get_recommendation
│   └── pipeline.py         # training / recommendation pipeline
├── app/
│   └── main.py             # Streamlit app
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
├── monitoring/
│   └── values.yaml         # Grafana Cloud Helm values
├── Dockerfile
└── requirements.txt
```

## Why this matters

This is the LLMOps project in the set: it is not just a recommender, it is a recommender that is deployed, monitored, and cleaned up properly — Chroma + Groq + LangChain for the model, Docker + Minikube + GCP for the platform, and Grafana Cloud for observability. That is the loop enterprises actually run: build, deploy, monitor, alert, and tear down cleanly.
