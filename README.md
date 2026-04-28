# InsightForge | Technical Guide

## 1. High-Level Intuition

### What problem does it solve?

Organizations sit on mountains of sales data but struggle to extract meaning from it. A business analyst might open a spreadsheet and manually compute averages, build pivot tables, and copy numbers into a report—a slow, error-prone process that doesn't scale to ad-hoc questions.

**InsightForge turns a CSV of sales transactions into a conversational BI analyst.** You ask a plain-English question ("How did the West region perform last quarter?"), and the system retrieves precomputed, verified statistics and hands them to an LLM that writes a clear, grounded answer—no hallucinated math, no manual pivot tables.

### Mental model for the user

Think of InsightForge as three layers stacked on top of each other:

```text
┌──────────────────────────────────────────────┐
│         Streamlit UI (what you see)          │
│    Chat  ·  Visualizations  ·  Evaluation    │
├──────────────────────────────────────────────┤
│      RAG Chain (what answers questions)      │
│     Retriever → Context → LLM → Response     │
├──────────────────────────────────────────────┤
│      Knowledge Base (what the LLM reads)     │
│  Precomputed facts from pandas aggregations  │
└──────────────────────────────────────────────┘
```

- **Bottom layer**: pandas crunches the raw CSV into verified facts (JSON + JSONL).
- **Middle layer**: when you ask a question, a custom retriever picks the relevant facts, injects them into a prompt, and the LLM summarizes them.
- **Top layer**: Streamlit renders the chat, charts, and evaluation UI.

The LLM never sees raw data or invents numbers. It only summarizes facts that pandas already computed.

---

## 2. Architecture & Data Flow

### Project structure

```text
insightforge/
  .env                          # OpenAI API key
  requirements.txt              # Python dependencies
  data/
    sales_data.csv              # 2,500 rows: Date, Product, Region, Sales,
                                #   Customer_Age, Customer_Gender, Customer_Satisfaction
  scripts/
    build_kb.py                 # Offline: CSV → artifacts/metrics.json + docs.jsonl
  artifacts/
    metrics.json                # Precomputed aggregates (overall, by_month, by_region, etc.)
    docs.jsonl                  # ~200 natural-language "fact" documents for retrieval
    eval_results.json           # (generated) LLM-as-judge grading output
  src/insightforge/
    config.py                   # Env loading, project paths
    data.py                     # DataFrame loader with type parsing
    metrics.py                  # On-demand pandas aggregations for the UI charts
    kb.py                       # Loads docs.jsonl into MetricDoc dataclass objects
    retriever.py                # StatsRetriever—custom LangChain BaseRetriever
    chain.py                    # RAG chain with conversational memory
    eval.py                     # LLM-as-judge evaluation harness
  app/
    streamlit_app.py            # Three-page UI: Chat, Visualizations, Evaluation
```

### Data flow—step by step

#### Phase 1: Knowledge base construction (offline, run once)

```text
sales_data.csv
      │
      ▼
  build_kb.py
      │
      ├──► artifacts/metrics.json   (structured aggregates)
      └──► artifacts/docs.jsonl     (natural-language fact documents)
```

`scripts/build_kb.py` reads the CSV with pandas, computes every required aggregate (monthly sales, regional breakdowns, product totals, demographics, satisfaction scores), and writes two files:

- **`metrics.json`**—a deeply nested JSON of all computed metrics. Used by the Streamlit sidebar and the visualization page.
- **`docs.jsonl`**—one JSON object per line, each containing a `text` field with a single human-readable fact (e.g., `"In 2022-01, total sales were $18,470.00."`) and a `metadata` field with structured tags. These are the documents the retriever searches over.

This separation means the LLM never processes raw CSV rows. It only sees precomputed, verified statistics.

#### Phase 2: Runtime (when the Streamlit app starts)

```text
User opens app
      │
      ▼
streamlit_app.py
      │
      ├── load_sales_data()      → raw DataFrame for charts
      ├── _load_metrics()        → metrics.json for sidebar KPIs
      └── build_chain()          → loads docs.jsonl → StatsRetriever → RAG chain
```

On startup, the app loads the DataFrame (for interactive charts) and builds the RAG chain (for the chat). Streamlit's `@st.cache_data` and `@st.cache_resource` decorators ensure these only run once, not on every UI rerun.

#### Phase 3: Answering a question (per chat message)

```text
"How did products compare last year?"
      │
      ▼
  ask() in chain.py
      │
      ├─ 1. Convert chat_history → [HumanMessage, AIMessage, ...]
      │
      ├─ 2. itemgetter("question") extracts the question string
      │     │
      │     ▼
      │  StatsRetriever._get_relevant_documents()
      │     │
      │     ├─ _detect_categories("how did products compare...")
      │     │     → {"product"}
      │     │
      │     └─ Filter docs where category == "product"
      │           → [Document("Total sales for Widget A..."), ...]
      │
      ├─ 3. _format_docs() joins them into a context string
      │
      ├─ 4. ChatPromptTemplate assembles:
      │        System: "You are InsightForge... RETRIEVED DATA: {context}"
      │        MessagesPlaceholder: [prior turns from chat_history]
      │        Human: "{question}"
      │
      ├─ 5. ChatOpenAI (gpt-4o-mini) generates the answer
      │
      └─ 6. StrOutputParser() extracts the text
              │
              ▼
         "Widget A had the highest total sales at $285,432..."
```

The key insight: **the retriever is deterministic**—it uses keyword matching, not embeddings. Given "products compare," it detects the `product` category and returns all product-related fact documents. The LLM's only job is to summarize and present those facts coherently.

#### Phase 4: Conversational memory

Memory is implemented via `MessagesPlaceholder("chat_history")` in the prompt template. The `ask()` function converts Streamlit's `st.session_state.messages` list (plain dicts with `role` + `content`) into LangChain `HumanMessage` / `AIMessage` objects.

This means the LLM sees all prior turns in the conversation, enabling follow-ups like:

- User: "How did the East region do?" → gets East region stats
- User: "Compare that to the West." → sees prior context, retrieves West + East, compares

The chat history lives in `st.session_state`, which Streamlit persists for the duration of the browser session.

---

## 3. The "Why"—Design Decisions

### Why precomputed facts instead of letting the LLM query the data?

| Approach                                     | Pros                                                 | Cons                                                                            |
| -------------------------------------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------- |
| **LLM writes pandas code at runtime**        | Flexible, handles any query                          | Hallucinated code, security risks, slow, unreliable math                        |
| **Embed raw rows in a vector store**         | Works for unstructured text                          | Overkill for structured tabular data; embeddings don't help with "sum of sales" |
| **Precompute facts, retrieve by category** ✅ | Deterministic, fast, no hallucinated math, auditable | Limited to precomputed questions; extending requires adding new metrics         |

The precompute-then-retrieve pattern was chosen because:

1. **Accuracy**—pandas computes the math once, correctly. The LLM can't miscalculate because it never calculates.
2. **Speed**—no vector embedding step, no similarity search. Category lookup is O(n) over ~100 docs.
3. **Auditability**—every fact in `docs.jsonl` is traceable back to a specific pandas groupby.
4. **Simplicity**—no FAISS, no Chroma, no embedding model dependency.

### Why a keyword-based retriever instead of embeddings?

For structured BI data with a known schema, keyword matching is more predictable than semantic similarity. When someone says "region," they mean the Region column—there's no ambiguity that embeddings would help resolve. The `_CATEGORY_KEYWORDS` dict in `retriever.py` makes the routing logic explicit and debuggable.

If InsightForge needed to handle truly open-ended, unstructured documents (e.g., company wiki pages), embeddings would be the better choice. For a dataset with 7 known columns and ~5 analysis categories, keywords are simpler and more reliable.

### Why `gpt-4o-mini` with temperature 0.1?

- **`gpt-4o-mini`**—cheapest model that's still good at following structured instructions and summarizing data. For a BI assistant that summarizes retrieved facts (not creative writing), it's the right cost/quality tradeoff.
- **Temperature 0.1**—near-deterministic output. BI answers should be consistent, not creative. A temperature of 0 sometimes causes issues with token sampling; 0.1 is the practical minimum.

### Why LCEL (LangChain Expression Language) pipe syntax?

The chain in `chain.py` uses the `|` pipe operator:

```python
chain = (
    {
        "context": itemgetter("question") | retriever | _format_docs,
        "chat_history": itemgetter("chat_history"),
        "question": itemgetter("question"),
    }
    | prompt
    | llm
    | StrOutputParser()
)
```

This is LangChain's declarative composition model (LCEL). Each `|` connects a `Runnable`—the output of one step becomes the input of the next. The dict at the top runs three branches in parallel (extracting question, running retrieval, and passing chat history), then merges them into the prompt template.

The alternative would be a `SequentialChain` or manual function calls. LCEL was chosen because:

- It's the current recommended pattern in LangChain v0.3+
- The chain is inspectable (`.get_graph()` works, LangSmith tracing works)
- Parallel branches (retrieval + passthrough) are handled automatically

### Why `st.cache_resource` for the chain vs `st.cache_data` for the DataFrame?

- **`st.cache_data`** is for serializable data (DataFrames, dicts, JSON). It copies the cached value on each access, so mutations in one rerun don't leak into the next.
- **`st.cache_resource`** is for non-serializable singletons (DB connections, ML models, LangChain chains). It returns the same object reference without copying.

The RAG chain contains an OpenAI client connection and Pydantic model instances—not serializable. The DataFrame is pure data. Using the wrong cache type would either error or cause subtle bugs.

### Why separate `build_kb.py` from `metrics.py`?

These serve different purposes:

- **`build_kb.py`** (offline script)—generates the knowledge base artifacts. Run once or whenever the data changes. Writes `metrics.json` + `docs.jsonl`.
- **`metrics.py`** (runtime module)—provides on-demand pandas aggregation functions (`sales_by_period`, `sales_by_region`, etc.) that the Streamlit visualization page calls directly on the DataFrame.

This means the charts always reflect the live DataFrame, while the chat always reflects the precomputed knowledge base. Both are backed by pandas, but their lifecycles are different.

---

## 4. Educational Context—Patterns Worth Learning

### Pattern: Retrieval-Augmented Generation (RAG)

RAG is the core architectural pattern. Instead of asking the LLM to "know" the data, you:

1. **Retrieve** relevant context from an external source
2. **Augment** the prompt with that context
3. **Generate** a response grounded in the retrieved information

In InsightForge, the "external source" is `docs.jsonl` (precomputed facts). In production RAG systems, it's typically a vector database. The principle is identical: **don't trust the LLM's memory—give it the data it needs.**

Key LangChain classes:

- `BaseRetriever` ([docs](https://reference.langchain.com/v0.3/python/core/retrievers/langchain_core.retrievers.BaseRetriever.html))—abstract base class with one method to implement: `_get_relevant_documents(query) → List[Document]`
- `Document`—LangChain's universal container: `page_content` (text) + `metadata` (dict)

### Pattern: Custom retriever via `BaseRetriever` subclass

`StatsRetriever` in `retriever.py` extends `BaseRetriever`—this is LangChain's plugin point for any retrieval strategy. By implementing `_get_relevant_documents`, you slot into the entire LangChain ecosystem (chains, agents, evaluation tools) without writing adapter code.

The retriever is a Pydantic model (inherits from `BaseRetriever` which inherits from `BaseModel`), so the `docs` field uses `Field(default_factory=list)` for proper Pydantic initialization.

### Pattern: Prompt engineering with role separation

The prompt in `chain.py` uses a three-part structure:

1. **System message**—sets the persona ("You are InsightForge…") and injects retrieved data via `{context}`
2. **MessagesPlaceholder**—injects conversation history for memory
3. **Human message**—the current question

This pattern keeps the LLM constrained: the system prompt explicitly says "Answer ONLY based on the retrieved statistics." Without this guardrail, the LLM might hallucinate numbers from its training data.

### Pattern: LLM-as-judge evaluation (QAEvalChain pattern)

`eval.py` implements the LLM-as-judge evaluation pattern to grade the assistant's outputs against reference answers. The workflow:

1. Run each test question through the RAG chain → get predictions
2. Pass (question, reference_answer, prediction) triples to a grading chain (`_GRADE_PROMPT | llm`)
3. The grader LLM responds with `CORRECT` or `INCORRECT` based on factual agreement

This follows the same principle as LangChain's `QAEvalChain`—useful when exact string matching won't work (because the LLM might phrase the same correct answer differently each time). The custom implementation is used here because `QAEvalChain` is deprecated in LangChain v0.3+.

### Library: Plotly Express

The visualization page uses `plotly.express` (`px`)—a high-level charting API that produces interactive HTML charts in one function call. Compared to matplotlib:

- Charts are **interactive** (hover tooltips, zoom, pan) with zero extra code
- Integrates natively with Streamlit via `st.plotly_chart()`
- Works directly with DataFrames (no manual x/y array extraction)

### Library: Streamlit caching

Streamlit reruns the entire script top-to-bottom on every user interaction (button click, chat input, etc.). Without caching, the app would reload the CSV and rebuild the LangChain chain on every keystroke. The `@st.cache_data` and `@st.cache_resource` decorators solve this by memoizing return values across reruns.

### Library: python-dotenv with `override=True`

A subtle but important detail: `load_dotenv(override=True)` in `config.py` ensures the `.env` file takes precedence over any system-level environment variables. Without `override=True`, an existing (possibly stale) `OPENAI_API_KEY` in the OS environment would silently win, causing authentication errors.

---

## 5. Quick Start

```powershell
# 1. Activate virtual environment
cd insightforge
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Rebuild knowledge base if data changes
python scripts/build_kb.py --input data/sales_data.csv --outdir artifacts

# 4. Launch the app
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501`.

---

## 6. Capstone Requirements Checklist

| Requirement                            | Implementation                                                       | File(s)                             |
| -------------------------------------- | -------------------------------------------------------------------- | ----------------------------------- |
| Data preparation                       | CSV loading with type coercion                                       | `data.py`                           |
| Knowledge base creation                | `build_kb.py` → `metrics.json` + `docs.jsonl`                        | `scripts/build_kb.py`, `kb.py`      |
| Sales performance by time period       | `sales_by_period()` + monthly fact docs                              | `metrics.py`, `build_kb.py`         |
| Product and regional analysis          | `sales_by_product()`, `sales_by_region()` + fact docs                | `metrics.py`, `build_kb.py`         |
| Customer segmentation by demographics  | `customer_segments()` + gender/age fact docs                         | `metrics.py`, `build_kb.py`         |
| Statistical measures (median, std dev) | `descriptive_stats()`, per-group stats in all aggregations           | `metrics.py`                        |
| Uses pandas for processing             | All metrics computed via pandas groupby/resample/agg                 | `metrics.py`, `build_kb.py`         |
| Custom retriever                       | `StatsRetriever(BaseRetriever)` with keyword routing                 | `retriever.py`                      |
| Prompt engineering                     | System prompt constraining LLM to retrieved data only                | `chain.py`                          |
| Chain prompts                          | LCEL pipe: retriever → format → prompt → LLM → parser                | `chain.py`                          |
| RAG system                             | Full retrieve-augment-generate pipeline                              | `chain.py`, `retriever.py`, `kb.py` |
| Memory integration                     | `MessagesPlaceholder` + `chat_history` conversion                    | `chain.py`, `streamlit_app.py`      |
| LLM-as-judge evaluation                | 10-question eval set with LLM-as-judge grading (QAEvalChain pattern) | `eval.py`                           |
| Data visualizations                    | Plotly charts: trends, products, regions, demographics               | `streamlit_app.py`                  |
| Streamlit UI                           | Three-page app: Chat, Visualizations, Evaluation                     | `streamlit_app.py`                  |
