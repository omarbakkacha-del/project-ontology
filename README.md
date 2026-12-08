# IVV investment graph

Explore IVV’s 31 December 2025 holdings and run two deterministic agents against the same graph. The frozen archive contains 507 positions. Apple, Microsoft and NVIDIA have the daily observations used by the agents.

## Run locally

From the project directory on Windows with Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py --server.address=127.0.0.1
```

Open [the local app](http://127.0.0.1:8501). Run the tests with ` .\.venv\Scripts\python -m unittest discover -s tests `.

## Review the demo

- **Ontology** — rotate the graph and click an object to inspect its data. Click an arrow for its input/output pairs and the source records. The selector provides the same access by keyboard. Add identities or composites, or highlight either agent’s projection.
- **Risk** — choose a window in 2025. The agent fits daily excess returns to the market, size and value factors on common dates and multiplies each beta by its year-end IVV weight.
- **Trading** — enter a dollar budget to simulate whole-share purchases using weights normalized across the three holdings. At $10,000 the simulation spends $9,894.04 and retains $105.96.

The SEC filing became public on 25 February 2026. The demo uses a frozen historical snapshot, zero simulated fees, and a single vintage of market data. Live prices, order execution and estimates for the entire fund are outside the demo’s scope.

## Optional explanations

On Windows x64, run `.\.venv\Scripts\python -m ivv_graph.local_model` once to download and verify Qwen2.5 0.5B Instruct (491 MB) and the llama.cpp CPU runtime (26 MB). The app starts the model on loopback on demand. Downloaded files are stored under the Git-ignored `.local/` directory. [Model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) · [Runtime release](https://github.com/ggml-org/llama.cpp/releases/tag/b13045)

In **Model settings**, select Local Qwen, Groq or OpenRouter. For a personal provider, enter its model ID and your API key. A local review can also use a custom Chat Completions base URL, such as a self-hosted model. Keys entered in the UI belong to that browser session; the selected provider receives the report only when you click **Generate explanation**. Remote providers apply their own plans and quotas.

For Streamlit Community Cloud, the entry point is `app.py`. A deployment owner may set `GROQ_API_KEY` in app secrets for the default Groq model or configure an additional provider with `IVV_LLM_BASE_URL`. Keep keys and local weights outside Git.

**AI use.** Codex helped implement and test the project. The language model chooses one finding for each covered stock. Risk explanations use the factor selected in the chart. Trading explanations show each stock’s basket weight, whole-share count and cost. Python supplies the figures from the active report and retains the source rows.
