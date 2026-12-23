# The Wandering Kettle

What should a café assistant say when the menu leaves out a detail? The Wandering Kettle uses a fictional café’s menu, FAQ, hours and dietary guide to explore when an answer has enough support.

Start with **retrieve** to inspect the ranked passages. Then run **rag-demo** to see how the assistant handles a missing fact. The [assistant](kettle/assistant.py) and [protocol implementation](kettle/protocol.py) show how answers and tool calls fit together.

[Assignment report](docs/assignment-report.pdf) · [Live screen recording](docs/demo.mp4) · [Terminal evidence](evidence/)

| Part | Command | What it shows |
| --- | --- | --- |
| A | `python -m kettle retrieve` | Five questions, ranked passages and an equal-top-K comparison of whole files and sections |
| B | `python -m kettle raw` | Raw JSON-RPC initialization, discovery and invocation |
| B | `python -m kettle sdk` | MCP SDK client calling the server's semantic search tool |
| C | `python -m kettle rag-demo` | Five café questions and one missing-information check using one tool call per question |
| D | `python -m kettle agent` | An iterative agent for the cat, terrace, food and allergy challenge |

## Setup

Use Python 3.11 or 3.12. From the repository root, in PowerShell:

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Use `& .\.venv\Scripts\python.exe` in place of `python` in the commands above, or activate the environment. On macOS or Linux, use `python3 -m venv .venv` and `source .venv/bin/activate` before installing requirements.

PyTorch and the model caches require several gigabytes. On Windows you can pass an absolute path on a drive with available space to `py -3.12 -m venv` and invoke that environment's `Scripts\python.exe` from the repository root.

The first search downloads the BGE small English embedding model. The index is rebuilt in memory per process, so edits to `data/documents/` take effect on the next run. Part A and both Part B demos run without a generative model.

For Parts C and D, install Ollama, start the app or run `ollama serve` in another terminal, then download the model:

```powershell
ollama pull qwen3:1.7b
& .\.venv\Scripts\python.exe -m kettle rag "How much is a flat white?"
& .\.venv\Scripts\python.exe -m kettle agent
```

Set `OLLAMA_MODEL` to use another tool-capable Ollama model. A local llama.cpp server is also supported. Start `llama-server` with your Qwen Instruct GGUF model and `--jinja`, set `KETTLE_OPENAI_URL` to the server's local URL ending in `/v1`, and set `OLLAMA_MODEL` to its model alias.

## Architecture

- **Retrieval.** UTF-8 source files become whole-file or heading-based passages. BGE small English maps passages and questions into 384-dimensional vectors, and ChromaDB retrieves the closest passages by cosine distance. Each hit includes the source filename, section, distance and evidence text.
- **MCP.** The client starts the server over stdio, negotiates the session, discovers the schemas and calls `search`, `list_documents` or `get_document`. The Python server delegates semantic retrieval to ChromaDB.
- **One-shot RAG.** The model provides search arguments. Python executes one MCP call, then asks the model for a verbatim answer and source. Python verifies that the quote appears in the named passage before displaying it.
- **ReAct.** The Python loop keeps action and observation messages, validates each call, feeds tool errors back to the model and runs until the model answers or the iteration budget expires. The trace displays observable tool decisions and results.

Running `agent` without a question supplies the assignment's original challenge to the same loop as a custom question. The model can choose further retrieval or a final answer on every turn. Python executes the tools and checks citations against retrieved sources. The llama.cpp adapter offers filename choices discovered through MCP and suggests files based on the question. When the model chooses to finish, it selects excerpts for its final answer from the observed evidence. Python displays those selections with their sources.

## Verification

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The integration tests use scripted model decisions and a real MCP subprocess to check message history, one-shot stopping, invalid calls, server errors and budget exhaustion. The live demos use an actual local model.

## GitHub submission

The destination already has a `main` branch. Clone it into a new sibling directory to preserve its existing history, copy the submission files, review the staged changes and push.

Run the following from the assignment workspace:

```powershell
$submission = '..\AI-Engineering-Assignment-03-github'
git clone https://github.com/zaidbinnaveed/AI-Engineering-Assignment-03.git $submission
if ($LASTEXITCODE -ne 0) { throw 'Clone failed. Check the destination folder and GitHub access.' }
Copy-Item .gitignore, README.md, requirements.txt, kettle, data, evidence, tests, docs -Destination $submission -Recurse -Force
Set-Location -LiteralPath $submission
git add -- .gitignore README.md requirements.txt kettle data evidence tests docs
git status --short
git diff --cached --stat
git commit -m "Complete Wandering Kettle knowledge assistant assignment"
git push origin main
```

The ignore file excludes the local virtual environment, bytecode, model weights and the original assignment handout. Use your GitHub account when Git prompts you to authenticate.

## Attribution

The seven fictional café documents and the three tool interfaces come from the [MCP RAG from scratch starter](https://github.com/t-ishii66/mcp-rag-from-scratch). See the [walkthrough](https://t-ishii66.github.io/mcp-rag-from-scratch/) for the original whole-file baseline and the progression from raw MCP to Ollama.
