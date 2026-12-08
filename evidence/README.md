# Execution evidence

The submission commands ran on Windows with Python 3.11, ChromaDB 1.5.9 and MCP SDK 1.30.0. The embedding checkpoint was BGE small English. The live model was Qwen2.5-0.5B-Instruct, quantized to Q8 and served locally by llama.cpp.

| File | Captures |
| --- | --- |
| `retrieval.txt` | All five questions, both top-two result sets and source text |
| `mcp-raw.txt` | Raw JSON-RPC stdio handshake, tool list and call |
| `mcp-sdk.txt` | SDK tool discovery and a semantic search round trip |
| `rag-final.txt` | Live baseline before quote verification, including an invented delivery fee |
| `rag-run.txt` | Live one-shot RAG questions, retrieval, quote decisions and guarded answers |
| `react-submit.txt` | Live challenge decisions, MCP replies and the model's final answer or safe stop |
| `agent-tests-submit.txt` | Scripted model decisions using the live MCP server and the test summary |
| `starter-*.txt` | Runs of the four starter stages in a separate temporary checkout |
| `starter-rag-verified.txt` | Adapted starter rerun with a model-selected query, MCP search and model response |

The starter runs used the cached BGE checkpoint, the MCP SDK v1 API and the local Python executable in place of the upstream E5 model, SDK v2 API and Docker/uv launcher. Step 4 used the local llama.cpp model through a small Ollama-call adapter. The initial run skipped the tool. The rerun constrained the model to search arguments and completed the full MCP round trip.
