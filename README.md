# AI Engineering Assignment — RAG, MCP, LLM Integration & ReAct Agent

## Project Overview

This project demonstrates the development of a Retrieval-Augmented Generation (RAG) system for a fictional café called **The Wandering Kettle**. It explores how document retrieval, vector databases, the Model Context Protocol (MCP), Large Language Models (LLMs), and ReAct agents can work together to answer user questions using a defined collection of café documents.

The project is divided into four parts:

- **Part A:** Build and evaluate a document-based RAG system.
- **Part B:** Implement MCP servers and clients for exposing café tools.
- **Part C:** Integrate an LLM with RAG through MCP for question answering.
- **Part D:** Implement an iterative ReAct agent that reasons, selects tools, observes results, and produces a final answer.

---

## Project Structure

```text
k230013_AIENG_A3/
│
├── cafe_docs/
│   ├── accessibility.txt
│   ├── allergies.txt
│   ├── faqs.txt
│   ├── hours.txt
│   ├── menu.txt
│   ├── policies.txt
│   └── [other café documents]
│
├── traces/
│   └── [generated ReAct execution traces]
│
├── .chroma/
│   └── [persistent ChromaDB data]
│
├── part_a_rag_demo.py
├── part_b_raw_jsonrpc_server.py
├── part_b_mcp_sdk_server.py
├── part_b_raw_demo.py
├── part_c_llm_rag.py
├── part_d_react_agent.py
├── agent_core.py
├── mcp_client.py
├── tools.py
├── requirements.txt
├── REPORT.md
└── README.md
```

*Note: The structure above describes the main project components. Generated files, local environments, and database files may vary.*

---

## Requirements

- Python 3.12
- pip
- An OpenRouter API key
- Internet connection for API requests and initial model downloads
- Required Python packages listed in `requirements.txt`

### 1. Clone or Download the Project

If using Git:

```bash
git clone <repository-url>
cd k230013_AIENG_A3
```

Alternatively, extract the project ZIP and open its directory in Command Prompt.

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## LLM Configuration — OpenRouter

This project uses OpenRouter to access an LLM through an OpenAI-compatible API interface.

The application uses the OpenAI-compatible configuration when `OPENROUTER_API_KEY` is provided.

### Configure environment variables

In Windows Command Prompt:

```cmd
set OPENROUTER_API_KEY=your_actual_openrouter_api_key
set OPENAI_MODEL=your_supported_openrouter_model
```

Replace the placeholders with your own credentials and a model identifier supported by OpenRouter.

**Important:**

- Do not commit your API key to GitHub.
- Do not include API keys in source code, screenshots, or reports.
- These `set` commands apply to the current Command Prompt session. If you open a new terminal, configure the variables again.
- The `OPENAI_MODEL` value must be a valid model identifier available through OpenRouter.

The project uses:

- `--llm openai` to select the OpenAI-compatible client configuration.
- `OPENROUTER_API_KEY` to authenticate with OpenRouter.
- `OPENAI_MODEL` to specify the selected model.

Do not use `--llm anthropic` with an OpenRouter key. That option selects direct Anthropic authentication and requires an Anthropic API key.

---

# Part A — Retrieval-Augmented Generation (RAG)

## Overview

Part A implements a document-based RAG system using the café's text documents.

The system retrieves relevant information from the documents before generating or presenting an answer. This helps ensure that responses are grounded in the available café information.

### Implementation

The RAG pipeline consists of the following stages:

1. **Document loading:** Read the café's `.txt` files.
2. **Chunking:** Divide documents into smaller sections using headings.
3. **Embedding generation:** Convert text chunks into numerical vector representations.
4. **Vector storage:** Store embeddings, text, and metadata in ChromaDB.
5. **Similarity search:** Retrieve the most relevant chunks for a user query.
6. **Response generation:** Use retrieved information to answer questions.

### Technologies

- ChromaDB
- Sentence Transformers
- `all-MiniLM-L6-v2`
- Cosine similarity

### Chunking Strategy

The implementation uses section-level chunking. Each section is treated as a separate record, with relevant metadata such as:

- Source document
- Topic
- Section name

This allows the system to retrieve focused passages rather than unnecessarily retrieving entire documents.

### Run Part A

```bash
python part_a_rag_demo.py --backend chroma
```

The script demonstrates document retrieval and the focused RAG evaluation tests.

### Evaluation

The implementation compares whole-document retrieval with section-level chunking using Top-K = 3.

| Evaluation | Whole-document retrieval | Section-level retrieval |
|---|---:|---:|
| Relevant queries retrieved | 11/12 | 12/12 |
| Average retrieved text | 3,367 characters | 657 characters |

Section-level chunking retrieved relevant information for all 12 evaluation queries while reducing the average retrieved text by approximately 80%.

The project also evaluates:

- Semantic search
- Topic filtering
- Top-K retrieval
- Similarity scores
- Queries with insufficient supporting information

**Note:** Similarity scores indicate relative semantic similarity. They are not calibrated probabilities and should not be treated as definitive proof that an answer is supported.

---

# Part B — Model Context Protocol (MCP)

## Overview

Part B demonstrates how the Model Context Protocol standardizes communication between an AI application and external tools.

The café functionality is exposed through MCP tools, allowing an MCP client to discover and invoke available operations.

### Available Tools

| Tool | Purpose |
|---|---|
| `search_cafe_docs` | Search café documents for relevant information |
| `list_topics` | Retrieve the available document topics |
| `get_document` | Retrieve a document using its topic |

### MCP Implementations

The project includes:

- A raw JSON-RPC MCP server.
- An MCP SDK-based server.
- A client implementation for communicating with the servers.

### Raw JSON-RPC Server

Run the raw server:

```bash
python part_b_raw_jsonrpc_server.py
```

The raw demonstration client can be run using:

```bash
python part_b_raw_demo.py
```

The client-server communication follows the MCP lifecycle:

1. The client sends an `initialize` request.
2. The server responds with its protocol version, capabilities, and server information.
3. The client sends the `notifications/initialized` notification.
4. The client sends `tools/list` to discover available tools.
5. The client sends `tools/call` to invoke a selected tool.
6. The server executes the corresponding function and returns its result.

### MCP SDK Server

Run the SDK-based server:

```bash
python part_b_mcp_sdk_server.py
```

The SDK implementation uses the MCP Python SDK to expose the same café functionality through the standardized protocol.

**Note:** The server and client must use compatible MCP SDK versions and the correct transport configuration.

### How MCP Works in This Project

The MCP server does not independently perform the entire RAG process. Instead, it exposes functions implemented in `tools.py`.

The general flow is:

```text
MCP Client
    |
    v
MCP Server
    |
    v
tools.py
    |
    v
RAG / ChromaDB
    |
    v
Tool Result
    |
    v
MCP Client
```

---

# Part C — LLM + RAG Integration

## Overview

Part C integrates an LLM with the RAG system through MCP.

The LLM determines which tool is required, while the application handles tool validation and execution. Retrieved information is then supplied to the LLM to generate a grounded response.

### Execution Flow

1. The user submits a question.
2. The application provides the available MCP tools to the LLM.
3. The LLM selects an appropriate tool and generates its arguments.
4. The application validates the tool selection and arguments.
5. The application sends a `tools/call` request to the MCP server.
6. The server executes the selected function.
7. The RAG system retrieves relevant café information.
8. The retrieved passages are returned to the application.
9. The LLM uses the retrieved context to generate the final answer.

### Run Part C

Using OpenRouter:

```bash
python part_c_llm_rag.py --llm openai --transport raw
```

To run without the additional grounding guard:

```bash
python part_c_llm_rag.py --llm openai --transport raw --no-guard
```

### Grounding and Unsupported Questions

The system should answer using information available in the retrieved café documents.

When the documents do not contain sufficient information, the assistant should explicitly indicate that the information is unavailable rather than inventing an answer.

An example unsupported question is:

> Can the café provide a private room for a meeting?

If the documents do not mention private rooms, the correct response is to explain that this cannot be confirmed from the available information.

The project also compares guarded and unguarded responses to examine how application-level safeguards affect unsupported answers.

---

# Part D — ReAct Agent

## Overview

Part D implements an iterative ReAct agent.

ReAct stands for **Reasoning and Acting**. Instead of making a single tool call, the agent repeatedly reasons about the user's question, selects an action, observes the result, and decides what to do next.

### ReAct Cycle

The agent follows three main stages:

1. **Thought:** Determine what information is needed.
2. **Action:** Select and execute an available MCP tool.
3. **Observation:** Examine the returned information and decide the next step.

This cycle continues until the agent has gathered sufficient information to produce a final answer or reaches its maximum number of steps.

### Run Part D

```bash
python part_d_react_agent.py --llm openai --transport raw --max-steps 8
```

The command runs the agent with a maximum of eight reasoning/action iterations.

### Example User Query

The agent can be tested with a multi-part question such as:

> I'm visiting on Sunday morning with my toddler and a friend who uses a wheelchair. When does the cafe open, what can my child order, and are any patio tables wheelchair accessible? Also, can we reserve a private room?

The agent can retrieve information from multiple documents:

- Opening hours
- Menu and children's menu
- Accessibility information
- Frequently asked questions and reservation policies

It combines the observations to produce a final response.

### Trace Files

Execution traces are saved in the `traces/` directory.

These traces provide a record of:

- Agent thoughts
- Selected tools
- Tool arguments
- Observations
- Subsequent decisions
- Final response

The trace can be used to demonstrate and evaluate the iterative ReAct process.

---

## One-Shot Tool Calling vs. ReAct

| One-shot LLM + RAG | ReAct Agent |
|---|---|
| Makes a tool-selection decision for the current retrieval step. | Repeatedly reasons and selects tools. |
| Retrieves information and generates a response. | Uses observations to decide what to retrieve next. |
| Suitable for relatively straightforward questions. | Suitable for multi-part questions requiring information from multiple sources. |
| Does not require an iterative reasoning loop. | Continues until sufficient information is collected or the step limit is reached. |

---

## Troubleshooting

### 1. OpenRouter Authentication Error

If authentication fails, check that the environment variables are configured:

```cmd
echo %OPENROUTER_API_KEY%
echo %OPENAI_MODEL%
```

Make sure:

- The API key is valid.
- The model identifier is supported by OpenRouter.
- The environment variables are set in the same terminal used to run the application.

Do not share your API key when requesting troubleshooting assistance.

### 2. Missing Python Packages

If a module is missing, activate the virtual environment and reinstall dependencies:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

### 3. ChromaDB or Retrieval Issues

Ensure that:

- The café documents are present in `cafe_docs/`.
- The correct project directory is open.
- The vector database can be initialized.
- The embedding model is available.

If the vector database needs to be rebuilt after changing the source documents, follow the database initialization or rebuild procedure implemented in the project.

### 4. MCP Connection Issues

If an MCP client reports that the connection was closed:

- Confirm that the server starts successfully.
- Check that the client and server use compatible SDK versions.
- Verify the Python interpreter and working directory.
- Check server error output for startup exceptions.
- Ensure that the selected transport matches the server implementation.

For the LLM demonstrations in Parts C and D, the commands above explicitly select the raw transport.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main implementation language |
| ChromaDB | Vector database and similarity search |
| Sentence Transformers | Text embedding generation |
| all-MiniLM-L6-v2 | Embedding model |
| MCP | Standardized tool communication |
| JSON-RPC | Raw MCP message communication |
| MCP Python SDK | SDK-based MCP implementation |
| OpenRouter | LLM API access |
| OpenAI-compatible client | Communication with the OpenRouter endpoint |

---

## Security and Limitations

- API keys should be stored in environment variables and never committed to version control.
- Responses depend on the quality and coverage of the café documents.
- Semantic similarity does not guarantee that retrieved information supports an answer.
- The LLM may generate unsupported information if grounding safeguards are insufficient.
- MCP provides standardized tool communication but does not guarantee the correctness of tool results.
- ReAct agents can make unnecessary tool calls or fail to gather sufficient information within the configured step limit.
- The system is a demonstration project and is not intended for production deployment.

---

## Assignment Deliverables

| Part | Deliverable |
|---|---|
| Part A | RAG implementation and retrieval evaluation |
| Part B | Raw JSON-RPC and MCP SDK implementations |
| Part C | One-shot LLM + RAG integration |
| Part D | Iterative ReAct agent and execution traces |
| Documentation | README.md and REPORT.md |

---

## Author

**Name:** Emaan Arshad 
**Project:** AI Engineering Assignment  
**Repository:** `i232560_AIENG_A3`
