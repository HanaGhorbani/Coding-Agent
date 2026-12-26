# Autonomous YOLO Coding Agent

**An LLM-powered coding agent that autonomously writes, tests, debugs, and verifies Python code using Ollama, Qwen3, LangGraph, MCP, and Docker.**

## Overview

This project implements an autonomous AI coding agent developed for the Multi-Agent Systems course.

The agent receives a programming instruction in natural language, explores the provided workspace, generates the required implementation, executes automated tests, analyzes potential failures, and attempts to repair its code.

The entire workflow is designed to operate without manual human modification of the generated code.

The target task is to implement a YOLOv8 object detection function that processes an image and returns structured detection results.

## Key Features

- **Autonomous Coding:** Converts natural-language instructions into Python implementations.
- **Local LLM Inference:** Uses Ollama to run Qwen3 8B locally.
- **Agent Orchestration:** Uses LangGraph to manage planning, execution, testing, verification, and retries.
- **MCP Integration:** Provides structured tools for workspace inspection and modification.
- **Automated Testing:** Executes Pytest inside an isolated Docker container.
- **Self-Correction:** Uses test failures and diagnostic feedback to improve generated code.
- **Independent Verification:** Validates the implementation separately from the LLM.
- **File Integrity Protection:** Uses SHA-256 hashing to ensure reference tests remain unchanged.
- **Execution Isolation:** Restricts network access, filesystem permissions, and container resources.

## Technology Stack

| Technology | Role |
|---|---|
| Python 3.12 | Core development |
| Ollama | Local model serving |
| Qwen3 8B | Coding and reasoning model |
| LangGraph | Agent workflow orchestration |
| LangChain | LLM integration |
| MCP | Tool communication |
| Docker | Isolated execution environment |
| Pytest | Automated testing |
| YOLOv8 | Object detection |
| PyTorch | Deep learning framework |

## Local LLM Configuration

The coding agent uses **Qwen3 8B through Ollama**, rather than a cloud-based language model API.

Ollama exposes an OpenAI-compatible API endpoint, allowing the agent to communicate with the locally hosted model.

### GPU Offloading Experiments

Two custom Modelfiles were created to experiment with GPU layer offloading:

| Configuration | GPU layers requested | Context |
|---|---:|---:|
| `Modelfile.gpu-test` | 18 | 4096 |
| `Modelfile.gpu20` | 20 | Inherited from parent |

The second configuration is based on the first custom model and changes the GPU layer parameter.

The model is executed using a hybrid CPU/GPU configuration. Actual GPU offloading depends on available hardware memory and Ollama's runtime allocation.

The following command can be used to inspect the running model:

```powershell
ollama ps
```

The `PROCESSOR` column reports the CPU/GPU allocation.

### Ollama Model Configuration

Example environment configuration:

```env
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
MODEL=qwen3:8b-gpu20
```

The actual model name must match the model available in Ollama.

## System Architecture

The agent follows a structured workflow orchestrated by LangGraph.

### Execution Pipeline

```text
Natural Language Instruction
             |
             v
        Planning Node
             |
             v
       Execution Node
             |
             v
         MCP Tools
             |
             v
      Code Generation
             |
             v
       Docker Testing
             |
             v
   Independent Verification
             |
       +-----+-----+
       |           |
     Failed      Passed
       |           |
       v           v
    Repair       Finalize
       |
       +----> Retry
```

### Main Components

| Component | Responsibility |
|---|---|
| `graph.py` | Defines the LangGraph workflow |
| `llm.py` | Configures the local LLM connection |
| `mcp_server.py` | Provides MCP server functionality |
| `tools.py` | Implements workspace interaction tools |
| `verify.py` | Performs independent verification |
| `sandbox.py` | Manages isolated Docker execution |
| `workspace.py` | Prepares the workspace and tracks test integrity |
| `coding_agent.py` | Contains the coding-agent implementation and tool-calling logic |

## MCP Tools

The agent uses tools to interact with its workspace.

| Tool | Description |
|---|---|
| `list_files` | Lists files and directories |
| `read_file` | Reads source files |
| `write_file` | Creates or modifies implementation files |
| `run_tests` | Executes automated tests |
| `grep` | Searches source code |
| `write_todos` | Creates and tracks implementation tasks |

The project includes file-access restrictions to prevent the agent from modifying protected test files.

## Docker Sandbox

Generated code is executed inside a dedicated Docker container.

The sandbox is configured with the following restrictions:

| Setting | Configuration |
|---|---|
| Network | Disabled |
| Memory limit | 3 GB |
| CPU limit | 4 cores |
| Process limit | 256 |
| User | Non-root |
| Root filesystem | Read-only |
| Workspace mount | Read-only |
| Temporary storage | 256 MB |
| Execution timeout | 300 seconds |

The Docker image uses Python 3.12, CPU-only PyTorch, Ultralytics YOLO, OpenCV, and Pytest.

These restrictions help isolate generated code from the host environment.

## Target Programming Task

The agent is instructed to create a file named `detect.py` containing:

```python
def detect(image_path):
    ...
```

The function must use YOLOv8 and return a list of dictionaries.

Each detection must contain:

| Field | Type | Description |
|---|---|---|
| `label` | String | Detected object class |
| `confidence` | Float | Detection confidence between 0 and 1 |
| `box` | List | Bounding box coordinates `[x1, y1, x2, y2]` in pixels |

The implementation uses the provided `yolov8n.pt` model weights and processes the supplied sample image.

## Independent Verification

The verification system checks the implementation independently of the LLM.

It validates the following requirements:

1. `detect.py` exists and defines the required `detect` function.
2. YOLO is imported and used.
3. Hardcoded detection labels are rejected.
4. The original reference test file remains unchanged.
5. The implementation passes the reference tests in a fresh Docker container.
6. Additional output-schema checks validate detection results on the sample image.
7. The final report includes the implementation and test status.

The original test file is protected using SHA-256 hashing.

## Test Results

The saved execution trace contains the following successful test run:

```text
......                                                                   [100%]
6 passed in 4.91s
```

The reference tests cover:

- Non-empty detection results.
- Correct dictionary structure.
- Required output keys.
- Valid label types.
- Confidence values between 0 and 1.
- Valid bounding box coordinates.
- Detection of at least one person.

The execution trace also records successful independent verification.

## Project Structure

```text
Project/
│
├── agent/
│   ├── __init__.py
│   ├── graph.py
│   ├── llm.py
│   ├── mcp_server.py
│   ├── tools.py
│   ├── verify.py
│   ├── sandbox.py
│   └── workspace.py
│
├── docker/
│   └── Dockerfile
│
├── fixtures/
│   └── yolo-task/
│       ├── images/
│       │   └── street.jpg
│       ├── test_detect.py
│       └── yolov8n.pt
│
├── evals/
│   └── results/
│       ├── last_detect.py
│       └── last_trace.txt
│
├── workspace/
│
├── Modelfile.gpu-test
├── Modelfile.gpu20
├── requirements.txt
├── run.py
├── smoke_check.py
├── smoke_tools.py
└── smoke_verify.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
cd Project
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Install Ollama and make sure it is running.

Download Qwen3 8B:

```powershell
ollama pull qwen3:8b
```

Create the custom GPU configurations:

```powershell
ollama create qwen3:8b-gpu18 -f Modelfile.gpu-test
ollama create qwen3:8b-gpu20 -f Modelfile.gpu20
```

Verify the available models:

```powershell
ollama list
```

### 5. Configure Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=ollama
OPENAI_BASE_URL=http://localhost:11434/v1
MODEL=qwen3:8b-gpu20
```

**Important:** Never commit your actual `.env` file or API credentials to GitHub.

### 6. Build the Docker Image

```powershell
docker build -t yolo-sandbox -f docker/Dockerfile .
```

### 7. Run the Coding Agent

```powershell
python run.py
```

The agent automatically prepares a clean workspace and starts the coding workflow.

## Running Smoke Tests

The repository includes additional scripts for checking individual components.

```powershell
python smoke_check.py
python smoke_tools.py
python smoke_verify.py
```

These scripts help validate the sandbox, workspace tools, and independent verification logic.

## Security Considerations

The project implements several safeguards:

- Restricted workspace access.
- Protection against test-file modification.
- SHA-256 integrity checking.
- Isolated Docker execution.
- Disabled container networking.
- Read-only workspace mounting.
- Resource and execution-time limits.
- Independent validation of generated code.

## Future Improvements

Potential extensions include:

- Supporting multiple programming tasks.
- Benchmarking different local LLMs.
- Comparing GPU offloading configurations.
- Measuring coding accuracy and execution time.
- Improving error diagnosis and self-correction.
- Supporting more sophisticated multi-agent workflows.

## Author

Developed as an academic project for the **Multi-Agent Systems (AI Agent)** course.

**Project:** Autonomous Coding Agent  
**Core Model:** Qwen3 8B  
**Inference Engine:** Ollama  
**Workflow Framework:** LangGraph

---

*This project demonstrates how local language models, agent orchestration, tool integration, containerized execution, and independent verification can be combined to build an autonomous software engineering agent.*