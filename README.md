![image](https://github.com/user-attachments/assets/7f3bde9b-0ab4-4266-a76c-f2bcf4a5ae76)


**🏆 Multi-Agent Orchestration Framework for Edge-Cloud Environments**

> **Breakthrough Results**: 107% improvement in success rates (96.7% vs 46.7%) and 64% improvement in alignment scores (0.854 vs 0.519) compared to ReAct baseline.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![AgentX Competition](https://img.shields.io/badge/AgentX-Competition-green.svg)](https://agent-x.ai/)

---

> **Note:** Each major component (Agents, Simulator, LLM Providers, Evaluation, Testing) has its own detailed README. For advanced usage, configuration, and troubleshooting, see the referenced README in each section below.

---

## 🎯 What is MANTRA?

MANTRA is the **first hierarchical graph-of-graphs multi-agent architecture** specifically designed for edge-cloud orchestration. Unlike monolithic orchestrators that fail with complex constraints, MANTRA decomposes orchestration into specialized agents that collaborate through our novel **ActSimCrit paradigm**.

### 🚀 Key Innovations

- **🧠 ActSimCrit Paradigm**: Extends ReAct with simulation-based validation and critic-driven refinement
- **📊 Hierarchical Graph Architecture**: Each agent operates as a modular DAG microservice
- **🔒 Formal Verification**: Graph-based workflow constraints ensure type-safe collaboration

---

## 📊 Performance Results

| Metric | MANTRA | ReAct Baseline | Improvement |
|--------|---------|----------------|-------------|
| **Success Rate** | **96.7%** | 46.7% | **+107%** |
| **Alignment Score** | **0.854** | 0.519 | **+64%** |
| **Actual Execution Time** | **1.55s** | 27.98s | **+98.4%** |

### 🎯 Scenario Performance
- **Resource Optimization**: 100% success (vs 50% baseline)
- **Energy Efficiency**: 90% success (vs 40% baseline)  
- **Deadlock Detection**: 100% success (vs 0% baseline)

---

## 🏗️ Architecture Overview

See [`agents/README_agents.md`](agents/README_agents.md) for a full breakdown of agent roles, communication flow, and extension guidelines.

```
┌─────────────────────────────────────────────────────────────┐
│                    MANTRA Orchestrator                      │
├─────────────┬─────────────┬─────────────┬─────────────────┤
│ Intent      │ Observability│ Planning    │ Infrastructure  │
│ Agent       │ Agent        │ Agent       │ Action Agent    │
│             │              │ (ActSimCrit)│                 │
└─────────────┴─────────────┴─────────────┴─────────────────┘
      │              │              │              │
      ▼              ▼              ▼              ▼
Natural Language  System State   Strategic      Real-time
Understanding     Analysis       Planning       Execution
```

### 🔄 ActSimCrit Workflow
```
Analyze → Select Action → Set Parameters → Simulate → Critic → Execute
    ↑                                                      ↓
    └──────────── Iterative Refinement ──────────────────┘
```

---

## ⚡ Quick Start

**🚨 Prerequisite: You must use Python 3.13 or newer!**  
*Only Python 3.13+ contains the essential support for agentic frameworks required by this project. Older versions will not work properly.*

- Check your version:
  ```bash
  python3 --version
  ```
- If you do not see Python 3.13 or newer, please [download and install Python 3.13](https://www.python.org/downloads/) before proceeding.

### 1. Installation & Run demo (< 5 minutes)

**Get the code (choose ONE of the following):**

1. **If you received a ZIP file (mantra-orchestration.zip):**
   ```bash
   unzip mantra-orchestration.zip
   cd mantra-orchestration
   ```

2. **Or, clone the repository:**
   ```bash
   git clone https://github.com/nbycomp/inno-agentic-orchestration
   cd mantra-code-base
   ```

2. **(Recommended) Create and activate a virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up your environment variables:**
   - **Only `GROQ_API_KEY` is required to run the system out of the box.**
   - Create a free Groq account and generate your API key at: [https://console.groq.com/keys](https://console.groq.com/keys)
   ```bash
   cp .env.example .env
   # Now edit .env and fill in your GROQ_API_KEY
   # (e.g. nano .env or use your favorite editor)
   ```
   *(Optionally, you can also export the key directly:)*
   ```bash
   export GROQ_API_KEY="your_groq_key"
   ```
   > **Note:** Other keys in `.env.example` are optional and only needed for advanced use (Fireworks, Cerebras, Langfuse, etc.).

5. **Run the MAESTRO system demo:**
   ```bash
   ./run_demo.sh
   ```

6. **Open the MAESTRO interface:**
   - The script will print a link like: [http://localhost:7860](http://localhost:7860)
   - Open this link in your browser to access the MAESTRO UI.

7. **Using the MAESTRO UI:**
   1. In the web interface, **select a scenario** in the scenario loader (top section).
   2. **Refresh the page** to see the changes.
   3. **Run an example** from below the chatbox to start the orchestration.
   4. When the example is done, **refresh the page again** to see the results.
      - *(Use the refresh button frequently; the UI is not real-time and requires manual refresh to update.)*

> **Tip:**
> You can observe what the individual agents are doing by opening the `logs` folder in your IDE or coding environment and clicking on any of the log files (e.g., `intent.log`, `observability.log`, `planning.log`, `infra_action.log`, `simulator.log`, or `demo_ui.log`). This is helpful for debugging or understanding agent behavior.

> **Important:**
> Don't rely too much on the UI—it is a basic interface and may not always reflect the real-time or complete state of the system. The log files are more indicative and provide a more accurate and detailed view of what is actually happening in the system.

> **Note:**
> - `.env.example` is a template. Copy it to `.env` and fill in your API keys for Groq, Fireworks, Cerebras, or OpenAI as needed.
> - This is required for LLM access. See `.env.example` for all supported providers and variable names.
> - The MAESTRO interface will be available at the localhost link shown in your terminal after running the script.
> - You must select a scenario, refresh, and use the refresh button after running examples to see updates.

---

## 🧪 Evaluation Suite (Benchmarking & Testing)

For comprehensive benchmarking, model selection, and baseline comparison, see [`evaluation/README_eval.md`](evaluation/README_eval.md) for full instructions and advanced options.

**Quick Start:**

```bash
# (Optional) Clean up any old simulator processes
pkill -f "simulator" || true

# Phase 1: Model Selection (quick debug run)
python evaluation/measurements/p1_model_selection.py --debug

# Phase 2: Baseline Comparison (quick test)
python evaluation/measurements/p2_baseline_react.py --scenarios constrained_deployment --iterations 5
```

- Results are saved in `evaluation/_data/`.
- For more options, troubleshooting, and scenario/model lists, see the evaluation README.

#### 🧪 Test Suite
- For verifying agent and system correctness:
  - See [`tests/README_tests.md`](tests/README_tests.md) for all test commands, agent-specific tests, and scenario descriptions.
  - The test suite covers:
    - **Intent Agent**: Natural language understanding and requirement extraction
    - **Observability Agent**: System monitoring and health analysis
    - **Planning Agent**: Strategic planning and optimization (ActSimCrit)
    - **Infrastructure Action Agent**: Direct infrastructure operations
    - **Baseline ReAct Agent**: Single-agent baseline for comparison
    - **API Provider Tests**: Groq, Cerebras, and provider comparison
  - Example usage (from the main folder):
    ```bash
    # Run all tests
    python -m pytest tests/ -v
    python -m unittest tests.test_intent_agent -v
    python -m unittest tests.test_observability_agent -v
    python -m unittest tests.test_planning_agent -v
    python -m unittest tests.test_infra_action_agent -v
    ```
    - *Note: The `tests` directory should contain an `__init__.py` file for the unittest commands above to work.*
  - Scenario descriptions and expected outcomes are detailed in [`tests/README_tests.md`](tests/README_tests.md).

---

## 🔧 Core Components

### 🎭 Specialized Agents
- **Intent Agent**: Transforms natural language → structured goals (97% accuracy)
- **Observability Agent**: Real-time constraint monitoring + health analysis
- **Planning Agent**: ActSimCrit reasoning with simulation validation  
- **Infrastructure Action Agent**: Atomic operations with error recovery

> For full agent architecture, extension, and communication flow, see [`agents/README_agents.md`](agents/README_agents.md).

### 🏗️ Infrastructure Simulator
- **Multi-tier Architecture**: Edge → Fog → Cloud simulation
- **Resource Management**: CPU, memory, storage, energy constraints
- **Scenario System**: YAML-based reproducible test environments
- **Metrics Collection**: Real-time performance and utilization tracking

> For scenario setup, API endpoints, and advanced usage, see [`infrastructure_simulator/README_sim.md`](infrastructure_simulator/README_sim.md).

### 🔗 LLM Providers
- **Groq**: Ultra-fast inference (selected for performance)
- **Cerebras**: Advanced reasoning capabilities
- **Fireworks**: Flexible deployment options
- **Unified Interface**: Consistent API across providers

> For provider selection, environment variables, and integration patterns, see [`llm_api_providers/README_LLM_api.md`](llm_api_providers/README_LLM_api.md).

---

## 📈 Research Contributions

### 1. **ActSimCrit Paradigm**
First orchestration-specific extension of ReAct that eliminates trial-and-error execution:
- **Decomposed Action Selection**: Separates action choice from parameterization
- **Simulation Validation**: Constraint checking without environment modification
- **Critic Evaluation**: Three-way decisions (accept/reject/modify) vs binary outcomes

### 2. **PARES Framework** 
Formal framework for agent characterization:
```
Agent(t) = S(E(R(A(P(et, st-1)))))
```
Where: Perceive → Act → Reason → Evaluate → Sustain

### 3. **Hierarchical Graph Architecture**
- **Graph-of-Graphs**: MANTRA = (Gorchestrator, {Gagenti}⁴ᵢ₌₁)
- **Constrained Workflows**: DAG enforcement prevents unauthorized transitions
- **Formal Verification**: Mathematical verification of orchestration paths

---

## 🎯 Use Cases

### Cloud Infrastructure Management
```python
# Auto-scaling with resource optimization
result = mantra.orchestrate("Scale web tier to handle 2x traffic while minimizing costs")
```

### Edge Computing Deployment  
```python
# Constrained edge deployment
result = mantra.orchestrate("Deploy ML inference service on edge nodes with <100ms latency")
```

### Hybrid Multi-Cloud Operations
```python
# Cross-cloud migration with compliance
result = mantra.orchestrate("Migrate sensitive workloads to EU regions for GDPR compliance")
```

---

## 🏆 Competition Highlights

### **AgentX Research Track Submission**
- **Novel Architecture**: First hierarchical multi-agent edge-cloud orchestrator
- **Breakthrough Performance**: 96.7% success rate, 64% improvement over baselines
- **Practical Impact**: Real-world microservice orchestration with formal guarantees
- **Reproducible Science**: Complete evaluation framework with 120+ test scenarios

### **Technical Innovations**
- ✅ **ActSimCrit**: Simulation-based planning eliminates costly trial-and-error
- ✅ **Dynamic Schemas**: Context-specific validation prevents LLM hallucinations  
- ✅ **Graph Constraints**: Formal workflow verification with DAG enforcement
- ✅ **PARES Framework**: Scientific foundation for agent identification

### **Evaluation Rigor**
- 🔬 **4-Phase Study**: Model selection → Architecture comparison → Ablation → Performance
- 🎯 **Continuous Metrics**: State-space alignment scoring vs binary success/failure
- 📊 **Statistical Significance**: 30 runs per configuration, 120 total experiments
- 🏗️ **Realistic Environment**: Custom edge-fog-cloud simulator with production constraints

---

## 📄 Citation

```bibtex
@article{mantra2025,
  title={MANTRA: Multi-Agent Network for Task Resolution and Adaptation},
  author={Berend J.D. Gort, Godfrey M. Kibalya & Angelos Antonopoulos},
  journal={AgentX Competition Research Track},
  year={2025}
}
```

---

## 📞 Contact

**Team**: Berend J.D. Gort, Godfrey M. Kibalya & Angelos Antonopoulos
**Primary Contact Email**: berend.gort@nearbycomputing.com
**Competition**: AgentX Research Track 2025

---

<div align="center">

**🏆 Built for the AgentX Competition | 🤖 Advancing Multi-Agent Orchestration**

</div>

---

## 📁 Project Structure

```
mantra-orchestration/
├── agents/                    # 🤖 Specialized agent implementations
│   ├── intent_agent/         #   Natural language understanding
│   ├── observability_agent/  #   System monitoring & analysis
│   ├── planning_agent/       #   ActSimCrit strategic planning
│   └── infra_action_agent/   #   Infrastructure operations
├── infrastructure_simulator/  # 🏗️ Edge-cloud simulation environment
├── llm_api_providers/        # 🔗 Unified LLM provider interface
├── evaluation/               # 📊 Comprehensive evaluation suite
├── tests/                    # 🧪 Test cases and scenarios
└── _plotting/                # 📈 Results visualization
```

---
# inno-agent-nbi-nby
