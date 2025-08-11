# 🏗️ Infrastructure Simulator

High-fidelity edge-cloud infrastructure simulation environment for multi-agent orchestration evaluation.

## 🎯 Overview

The infrastructure simulator provides a realistic testing environment that simulates:
- **Edge-Fog-Cloud** distributed infrastructure tiers
- **Resource management** (CPU, memory, storage, energy)
- **Service deployment** and lifecycle operations
- **Metrics collection** and performance monitoring
- **Scenario-based** evaluation and testing

## 📁 Directory Structure

```
infrastructure_simulator/
├── simulator.py              # Main simulator engine (1,864 lines)
├── scenario.py               # Scenario loading and management (193 lines)
├── events.py                 # Event system and logging (205 lines)
├── metrics_collector.py      # Performance metrics collection (594 lines)
├── inject_scenario.py        # Scenario injection utilities (61 lines)
├── scenarios/                # Scenario definition files
├── data_runs/                # Simulation run data storage
└── __init__.py               # Package initialization
```

---

## 🚀 Running the Simulator

### Basic Usage

```bash
# Start simulator with default settings
python -m infrastructure_simulator.simulator

# Start on specific port
python -m infrastructure_simulator.simulator --port=8004

# Start with specific scenario
python -m infrastructure_simulator.simulator --scenario=constrained_deployment
```

### Advanced Options

```bash
# Enable verbose logging
python -m infrastructure_simulator.simulator --verbose

# Custom data directory
python -m infrastructure_simulator.simulator --data-dir=custom_runs/

# Background mode
python -m infrastructure_simulator.simulator --port=8004 &
```

---

## 🏗️ Core Components

### Main Simulator (`simulator.py`)
**Central simulation engine** managing infrastructure state and operations.

**Key Features**:
- Multi-tier infrastructure simulation (edge/fog/cloud)
- Resource allocation and constraint enforcement
- Service lifecycle management (deploy, scale, migrate, terminate)
- Real-time state tracking and updates
- RESTful API endpoints for agent interaction

**API Endpoints**:
```
GET  /health           # Health check
GET  /state            # Current system state
POST /initialize       # Initialize with scenario
POST /deploy           # Deploy service
POST /migrate          # Migrate service
POST /scale            # Scale service resources
POST /terminate        # Terminate service
```

### Scenario System (`scenario.py`)
**Scenario loading and configuration management**.

**Key Features**:
- YAML-based scenario definitions
- Initial state configuration
- Resource constraints and limits
- Expected end states for evaluation

**Usage**:
```python
from infrastructure_simulator.scenario import load_scenario
scenario = load_scenario("constrained_deployment")
```

### Event System (`events.py`)
**Event logging and state change tracking**.

**Key Features**:
- Operation event logging
- State transition tracking
- Audit trail for debugging
- Performance event collection

### Metrics Collection (`metrics_collector.py`)
**Comprehensive performance and resource metrics**.

**Key Features**:
- Real-time resource utilization tracking
- Service performance metrics
- Energy consumption monitoring
- Historical data collection and export

---

## 📋 Scenario System

### Scenario Structure

Scenarios are defined in YAML files located in `scenarios/`:

```yaml
name: "Constrained Deployment"
description: "Deploy service with resource constraints"

initial_state:
  node_counts:
    edge: 2
    fog: 1
    cloud: 1
  
  nodes:
    - id: "edge-0"
      tier: "edge"
      resources:
        cpu: 4.0
        memory: 8.0
        storage: 5.12

  services:
    - id: "WebApp"
      type: "web"
      placement:
        tier: "edge"
        node_id: "edge-0"
      resources:
        cpu: 1.6
        memory: 0.128
        storage: 0.256

possible_end_states:
  - id: "successful_deployment"
    description: "Service deployed successfully"
    conditions:
      - service_deployed: "service-4"
      - target_node: "edge-0"
```

### Available Scenarios

```
scenarios/
├── p1p2p3_constrained_deployment.yaml
├── p1p2p3_low_power_mode_and_scaling.yaml
├── p1p2p3_low_power_mode_and_scaling_deadlock.yaml
└── [additional scenario files]
```

### Loading Scenarios

```bash
# Inject scenario into running simulator
python inject_scenario.py --scenario=constrained_deployment --port=8004

# Start simulator with pre-loaded scenario
python -m infrastructure_simulator.simulator --scenario=constrained_deployment
```

---

## 🔧 API Integration

### State Management

```python
import requests

# Get current state
response = requests.get("http://localhost:8004/state")
state = response.json()

# Initialize with custom state
init_data = {
    "edge": {"nodes": [...]},
    "services": [...]
}
requests.post("http://localhost:8004/initialize", json=init_data)
```

### Service Operations

```python
# Deploy service
deploy_config = {
    "service_config": {
        "name": "test-service",
        "type": "web",
        "resources": {"cpu": 1.0, "memory": 0.128, "storage": 0.256}
    },
    "placement": {"tier": "edge", "node_id": "edge-0"}
}
requests.post("http://localhost:8004/deploy", json=deploy_config)

# Migrate service
migrate_config = {
    "service_id": "service-123",
    "target_node_id": "edge-1"
}
requests.post("http://localhost:8004/migrate", json=migrate_config)
```

---

## 📊 Data Collection

### Metrics Storage

Simulation data is automatically saved to `data_runs/`:

```
data_runs/
├── run_20241201_143022/        # Timestamped run directory
│   ├── system_metrics.json     # System-wide metrics
│   ├── node_metrics.json       # Per-node resource metrics
│   ├── service_metrics.json    # Service performance metrics
│   └── events.log              # Operation event log
```

### Metrics Access

```python
# Access metrics collector
from infrastructure_simulator.metrics_collector import MetricsCollector

collector = MetricsCollector()
system_metrics = collector.get_system_metrics()
node_metrics = collector.get_node_metrics("edge-0")
```

---

## 🛠️ Configuration

### Resource Limits

Default resource configurations per tier:

| Tier  | CPU Cores | Memory (GB) | Storage (GB) | Energy (Watts) |
|-------|-----------|-------------|--------------|----------------|
| Edge  | 4.0       | 8.0         | 5.12         | 10-35          |
| Fog   | 16.0      | 32.0        | 256.0        | 40-120         |
| Cloud | 64.0      | 256.0       | 2048.0       | 180-450        |

### Energy Models

Each node tier includes realistic energy consumption:
- **Idle power**: Base power consumption
- **Max power**: Peak power under full load
- **Dynamic scaling**: Power scales with resource utilization

---

## 🔍 Health Monitoring

### Health Check

```bash
# Check simulator health
curl http://localhost:8004/health

# Expected response
{"status": "healthy", "uptime": 123.45, "active_services": 3}
```

### Debugging

```bash
# Check simulator logs
tail -f logs/simulator.log

# Monitor resource usage
curl http://localhost:8004/state | jq '.edge.nodes'
```
