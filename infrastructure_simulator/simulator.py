"""
Enhanced Infrastructure Simulator with REST API and Scenario Support

This module provides a simulated edge-fog-cloud infrastructure for testing MAESTRO,
exposing its functionality through a REST API.
"""

import logging
import random
import threading
import time
import json
import os
import uuid
import copy
import sys
import argparse
from typing import Dict, Any, List, Optional
from flask import Flask, request, jsonify
import functools
import requests
from datetime import datetime

from infrastructure_simulator.scenario import Scenario, load_scenario, list_scenarios
from infrastructure_simulator.events import InfrastructureEvent
from infrastructure_simulator.metrics_collector import MetricsCollector, APILatencyMiddleware

# Import API call tracking
from infrastructure_simulator.api_call_tracker import get_tracker, APICallRecord

# Import log clearing utility
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agents.agent_utils import clear_agent_logs, setup_agent_seed

# Clear existing logs for the simulator before setting up new logging
clear_agent_logs("simulator")

# Get absolute path to logs directory (from project root)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
logs_dir = os.path.join(project_root, "logs")
os.makedirs(logs_dir, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(logs_dir, "simulator.log"))
    ]
)
logger = logging.getLogger("MAESTRO.InfrastructureSimulator")

# Create global app and simulator variables
app = Flask(__name__)
metrics_collector = MetricsCollector()
middleware = APILatencyMiddleware(app, metrics_collector)

def log_api_request(f):
    """Decorator to log API requests and responses with tracking integration"""
    @functools.wraps(f)
    def decorated(*args, **kwargs):
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        logger.info(f"API REQUEST [{request_id}] - {request.method} {request.path} - Headers: {dict(request.headers)}")
        
        # Log request body for POST/PUT requests
        if request.method in ['POST', 'PUT'] and request.is_json:
            logger.info(f"API REQUEST [{request_id}] - Body: {json.dumps(request.json)}")
        
        # Extract agent type from headers or use 'unknown'
        agent_type = request.headers.get('X-Agent-Type', 'unknown')
        
        try:
            result = f(*args, **kwargs)
            end_time = time.time()
            duration = end_time - start_time
            
            # Get status code from response tuple or default to 200
            status_code = 200
            response_data = None
            if isinstance(result, tuple) and len(result) > 1:
                status_code = result[1]
                if isinstance(result[0], dict):
                    response_data = result[0]
            elif hasattr(result, 'json'):
                response_data = result.json if callable(result.json) else result.json
            
            # Track the API call
            tracker = get_tracker()
            tracker.track_call(
                method=request.method,
                url=request.url,
                agent_type=agent_type,
                request_data=request.json if request.is_json else None,
                response=None,  # We'll manually set response data
                start_time=start_time,
                end_time=end_time
            )
            
            # Update the last call with response data
            if tracker.calls:
                tracker.calls[-1].response_data = response_data
                tracker.calls[-1].status_code = status_code
                tracker.calls[-1].success = 200 <= status_code < 300
            
            # Log basic response info
            logger.info(f"API RESPONSE [{request_id}] - {request.method} {request.path} - Status: {status_code} - Duration: {duration:.4f}s")
            
            return result
            
        except Exception as e:
            end_time = time.time()
            duration = end_time - start_time
            
            # Track the failed API call
            tracker = get_tracker()
            tracker.track_call(
                method=request.method,
                url=request.url,
                agent_type=agent_type,
                request_data=request.json if request.is_json else None,
                error=e,
                start_time=start_time,
                end_time=end_time
            )
            
            logger.error(f"API ERROR [{request_id}] - {request.method} {request.path} - Error: {str(e)} - Duration: {duration:.4f}s")
            
            raise e
    
    return decorated

class InfrastructureTimingModel:
    """
    Models realistic timing for infrastructure operations based on actual deployment scenarios.
    Modified to return timing information without actually sleeping.
    """
    
    @staticmethod
    def calculate_deployment_time(service_type: str, tier: str, resources: Dict[str, Any]) -> float:
        """
        Calculate realistic deployment time based on service type, tier, and resources.
        
        Args:
            service_type: Type of service being deployed
            tier: Infrastructure tier (edge/fog/cloud)
            resources: Resource requirements
            
        Returns:
            Deployment time in seconds (for tracking, not actual delay)
        """
        # Base deployment times by service type (in seconds)
        base_times = {
            "web": 15.0,         # Web services: 15-45 seconds
            "api": 12.0,         # API services: 12-35 seconds
            "database": 45.0,    # Databases: 45-120 seconds (startup time)
            "mysql": 60.0,       # MySQL: 60-150 seconds
            "postgresql": 55.0,  # PostgreSQL: 55-140 seconds
            "mongodb": 40.0,     # MongoDB: 40-100 seconds
            "redis": 8.0,        # Redis: 8-25 seconds (fast in-memory)
            "memcached": 6.0,    # Memcached: 6-20 seconds
            "analytics": 30.0,   # Analytics: 30-90 seconds
            "streaming": 25.0,   # Streaming: 25-70 seconds
            "unknown": 20.0      # Default: 20-60 seconds
        }
        
        # Tier multipliers (edge is faster due to simpler setup, cloud is slower due to provisioning)
        tier_multipliers = {
            "edge": 0.7,    # Edge: 30% faster (simpler, pre-configured)
            "fog": 1.0,     # Fog: baseline
            "cloud": 1.4    # Cloud: 40% slower (complex provisioning, network setup)
        }
        
        # Extract actual numeric values from resource structure
        cores_raw = resources.get("cores", 0.5)
        if isinstance(cores_raw, dict):
            cores_value = cores_raw.get("cores", 0.5)
        else:
            cores_value = cores_raw
            
        memory_raw = resources.get("memory", 0.128)
        if isinstance(memory_raw, dict):
            memory_value = memory_raw.get("gb", 0.128)
        else:
            memory_value = memory_raw
        
        # Resource complexity factors
        cores_factor = 1.0 + (cores_value - 0.5) * 0.3  # +30% for each additional core
        memory_factor = 1.0 + (memory_value - 0.128) * 0.2  # +20% for each GB
        
        # Calculate base time
        base_time = base_times.get(service_type, base_times["unknown"])
        tier_multiplier = tier_multipliers.get(tier, 1.0)
        
        # Apply factors
        total_time = base_time * tier_multiplier * cores_factor * memory_factor
        
        # Add random variation (±25%)
        variation = random.uniform(0.75, 1.25)
        
        return total_time * variation
    
    @staticmethod
    def calculate_migration_time(service_type: str, source_tier: str, target_tier: str, resources: Dict[str, Any]) -> float:
        """
        Calculate realistic migration time based on service characteristics and tiers.
        
        Args:
            service_type: Type of service being migrated
            source_tier: Source infrastructure tier
            target_tier: Target infrastructure tier
            resources: Service resources
            
        Returns:
            Migration time in seconds (for tracking, not actual delay)
        """
        # Base migration times by service type
        base_times = {
            "web": 8.0,          # Stateless web services: fast migration
            "api": 10.0,         # API services: moderate migration
            "database": 120.0,   # Databases: slow (data transfer)
            "mysql": 180.0,      # MySQL: very slow (ACID compliance)
            "postgresql": 160.0, # PostgreSQL: slow (data consistency)
            "mongodb": 100.0,    # MongoDB: moderate (document-based)
            "redis": 25.0,       # Redis: moderate (in-memory dump/restore)
            "memcached": 5.0,    # Memcached: very fast (cache rebuild)
            "analytics": 60.0,   # Analytics: slow (state transfer)
            "streaming": 30.0,   # Streaming: moderate (buffer transfer)
            "unknown": 45.0      # Default migration time
        }
        
        # Cross-tier migration multipliers (network latency + complexity)
        tier_distances = {
            ("edge", "edge"): 1.0,      # Same tier: minimal overhead
            ("fog", "fog"): 1.0,
            ("cloud", "cloud"): 1.0,
            ("edge", "fog"): 1.5,       # Edge to fog: moderate network
            ("fog", "edge"): 1.3,       # Fog to edge: slightly less data
            ("edge", "cloud"): 2.2,     # Edge to cloud: high latency
            ("cloud", "edge"): 2.0,     # Cloud to edge: bandwidth limited
            ("fog", "cloud"): 1.8,      # Fog to cloud: good connection
            ("cloud", "fog"): 1.6       # Cloud to fog: good bandwidth
        }
        
        # Extract actual numeric values from nested resource structure
        storage_raw = resources.get("storage", 0.5)
        if isinstance(storage_raw, dict):
            storage_gb = storage_raw.get("gb", 0.5)
        else:
            storage_gb = storage_raw
            
        memory_raw = resources.get("memory", 0.128)
        if isinstance(memory_raw, dict):
            memory_gb = memory_raw.get("gb", 0.128)
        else:
            memory_gb = memory_raw
        
        # Data size factor based on storage requirements
        data_factor = 1.0 + (storage_gb * 0.1)  # +10% per GB of storage
        
        # Memory state factor
        memory_factor = 1.0 + (memory_gb * 0.05)  # +5% per GB of memory state
        
        base_time = base_times.get(service_type, base_times["unknown"])
        distance_multiplier = tier_distances.get((source_tier, target_tier), 2.0)
        
        total_time = base_time * distance_multiplier * data_factor * memory_factor
        
        # Add random variation (±20%)
        variation = random.uniform(0.8, 1.2)
        
        return total_time * variation
    
    @staticmethod
    def calculate_scaling_time(service_type: str, scale_direction: str, resource_change: Dict[str, Any]) -> float:
        """
        Calculate realistic scaling time based on service type and scaling direction.
        
        Args:
            service_type: Type of service being scaled
            scale_direction: "up" or "down"
            resource_change: Changes in resources
            
        Returns:
            Scaling time in seconds (for tracking, not actual delay)
        """
        # Base scaling times by service type
        base_times = {
            "web": 5.0,          # Web services: fast scaling
            "api": 6.0,          # API services: fast scaling
            "database": 30.0,    # Databases: slow (connection management)
            "mysql": 45.0,       # MySQL: very slow (buffer pool adjustment)
            "postgresql": 40.0,  # PostgreSQL: slow (memory allocation)
            "mongodb": 25.0,     # MongoDB: moderate (shard rebalancing)
            "redis": 15.0,       # Redis: moderate (memory reallocation)
            "memcached": 8.0,    # Memcached: fast (simple restart)
            "analytics": 20.0,   # Analytics: moderate (worker adjustment)
            "streaming": 12.0,   # Streaming: moderate (buffer adjustment)
            "unknown": 15.0      # Default scaling time
        }
        
        # Scaling direction multipliers
        direction_multipliers = {
            "up": 1.2,    # Scaling up: 20% slower (resource allocation)
            "down": 0.8   # Scaling down: 20% faster (resource release)
        }
        
        # Extract actual numeric values from resource structure
        cores_raw = resource_change.get("cores", 0) 
        if isinstance(cores_raw, dict):
            cores_change = abs(cores_raw.get("cores", 0))
        else:
            cores_change = abs(cores_raw)
            
        memory_raw = resource_change.get("memory", 0)
        if isinstance(memory_raw, dict):
            memory_change = abs(memory_raw.get("gb", 0))
        else:
            memory_change = abs(memory_raw)
        
        # Resource change magnitude factor
        change_factor = 1.0 + (cores_change * 0.2) + (memory_change * 0.15)
        
        base_time = base_times.get(service_type, base_times["unknown"])
        direction_multiplier = direction_multipliers.get(scale_direction, 1.0)
        
        total_time = base_time * direction_multiplier * change_factor
        
        # Add random variation (±15%)
        variation = random.uniform(0.85, 1.15)
        
        return total_time * variation
    
    @staticmethod
    def calculate_node_status_change_time(tier: str, status_change: str) -> float:
        """
        Calculate realistic time for node status changes.
        
        Args:
            tier: Infrastructure tier
            status_change: "online_to_low_power" or "low_power_to_online"
            
        Returns:
            Status change time in seconds (for tracking, not actual delay)
        """
        # Base times by tier and operation
        base_times = {
            "edge": {
                "online_to_low_power": 3.0,      # Edge: fast suspend
                "low_power_to_online": 8.0       # Edge: fast wake
            },
            "fog": {
                "online_to_low_power": 8.0,      # Fog: moderate suspend
                "low_power_to_online": 20.0      # Fog: moderate wake
            },
            "cloud": {
                "online_to_low_power": 15.0,     # Cloud: slow suspend (state save)
                "low_power_to_online": 45.0      # Cloud: slow wake (full boot)
            }
        }
        
        base_time = base_times.get(tier, base_times["fog"]).get(status_change, 10.0)
        
        # Add random variation (±10%)
        variation = random.uniform(0.9, 1.1)
        
        return base_time * variation
    
    @staticmethod
    def calculate_service_deletion_time(service_type: str, tier: str) -> float:
        """
        Calculate realistic service deletion time.
        
        Args:
            service_type: Type of service being deleted
            tier: Infrastructure tier
            
        Returns:
            Deletion time in seconds (for tracking, not actual delay)
        """
        # Base deletion times by service type
        base_times = {
            "web": 2.0,          # Web services: very fast
            "api": 3.0,          # API services: fast
            "database": 20.0,    # Databases: slow (graceful shutdown)
            "mysql": 30.0,       # MySQL: slow (transaction cleanup)
            "postgresql": 25.0,  # PostgreSQL: moderate (connection cleanup)
            "mongodb": 15.0,     # MongoDB: moderate
            "redis": 5.0,        # Redis: fast (memory dump optional)
            "memcached": 1.0,    # Memcached: instant
            "analytics": 10.0,   # Analytics: moderate (job cleanup)
            "streaming": 8.0,    # Streaming: moderate (buffer flush)
            "unknown": 8.0       # Default deletion time
        }
        
        # Tier multipliers (edge is faster due to simpler cleanup)
        tier_multipliers = {
            "edge": 0.8,    # Edge: 20% faster
            "fog": 1.0,     # Fog: baseline
            "cloud": 1.3    # Cloud: 30% slower (cleanup complexity)
        }
        
        base_time = base_times.get(service_type, base_times["unknown"])
        tier_multiplier = tier_multipliers.get(tier, 1.0)
        
        total_time = base_time * tier_multiplier
        
        # Add random variation (±20%)
        variation = random.uniform(0.8, 1.2)
        
        return total_time * variation

class InfrastructureSimulator:
    """
    Enhanced infrastructure simulator with scenario support for MAESTRO.
    Simulates edge-cloud infrastructure with configurable scenarios.
    """
    
    def __init__(self, update_interval: float = 5.0, scenario: Optional[Scenario] = None):
        """
        Initialize the infrastructure simulator.
        
        Args:
            update_interval: Time interval between metric updates (seconds)
            scenario: Optional scenario to configure the simulator
        """
        # Setup agent seed for consistent randomness
        setup_agent_seed("InfrastructureSimulator")
        
        self.update_interval = update_interval
        self.scenario = scenario
        
        # Initialize infrastructure model with empty structures
        self.infrastructure = {
            "edge": {"nodes": []},
            "fog": {"nodes": []},
            "cloud": {"nodes": []},
            "services": []
        }
        
        # Use the existing metrics_collector, don't create a new one
        self.metrics_collector = metrics_collector
        
        # Initialize metrics storage (for backward compatibility)
        self.metrics = self.metrics_collector.collect_metrics(self.infrastructure)
        
        # Event handling
        self.events = []
        self.current_time = 0
        
        # Start simulation thread
        self.running = True
        self.simulation_thread = threading.Thread(target=self._simulation_loop)
        self.simulation_thread.daemon = True
        
        # Tracking the metrics output file
        self.metrics_output_file = os.path.join(self.metrics_collector.metrics_dir, "metrics.json")
        logger.info(f"Metrics will be stored in: {self.metrics_output_file}")
        
        # Add a timer for periodic metrics recording
        self.metrics_interval = 5  # Record detailed metrics every 5 seconds
        self.last_metrics_time = time.time()
        
        # Add timing simulation tracking
        self.timing_records = []  # Track all simulated timing operations
        
        logger.info("Initialized Infrastructure Simulator with empty state - waiting for initialization")
    
    def _load_scenario(self, scenario: Scenario) -> None:
        """
        Load a scenario into the simulator.
        
        Args:
            scenario: The scenario to load
        """
        logger.info(f"===== Loading scenario: {scenario.name} =====")
        
        # Apply initial state from scenario
        self._apply_initial_state(scenario.initial_state)
        
        # Load events from scenario
        self.events = list(scenario.events)  # Make a copy of the events list
        
        # Sort by event time
        self.events.sort(key=lambda x: x.event_time)
        
        logger.info(f"===== Loaded {len(self.events)} events from scenario =====")
        
        # Log scenario configuration details
        if hasattr(scenario, 'initial_state') and scenario.initial_state:
            initial_state = scenario.initial_state
            logger.info("===== Scenario Initial Configuration =====")
            if 'nodes' in initial_state:
                logger.info(f"Custom nodes: {len(initial_state['nodes'])} nodes with custom configurations")
                for node in initial_state['nodes']:
                    node_id = node.get('id', 'unknown')
                    resources = node.get('resources', {})
                    logger.info(f"   └─ {node_id}: cores={resources.get('cores', 'default')}, Memory={resources.get('memory', 'default')}, Storage={resources.get('storage', 'default')}")
            else:
                logger.warning("Custom nodes: None - this will cause an error as fallback is disabled")
            if 'services' in initial_state:
                logger.info(f"Initial services: {len(initial_state['services'])} services configured")
            if 'node_status' in initial_state:
                logger.info(f"Initial node status: {initial_state['node_status']}")
        
        # Log event timeline
        if self.events:
            logger.info("===== Scenario Event Timeline =====")
            for i, event in enumerate(self.events):
                duration_info = f", duration: {event.duration}s" if event.duration else ""
                logger.info(f"Event {i+1}: {event.__class__.__name__} at {event.event_time}s{duration_info}")
    
    def _apply_initial_state(self, initial_state: Dict[str, Any]) -> None:
        """
        Apply initial state from scenario.
        
        Args:
            initial_state: Initial state configuration
        """
        logger.info("🚀 Starting scenario initial state application...")
        
        # Apply custom node configurations - REQUIRED, no fallback
        if "nodes" in initial_state:
            logger.info("🔧 Applying custom node configurations...")
            self._apply_custom_node_configs(initial_state["nodes"])
            logger.info("✅ Custom node configurations applied successfully")
        else:
            # No fallback - scenario files must define all nodes explicitly
            raise ValueError("❌ ERROR: Scenario file must define all nodes explicitly in 'nodes:' section. No node_counts fallback available.")
        
        # Apply initial services
        if "services" in initial_state:
            logger.info("🔄 Applying initial services...")
            self._add_initial_services(initial_state["services"])
            logger.info("✅ Initial services applied successfully")
        
        # Apply node status
        if "node_status" in initial_state:
            logger.info("⚡ Applying node status configurations...")
            self._apply_node_status(initial_state["node_status"])
            logger.info("✅ Node status configurations applied successfully")
        
        logger.info("🎉 Scenario initial state application completed!")
    
    def _apply_custom_node_configs(self, custom_nodes: List[Dict[str, Any]]) -> None:
        """
        Apply custom node configurations from scenario.
        
        Args:
            custom_nodes: List of custom node configurations
        """
        logger.info(f"🔧 Applying custom configurations to {len(custom_nodes)} nodes...")
        
        for node_config in custom_nodes:
            node_id = node_config.get("id")
            tier = node_config.get("tier", "edge")
            resources = node_config.get("resources", {})
            energy_config = node_config.get("energy", {})
            
            logger.info(f"🔧 Processing custom config for {node_id} (tier: {tier})")
            
            # Create new node with custom configuration
            node = {
                "id": node_id,
                "status": node_config.get("status", "online"),
                "cores": {
                    "total": float(resources.get("cores", 4.0)),
                    "used": 0.0,
                    "available": float(resources.get("cores", 4.0))
                },
                "memory": {
                    "total": float(resources.get("memory", 8.0)),
                    "used": 0.0,
                    "available": float(resources.get("memory", 8.0))
                },
                "storage": {
                    "total": float(resources.get("storage", 64.0)),
                    "used": 0.0,
                    "available": float(resources.get("storage", 64.0))
                },
                "energy": {
                    "idle_watts": float(energy_config.get("idle_watts", 25.0)),
                    "max_watts": float(energy_config.get("max_watts", 75.0)),
                    "current_watts": float(energy_config.get("current_watts", 25.0)),
                    "cumulative_kwh": 0.0  # Always initialize to 0.0 for fresh scenarios
                },
                "services": []
            }
            
            # Add to infrastructure
            if tier not in self.infrastructure:
                self.infrastructure[tier] = {"nodes": []}
            
            self.infrastructure[tier]["nodes"].append(node)
            logger.info(f"✅ Added custom node {node_id} to {tier} tier")
        
        # Log summary of created nodes
        logger.info("📊 INFRASTRUCTURE SUMMARY:")
        for tier in ["edge", "fog", "cloud"]:
            if tier in self.infrastructure:
                count = len(self.infrastructure[tier]["nodes"])
                logger.info(f"   {tier.upper()}: {count} nodes")
                for node in self.infrastructure[tier]["nodes"]:
                    logger.info(f"   {node['id']}: cores={node['cores']['total']}, Memory={node['memory']['total']}, Storage={node['storage']['total']}")
    
    def _get_default_service_resources(self, service_type: str) -> Dict[str, float]:
        """
        Get default resources for a service based on its type.
        
        Args:
            service_type: Type of service
            
        Returns:
            Dictionary with default resources (GREATLY REDUCED for edge computing)
        """
        if service_type in ["mysql", "postgresql", "mariadb", "database"]:
            return {
                "cores": 0.5,     # Reduced from 2.0
                "memory": 0.256,  # Reduced from 4.0 GB
                "storage": 1.0    # Reduced from 20.0 GB
            }
        elif service_type in ["mongodb", "cassandra"]:
            return {
                "cores": 0.5,     # Reduced from 2.0
                "memory": 0.512,  # Reduced from 6.0 GB
                "storage": 2.0    # Reduced from 25.0 GB
            }
        elif service_type in ["redis", "memcached"]:
            return {
                "cores": 0.25,    # Reduced from 1.0
                "memory": 0.128,  # Reduced from 2.0 GB
                "storage": 0.1    # Reduced from 2.0 GB
            }
        elif service_type in ["web", "api"]:
            return {
                "cores": 0.25,    # Reduced from 1.0
                "memory": 0.128,  # Reduced from 2.0 GB
                "storage": 0.5    # Reduced from 5.0 GB
            }
        else:
            # CRITICAL: Much smaller default for unknown service types
            return {
                "cores": 0.25,    # Reduced from 1.0
                "memory": 0.128,  # Reduced from 2.0 GB (this was the main problem!)
                "storage": 0.5    # Reduced from 5.0 GB
            }
    
    def _apply_node_status(self, node_status: Dict[str, str]) -> None:
        """
        Apply status to specific nodes.
        
        Args:
            node_status: Dictionary mapping node IDs to status
        """
        for node_id, status in node_status.items():
            tier, _ = node_id.split("-", 1)
            
            for node in self.infrastructure[tier]["nodes"]:
                if node["id"] == node_id:
                    old_status = node["status"]
                    
                    # Calculate realistic status change time if status is actually changing
                    if old_status != status:
                        if old_status == "online" and status == "low-power":
                            status_change = "online_to_low_power"
                        elif old_status == "low-power" and status == "online":
                            status_change = "low_power_to_online"
                        else:
                            status_change = "online_to_low_power"  # Default fallback
                        
                        status_change_time = InfrastructureTimingModel.calculate_node_status_change_time(
                            tier, status_change
                        )
                        
                        logger.info(f"Node status change will take {status_change_time:.2f} seconds")
                        
                        # Simulate status change time
                        time.sleep(status_change_time)
                    else:
                        status_change_time = 0
                    
                    node["status"] = status
                    node_found = True
                    
                    # Calculate energy impact of this change
                    energy_impact = 0
                    
                    if status == "low-power" and old_status == "online":
                        # Node is going to low-power - realistic energy savings (about 60% reduction)
                        current_watts = node["energy"]["current_watts"]
                        low_power_watts = node["energy"]["idle_watts"] * 0.4
                        energy_impact = -(current_watts - low_power_watts)  # Negative = savings
                        node["energy"]["current_watts"] = low_power_watts
                        logger.info(f"Energy savings from setting {node_id} to low-power: {-energy_impact:.1f}W after {status_change_time:.2f}s")
                    elif status == "online" and old_status == "low-power":
                        # Node is coming online from low-power - energy cost increase
                        old_low_power = node["energy"]["current_watts"]
                        # Calculate new online power based on current utilization
                        cores_usage = node["cores"]["used"] / max(node["cores"]["total"], 1)
                        memory_usage = node["memory"]["used"] / max(node["memory"]["total"], 1)
                        weighted_utilization = (0.6 * cores_usage) + (0.3 * memory_usage) + (0.1 * 0.1)
                        
                        idle_watts = node["energy"]["idle_watts"]
                        max_watts = node["energy"]["max_watts"]
                        new_online_watts = idle_watts + (max_watts - idle_watts) * (weighted_utilization ** 1.2)
                        
                        energy_impact = new_online_watts - old_low_power  # Positive = cost
                        node["energy"]["current_watts"] = new_online_watts
                        logger.info(f"Energy cost from bringing {node_id} back online: {energy_impact:.1f}W after {status_change_time:.2f}s")
                    
                    # NEW: Immediately record the status change in timeseries to capture energy effects
                    self._record_immediate_status_change(node_id, old_status, status, energy_impact)
                    
                    break
    
    def _init_infrastructure_model(self) -> None:
        """Initialize an empty infrastructure model."""
        # Initialize with empty structures - no defaults
        self.infrastructure = {
            "edge": {"nodes": []},
            "fog": {"nodes": []},
            "cloud": {"nodes": []},
            "services": []
        }
        
        # Apply scenario if provided
        if self.scenario:
            self._load_scenario(self.scenario)
            logger.info("Infrastructure model initialized from scenario")
        else:
            logger.warning("Infrastructure initialized with empty state - requires initialization via API")
    
    def _add_initial_services(self, services: List[Dict[str, Any]]) -> None:
        """
        Add initial services from scenario.
        
        Args:
            services: List of service configurations
        """
        # Clear existing services
        self.infrastructure["services"] = []
        
        logger.info(f"🔄 Loading {len(services)} initial services...")
        
        # Add configured services
        for service_config in services:
            # STRICT YAML COMPLIANCE: All values must be specified in YAML
            service_type = service_config["type"]  # No fallback
            placement = service_config["placement"]  # No fallback
            
            # Get tier and node_id from placement - must be specified in YAML
            tier = placement["tier"]
            node_id = placement["node_id"]
            
            # STRICT YAML COMPLIANCE: Resources must be specified in YAML
            resources = service_config["resources"].copy()
            logger.info(f"🎯 Using YAML-specified resources for {service_config['id']}: {resources}")
            
            # Create the service
            service = {
                "id": service_config["id"],  # No fallback
                "type": service_type,
                "status": service_config["status"],  # No fallback
                "placement": {
                    "tier": tier,
                    "node_id": node_id
                },
                "resources": resources
            }
            
            # Add metrics if provided
            if "metrics" in service_config:
                service["metrics"] = service_config["metrics"]
            
            self.infrastructure["services"].append(service)
            
            # Update node resource tracking for initial services
            logger.info(f"🔧 INITIAL SERVICE: {service['id']} on {node_id} - allocating resources: {resources}")
            self._update_node_resources(tier, node_id, resources, add=True)
            logger.info(f"✅ Allocated resources for initial service {service['id']} on {node_id}: {resources}")
        
        # DEBUG: Log final resource state after loading initial services
        logger.info("📊 RESOURCE STATE AFTER INITIAL SERVICES:")
        for tier in ["edge", "fog", "cloud"]:
            for node in self.infrastructure[tier]["nodes"]:
                cores_used = node["cores"]["used"]
                cores_total = node["cores"]["total"]
                memory_used = node["memory"]["used"] 
                memory_total = node["memory"]["total"]
                logger.info(f"   {node['id']}: cores {cores_used:.1f}/{cores_total:.1f}, Memory {memory_used:.3f}/{memory_total:.3f} GB")
    
    def start(self) -> None:
        """Start the simulation"""
        if not self.simulation_thread.is_alive():
            self.simulation_thread.start()
            logger.info("Started infrastructure simulation thread")
    
    def _simulation_loop(self) -> None:
        """Simulation loop with scenario event processing and metrics collection."""
        
        # Record initial metrics immediately when simulation starts
        # This prevents the 5-second delay that causes API calls to appear before power monitoring
        logger.info("Recording initial power monitoring data...")
        self._record_detailed_metrics()
        self.last_metrics_time = time.time()
        logger.info(f"Initial power monitoring started at timestamp: {self.last_metrics_time}")
        
        while self.running:
            # Process any events that should trigger at the current time
            self._process_events()
            
            # Update metrics
            self._update_metrics()
            
            # Add periodic detailed metrics recording
            current_time = time.time()
            if current_time - self.last_metrics_time >= self.metrics_interval:
                self._record_detailed_metrics()
                self.last_metrics_time = current_time
            
            # Increment simulation time
            self.current_time += self.update_interval
            
            # Export metrics periodically if running a scenario
            if self.scenario and self.metrics_output_file and self.current_time % 60 < self.update_interval:
                self._export_metrics()
            
            # Sleep for update interval
            time.sleep(self.update_interval)
    
    def _process_events(self) -> None:
        """Process events that should be activated or deactivated."""
        # Check for events to activate
        for event in self.events:
            # Activate events that have reached their time
            if not event.is_active and event.event_time <= self.current_time:
                event.activate(self)
                logger.info(f"Activated event at time {self.current_time:.1f}s: {event.__class__.__name__}")
            
            # Deactivate events that have reached their end time
            if event.is_active and event.duration is not None:
                if event.event_time + event.duration <= self.current_time:
                    event.deactivate(self)
                    logger.info(f"Deactivated event at time {self.current_time:.1f}s: {event.__class__.__name__}")
    
    def _update_metrics(self) -> None:
        """Update metrics with realistic temporal patterns"""
        # Use the metrics collector to update metrics
        self.metrics = self.metrics_collector.collect_metrics(self.infrastructure)
        
        # Track the time difference since last update for energy calculations
        current_time = time.time()
        time_diff_hours = self.update_interval / 3600.0  # Convert seconds to hours
        
        # Update node metrics with realistic energy patterns
        for layer in ["edge", "fog", "cloud"]:
            for node in self.infrastructure[layer]["nodes"]:
                if node["status"] == "online":
                    # Calculate utilization ratios based on actual resource usage
                    cores_usage = node["cores"]["used"] / max(node["cores"]["total"], 1)
                    memory_usage = node["memory"]["used"] / max(node["memory"]["total"], 1)
                    storage_usage = node["storage"]["used"] / max(node["storage"]["total"], 1)
                    
                    # Realistic energy usage based on actual cores utilization
                    # Using a moderate power exponent for realistic scaling
                    power_exponent = 1.2  # Moderate non-linear relationship
                    idle_watts = node["energy"]["idle_watts"]
                    max_watts = node["energy"]["max_watts"]
                    
                    # Calculate current power based on weighted utilization
                    # cores has higher impact than memory, storage has minimal impact
                    weighted_utilization = (0.6 * cores_usage) + (0.3 * memory_usage) + (0.1 * storage_usage)
                    current_watts = idle_watts + (max_watts - idle_watts) * (weighted_utilization ** power_exponent)
                    
                    # Update energy metrics
                    node["energy"]["current_watts"] = current_watts
                    
                    # Calculate energy consumption since last update (kWh) and add to cumulative
                    if node["status"] == "online":  # Only accumulate if node is online
                        energy_kwh = (current_watts / 1000.0) * time_diff_hours
                        node["energy"]["cumulative_kwh"] += energy_kwh
        
                elif node["status"] == "low-power":
                    # Realistic power savings in low-power mode (about 60% reduction)
                    idle_watts = node["energy"]["idle_watts"]
                    low_power_watts = idle_watts * 0.4  # 40% of idle power
                    
                    node["energy"]["current_watts"] = low_power_watts
                    
                    # Calculate energy consumption and add to cumulative
                    energy_kwh = (low_power_watts / 1000.0) * time_diff_hours
                    node["energy"]["cumulative_kwh"] += energy_kwh
                        
                elif node["status"] == "offline":
                    # Offline nodes consume no power
                    node["energy"]["current_watts"] = 0
                    # No energy consumption when offline

        # Service status transitions
        for service in self.infrastructure["services"]:
            # Auto-transition from "starting" to "running" after a suitable delay
            if service["status"] == "starting":
                service["status"] = "running"
                logger.info(f"Service {service.get('id', 'unknown')} transitioned from starting to running")
            
            # Auto-transition from "migrating" to "running" after a cycle
            if service["status"] == "migrating":
                service["status"] = "running"
                logger.info(f"Service {service.get('id', 'unknown')} transitioned from migrating to running")
            
            # Continue with normal metric updates for running services
            if service["status"] == "running":
                # Get the node this service is running on
                tier = service["placement"]["tier"]
                node_id = service["placement"]["node_id"]
                
                # Find the node
                node = None
                for n in self.infrastructure[tier]["nodes"]:
                    if n["id"] == node_id:
                        node = n
                        break
                
                # Create realistic metrics that correlate with node load
                if node:
                    cores_util = node["cores"]["used"] / max(node["cores"]["total"], 1)
                    
                    # Create realistic correlated metrics
                    prev_latency = service.get("metrics", {}).get("latency_ms", 50)
                    prev_throughput = service.get("metrics", {}).get("throughput_rps", 100)
                    
                    # Realistic latency increases with cores utilization
                    latency_factor = 1 + (cores_util * 1.5)  # 1x to 2.5x multiplier
                    target_latency = 25 * latency_factor + random.uniform(-5, 5)
                    # Smooth changes
                    latency = 0.7 * prev_latency + 0.3 * target_latency
                    
                    # Realistic throughput decreases with cores utilization
                    throughput_factor = 1 - (cores_util * 0.6)  # Down to 40% at full utilization
                    target_throughput = 150 * throughput_factor + random.uniform(-10, 10)
                    # Smooth changes
                    throughput = 0.7 * prev_throughput + 0.3 * target_throughput
                    
                    # Realistic error rate increases gradually
                    if cores_util > 0.8:  # Errors start appearing at high utilization
                        error_factor = (cores_util - 0.8) / 0.2  # Linear increase from 80% to 100%
                        error_rate = min(0.05, 0.005 * error_factor)  # Cap at 5%
                    else:
                        error_rate = random.uniform(0, 0.002)  # Very low baseline
                    
                    service["metrics"] = {
                        "latency_ms": latency,
                        "throughput_rps": throughput,
                        "error_rate": error_rate
                    }
                else:
                    # Fallback if node not found
                    service["metrics"] = {
                        "latency_ms": random.uniform(20, 80),
                        "throughput_rps": random.uniform(80, 180),
                        "error_rate": random.uniform(0, 0.01)
                    }
        
        # Update network metrics with realistic variations
        prev_edge_latency = self.metrics["network"].get("edge_to_fog_latency_ms", 15)
        prev_cloud_latency = self.metrics["network"].get("fog_to_cloud_latency_ms", 35)
        
        # Small realistic variations in network latency
        edge_delta = random.uniform(-1, 1)
        cloud_delta = random.uniform(-2, 2)
        
        self.metrics["network"] = {
            "edge_to_fog_latency_ms": max(10, min(25, prev_edge_latency + edge_delta)),
            "fog_to_cloud_latency_ms": max(25, min(60, prev_cloud_latency + cloud_delta))
        }
    
    def _export_metrics(self) -> None:
        """Export current metrics to a file for analysis."""
        try:
            # Use the metrics collector to export metrics
            self.metrics_collector.export_metrics()
            logger.info(f"Successfully exported metrics to {self.metrics_collector.metrics_dir}")
        except Exception as e:
            logger.error(f"Error exporting metrics: {str(e)}")
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get current metrics (compatibility with original API)"""
        return self.metrics
    
    def get_service_metrics(self, service_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Get metrics for a specific service or all services (compatibility with original API).
        
        Args:
            service_id: ID of the service to get metrics for, or None for all services
            
        Returns:
            Dictionary with service metrics
        """
        if service_id:
            # Return metrics for a specific service
            if service_id in self.metrics["services"]:
                return {
                    "service": self.metrics["services"][service_id]
                }
            return {}
        else:
            # Return metrics for all services
            return {
                "services": self.metrics["services"]
            }
    
    def get_layer_metrics(self) -> Dict[str, Any]:
        """
        Get metrics for all infrastructure layers (compatibility with original API).
        
        Returns:
            Dictionary with layer metrics
        """
        return {
            "edge": self.metrics["edge"],
            "fog": self.metrics["fog"],
            "cloud": self.metrics["cloud"],
            "network": self.metrics["network"]
        }
    
    def get_capabilities(self) -> Dict[str, Any]:
        """
        Get system capabilities (compatibility with original API).
        
        Returns:
            Dictionary with system capabilities
        """
        return self.get_system_capabilities()
    
    def get_system_capabilities(self) -> Dict[str, Any]:
        """Get system capabilities with simpler structure (compatibility with original API)"""
        capabilities = {
            "available_resources": {
                "edge": {
                    "compute_nodes": len(self.infrastructure["edge"]["nodes"]),
                    "cores_available": sum(n["cores"]["total"] - n["cores"]["used"] for n in self.infrastructure["edge"]["nodes"]),
                    "memory_gb_available": sum(n["memory"]["total"] - n["memory"]["used"] for n in self.infrastructure["edge"]["nodes"]),
                    "storage_gb_available": sum(n["storage"]["total"] - n["storage"]["used"] for n in self.infrastructure["edge"]["nodes"])
                },
                "fog": {
                    "compute_nodes": len(self.infrastructure["fog"]["nodes"]),
                    "cores_available": sum(n["cores"]["total"] - n["cores"]["used"] for n in self.infrastructure["fog"]["nodes"]),
                    "memory_gb_available": sum(n["memory"]["total"] - n["memory"]["used"] for n in self.infrastructure["fog"]["nodes"]),
                    "storage_gb_available": sum(n["storage"]["total"] - n["storage"]["used"] for n in self.infrastructure["fog"]["nodes"])
                },
                "cloud": {
                    "compute_nodes": len(self.infrastructure["cloud"]["nodes"]),
                    "cores_available": sum(n["cores"]["total"] - n["cores"]["used"] for n in self.infrastructure["cloud"]["nodes"]),
                    "memory_gb_available": sum(n["memory"]["total"] - n["memory"]["used"] for n in self.infrastructure["cloud"]["nodes"]),
                    "storage_gb_available": sum(n["storage"]["total"] - n["storage"]["used"] for n in self.infrastructure["cloud"]["nodes"])
                }
            },
            "supported_services": ["web", "database", "api", "analytics", "streaming", 
                                  "mysql", "postgresql", "mariadb", "mongodb", "redis"],
            "network_status": {
                "edge_to_fog_latency_ms": self.metrics["network"]["edge_to_fog_latency_ms"],
                "fog_to_cloud_latency_ms": self.metrics["network"]["fog_to_cloud_latency_ms"]
            }
        }
        return capabilities
    
    def stop(self) -> None:
        """
        Alias for shutdown for backward compatibility.
        """
        return self.shutdown()
    
    def shutdown(self) -> None:
        """Shutdown the simulator"""
        logger.info("Shutting down Infrastructure Simulator")
        self.running = False
        if self.simulation_thread.is_alive():
            self.simulation_thread.join(timeout=1.0)
        
        # Export final metrics if running a scenario
        if self.scenario and self.metrics_output_file:
            self._export_metrics()
            
        # Export metrics from the collector
        try:
            self.metrics_collector.shutdown()
        except Exception as e:
            logger.error(f"Error shutting down metrics collector: {str(e)}")
    
    def get_system_state(self) -> Dict[str, Any]:
        """
        Get the complete system state for use by agents (compatibility with original API).
        
        Returns:
            Dict with complete system state
        """
        # Get the current timestamp
        current_time = time.time()
        
        # Build comprehensive system state
        system_state = {
            "timestamp": current_time,
            "last_updated": self.metrics.get("last_updated", current_time),  # Use get with fallback
            
            # Include each tier with its nodes
            "edge": {
                "total_nodes": len(self.infrastructure["edge"]["nodes"]),
                "online_nodes": sum(1 for n in self.infrastructure["edge"]["nodes"] if n["status"] == "online"),
                "nodes": {
                    node["id"]: {
                        "status": node["status"],
                        "cores": {
                            "total": node["cores"]["total"],
                            "used": node["cores"]["used"],
                            "utilization": node["cores"]["used"] / node["cores"]["total"] if node["cores"]["total"] > 0 else 0
                        },
                        "memory": {
                            "total": node["memory"]["total"],
                            "used": node["memory"]["used"],
                            "utilization": node["memory"]["used"] / node["memory"]["total"] if node["memory"]["total"] > 0 else 0
                        },
                        "storage": {
                            "total": node["storage"]["total"],
                            "used": node["storage"]["used"],
                            "utilization": node["storage"]["used"] / node["storage"]["total"] if node["storage"]["total"] > 0 else 0
                        },
                        "network": {
                            "utilization": random.uniform(0.1, 0.7)
                        },
                        "energy": {
                            "current_watts": node["energy"]["current_watts"],
                            "cumulative_kwh": node["energy"]["cumulative_kwh"],
                            "idle_watts": node["energy"]["idle_watts"],
                            "max_watts": node["energy"]["max_watts"]
                        }
                    }
                    for node in self.infrastructure["edge"]["nodes"]
                }
            },
            
            "fog": {
                "total_nodes": len(self.infrastructure["fog"]["nodes"]),
                "online_nodes": sum(1 for n in self.infrastructure["fog"]["nodes"] if n["status"] == "online"),
                "nodes": {
                    node["id"]: {
                        "status": node["status"],
                        "cores": {
                            "total": node["cores"]["total"],
                            "used": node["cores"]["used"],
                            "utilization": node["cores"]["used"] / node["cores"]["total"] if node["cores"]["total"] > 0 else 0
                        },
                        "memory": {
                            "total": node["memory"]["total"],
                            "used": node["memory"]["used"],
                            "utilization": node["memory"]["used"] / node["memory"]["total"] if node["memory"]["total"] > 0 else 0
                        },
                        "storage": {
                            "total": node["storage"]["total"],
                            "used": node["storage"]["used"],
                            "utilization": node["storage"]["used"] / node["storage"]["total"] if node["storage"]["total"] > 0 else 0
                        },
                        "network": {
                            "utilization": random.uniform(0.1, 0.5)
                        },
                        "energy": {
                            "current_watts": node["energy"]["current_watts"],
                            "cumulative_kwh": node["energy"]["cumulative_kwh"],
                            "idle_watts": node["energy"]["idle_watts"],
                            "max_watts": node["energy"]["max_watts"]
                        }
                    }
                    for node in self.infrastructure["fog"]["nodes"]
                }
            },
            
            "cloud": {
                "total_nodes": len(self.infrastructure["cloud"]["nodes"]),
                "online_nodes": sum(1 for n in self.infrastructure["cloud"]["nodes"] if n["status"] == "online"),
                "nodes": {
                    node["id"]: {
                        "status": node["status"],
                        "cores": {
                            "total": node["cores"]["total"],
                            "used": node["cores"]["used"],
                            "utilization": node["cores"]["used"] / node["cores"]["total"] if node["cores"]["total"] > 0 else 0
                        },
                        "memory": {
                            "total": node["memory"]["total"],
                            "used": node["memory"]["used"],
                            "utilization": node["memory"]["used"] / node["memory"]["total"] if node["memory"]["total"] > 0 else 0
                        },
                        "storage": {
                            "total": node["storage"]["total"],
                            "used": node["storage"]["used"],
                            "utilization": node["storage"]["used"] / node["storage"]["total"] if node["storage"]["total"] > 0 else 0
                        },
                        "network": {
                            "utilization": random.uniform(0.05, 0.3)
                        },
                        "energy": {
                            "current_watts": node["energy"]["current_watts"],
                            "cumulative_kwh": node["energy"]["cumulative_kwh"],
                            "idle_watts": node["energy"]["idle_watts"],
                            "max_watts": node["energy"]["max_watts"]
                        }
                    }
                    for node in self.infrastructure["cloud"]["nodes"]
                }
            },
            
            # Include services information
            "services": {
                service["id"]: {
                    "type": service["type"],
                    "status": service["status"],
                    "placement": service["placement"],
                    "resources": service["resources"],
                    "metrics": service.get("metrics", {})
                }
                for service in self.infrastructure["services"]
            },
            
            # Include network information
            "network": {
                "edge_to_fog_latency_ms": self.metrics["network"]["edge_to_fog_latency_ms"],
                "fog_to_cloud_latency_ms": self.metrics["network"]["fog_to_cloud_latency_ms"],
                "status": "normal"
            },
            
            # System capabilities summary
            "capabilities": self.get_system_capabilities()
        }
        
        return system_state
    
    def deploy_service(self, deployment_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deploy a new service in the simulated infrastructure.
        
        Args:
            deployment_plan: Complete deployment plan containing:
                - service_config: Configuration of the service
                - placement_info: Placement decision information
            
        Returns:
            Deployment result with service details
        """
        
        logger.info(f"Received deployment request: {json.dumps(deployment_plan)}")
        
        # Extract service info from service_config
        service_config = deployment_plan.get("service_config", {})
        service_type = service_config.get("service_type", "unknown")
        
        # Extract placement info - this has a specific structure from the placement agent
        placement_info = deployment_plan.get("placement_info", {})
        
        # The placement agent returns placement with nested "placement" key
        # Extract the actual placement data from the structure
        placement_data = placement_info.get("placement", {})
        if not placement_data:
            # If empty, try other fields where placement might be
            placement_data = placement_info
        
        # Get the tier and node information
        tier = placement_data.get("tier", placement_data.get("node_tier", "cloud"))
        node_id = placement_data.get("node_id", "cloud-0")
        
        # CRITICAL FIX: Infer tier from node_id if tier is not provided
        if tier == "cloud" and node_id != "cloud-0":
            # Try to infer tier from node_id format (e.g., "edge-0" -> "edge")
            if "-" in node_id:
                inferred_tier = node_id.split("-")[0]
                if inferred_tier in ["edge", "fog", "cloud"]:
                    tier = inferred_tier
                    logger.info(f"Inferred tier '{tier}' from node_id '{node_id}'")
        
        # Generate a service ID if not provided
        service_id = placement_info.get("service_id", str(uuid.uuid4()))
        
        # Create the new service object
        new_service = {
            "id": service_id,
            "type": service_type,
            "status": "running",
            "placement": {
                "tier": tier,
                "node_id": node_id
            },
            "resources": {},  # Start with empty resources
            "metrics": {
                # Initialize with basic metrics
                "latency_ms": random.uniform(10, 50),
                "throughput_rps": random.uniform(100, 200),
                "error_rate": random.uniform(0, 0.005)
            }
        }
        
        # CRITICAL FIX: Respect the exact resources provided by the planning agent
        if "resources" in service_config and service_config["resources"]:
            # Use the exact resources specified by the planning agent
            new_service["resources"] = service_config["resources"].copy()
            logger.info(f"Using planned resources: {new_service['resources']}")
        else:
            # Only use defaults if NO resources are provided at all
            new_service["resources"] = self._get_default_service_resources(service_type)
            logger.info(f"Using default resources for {service_type}: {new_service['resources']}")
        
        # Ensure minimal memory if not specified (consistent with planning agent)
        if "memory" not in new_service["resources"]:
            new_service["resources"]["memory"] = 0.128  # Minimal default like planning agent
            logger.info("Applied minimal memory default: 0.128 GB")
        
        # CRITICAL FIX: Check if there are sufficient resources on the target node before deployment
        node_found = False
        for node in self.infrastructure[tier]["nodes"]:
            if node["id"] == node_id:
                node_found = True
                # Check all resource types
                required = new_service["resources"]
                available = {
                    "cores": node["cores"]["total"] - node["cores"]["used"],
                    "memory": node["memory"]["total"] - node["memory"]["used"],
                    "storage": node["storage"]["total"] - node["storage"]["used"]
                }
                
                # DEBUG: Log current node state before validation
                logger.info(f"🔍 RESOURCE VALIDATION for {service_id} on {node_id}:")
                logger.info(f"   Node state: cores {node['cores']['used']:.1f}/{node['cores']['total']:.1f}, Memory {node['memory']['used']:.3f}/{node['memory']['total']:.3f} GB")
                logger.info(f"   Available: cores {available['cores']:.1f}, Memory {available['memory']:.3f} GB")
                
                # Extract numeric values from resource configuration
                cores_config = required.get("cores", 0)
                memory_config = required.get("memory", 0)
                storage_config = required.get("storage", 0)
                
                # Handle different resource specification formats
                if isinstance(cores_config, dict):
                    req_cores = cores_config.get("cores", 0)
                else:
                    req_cores = cores_config or 0
                    
                if isinstance(memory_config, dict):
                    req_mem = memory_config.get("gb", 0)
                else:
                    req_mem = memory_config or 0
                    
                if isinstance(storage_config, dict):
                    req_storage = storage_config.get("gb", 0)
                else:
                    req_storage = storage_config or 0
                
                # Convert memory to GB if needed (if value is very large, assume it's in MB)
                if req_mem > 10:
                    req_mem = req_mem / 1024
                    
                reqs = {
                    "cores": req_cores,
                    "memory": req_mem,
                    "storage": req_storage
                }
                
                logger.info(f"   Required: cores {reqs['cores']:.1f}, Memory {reqs['memory']:.3f} GB")
                
                for rtype in ["cores", "memory", "storage"]:
                    if reqs[rtype] > available[rtype]:
                        error_msg = f"Insufficient {rtype} resources on {node_id}. Required: {reqs[rtype]}, Available: {available[rtype]}"
                        logger.warning(f"❌ DEPLOY VALIDATION FAILED - Service: {service_id} - Reason: {error_msg}")
                        return {
                            "success": False,
                            "message": error_msg,
                            "service_id": service_id,
                            "node_id": node_id,
                            "required_resources": {rtype: reqs[rtype]},
                            "available_resources": {rtype: available[rtype]}
                        }
                
                logger.info(f"✅ DEPLOY VALIDATION PASSED - Sufficient resources available on {node_id}")
                break
        
        if not node_found:
            error_msg = f"Target node {node_id} not found"
            logger.warning(f"DEPLOY FAILED - Service: {service_id} - Reason: {error_msg}")
            return {
                "success": False,
                "message": error_msg,
                "service_id": service_id,
                "node_id": node_id
            }
        
        # Calculate realistic deployment time
        deployment_time = InfrastructureTimingModel.calculate_deployment_time(
            service_type, tier, new_service["resources"]
        )
        
        # Record timing operation instead of sleeping
        self._record_timing_operation(
            operation_type="deploy",
            operation_details={
                "service_id": service_id,
                "service_type": service_type,
                "tier": tier,
                "node_id": node_id,
                "resources": new_service["resources"]
            },
            simulated_time=deployment_time
        )
        
        # Add the service to the infrastructure
        self.infrastructure["services"].append(new_service)
        
        # Update node resources
        self._update_node_resources(tier, node_id, new_service["resources"], add=True)
        
        logger.info(f"Deployed service {service_id} of type {service_type} on {node_id} (status: running) - simulated time: {deployment_time:.2f}s")
        
        # Return deployment result
        return {
            "success": True,
            "service_id": service_id,
            "status": "running",
            "message": f"Service {service_id} deployed successfully on {node_id}",
            "placement": {
                "tier": tier,
                "node_id": node_id
            },
            "deployment_time": deployment_time,
            "simulated": True  # Indicate this was a simulated timing
        }

    def _record_detailed_metrics(self) -> None:
        """Record detailed metrics for analysis."""
        try:
            # Record system snapshot and resource utilization
            self.metrics_collector.record_system_snapshot(self.infrastructure)
            self.metrics_collector.record_resource_utilization(self.infrastructure)
            
            # Record network metrics with the correct parameter
            self.metrics_collector.record_network_metrics(self.metrics["network"])
            
            # Update time series data for plotting
            self.metrics_collector.update_time_series(self.infrastructure, self.metrics["network"])
            
            # Log successful metrics collection
            logger.info(f"Detailed metrics successfully recorded at {time.time()} to {self.metrics_collector.metrics_dir}")
        except Exception as e:
            logger.error(f"Error recording detailed metrics: {str(e)}")

    def update_node_status(self, node_id: str, status: str) -> Dict[str, Any]:
        """
        Update the status of a node.
        
        Args:
            node_id: ID of the node to update
            status: New status for the node ('online' or 'low-power')
            
        Returns:
            Dictionary with update result
        """
        
        if status not in ['online', 'low-power']:
            return {
                "success": False,
                "message": "Status must be 'online' or 'low-power'",
                "node_id": node_id
            }
        
        try:
            tier, _ = node_id.split('-', 1)
            if tier not in self.infrastructure:
                return {
                    "success": False,
                    "message": f"Invalid tier: {tier}",
                    "node_id": node_id
                }
            
            node_found = False
            for node in self.infrastructure[tier]["nodes"]:
                if node["id"] == node_id:
                    old_status = node["status"]
                    
                    # Calculate realistic status change time if status is actually changing
                    status_change_time = 0
                    if old_status != status:
                        if old_status == "online" and status == "low-power":
                            status_change = "online_to_low_power"
                        elif old_status == "low-power" and status == "online":
                            status_change = "low_power_to_online"
                        else:
                            status_change = "online_to_low_power"  # Default fallback
                        
                        status_change_time = InfrastructureTimingModel.calculate_node_status_change_time(
                            tier, status_change
                        )
                        
                        # Record timing operation instead of sleeping
                        self._record_timing_operation(
                            operation_type="status_change",
                            operation_details={
                                "node_id": node_id,
                                "tier": tier,
                                "old_status": old_status,
                                "new_status": status,
                                "status_change": status_change
                            },
                            simulated_time=status_change_time
                        )
                    
                    node["status"] = status
                    node_found = True
                    
                    # Calculate energy impact of this change
                    energy_impact = 0
                    
                    if status == "low-power" and old_status == "online":
                        # Node is going to low-power - realistic energy savings (about 60% reduction)
                        current_watts = node["energy"]["current_watts"]
                        low_power_watts = node["energy"]["idle_watts"] * 0.4
                        energy_impact = -(current_watts - low_power_watts)  # Negative = savings
                        node["energy"]["current_watts"] = low_power_watts
                        logger.info(f"Energy savings from setting {node_id} to low-power: {-energy_impact:.1f}W after {status_change_time:.2f}s")
                    elif status == "online" and old_status == "low-power":
                        # Node is coming online from low-power - energy cost increase
                        old_low_power = node["energy"]["current_watts"]
                        # Calculate new online power based on current utilization
                        cores_usage = node["cores"]["used"] / max(node["cores"]["total"], 1)
                        memory_usage = node["memory"]["used"] / max(node["memory"]["total"], 1)
                        weighted_utilization = (0.6 * cores_usage) + (0.3 * memory_usage) + (0.1 * 0.1)
                        
                        idle_watts = node["energy"]["idle_watts"]
                        max_watts = node["energy"]["max_watts"]
                        new_online_watts = idle_watts + (max_watts - idle_watts) * (weighted_utilization ** 1.2)
                        
                        energy_impact = new_online_watts - old_low_power  # Positive = cost
                        node["energy"]["current_watts"] = new_online_watts
                        logger.info(f"Energy cost from bringing {node_id} back online: {energy_impact:.1f}W after {status_change_time:.2f}s")
                    
                    # NEW: Immediately record the status change in timeseries to capture energy effects
                    self._record_immediate_status_change(node_id, old_status, status, energy_impact)
                    
                    break
            
            if not node_found:
                return {
                    "success": False,
                    "message": f"Node not found: {node_id}",
                    "node_id": node_id
                }
            
            # Update any services that might be running on this node
            services_affected = []
            if status == "low-power":
                for service in self.infrastructure["services"]:
                    if service["placement"]["tier"] == tier and service["placement"]["node_id"] == node_id:
                        service["status"] = "error"
                        services_affected.append(service["id"])
                        logger.warning(f"Service {service['id']} marked as 'error' because node {node_id} is now in low-power mode")
            
            return {
                "success": True,
                "message": f"Node {node_id} status updated from '{old_status}' to '{status}'",
                "node_id": node_id,
                "old_status": old_status,
                "new_status": status,
                "energy_impact_watts": energy_impact,
                "services_affected": services_affected,
                "status_change_time": status_change_time,
                "simulated": True
            }
        except Exception as e:
            logger.error(f"Error updating node status: {str(e)}")
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "node_id": node_id
            }

    def _record_immediate_status_change(self, node_id: str, old_status: str, new_status: str, energy_impact: float) -> None:
        """
        Immediately record node status changes in timeseries data to capture energy effects.
        This ensures that status changes and their energy impacts are captured immediately.
        
        Args:
            node_id: ID of the affected node
            old_status: Previous node status
            new_status: New node status
            energy_impact: Energy impact in watts (negative = savings, positive = cost)
        """
        try:
            # Update metrics and record detailed timeseries immediately
            self.metrics = self.metrics_collector.collect_metrics(self.infrastructure)
            
            # Record system snapshot and resource utilization
            self.metrics_collector.record_system_snapshot(self.infrastructure)
            self.metrics_collector.record_resource_utilization(self.infrastructure)
            
            # Update time series data for plotting
            self.metrics_collector.update_time_series(self.infrastructure, self.metrics["network"])
            
            logger.info(f"IMMEDIATE TIMESERIES UPDATE: {node_id} status {old_status} → {new_status} (energy impact: {energy_impact:.1f}W)")
            
        except Exception as e:
            logger.error(f"Error recording immediate status change: {str(e)}")

    def migrate_service(self, service_id: str, target_node_id: str) -> Dict[str, Any]:
        """
        Migrate a service from its current node to a target node.
        
        Args:
            service_id: ID of the service to migrate
            target_node_id: ID of the target node
            
        Returns:
            Dictionary with migration result
        """
        
        try:
            # Find the service
            service_found = False
            service_info = None
            original_placement = None
            for service in self.infrastructure["services"]:
                if service["id"] == service_id:
                    service_found = True
                    service_info = service
                    original_placement = {
                        "tier": service["placement"]["tier"],
                        "node_id": service["placement"]["node_id"]
                    }
                    break
            if not service_found:
                return {
                    "success": False,
                    "message": f"Service not found: {service_id}",
                    "service_id": service_id
                }
            # Check if target node exists and is online
            tier, _ = target_node_id.split('-', 1)
            if tier not in self.infrastructure:
                return {
                    "success": False,
                    "message": f"Invalid tier in target node: {tier}",
                    "service_id": service_id,
                    "target_node_id": target_node_id
                }
            target_node_found = False
            target_node_status = "unknown"
            for node in self.infrastructure[tier]["nodes"]:
                if node["id"] == target_node_id:
                    target_node_found = True
                    target_node_status = node["status"]
                    # Strict resource check for migration
                    required = service_info["resources"]
                    available = {
                        "cores": node["cores"]["total"] - node["cores"]["used"],
                        "memory": node["memory"]["total"] - node["memory"]["used"],
                        "storage": node["storage"]["total"] - node["storage"]["used"]
                    }
                    req_mem = required.get("memory", 0)
                    if req_mem > 10:
                        req_mem = req_mem / 1024
                    reqs = {
                        "cores": required.get("cores", 0),
                        "memory": req_mem,
                        "storage": required.get("storage", 0)
                    }
                    for rtype in ["cores", "memory", "storage"]:
                        if reqs[rtype] > available[rtype]:
                            return {
                                "success": False,
                                "message": f"Insufficient {rtype} resources on {target_node_id}. Required: {reqs[rtype]}, Available: {available[rtype]}",
                                "service_id": service_id,
                                "target_node_id": target_node_id,
                                "required_resources": {rtype: reqs[rtype]},
                                "available_resources": {rtype: available[rtype]}
                            }
                    break
            if not target_node_found:
                return {
                    "success": False,
                    "message": f"Target node not found: {target_node_id}",
                    "service_id": service_id,
                    "target_node_id": target_node_id
                }
            if target_node_status != "online":
                return {
                    "success": False,
                    "message": f"Target node is not online (status: {target_node_status})",
                    "service_id": service_id,
                    "target_node_id": target_node_id
                }
            
            # Calculate realistic migration time
            source_tier = original_placement["tier"]
            target_tier = tier
            migration_time = InfrastructureTimingModel.calculate_migration_time(
                service_info["type"], source_tier, target_tier, service_info["resources"]
            )
            
            # Record timing operation instead of sleeping
            self._record_timing_operation(
                operation_type="migrate",
                operation_details={
                    "service_id": service_id,
                    "service_type": service_info["type"],
                    "source_tier": source_tier,
                    "source_node": original_placement["node_id"],
                    "target_tier": target_tier,
                    "target_node": target_node_id,
                    "resources": service_info["resources"]
                },
                simulated_time=migration_time
            )
            
            # Simulate brief disruption during migration
            original_status = service_info["status"]
            service_info["status"] = "migrating"
            
            # Perform the migration
            service_info["placement"] = {
                "tier": tier,
                "node_id": target_node_id
            }
            
            # CRITICAL FIX: Update resource tracking on both nodes
            # Remove resources from source node
            self._update_node_resources(source_tier, original_placement["node_id"], service_info["resources"], add=False)
            # Add resources to target node  
            self._update_node_resources(tier, target_node_id, service_info["resources"], add=True)
            
            # Restore service status after migration
            service_info["status"] = original_status
            
            logger.info(f"Service {service_id} migrated from {original_placement['node_id']} to {target_node_id} - simulated time: {migration_time:.2f}s")
            return {
                "success": True,
                "message": f"Service {service_id} successfully migrated to {target_node_id}",
                "service_id": service_id,
                "original_placement": original_placement,
                "new_placement": {
                    "tier": tier,
                    "node_id": target_node_id
                },
                "status": original_status,
                "migration_time": migration_time,
                "simulated": True
            }
        except Exception as e:
            logger.error(f"Error migrating service: {str(e)}")
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "service_id": service_id,
                "target_node_id": target_node_id
            }

    def get_energy_metrics(self) -> Dict[str, Any]:
        """
        Get energy consumption metrics across the infrastructure.
        
        Returns:
            Dictionary with energy metrics
        """
        try:
            energy_metrics = {
                "timestamp": time.time(),
                "total_power_watts": 0,
                "total_energy_kwh": 0,
                "by_tier": {
                    "edge": {"current_watts": 0, "cumulative_kwh": 0, "active_nodes": 0, "inactive_nodes": 0},
                    "fog": {"current_watts": 0, "cumulative_kwh": 0, "active_nodes": 0, "inactive_nodes": 0},
                    "cloud": {"current_watts": 0, "cumulative_kwh": 0, "active_nodes": 0, "inactive_nodes": 0}
                },
                "by_node": {}
            }
            
            # Calculate energy metrics by tier and total
            for tier in ["edge", "fog", "cloud"]:
                for node in self.infrastructure[tier]["nodes"]:
                    # Add to tier metrics
                    if node["status"] == "online":
                        energy_metrics["by_tier"][tier]["current_watts"] += node["energy"]["current_watts"]
                        energy_metrics["by_tier"][tier]["active_nodes"] += 1
                    else:
                        energy_metrics["by_tier"][tier]["inactive_nodes"] += 1
                    
                    energy_metrics["by_tier"][tier]["cumulative_kwh"] += node["energy"]["cumulative_kwh"]
                    
                    # Add to total metrics
                    if node["status"] == "online":
                        energy_metrics["total_power_watts"] += node["energy"]["current_watts"]
                    energy_metrics["total_energy_kwh"] += node["energy"]["cumulative_kwh"]
                    
                    # Add node-specific metrics
                    energy_metrics["by_node"][node["id"]] = {
                        "current_watts": node["energy"]["current_watts"] if node["status"] == "online" else 0,
                        "cumulative_kwh": node["energy"]["cumulative_kwh"],
                        "idle_watts": node["energy"]["idle_watts"],
                        "max_watts": node["energy"]["max_watts"],
                        "status": node["status"]
                    }
            
            # Calculate energy efficiency metrics
            total_services = len(self.infrastructure["services"])
            running_services = sum(1 for s in self.infrastructure["services"] if s["status"] == "running")
            
            energy_metrics["efficiency"] = {
                "watts_per_service": energy_metrics["total_power_watts"] / max(running_services, 1),
                "total_services": total_services,
                "running_services": running_services
            }
            
            return energy_metrics
        except Exception as e:
            logger.error(f"Error getting energy metrics: {str(e)}")
            return {
                "error": f"Failed to get energy metrics: {str(e)}",
                "timestamp": time.time()
            }

    def scale_service(self, service_id: str, resources: Dict[str, Any]) -> Dict[str, Any]:
        """
        Scale a service by adjusting its resource allocation.
        
        Args:
            service_id: ID of the service to scale
            resources: New resource requirements (cores, memory, storage)
            
        Returns:
            Dictionary with scaling result
        """
        
        try:
            # Find the service
            service_found = False
            service_info = None
            
            for service in self.infrastructure["services"]:
                if service["id"] == service_id:
                    service_found = True
                    service_info = service
                    break
            
            if not service_found:
                return {
                    "success": False,
                    "message": f"Service not found: {service_id}",
                    "service_id": service_id
                }
            
            # Check if node is online
            tier = service_info["placement"]["tier"]
            node_id = service_info["placement"]["node_id"]
            
            node_found = False
            node_online = False
            
            for node in self.infrastructure[tier]["nodes"]:
                if node["id"] == node_id:
                    node_found = True
                    node_online = node["status"] == "online"
                    break
            
            if not node_found:
                return {
                    "success": False,
                    "message": f"Node not found: {node_id}",
                    "service_id": service_id
                }
            
            if not node_online:
                return {
                    "success": False,
                    "message": f"Node is not online: {node_id}",
                    "service_id": service_id
                }
            
            # Get original resources
            original_resources = service_info["resources"].copy()
            
            # Check resource constraints
            can_scale = True
            resource_issues = []
            
            for resource_type in ["cores", "memory", "storage"]:
                if resource_type in resources:
                    new_value = resources[resource_type]
                    current_value = original_resources.get(resource_type, 0)
                    
                    # Calculate the increment (could be negative for downscaling)
                    increment = new_value - current_value
                    
                    if increment > 0:
                        # Check available capacity on the node
                        for node in self.infrastructure[tier]["nodes"]:
                            if node["id"] == node_id:
                                available = node[resource_type]["total"] - node[resource_type]["used"]
                                if increment > available:
                                    can_scale = False
                                    resource_issues.append(
                                        f"Not enough {resource_type} available. Need {increment}, have {available}"
                                    )
            
            if not can_scale:
                return {
                    "success": False,
                    "message": f"Cannot scale service {service_id}: {'; '.join(resource_issues)}",
                    "service_id": service_id,
                    "original_resources": original_resources
                }
            
            # Strict check: new allocation must not exceed total available
            for resource_type in ["cores", "memory", "storage"]:
                if resource_type in resources:
                    new_value = resources[resource_type]
                    for node in self.infrastructure[tier]["nodes"]:
                        if node["id"] == node_id:
                            available = node[resource_type]["total"] - node[resource_type]["used"] + original_resources.get(resource_type, 0)
                            if new_value > available:
                                return {
                                    "success": False,
                                    "message": f"Scaling would over-allocate {resource_type} on {node_id}. Requested: {new_value}, Available: {available}",
                                    "service_id": service_id,
                                    "original_resources": original_resources
                                }
            
            # Calculate resource changes for timing calculation
            resource_change = {}
            total_increase = 0
            total_decrease = 0
            
            for resource_type in ["cores", "memory", "storage"]:
                if resource_type in resources:
                    new_value = resources[resource_type]
                    current_value = original_resources.get(resource_type, 0)
                    change = new_value - current_value
                    resource_change[resource_type] = change
                    
                    if change > 0:
                        total_increase += change
                    else:
                        total_decrease += abs(change)
            
            # Determine scaling direction
            scale_direction = "up" if total_increase > total_decrease else "down"
            
            # Calculate realistic scaling time
            scaling_time = InfrastructureTimingModel.calculate_scaling_time(
                service_info["type"], scale_direction, resource_change
            )
            
            # Record timing operation instead of sleeping
            self._record_timing_operation(
                operation_type="scale",
                operation_details={
                    "service_id": service_id,
                    "service_type": service_info["type"],
                    "tier": tier,
                    "node_id": node_id,
                    "scale_direction": scale_direction,
                    "original_resources": original_resources,
                    "new_resources": resources,
                    "resource_change": resource_change
                },
                simulated_time=scaling_time
            )
            
            # Update the resources - CRITICAL FIX: Only update provided resources, preserve others
            old_resources = original_resources.copy()
            
            # Update node resource tracking first (remove old allocation)
            self._update_node_resources(tier, node_id, old_resources, add=False)
            
            # Update only the specified resources, preserve existing ones
            for resource_type in resources:
                service_info["resources"][resource_type] = resources[resource_type]
            
            # Update node resource tracking with new allocation
            self._update_node_resources(tier, node_id, service_info["resources"], add=True)
            
            logger.info(f"Service {service_id} scaled {scale_direction} - simulated time: {scaling_time:.2f}s")
            logger.info(f"Resource update: {old_resources} → {service_info['resources']}")
            
            # Return scaling result
            return {
                "success": True,
                "message": f"Service {service_id} scaled successfully",
                "service_id": service_id,
                "original_resources": original_resources,
                "new_resources": service_info["resources"].copy(),
                "scaling_direction": scale_direction,
                "scaling_time": scaling_time,
                "simulated": True
            }
            
        except Exception as e:
            logger.error(f"Error scaling service: {str(e)}")
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "service_id": service_id
            }

    def delete_service(self, service_id: str) -> Dict[str, Any]:
        """
        Delete a service from the infrastructure.
        
        Args:
            service_id: ID of the service to delete
            
        Returns:
            Dictionary with deletion result
        """
        
        try:
            # Find the service
            service_found = False
            service_info = None
            service_index = None
            
            for i, service in enumerate(self.infrastructure["services"]):
                if service["id"] == service_id:
                    service_found = True
                    service_info = service
                    service_index = i
                    break
            
            if not service_found:
                return {
                    "success": False,
                    "message": f"Service not found: {service_id}",
                    "service_id": service_id
                }
            
            # Get service details for timing calculation
            service_type = service_info["type"]
            tier = service_info["placement"]["tier"]
            node_id = service_info["placement"]["node_id"]
            
            # Calculate realistic deletion time
            deletion_time = InfrastructureTimingModel.calculate_service_deletion_time(
                service_type, tier
            )
            
            # Record timing operation instead of sleeping
            self._record_timing_operation(
                operation_type="delete",
                operation_details={
                    "service_id": service_id,
                    "service_type": service_type,
                    "tier": tier,
                    "node_id": node_id,
                    "resources": service_info["resources"]
                },
                simulated_time=deletion_time
            )
            
            # Mark service as stopping
            original_status = service_info["status"]
            service_info["status"] = "stopping"
            
            # Free up node resources
            self._update_node_resources(tier, node_id, service_info["resources"], add=False)
            
            # Remove the service from infrastructure
            del self.infrastructure["services"][service_index]
            
            logger.info(f"Service {service_id} of type {service_type} deleted from {node_id} - simulated time: {deletion_time:.2f}s")
            
            return {
                "success": True,
                "message": f"Service {service_id} deleted successfully",
                "service_id": service_id,
                "service_type": service_type,
                "original_status": original_status,
                "deletion_time": deletion_time,
                "freed_resources": service_info["resources"],
                "simulated": True
            }
            
        except Exception as e:
            logger.error(f"Error deleting service: {str(e)}")
            return {
                "success": False,
                "message": f"Error: {str(e)}",
                "service_id": service_id
            }

    def _update_node_resources(self, tier: str, node_id: str, resources: Dict[str, float], add: bool = True) -> None:
        """
        Update node resources after adding or removing a service.
        
        Args:
            tier: Infrastructure tier (edge, fog, cloud)
            node_id: ID of the node to update
            resources: Resources to add or remove
            add: True to add resources (deploy), False to remove (delete)
        """
        # Find the node
        for node in self.infrastructure[tier]["nodes"]:
            if node["id"] == node_id:
                # Update resource usage
                for resource_type in ["cores", "memory", "storage"]:
                    if resource_type in resources:
                        resource_raw = resources.get(resource_type, 0)
                        
                        # Extract actual numeric values from nested resource structure
                        if isinstance(resource_raw, dict):
                            if resource_type == "cores":
                                resource_value = resource_raw.get("cores", 0)
                            elif resource_type == "memory":
                                resource_value = resource_raw.get("gb", 0)
                            elif resource_type == "storage":
                                resource_value = resource_raw.get("gb", 0)
                            else:
                                resource_value = 0
                        else:
                            resource_value = resource_raw
                        
                        # Convert memory from MB to GB if needed
                        if resource_type == "memory" and resource_value > 10:
                            # If value is large (like 128, 256, etc.), it's likely in MB, convert to GB
                            resource_value = resource_value / 1024
                        
                        if add:
                            # Add resources (deploy)
                            node[resource_type]["used"] += resource_value
                        else:
                            # Remove resources (delete)
                            node[resource_type]["used"] = max(0, node[resource_type]["used"] - resource_value)
                        
                # Log the update
                action = "Added" if add else "Removed"
                logger.info(f"{action} resources on {node_id}: {json.dumps(resources)}")
                
                # CRITICAL FIX: Immediately recalculate energy consumption after resource change
                self._recalculate_node_energy(node)
                
                # NEW: Immediately record the infrastructure change in timeseries
                self._record_immediate_infrastructure_change(action.lower(), node_id, resources)
                break

    def _record_immediate_infrastructure_change(self, action: str, node_id: str, resources: Dict[str, Any]) -> None:
        """
        Immediately record infrastructure changes in timeseries data to capture energy effects.
        This ensures that resource and energy changes are captured immediately rather than
        waiting for the next periodic update cycle.
        
        Args:
            action: The action performed ('added' or 'removed')
            node_id: ID of the affected node
            resources: Resources that were changed
        """
        try:
            # Update metrics and record detailed timeseries immediately
            self.metrics = self.metrics_collector.collect_metrics(self.infrastructure)
            
            # Record system snapshot and resource utilization
            self.metrics_collector.record_system_snapshot(self.infrastructure)
            self.metrics_collector.record_resource_utilization(self.infrastructure)
            
            # Update time series data for plotting
            self.metrics_collector.update_time_series(self.infrastructure, self.metrics["network"])
            
            logger.info(f"IMMEDIATE TIMESERIES UPDATE: {action} resources on {node_id} - energy effects captured")
            
        except Exception as e:
            logger.error(f"Error recording immediate infrastructure change: {str(e)}")

    def _recalculate_node_energy(self, node: Dict[str, Any]) -> None:
        """
        Immediately recalculate energy consumption for a specific node based on current resource utilization.
        This is called after any resource change to ensure energy metrics reflect the new state.
        
        Args:
            node: The node whose energy consumption should be recalculated
        """
        if node["status"] == "online":
            # Calculate utilization ratios based on actual resource usage
            cores_usage = node["cores"]["used"] / max(node["cores"]["total"], 1)
            memory_usage = node["memory"]["used"] / max(node["memory"]["total"], 1)
            storage_usage = node["storage"]["used"] / max(node["storage"]["total"], 1)
            
            # Realistic energy usage calculation
            power_exponent = 1.2  # Moderate non-linear relationship
            idle_watts = node["energy"]["idle_watts"]
            max_watts = node["energy"]["max_watts"]
            
            # Calculate current power based on weighted utilization
            # cores has higher impact than memory, storage has minimal impact
            weighted_utilization = (0.6 * cores_usage) + (0.3 * memory_usage) + (0.1 * storage_usage)
            current_watts = idle_watts + (max_watts - idle_watts) * (weighted_utilization ** power_exponent)
            
            # Update energy metrics immediately
            old_watts = node["energy"]["current_watts"]
            node["energy"]["current_watts"] = current_watts
            
            logger.info(f"Energy update for {node['id']}: {old_watts:.1f}W → {current_watts:.1f}W (cores: {cores_usage:.1%}, Memory: {memory_usage:.1%})")
        elif node["status"] == "low-power":
            # Realistic low-power consumption
            idle_watts = node["energy"]["idle_watts"]
            low_power_watts = idle_watts * 0.4  # 40% of idle power
            node["energy"]["current_watts"] = low_power_watts
        elif node["status"] == "offline":
            # Offline nodes consume no power
            node["energy"]["current_watts"] = 0

    def _record_timing_operation(self, operation_type: str, operation_details: Dict[str, Any], simulated_time: float) -> None:
        """
        Record a timing operation for post-processing without actually sleeping.
        
        Args:
            operation_type: Type of operation (deploy, migrate, scale, delete, status_change)
            operation_details: Details about the operation
            simulated_time: Simulated time that would have been spent
        """
        timing_record = {
            "timestamp": time.time(),
            "operation_type": operation_type,
            "operation_details": operation_details,
            "simulated_time_seconds": simulated_time,
            "actual_delay": 0.0  # No actual delay in simulator
        }
        self.timing_records.append(timing_record)
        
        logger.info(f"TIMING SIMULATION - {operation_type}: {simulated_time:.2f}s (simulated, no actual delay)")
    
    def get_timing_records(self) -> List[Dict[str, Any]]:
        """
        Get all recorded timing operations for post-processing.
        
        Returns:
            List of timing records
        """
        return self.timing_records.copy()
    
    def clear_timing_records(self) -> None:
        """Clear all timing records."""
        self.timing_records.clear()


# Define API routes for the simulator - modified to match what the agents expect
@app.route('/health', methods=['GET'])
@log_api_request
def health_check():
    """Health check endpoint"""
    try:
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({
                "status": "unhealthy",
                "message": "Simulator not initialized",
                "initialized": False
            }), 503
        
        total_nodes = sum(len(simulator.infrastructure[tier]["nodes"]) for tier in ["edge", "fog", "cloud"])
        total_services = len(simulator.infrastructure.get("services", []))
        
        return jsonify({
            "status": "healthy",
            "initialized": True,
            "nodes": {
                "total": total_nodes,
                "edge": len(simulator.infrastructure["edge"]["nodes"]),
                "fog": len(simulator.infrastructure["fog"]["nodes"]),
                "cloud": len(simulator.infrastructure["cloud"]["nodes"])
            },
            "services": total_services
        }), 200
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e),
            "initialized": False
        }), 503

@app.route('/state', methods=['GET'])
@log_api_request
def get_system_state():
    """Get current system state"""
    try:
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({
                "error": "Simulator not initialized"
            }), 503
        
        state = simulator.get_system_state()
        return jsonify({
            "success": True,
            "data": state
        }), 200
        
    except Exception as e:
        return jsonify({
            "error": f"Failed to retrieve state: {str(e)}"
        }), 500

@app.route('/services/<service_id>', methods=['GET'])
@log_api_request
def get_service_info(service_id):
    """Get service information"""
    try:
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({
                "error": "Simulator not initialized"
            }), 503
        
        service = None
        for svc in simulator.infrastructure.get("services", []):
            if svc.get("id") == service_id:
                service = svc
                break
        
        if not service:
            return jsonify({
                "error": "Service not found",
                "service_id": service_id
            }), 404
        
        return jsonify({
            "success": True,
            "service": service
        }), 200
        
    except Exception as e:
        return jsonify({
            "error": f"Failed to retrieve service: {str(e)}"
        }), 500

@app.route('/deploy', methods=['POST'])
@log_api_request
def deploy_service():
    """Deploy a service"""
    try:
        if not request.json:
            return jsonify({"error": "Missing request body"}), 400
        
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({"error": "Simulator not initialized"}), 503
        
        deployment_plan = request.json
        
        if "service_config" not in deployment_plan or "placement_info" not in deployment_plan:
            return jsonify({
                "error": "Missing required fields: service_config, placement_info"
            }), 400
        
        result = simulator.deploy_service(deployment_plan)
        
        if result.get('success', False):
            return jsonify({
                "success": True,
                "service_id": result.get('service_id'),
                "message": "Service deployed successfully",
                "placement": result.get('placement', {})
            }), 200
        else:
            return jsonify({
                "error": result.get('message', 'Deployment failed')
            }), 400
        
    except Exception as e:
        return jsonify({
            "error": f"Deployment error: {str(e)}"
        }), 500

@app.route('/energy', methods=['GET'])
@log_api_request
def get_energy_metrics():
    """Get energy consumption metrics"""
    try:
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({"error": "Simulator not initialized"}), 503
        
        energy_data = simulator.get_energy_metrics()
        return jsonify({
            "success": True,
            "metrics": energy_data
        }), 200
        
    except Exception as e:
        return jsonify({
            "error": f"Failed to retrieve energy metrics: {str(e)}"
        }), 500

@app.route('/node/<node_id>/status', methods=['PUT'])
@log_api_request
def update_node_status(node_id):
    """Update node status"""
    try:
        if not request.json or "status" not in request.json:
            return jsonify({"error": "Missing status field"}), 400
        
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({"error": "Simulator not initialized"}), 503
        
        status = request.json["status"]
        result = simulator.update_node_status(node_id, status)
        
        if result.get('success', False):
            return jsonify({
                "success": True,
                "node_id": node_id,
                "status": status,
                "message": "Node status updated"
            }), 200
        else:
            return jsonify({
                "error": result.get('message', 'Status update failed')
            }), 400
        
    except Exception as e:
        return jsonify({
            "error": f"Update failed: {str(e)}"
        }), 500

@app.route('/service/<service_id>/migrate', methods=['POST'])
@log_api_request
def migrate_service(service_id):
    """Migrate service to different node"""
    try:
        if not request.json or "target_node" not in request.json:
            return jsonify({"error": "Missing target_node field"}), 400
        
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({"error": "Simulator not initialized"}), 503
        
        target_node_id = request.json["target_node"]
        
        # Check if service exists
        service = None
        for svc in simulator.infrastructure.get("services", []):
            if svc.get("id") == service_id:
                service = svc
                break
        
        if not service:
            return jsonify({
                "error": "Service not found",
                "service_id": service_id
            }), 404
        
        result = simulator.migrate_service(service_id, target_node_id)
        
        if result.get('success', False):
            return jsonify({
                "success": True,
                "service_id": service_id,
                "target_node": target_node_id,
                "message": "Service migrated successfully"
            }), 200
        else:
            return jsonify({
                "error": result.get('message', 'Migration failed')
            }), 400
        
    except Exception as e:
        return jsonify({
            "error": f"Migration error: {str(e)}"
        }), 500

@app.route('/services/<service_id>', methods=['DELETE'])
@log_api_request
def delete_service(service_id):
    """Delete a service"""
    try:
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({"error": "Simulator not initialized"}), 503
        
        # Check if service exists
        service = None
        for svc in simulator.infrastructure.get("services", []):
            if svc.get("id") == service_id:
                service = svc
                break
        
        if not service:
            return jsonify({
                "error": "Service not found",
                "service_id": service_id
            }), 404
        
        result = simulator.delete_service(service_id)
        
        if result.get('success', False):
            return jsonify({
                "success": True,
                "service_id": service_id,
                "message": "Service deleted successfully"
            }), 200
        else:
            return jsonify({
                "error": result.get('message', 'Deletion failed')
            }), 400
        
    except Exception as e:
        return jsonify({
            "error": f"Deletion error: {str(e)}"
        }), 500

@app.route('/services/<service_id>/scale', methods=['PUT'])
@log_api_request
def scale_service(service_id):
    """Scale service resources"""
    try:
        if not request.json or "resources" not in request.json:
            return jsonify({"error": "Missing resources field"}), 400
        
        if not hasattr(simulator, 'infrastructure') or not simulator.infrastructure:
            return jsonify({"error": "Simulator not initialized"}), 503
        
        resources = request.json["resources"]
        
        # Check if service exists
        service = None
        for svc in simulator.infrastructure.get("services", []):
            if svc.get("id") == service_id:
                service = svc
                break
        
        if not service:
            return jsonify({
                "error": "Service not found",
                "service_id": service_id
            }), 404
        
        result = simulator.scale_service(service_id, resources)
        
        if result.get('success', False):
            return jsonify({
                "success": True,
                "service_id": service_id,
                "resources": resources,
                "message": "Service scaled successfully"
            }), 200
        else:
            return jsonify({
                "error": result.get('message', 'Scaling failed')
            }), 400
        
    except Exception as e:
        return jsonify({
            "error": f"Scaling error: {str(e)}"
        }), 500

@app.route('/load_scenario', methods=['POST'])
@log_api_request
def load_scenario_endpoint():
    """Load infrastructure scenario"""
    try:
        if not request.json:
            return jsonify({"error": "Missing request body"}), 400
        
        scenario_data = request.json
        simulator._load_scenario(Scenario(**scenario_data))
        
        return jsonify({
            "success": True,
            "message": "Scenario loaded successfully"
        }), 200
        
    except Exception as e:
        return jsonify({
            "error": f"Failed to load scenario: {str(e)}"
        }), 500

@app.route('/initialize', methods=['POST'])
@log_api_request
def initialize_infrastructure():
    """Initialize infrastructure"""
    try:
        if not request.json:
            return jsonify({"error": "Missing request body"}), 400
        
        config = request.json
        simulator._init_infrastructure_model()
        
        # CRITICAL FIX: Process node data from the initialization request
        for tier in ["edge", "fog", "cloud"]:
            if tier in config and "nodes" in config[tier]:
                logger.info(f"🏗️ Initializing {len(config[tier]['nodes'])} {tier} nodes from request data")
                simulator.infrastructure[tier]["nodes"] = config[tier]["nodes"].copy()
                
                # Ensure each node has proper structure
                for node in simulator.infrastructure[tier]["nodes"]:
                    # Ensure all required fields exist
                    if "cores" in node and isinstance(node["cores"], dict):
                        if "available" not in node["cores"]:
                            node["cores"]["available"] = node["cores"]["total"] - node["cores"]["used"]
                    if "memory" in node and isinstance(node["memory"], dict):
                        if "available" not in node["memory"]:
                            node["memory"]["available"] = node["memory"]["total"] - node["memory"]["used"]
                    if "storage" in node and isinstance(node["storage"], dict):
                        if "available" not in node["storage"]:
                            node["storage"]["available"] = node["storage"]["total"] - node["storage"]["used"]
                    
                    # Ensure energy field has cumulative_kwh initialized to 0.0
                    if "energy" in node and isinstance(node["energy"], dict):
                        if "cumulative_kwh" not in node["energy"]:
                            node["energy"]["cumulative_kwh"] = 0.0
                    
                    # Ensure services list exists
                    if "services" not in node:
                        node["services"] = []
                        
                    logger.info(f"✅ Initialized node {node['id']} with cores={node.get('cores', {}).get('total', 0)}, Memory={node.get('memory', {}).get('total', 0)} GB")
        
        if "services" in config:
            simulator._add_initial_services(config["services"])
        
        return jsonify({
            "success": True,
            "message": "Infrastructure initialized successfully"
        }), 200
        
    except Exception as e:
        return jsonify({
            "error": f"Initialization failed: {str(e)}"
        }), 500

@app.route('/timing-records', methods=['GET'])
@log_api_request
def get_timing_records():
    """Get timing records"""
    try:
        records = simulator.get_timing_records()
        return jsonify({
            "success": True,
            "records": records,
            "count": len(records)
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/timing-records', methods=['DELETE'])
@log_api_request
def clear_timing_records():
    """Clear timing records"""
    try:
        simulator.clear_timing_records()
        return jsonify({
            "success": True,
            "message": "Timing records cleared"
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api-call-tracking', methods=['GET'])
@log_api_request
def get_api_call_tracking():
    """Get API call tracking data"""
    tracker = get_tracker()
    summary = tracker.get_summary()
    return jsonify({
        "success": True,
        "summary": summary,
        "total_calls": summary.get("total_calls", 0)
    }), 200

@app.route('/api-call-tracking/detailed', methods=['GET'])
@log_api_request
def get_detailed_api_calls():
    """Get detailed API call data"""
    tracker = get_tracker()
    return jsonify({
        "success": True,
        "detailed_calls": tracker.get_detailed_calls()
    }), 200

@app.route('/api-call-tracking', methods=['DELETE'])
@log_api_request
def clear_api_call_tracking():
    """Clear API call tracking"""
    tracker = get_tracker()
    tracker.clear()
    return jsonify({
        "success": True,
        "message": "API call tracking cleared"
    }), 200

@app.route('/export-tracking-data', methods=['POST'])
@log_api_request
def export_tracking_data():
    """Export tracking data"""
    try:
        if not request.json or "filename" not in request.json:
            return jsonify({"error": "Missing filename field"}), 400
        
        filename = request.json["filename"]
        
        tracker = get_tracker()
        data = {
            "api_calls": tracker.get_detailed_calls(),
            "api_summary": tracker.get_summary(),
            "timing_records": simulator.get_timing_records(),
            "export_time": datetime.now().isoformat()
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        return jsonify({
            "success": True,
            "message": "Data exported successfully",
            "filename": filename
        }), 200
        
    except Exception as e:
        return jsonify({
            "error": f"Export failed: {str(e)}"
        }), 500

def main():
    """Main function to initialize and run the simulator."""
    parser = argparse.ArgumentParser(description='Infrastructure Simulator for MAESTRO')
    parser.add_argument('--port', type=int, default=8004, help='Port to run the API server on')
    parser.add_argument('--scenario', type=str, help='Path to scenario file to load')
    parser.add_argument('--list-scenarios', action='store_true', help='List available scenarios')
    parser.add_argument('--update-interval', type=float, default=5.0, help='Update interval in seconds')
    args = parser.parse_args()
    
    # Create logs directory if it doesn't exist
    os.makedirs("logs", exist_ok=True)
    
    # List scenarios if requested
    if args.list_scenarios:
        scenarios = list_scenarios()
        print("Available scenarios:")
        for scenario in scenarios:
            print(f"  - {scenario}")
        return
    
    # Load scenario if provided (but don't require one)
    scenario = None
    if args.scenario:
        logger.info("=" * 80)
        logger.info(f"===== STARTING SIMULATOR WITH SCENARIO: {args.scenario} =====")
        logger.info("=" * 80)
        scenario = load_scenario(args.scenario)
        if scenario is None:
            error_msg = f"WARNING: Failed to load scenario '{args.scenario}'. Starting with empty state."
            logger.warning(error_msg)
    else:
        logger.info("=" * 80)
        logger.info("===== STARTING SIMULATOR WITH EMPTY STATE =====")
        logger.info("===== USE /initialize ENDPOINT TO SET INITIAL STATE =====")
        logger.info("=" * 80)
    
    # Create and start the simulator
    global simulator
    simulator = InfrastructureSimulator(update_interval=args.update_interval, scenario=scenario)
    simulator.start()
    
    try:
        # Run the Flask app
        app.run(host='0.0.0.0', port=args.port, debug=False)
    finally:
        # Ensure simulator is shutdown when Flask app exits
        simulator.shutdown()

if __name__ == "__main__":
    main()