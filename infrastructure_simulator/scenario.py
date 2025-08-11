"""
Infrastructure Simulator Scenarios

This module provides functionality for loading and managing simulation scenarios.
Scenarios define events, initial state, and behavior of the infrastructure simulator.
"""

import os
import yaml
import logging
from typing import List, Dict, Any, Optional, Union

from .events import (
    InfrastructureEvent, 
    NodeFailureEvent, 
    LoadSpikeEvent, 
    NetworkDegradationEvent,
    ResourceConstraintEvent,
    ServiceDegradationEvent
)

logger = logging.getLogger("MAESTRO.InfrastructureSimulator.Scenario")

class Scenario:
    """Class representing a scenario configuration"""
    def __init__(self, name: str, description: str, duration: int):
        self.name = name
        self.description = description
        self.duration = duration
        self.initial_state = {}
        self.events: List[InfrastructureEvent] = []
        self.observability = {}

def _parse_initial_state(config: Dict[str, Any]) -> Dict[str, Any]:
    """Parse the initial state configuration"""
    initial_state = {}
    
    # Extract custom node configurations - REQUIRED, no fallback
    if "nodes" in config:
        initial_state["nodes"] = config["nodes"]
    else:
        raise ValueError("❌ ERROR: Scenario file must define all nodes explicitly in 'nodes:' section. No node_counts fallback available.")
    
    # Extract initial services
    if "services" in config:
        initial_state["services"] = config["services"]
    
    # Extract initial node status
    if "node_status" in config:
        initial_state["node_status"] = config["node_status"]
    
    return initial_state

def _create_event_from_config(event_config: Dict[str, Any]) -> Optional[InfrastructureEvent]:
    """Create an event object from configuration"""
    event_type = event_config.get("type")
    if not event_type:
        logger.warning("Event configuration missing 'type' field")
        return None
        
    event_time = int(event_config.get("time", 0))
    duration = event_config.get("duration")
    
    if event_type == "node_failure":
        target = event_config.get("target")
        if target:
            return NodeFailureEvent(event_time, target, duration)
        logger.warning("Node failure event missing 'target' field")
    
    elif event_type == "load_spike":
        scale = float(event_config.get("scale", 2.0))
        target = event_config.get("target")
        return LoadSpikeEvent(event_time, scale, target, duration)
    
    elif event_type == "network_degradation":
        connection = event_config.get("connection")
        latency_factor = float(event_config.get("latency_factor", 2.0))
        if connection:
            return NetworkDegradationEvent(event_time, connection, latency_factor, duration)
        logger.warning("Network degradation event missing 'connection' field")
    
    elif event_type == "resource_constraint":
        tier = event_config.get("tier")
        constraint_type = event_config.get("constraint_type")
        constraint_level = float(event_config.get("constraint_level", 0.5))
        if tier and constraint_type:
            return ResourceConstraintEvent(event_time, tier, constraint_type, constraint_level, duration)
        logger.warning("Resource constraint event missing 'tier' or 'constraint_type' field")
    
    elif event_type == "service_degradation":
        service_id = event_config.get("service_id")
        error_rate = float(event_config.get("error_rate", 0.0))
        latency_factor = float(event_config.get("latency_factor", 1.0))
        if service_id:
            return ServiceDegradationEvent(event_time, service_id, error_rate, latency_factor, duration)
        logger.warning("Service degradation event missing 'service_id' field")
    
    else:
        logger.warning(f"Unknown event type: {event_type}")
    
    return None

def load_scenario(scenario_name: str) -> Optional[Scenario]:
    """
    Load a scenario from a YAML file
    
    Args:
        scenario_name: Name of the scenario file (without .yaml extension)
        
    Returns:
        Scenario object or None if loading failed
    """
    # Find the scenarios directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    scenarios_dir = os.path.join(script_dir, "scenarios")
    
    # Check if the scenario file exists
    scenario_file = os.path.join(scenarios_dir, f"{scenario_name}.yaml")
    if not os.path.exists(scenario_file):
        logger.error(f"Scenario file not found: {scenario_file}")
        return None
    
    try:
        # Load the YAML file
        with open(scenario_file, 'r') as f:
            config = yaml.safe_load(f)
        
        # Create the scenario object
        scenario = Scenario(
            name=config.get("name", scenario_name),
            description=config.get("description", ""),
            duration=int(config.get("duration", 3600))
        )
        
        # Load initial state
        initial_state_config = config.get("initial_state", {})
        scenario.initial_state = _parse_initial_state(initial_state_config)
        
        # Load observability configuration
        scenario.observability = config.get("observability", {})
        
        # Load events
        events_config = config.get("events", [])
        for event_config in events_config:
            event = _create_event_from_config(event_config)
            if event:
                scenario.events.append(event)
        
        # Sort events by time
        scenario.events.sort(key=lambda e: e.event_time)
        
        logger.info(f"Loaded scenario '{scenario.name}' with {len(scenario.events)} events")
        return scenario
    
    except Exception as e:
        logger.error(f"Error loading scenario {scenario_name}: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return None

def list_scenarios() -> List[str]:
    """
    List all available scenarios
    
    Returns:
        List of scenario names (without .yaml extension)
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    scenarios_dir = os.path.join(script_dir, "scenarios")
    
    if not os.path.exists(scenarios_dir):
        logger.warning(f"Scenarios directory not found: {scenarios_dir}")
        return []
    
    # Get all YAML files
    scenario_files = [f[:-5] for f in os.listdir(scenarios_dir) if f.endswith('.yaml')]
    return scenario_files


