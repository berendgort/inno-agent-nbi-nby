"""
Infrastructure Simulator Events

This module defines various event types that can be used in simulation scenarios.
Events are activated at specified times and can modify the simulator state.
"""

import logging
from typing import Optional, Dict, Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .simulator import InfrastructureSimulator

logger = logging.getLogger("MAESTRO.InfrastructureSimulator.Events")

class InfrastructureEvent:
    """Base class for infrastructure events"""
    def __init__(self, event_time: int, duration: Optional[int] = None):
        self.event_time = event_time
        self.duration = duration
        self.is_active = False
        
    def activate(self, simulator: 'InfrastructureSimulator') -> None:
        """Activate this event in the simulator"""
        self.is_active = True
        logger.info(f"Event activated: {self.__class__.__name__}")
        
    def deactivate(self, simulator: 'InfrastructureSimulator') -> None:
        """Deactivate this event in the simulator"""
        self.is_active = False
        logger.info(f"Event deactivated: {self.__class__.__name__}")

class NodeFailureEvent(InfrastructureEvent):
    """Event that simulates a node failure"""
    def __init__(self, event_time: int, target: str, duration: Optional[int] = None):
        super().__init__(event_time, duration)
        self.target = target
        
    def activate(self, simulator: 'InfrastructureSimulator') -> None:
        super().activate(simulator)
        # Find and take the node into low-power mode
        tier, node_id = self.target.split('-', 1)
        if tier in simulator.infrastructure:
            for node in simulator.infrastructure[tier]["nodes"]:
                if node["id"] == self.target:
                    node["status"] = "low-power"
                    simulator.metrics[tier]["online_nodes"] -= 1
                    logger.info(f"Node {self.target} has gone into low-power mode")
                    break
    
    def deactivate(self, simulator: 'InfrastructureSimulator') -> None:
        super().deactivate(simulator)
        # Bring the node back online
        tier, node_id = self.target.split('-', 1)
        if tier in simulator.infrastructure:
            for node in simulator.infrastructure[tier]["nodes"]:
                if node["id"] == self.target:
                    node["status"] = "online"
                    simulator.metrics[tier]["online_nodes"] += 1
                    logger.info(f"Node {self.target} is back online")
                    break

class LoadSpikeEvent(InfrastructureEvent):
    """Event that simulates a load spike on services"""
    def __init__(self, event_time: int, scale: float, target: Optional[str] = None, 
                 duration: Optional[int] = None):
        super().__init__(event_time, duration)
        self.scale = scale
        self.target = target  # Can be a service type or None
        self.original_metrics = {}
        
    def activate(self, simulator: 'InfrastructureSimulator') -> None:
        super().activate(simulator)
        # Save original metrics for restoration later
        self.original_metrics = {}
        
        # Increase load on targeted services or all services
        for service in simulator.infrastructure["services"]:
            if self.target is None or service["type"] == self.target:
                service_id = service["id"]
                # Save original metrics
                self.original_metrics[service_id] = {
                    "cores": service["resources"]["cores"],
                    "memory": service["resources"]["memory"]
                }
                
                # Scale up resources
                service["resources"]["cores"] *= self.scale
                service["resources"]["memory"] *= self.scale
                
                logger.info(f"Load spike applied to service {service_id} (scale: {self.scale}x)")
    
    def deactivate(self, simulator: 'InfrastructureSimulator') -> None:
        super().deactivate(simulator)
        # Restore original metrics
        for service_id, metrics in self.original_metrics.items():
            for service in simulator.infrastructure["services"]:
                if service["id"] == service_id:
                    service["resources"]["cores"] = metrics["cores"]
                    service["resources"]["memory"] = metrics["memory"]
                    logger.info(f"Load spike removed from service {service_id}")
                    break

class NetworkDegradationEvent(InfrastructureEvent):
    """Event that simulates network degradation between tiers"""
    def __init__(self, event_time: int, connection: str, latency_factor: float, 
                 duration: Optional[int] = None):
        super().__init__(event_time, duration)
        self.connection = connection  # "edge_to_fog" or "fog_to_cloud"
        self.latency_factor = latency_factor
        self.original_latency = None
        
    def activate(self, simulator: 'InfrastructureSimulator') -> None:
        super().activate(simulator)
        # Save original latency
        if self.connection == "edge_to_fog":
            self.original_latency = simulator.metrics["network"]["edge_to_fog_latency_ms"]
            simulator.metrics["network"]["edge_to_fog_latency_ms"] *= self.latency_factor
            logger.info(f"Edge-to-fog latency increased by {self.latency_factor}x")
        elif self.connection == "fog_to_cloud":
            self.original_latency = simulator.metrics["network"]["fog_to_cloud_latency_ms"]
            simulator.metrics["network"]["fog_to_cloud_latency_ms"] *= self.latency_factor
            logger.info(f"Fog-to-cloud latency increased by {self.latency_factor}x")
    
    def deactivate(self, simulator: 'InfrastructureSimulator') -> None:
        super().deactivate(simulator)
        # Restore original latency
        if self.original_latency is not None:
            if self.connection == "edge_to_fog":
                simulator.metrics["network"]["edge_to_fog_latency_ms"] = self.original_latency
                logger.info("Edge-to-fog latency restored to normal")
            elif self.connection == "fog_to_cloud":
                simulator.metrics["network"]["fog_to_cloud_latency_ms"] = self.original_latency
                logger.info("Fog-to-cloud latency restored to normal")

class ResourceConstraintEvent(InfrastructureEvent):
    """Event that simulates resource constraints on a tier"""
    def __init__(self, event_time: int, tier: str, constraint_type: str, 
                 constraint_level: float, duration: Optional[int] = None):
        super().__init__(event_time, duration)
        self.tier = tier  # "edge", "fog", or "cloud"
        self.constraint_type = constraint_type  # "cores", "memory", or "storage"
        self.constraint_level = constraint_level  # Percentage of resources to make unavailable (0.0-1.0)
        self.original_resources = {}
        
    def activate(self, simulator: 'InfrastructureSimulator') -> None:
        super().activate(simulator)
        # Save original resource configuration
        for node in simulator.infrastructure[self.tier]["nodes"]:
            self.original_resources[node["id"]] = {
                self.constraint_type: node[self.constraint_type]["total"]
            }
            
            # Apply constraint by reducing available resources
            new_total = node[self.constraint_type]["total"] * (1 - self.constraint_level)
            node[self.constraint_type]["total"] = new_total
            
        logger.info(f"Resource constraint applied to {self.tier} tier: "
                   f"{self.constraint_type} reduced by {self.constraint_level * 100}%")
    
    def deactivate(self, simulator: 'InfrastructureSimulator') -> None:
        super().deactivate(simulator)
        # Restore original resources
        for node in simulator.infrastructure[self.tier]["nodes"]:
            if node["id"] in self.original_resources:
                node[self.constraint_type]["total"] = self.original_resources[node["id"]][self.constraint_type]
                
        logger.info(f"Resource constraint removed from {self.tier} tier")

class ServiceDegradationEvent(InfrastructureEvent):
    """Event that simulates a specific service degradation or failure"""
    def __init__(self, event_time: int, service_id: str, error_rate: float = 0.0,
                 latency_factor: float = 1.0, duration: Optional[int] = None):
        super().__init__(event_time, duration)
        self.service_id = service_id
        self.error_rate = error_rate
        self.latency_factor = latency_factor
        self.original_metrics = {}
        
    def activate(self, simulator: 'InfrastructureSimulator') -> None:
        super().activate(simulator)
        # Find the service and save its original metrics
        for service_id, service_metrics in simulator.metrics["services"].items():
            if service_id == self.service_id:
                self.original_metrics = {
                    "error_rate": service_metrics["metrics"]["error_rate"],
                    "latency_ms": service_metrics["metrics"]["latency_ms"]
                }
                
                # Apply degradation
                service_metrics["metrics"]["error_rate"] = self.error_rate
                service_metrics["metrics"]["latency_ms"] *= self.latency_factor
                
                logger.info(f"Service {self.service_id} degraded: error_rate={self.error_rate}, "
                           f"latency increased by {self.latency_factor}x")
                break
    
    def deactivate(self, simulator: 'InfrastructureSimulator') -> None:
        super().deactivate(simulator)
        # Restore original metrics
        if self.original_metrics and self.service_id in simulator.metrics["services"]:
            simulator.metrics["services"][self.service_id]["metrics"]["error_rate"] = self.original_metrics["error_rate"]
            simulator.metrics["services"][self.service_id]["metrics"]["latency_ms"] = self.original_metrics["latency_ms"]
            logger.info(f"Service {self.service_id} restored to normal operation")
