"""
Metrics Collector Module for Infrastructure Simulator

Records operational metrics including API call latency, system snapshots,
service operations, resource utilization, and network performance.
"""

import json
import time
import os
import threading
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
import pandas as pd
import numpy as np
import csv
from pathlib import Path

logger = logging.getLogger("MAESTRO.MetricsCollector")

class MetricsCollector:
    """
    Metrics collector for the infrastructure simulator with data export capabilities.
    """
    
    def __init__(self, export_dir: str = "data/metrics"):
        """Initialize the metrics collector with export directory"""
        self.export_dir = export_dir
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.metrics_dir = os.path.join(export_dir, self.run_id)
        
        # Create better organized subdirectories
        self.nodes_dir = os.path.join(self.metrics_dir, "nodes")
        self.services_dir = os.path.join(self.metrics_dir, "services")
        self.system_dir = os.path.join(self.metrics_dir, "system")
        
        # Create all directories
        for directory in [self.metrics_dir, self.nodes_dir, self.services_dir, self.system_dir]:
            Path(directory).mkdir(parents=True, exist_ok=True)
        
        # Create metrics structure
        self.api_calls = []
        self.system_snapshots = []
        self.service_operations = []
        self.resource_utilization = []
        self.network_metrics = []
        
        # Enhanced time-series data with per-node metrics
        self.time_series_data = {
            "timestamp": [],
            # Tier aggregates (keep these for overview)
            "edge_cores_util": [],
            "edge_memory_util": [],
            "fog_cores_util": [],
            "fog_memory_util": [],
            "cloud_cores_util": [],
            "cloud_memory_util": [],
            "edge_to_fog_latency": [],
            "fog_to_cloud_latency": [],
            # Add per-node details
            "nodes": {}  # Will be populated dynamically
        }
        
        # Ensure directories exist
        Path(self.metrics_dir).mkdir(parents=True, exist_ok=True)
        
        # Create CSV files with headers
        self._init_csv_files()
        
        # Lock for thread safety
        self.lock = threading.Lock()
        
        # Start background thread for periodic export
        self.running = True
        self.export_interval = 60  # seconds
        self.export_thread = threading.Thread(target=self._periodic_export, daemon=True)
        self.export_thread.start()
        
        logger.info(f"Metrics collector initialized with export dir: {self.metrics_dir}")
        logger.info(f"System metrics in: {self.system_dir}")
        logger.info(f"Node metrics in: {self.nodes_dir}")
        logger.info(f"Service metrics in: {self.services_dir}")
    
    def _init_csv_files(self):
        """Initialize CSV files with headers."""
        # Create time series CSV with headers
        csv_path = os.path.join(self.metrics_dir, "time_series.csv")
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(self.time_series_data.keys())
    
    def record_api_call(self, endpoint: str, method: str, latency_ms: float, 
                       status_code: int = 200, client_info: str = None) -> None:
        """Record API call latency and details"""
        with self.lock:
            self.api_calls.append({
                "timestamp": time.time(),
                "endpoint": endpoint,
                "method": method,
                "latency_ms": latency_ms,
                "status_code": status_code,
                "client": client_info
            })
    
    def record_system_snapshot(self, infrastructure: Dict[str, Any]) -> None:
        """Take a snapshot of the current system state"""
        with self.lock:
            # Create a simplified snapshot that's more suitable for time-series analysis
            snapshot = {
                "timestamp": time.time(),
                "edge_nodes": len(infrastructure.get("edge", {}).get("nodes", [])),
                "fog_nodes": len(infrastructure.get("fog", {}).get("nodes", [])),
                "cloud_nodes": len(infrastructure.get("cloud", {}).get("nodes", [])),
                "services_count": len(infrastructure.get("services", [])),
                "resources": {
                    "edge": self._calculate_tier_resources(infrastructure.get("edge", {}).get("nodes", [])),
                    "fog": self._calculate_tier_resources(infrastructure.get("fog", {}).get("nodes", [])),
                    "cloud": self._calculate_tier_resources(infrastructure.get("cloud", {}).get("nodes", []))
                }
            }
            
            self.system_snapshots.append(snapshot)
    
    def _calculate_tier_resources(self, nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate resource totals and usage for a tier"""
        result = {
            "cores_total": 0,
            "cores_used": 0,
            "memory_total": 0,
            "memory_used": 0,
            "storage_total": 0,
            "storage_used": 0
        }
        
        for node in nodes:
            if node.get("status") == "online":
                # Add up resources
                result["cores_total"] += node.get("cores", {}).get("total", 0)
                result["cores_used"] += node.get("cores", {}).get("used", 0)
                result["memory_total"] += node.get("memory", {}).get("total", 0)
                result["memory_used"] += node.get("memory", {}).get("used", 0)
                result["storage_total"] += node.get("storage", {}).get("total", 0)
                result["storage_used"] += node.get("storage", {}).get("used", 0)
        
        return result
    
    def record_service_operation(self, operation: str, service_id: str, 
                              service_type: str, tier: str, 
                              node_id: str, result: str) -> None:
        """Record service operations (deploy, remove, etc.)"""
        with self.lock:
            self.service_operations.append({
                "timestamp": time.time(),
                "operation": operation,
                "service_id": service_id,
                "service_type": service_type,
                "tier": tier,
                "node_id": node_id,
                "result": result
            })
    
    def record_resource_utilization(self, infrastructure: Dict[str, Any]) -> None:
        """Record detailed resource utilization"""
        with self.lock:
            # Record node-level utilization
            for tier in ["edge", "fog", "cloud"]:
                if tier in infrastructure:
                    for node in infrastructure[tier].get("nodes", []):
                        if node.get("status") == "online":
                            self.resource_utilization.append({
                                "timestamp": time.time(),
                                "tier": tier,
                                "node_id": node.get("id"),
                                "cores_utilization": node.get("cores", {}).get("used", 0) / max(node.get("cores", {}).get("total", 1), 1),
                                "memory_utilization": node.get("memory", {}).get("used", 0) / max(node.get("memory", {}).get("total", 1), 1),
                                "storage_utilization": node.get("storage", {}).get("used", 0) / max(node.get("storage", {}).get("total", 1), 1)
                            })
    
    def record_network_metrics(self, network_metrics: Dict[str, Any]) -> None:
        """Record network metrics between tiers"""
        with self.lock:
            self.network_metrics.append({
                "timestamp": time.time(),
                "edge_to_fog_latency_ms": network_metrics.get("edge_to_fog_latency_ms", 0),
                "fog_to_cloud_latency_ms": network_metrics.get("fog_to_cloud_latency_ms", 0)
            })
    
    def export_metrics(self) -> None:
        """Export all metrics to files"""
        with self.lock:
            # Export API calls
            api_calls_file = os.path.join(self.metrics_dir, "api_calls.json")
            with open(api_calls_file, 'w') as f:
                json.dump(self.api_calls, f, indent=2)
            
            # Export system snapshots
            snapshots_file = os.path.join(self.metrics_dir, "system_snapshots.json")
            with open(snapshots_file, 'w') as f:
                json.dump(self.system_snapshots, f, indent=2)
            
            # Export service operations
            ops_file = os.path.join(self.metrics_dir, "service_operations.json")
            with open(ops_file, 'w') as f:
                json.dump(self.service_operations, f, indent=2)
            
            # Export resource utilization
            util_file = os.path.join(self.metrics_dir, "resource_utilization.json")
            with open(util_file, 'w') as f:
                json.dump(self.resource_utilization, f, indent=2)
            
            # Export network metrics
            network_file = os.path.join(self.metrics_dir, "network_metrics.json")
            with open(network_file, 'w') as f:
                json.dump(self.network_metrics, f, indent=2)
            
            # Export time series data as CSV
            if self.time_series_data["timestamp"]:
                try:
                    # Create a copy without the nested dictionaries
                    time_series_flat = {k: v for k, v in self.time_series_data.items() 
                                      if not isinstance(v, dict)}
                    
                    # Convert to DataFrame for easier analysis
                    df = pd.DataFrame(time_series_flat)
                    csv_path = os.path.join(self.metrics_dir, "time_series_full.csv")
                    df.to_csv(csv_path, index=False)
                    logger.info(f"Exported time series data to {csv_path}")
                except Exception as e:
                    logger.warning(f"Could not export time series to CSV: {str(e)}")
            
            # Export latest metrics summary
            latest_metrics = {
                "timestamp": time.time(),
                "data_points": len(self.time_series_data["timestamp"]),
                "latest_metrics": {k: v[-1] if isinstance(v, list) and v else None 
                                 for k, v in self.time_series_data.items() 
                                 if not isinstance(v, dict)}
            }
            
            with open(os.path.join(self.metrics_dir, "latest_metrics.json"), 'w') as f:
                json.dump(latest_metrics, f, indent=2)
            
            # Create symlinks to the latest metrics directories
            latest_base = os.path.dirname(self.metrics_dir)
            for src_dir, name in [
                (self.system_dir, "latest_system"),
                (self.nodes_dir, "latest_nodes"),
                (self.services_dir, "latest_services")
            ]:
                link_path = os.path.join(latest_base, name)
                try:
                    # Check if it exists and is a symlink
                    if os.path.islink(link_path):
                        os.unlink(link_path)
                    # Also remove if it's a regular file or directory
                    elif os.path.exists(link_path):
                        if os.path.isdir(link_path):
                            import shutil
                            shutil.rmtree(link_path)  # Remove directory and contents
                        else:
                            os.remove(link_path)
                    # Create the symlink
                    os.symlink(src_dir, link_path, target_is_directory=True)
                except Exception as e:
                    logger.warning(f"Could not create symlink to {name}: {str(e)}")
    
    def _periodic_export(self) -> None:
        """Periodically export metrics in the background"""
        while self.running:
            time.sleep(self.export_interval)
            try:
                self.export_metrics()
                logger.debug(f"Exported metrics to {self.metrics_dir}")
            except Exception as e:
                logger.error(f"Error exporting metrics: {str(e)}")
    
    def shutdown(self) -> None:
        """Shutdown the metrics collector"""
        self.running = False
        if self.export_thread.is_alive():
            self.export_thread.join(timeout=2.0)
        
        # Export final metrics
        try:
            self.export_metrics()
            logger.info(f"Final metrics exported to {self.metrics_dir}")
        except Exception as e:
            logger.error(f"Error exporting final metrics: {str(e)}")

    def collect_metrics(self, infrastructure: Dict[str, Any]) -> Dict[str, Any]:
        """
        Collect metrics from the current infrastructure state.
        
        Args:
            infrastructure: Current infrastructure state
            
        Returns:
            Dictionary with collected metrics
        """
        # Take a snapshot and record utilization for historical tracking
        self.record_system_snapshot(infrastructure)
        self.record_resource_utilization(infrastructure)
        
        # Create and return current metrics
        metrics = {
            "timestamp": time.time(),
            "edge": self._calculate_tier_metrics(infrastructure.get("edge", {}).get("nodes", [])),
            "fog": self._calculate_tier_metrics(infrastructure.get("fog", {}).get("nodes", [])),
            "cloud": self._calculate_tier_metrics(infrastructure.get("cloud", {}).get("nodes", [])),
            "services": self._calculate_service_metrics(infrastructure.get("services", [])),
            "network": {
                "edge_to_fog_latency_ms": 15,  # Default values
                "fog_to_cloud_latency_ms": 50
            }
        }
        
        return metrics

    def _calculate_tier_metrics(self, nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate metrics for a tier"""
        # Use existing tier resource calculation and add more metrics
        resources = self._calculate_tier_resources(nodes)
        
        # Calculate energy metrics
        total_current_watts = 0
        total_cumulative_kwh = 0
        
        for node in nodes:
            if node.get("status") == "online" and "energy" in node:
                total_current_watts += node["energy"].get("current_watts", 0)
                total_cumulative_kwh += node["energy"].get("cumulative_kwh", 0)
        
        return {
            "nodes": len(nodes),
            "online_nodes": sum(1 for n in nodes if n.get("status") == "online"),
            "offline_nodes": sum(1 for n in nodes if n.get("status") != "online"),
            "cores_usage": resources["cores_used"] / max(resources["cores_total"], 1),
            "memory_usage": resources["memory_used"] / max(resources["memory_total"], 1),
            "storage_usage": resources["storage_used"] / max(resources["storage_total"], 1),
            "resources": resources,
            "energy": {
                "current_watts": total_current_watts,
                "cumulative_kwh": total_cumulative_kwh
            }
        }

    def _calculate_service_metrics(self, services: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Calculate metrics for services"""
        service_metrics = {}
        
        for service in services:
            service_id = service.get("id", "unknown")
            service_metrics[service_id] = {
                "type": service.get("type", "unknown"),
                "status": service.get("status", "unknown"),
                "placement": service.get("placement", {}),
                "resources": service.get("resources", {}),
                "metrics": service.get("metrics", {})
            }
        
        return service_metrics

    def update_time_series(self, infrastructure: Dict[str, Any], network_metrics: Dict[str, Any]):
        """Update time series data for plotting with detailed per-node metrics."""
        now = time.time()
        
        # Calculate tier utilization (keep this for aggregates)
        edge_util = self._calculate_tier_utilization(infrastructure.get("edge", {}).get("nodes", []))
        fog_util = self._calculate_tier_utilization(infrastructure.get("fog", {}).get("nodes", []))
        cloud_util = self._calculate_tier_utilization(infrastructure.get("cloud", {}).get("nodes", []))
        
        # Update time series data
        self.time_series_data["timestamp"].append(now)
        self.time_series_data["edge_cores_util"].append(edge_util["cores"])
        self.time_series_data["edge_memory_util"].append(edge_util["memory"])
        self.time_series_data["fog_cores_util"].append(fog_util["cores"])
        self.time_series_data["fog_memory_util"].append(fog_util["memory"])
        self.time_series_data["cloud_cores_util"].append(cloud_util["cores"])
        self.time_series_data["cloud_memory_util"].append(cloud_util["memory"])
        self.time_series_data["edge_to_fog_latency"].append(network_metrics.get("edge_to_fog_latency_ms", 0))
        self.time_series_data["fog_to_cloud_latency"].append(network_metrics.get("fog_to_cloud_latency_ms", 0))
        
        # Add detailed per-node metrics
        for tier in ["edge", "fog", "cloud"]:
            for node in infrastructure.get(tier, {}).get("nodes", []):
                node_id = node.get("id")
                if not node_id:
                    continue
                    
                # Initialize node data structure if it doesn't exist
                if node_id not in self.time_series_data["nodes"]:
                    self.time_series_data["nodes"][node_id] = {
                        "timestamp": [],
                        "cores_total": [],
                        "cores_used": [],
                        "memory_total": [],
                        "memory_used": [],
                        "storage_total": [],
                        "storage_used": [],
                        "status": [],
                        "current_watts": [],
                        "cumulative_kwh": []
                    }
                
                # Record detailed metrics for this node
                node_data = self.time_series_data["nodes"][node_id]
                node_data["timestamp"].append(now)
                node_data["cores_total"].append(node.get("cores", {}).get("total", 0))
                node_data["cores_used"].append(node.get("cores", {}).get("used", 0))
                node_data["memory_total"].append(node.get("memory", {}).get("total", 0))
                node_data["memory_used"].append(node.get("memory", {}).get("used", 0))
                node_data["storage_total"].append(node.get("storage", {}).get("total", 0))
                node_data["storage_used"].append(node.get("storage", {}).get("used", 0))
                node_data["status"].append(node.get("status", "unknown"))
                
                # Add energy metrics
                if "energy" in node:
                    node_data["current_watts"].append(node.get("energy", {}).get("current_watts", 0))
                    node_data["cumulative_kwh"].append(node.get("energy", {}).get("cumulative_kwh", 0))
                else:
                    node_data["current_watts"].append(0)
                    node_data["cumulative_kwh"].append(0)
        
        # Also add service-level metrics tracking
        if "services" not in self.time_series_data:
            self.time_series_data["services"] = {}
        
        for service in infrastructure.get("services", []):
            service_id = service.get("id")
            if not service_id:
                continue
            
            # Initialize service data structure if it doesn't exist
            if service_id not in self.time_series_data["services"]:
                self.time_series_data["services"][service_id] = {
                    "timestamp": [],
                    "status": [],
                    "latency_ms": [],
                    "throughput_rps": [],
                    "error_rate": []
                }
            
            # Record service metrics
            service_data = self.time_series_data["services"][service_id]
            service_data["timestamp"].append(now)
            service_data["status"].append(service.get("status", "unknown"))
            
            # Get service metrics if available
            metrics = service.get("metrics", {})
            service_data["latency_ms"].append(metrics.get("latency_ms", 0))
            service_data["throughput_rps"].append(metrics.get("throughput_rps", 0))
            service_data["error_rate"].append(metrics.get("error_rate", 0))
        
        # Append to CSV file
        self._append_to_csv()

    def _calculate_tier_utilization(self, nodes: List[Dict[str, Any]]) -> Dict[str, float]:
        """Calculate average utilization for a tier."""
        if not nodes:
            return {"cores": 0.0, "memory": 0.0, "storage": 0.0}
        
        cores_total = 0
        cores_used = 0
        memory_total = 0
        memory_used = 0
        storage_total = 0
        storage_used = 0
        
        for node in nodes:
            if node.get("status") == "online":
                cores_total += node.get("cores", {}).get("total", 0)
                cores_used += node.get("cores", {}).get("used", 0)
                memory_total += node.get("memory", {}).get("total", 0)
                memory_used += node.get("memory", {}).get("used", 0)
                storage_total += node.get("storage", {}).get("total", 0)
                storage_used += node.get("storage", {}).get("used", 0)
        
        return {
            "cores": cores_used / max(cores_total, 1),
            "memory": memory_used / max(memory_total, 1),
            "storage": storage_used / max(storage_total, 1)
        }
    
    def _append_to_csv(self):
        """Append the latest data point to the CSV files with improved organization."""
        # Main system overview CSV with tier aggregates
        csv_path = os.path.join(self.system_dir, "overview.csv")
        
        # Create header if file doesn't exist
        if not os.path.exists(csv_path):
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", 
                    "edge_cores_util", "edge_memory_util",
                    "fog_cores_util", "fog_memory_util",
                    "cloud_cores_util", "cloud_memory_util",
                    "edge_to_fog_latency", "fog_to_cloud_latency"
                ])
        
        # Append system overview data
        row = [lst[-1] if lst else None for lst in [
            self.time_series_data["timestamp"],
            self.time_series_data["edge_cores_util"],
            self.time_series_data["edge_memory_util"],
            self.time_series_data["fog_cores_util"],
            self.time_series_data["fog_memory_util"],
            self.time_series_data["cloud_cores_util"],
            self.time_series_data["cloud_memory_util"],
            self.time_series_data["edge_to_fog_latency"],
            self.time_series_data["fog_to_cloud_latency"]
        ]]
        
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)
        
        # Create separate CSVs for each node in the nodes directory
        for node_id, node_data in self.time_series_data["nodes"].items():
            node_csv_path = os.path.join(self.nodes_dir, f"{node_id}.csv")
            
            # Create header if file doesn't exist
            if not os.path.exists(node_csv_path):
                with open(node_csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(node_data.keys())
            
            # Append the latest data
            row = [lst[-1] if lst else None for lst in node_data.values()]
            with open(node_csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)
        
        # Similarly for services in the services directory
        for service_id, service_data in self.time_series_data["services"].items():
            service_csv_path = os.path.join(self.services_dir, f"{service_id}.csv")
            
            # Create header if file doesn't exist
            if not os.path.exists(service_csv_path):
                with open(service_csv_path, 'w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(service_data.keys())
            
            # Append the latest data
            row = [lst[-1] if lst else None for lst in service_data.values()]
            with open(service_csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(row)
        
        # Save network metrics separately for better analysis
        network_csv_path = os.path.join(self.system_dir, "network.csv")
        if not os.path.exists(network_csv_path):
            with open(network_csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "edge_to_fog_latency_ms", "fog_to_cloud_latency_ms"])
        
        # Get latest network data
        timestamp = self.time_series_data["timestamp"][-1] if self.time_series_data["timestamp"] else time.time()
        edge_latency = self.time_series_data["edge_to_fog_latency"][-1] if self.time_series_data["edge_to_fog_latency"] else 0
        cloud_latency = self.time_series_data["fog_to_cloud_latency"][-1] if self.time_series_data["fog_to_cloud_latency"] else 0
        
        with open(network_csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, edge_latency, cloud_latency])

class APILatencyMiddleware:
    """Middleware to track API call latency"""
    
    def __init__(self, app, metrics_collector):
        self.app = app
        self.metrics_collector = metrics_collector
        self.app.before_request(self.before_request)
        self.app.after_request(self.after_request)
    
    def before_request(self):
        from flask import request
        request.start_time = time.time()
    
    def after_request(self, response):
        from flask import request
        if hasattr(request, 'start_time'):
            latency_ms = (time.time() - request.start_time) * 1000
            
            # Record the API call
            self.metrics_collector.record_api_call(
                endpoint=request.endpoint or request.path,
                method=request.method,
                latency_ms=latency_ms,
                status_code=response.status_code,
                client_info=request.remote_addr
            )
        
        return response