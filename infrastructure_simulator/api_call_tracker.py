"""
API Call Tracker for Infrastructure Orchestration Agents

This module provides comprehensive tracking of API calls made by agents to the infrastructure simulator.
Tracks both successful and failed requests with detailed metrics for performance analysis.
"""

import time
import json
import threading
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import requests
from functools import wraps


@dataclass
class APICallRecord:
    """Detailed record of a single API call"""
    timestamp: str
    method: str
    url: str
    status_code: Optional[int]
    success: bool
    response_time_ms: float
    request_data: Optional[Dict]
    response_data: Optional[Dict]
    error_message: Optional[str]
    endpoint_type: str  # 'state', 'deploy', 'migrate', 'scale', 'delete', 'health', 'energy'
    agent_type: str  # 'maestro', 'baseline_react', 'planning', 'infra_action', 'observability'


class APICallTracker:
    """Centralized tracker for all API calls made by agents"""
    
    def __init__(self):
        self.calls: List[APICallRecord] = []
        self._lock = threading.Lock()
        self._session_start = datetime.now().isoformat()
        
    def track_call(self, method: str, url: str, agent_type: str, 
                   request_data: Optional[Dict] = None,
                   response: Optional[requests.Response] = None,
                   error: Optional[Exception] = None,
                   start_time: Optional[float] = None,
                   end_time: Optional[float] = None) -> None:
        """Record an API call with all relevant details"""
        
        with self._lock:
            # Determine endpoint type from URL
            endpoint_type = self._classify_endpoint(url)
            
            # Calculate response time
            if start_time and end_time:
                response_time_ms = (end_time - start_time) * 1000
            else:
                response_time_ms = 0.0
            
            # Extract response data safely
            response_data = None
            status_code = None
            success = False
            error_message = None
            
            if response:
                status_code = response.status_code
                success = 200 <= status_code < 300
                try:
                    response_data = response.json() if response.content else None
                except:
                    response_data = {"raw_content": response.text[:500]}  # Truncate for safety
            
            if error:
                error_message = str(error)
                success = False
            
            record = APICallRecord(
                timestamp=datetime.now().isoformat(),
                method=method.upper(),
                url=url,
                status_code=status_code,
                success=success,
                response_time_ms=response_time_ms,
                request_data=request_data,
                response_data=response_data,
                error_message=error_message,
                endpoint_type=endpoint_type,
                agent_type=agent_type
            )
            
            self.calls.append(record)
    
    def _classify_endpoint(self, url: str) -> str:
        """Classify the API endpoint based on URL"""
        url_lower = url.lower()
        
        if '/state' in url_lower:
            return 'state'
        elif '/deploy' in url_lower:
            return 'deploy'
        elif '/migrate' in url_lower:
            return 'migrate'
        elif '/scale' in url_lower:
            return 'scale'
        elif '/delete' in url_lower or '/remove' in url_lower:
            return 'delete'
        elif '/health' in url_lower:
            return 'health'
        elif '/energy' in url_lower:
            return 'energy'
        elif '/services' in url_lower:
            return 'services'
        else:
            return 'other'
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a comprehensive summary of all API calls"""
        with self._lock:
            if not self.calls:
                return {
                    "total_calls": 0,
                    "successful_calls": 0,
                    "failed_calls": 0,
                    "success_rate": 0.0,
                    "avg_response_time_ms": 0.0,
                    "total_response_time_ms": 0.0,
                    "calls_by_endpoint": {},
                    "calls_by_agent": {},
                    "calls_by_method": {},
                    "session_start": self._session_start
                }
            
            total_calls = len(self.calls)
            successful_calls = sum(1 for call in self.calls if call.success)
            failed_calls = total_calls - successful_calls
            success_rate = successful_calls / total_calls if total_calls > 0 else 0.0
            
            total_response_time = sum(call.response_time_ms for call in self.calls)
            avg_response_time = total_response_time / total_calls if total_calls > 0 else 0.0
            
            # Group by different dimensions
            calls_by_endpoint = {}
            calls_by_agent = {}
            calls_by_method = {}
            
            for call in self.calls:
                # By endpoint type
                if call.endpoint_type not in calls_by_endpoint:
                    calls_by_endpoint[call.endpoint_type] = {
                        "count": 0, "successful": 0, "failed": 0, "avg_response_time_ms": 0.0
                    }
                calls_by_endpoint[call.endpoint_type]["count"] += 1
                if call.success:
                    calls_by_endpoint[call.endpoint_type]["successful"] += 1
                else:
                    calls_by_endpoint[call.endpoint_type]["failed"] += 1
                
                # By agent type
                if call.agent_type not in calls_by_agent:
                    calls_by_agent[call.agent_type] = {
                        "count": 0, "successful": 0, "failed": 0, "avg_response_time_ms": 0.0
                    }
                calls_by_agent[call.agent_type]["count"] += 1
                if call.success:
                    calls_by_agent[call.agent_type]["successful"] += 1
                else:
                    calls_by_agent[call.agent_type]["failed"] += 1
                
                # By HTTP method
                if call.method not in calls_by_method:
                    calls_by_method[call.method] = {
                        "count": 0, "successful": 0, "failed": 0, "avg_response_time_ms": 0.0
                    }
                calls_by_method[call.method]["count"] += 1
                if call.success:
                    calls_by_method[call.method]["successful"] += 1
                else:
                    calls_by_method[call.method]["failed"] += 1
            
            # Calculate average response times for each group
            for endpoint_stats in calls_by_endpoint.values():
                endpoint_calls = [call for call in self.calls if call.endpoint_type == endpoint_stats.get("endpoint")]
                if endpoint_calls:
                    endpoint_stats["avg_response_time_ms"] = sum(call.response_time_ms for call in endpoint_calls) / len(endpoint_calls)
            
            for agent_stats in calls_by_agent.values():
                agent_calls = [call for call in self.calls if call.agent_type == agent_stats.get("agent")]
                if agent_calls:
                    agent_stats["avg_response_time_ms"] = sum(call.response_time_ms for call in agent_calls) / len(agent_calls)
            
            for method_stats in calls_by_method.values():
                method_calls = [call for call in self.calls if call.method == method_stats.get("method")]
                if method_calls:
                    method_stats["avg_response_time_ms"] = sum(call.response_time_ms for call in method_calls) / len(method_calls)
            
            return {
                "total_calls": total_calls,
                "successful_calls": successful_calls,
                "failed_calls": failed_calls,
                "success_rate": success_rate,
                "avg_response_time_ms": avg_response_time,
                "total_response_time_ms": total_response_time,
                "calls_by_endpoint": calls_by_endpoint,
                "calls_by_agent": calls_by_agent,
                "calls_by_method": calls_by_method,
                "session_start": self._session_start
            }
    
    def get_detailed_calls(self) -> List[Dict[str, Any]]:
        """Get all call records as dictionaries"""
        with self._lock:
            return [asdict(call) for call in self.calls]
    
    def clear(self) -> None:
        """Clear all recorded calls"""
        with self._lock:
            self.calls.clear()
            self._session_start = datetime.now().isoformat()
    
    def save_to_file(self, filepath: str) -> None:
        """Save all call records to a JSON file"""
        data = {
            "summary": self.get_summary(),
            "detailed_calls": self.get_detailed_calls()
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_from_file(self, filepath: str) -> None:
        """Load call records from a JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        with self._lock:
            self.calls.clear()
            for call_data in data.get("detailed_calls", []):
                record = APICallRecord(**call_data)
                self.calls.append(record)


# Global tracker instance
_global_tracker = APICallTracker()


def get_tracker() -> APICallTracker:
    """Get the global API call tracker instance"""
    return _global_tracker


def tracked_request(agent_type: str):
    """Decorator to automatically track API calls made by agents"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Extract request details
            method = func.__name__.replace('requests_', '').upper()
            if len(args) > 0:
                url = args[0]
            else:
                url = kwargs.get('url', 'unknown')
            
            request_data = kwargs.get('json', kwargs.get('data', None))
            
            start_time = time.time()
            
            try:
                response = func(*args, **kwargs)
                end_time = time.time()
                
                _global_tracker.track_call(
                    method=method,
                    url=url,
                    agent_type=agent_type,
                    request_data=request_data,
                    response=response,
                    start_time=start_time,
                    end_time=end_time
                )
                
                return response
                
            except Exception as e:
                end_time = time.time()
                
                _global_tracker.track_call(
                    method=method,
                    url=url,
                    agent_type=agent_type,
                    request_data=request_data,
                    error=e,
                    start_time=start_time,
                    end_time=end_time
                )
                
                raise e
        
        return wrapper
    return decorator


def track_manual_call(method: str, url: str, agent_type: str, 
                     request_data: Optional[Dict] = None,
                     response: Optional[requests.Response] = None,
                     error: Optional[Exception] = None,
                     response_time_ms: Optional[float] = None) -> None:
    """Manually track an API call"""
    _global_tracker.track_call(
        method=method,
        url=url,
        agent_type=agent_type,
        request_data=request_data,
        response=response,
        error=error,
        start_time=None,
        end_time=None
    ) 