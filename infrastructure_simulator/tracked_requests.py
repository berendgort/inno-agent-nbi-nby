"""
Tracked Requests Module
======================

This module provides wrapped HTTP request methods that automatically track
API calls made by agents to the infrastructure simulator.
"""

import requests as _requests
import time
from typing import Optional, Dict, Any, Union
from api_call_tracker import get_tracker


def _track_request(method: str, url: str, agent_type: str, **kwargs):
    """Helper function to track a request and return the response"""
    tracker = get_tracker()
    
    # Extract request data
    request_data = kwargs.get('json', kwargs.get('data', None))
    
    start_time = time.time()
    response = None
    error = None
    
    try:
        # Make the actual request
        if method.upper() == 'GET':
            response = _requests.get(url, **kwargs)
        elif method.upper() == 'POST':
            response = _requests.post(url, **kwargs)
        elif method.upper() == 'PUT':
            response = _requests.put(url, **kwargs)
        elif method.upper() == 'DELETE':
            response = _requests.delete(url, **kwargs)
        elif method.upper() == 'PATCH':
            response = _requests.patch(url, **kwargs)
        elif method.upper() == 'HEAD':
            response = _requests.head(url, **kwargs)
        else:
            response = _requests.request(method, url, **kwargs)
        
        end_time = time.time()
        
        # Track the successful call
        tracker.track_call(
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
        
        # Track the failed call
        tracker.track_call(
            method=method,
            url=url,
            agent_type=agent_type,
            request_data=request_data,
            error=e,
            start_time=start_time,
            end_time=end_time
        )
        
        # Re-raise the exception
        raise e


class TrackedRequests:
    """Requests wrapper that automatically tracks all API calls"""
    
    def __init__(self, agent_type: str):
        self.agent_type = agent_type
        self.tracker = get_tracker()
    
    def get(self, url: str, **kwargs):
        """Tracked GET request"""
        return _track_request('GET', url, self.agent_type, **kwargs)
    
    def post(self, url: str, **kwargs):
        """Tracked POST request"""
        return _track_request('POST', url, self.agent_type, **kwargs)
    
    def put(self, url: str, **kwargs):
        """Tracked PUT request"""
        return _track_request('PUT', url, self.agent_type, **kwargs)
    
    def delete(self, url: str, **kwargs):
        """Tracked DELETE request"""
        return _track_request('DELETE', url, self.agent_type, **kwargs)
    
    def patch(self, url: str, **kwargs):
        """Tracked PATCH request"""
        return _track_request('PATCH', url, self.agent_type, **kwargs)
    
    def head(self, url: str, **kwargs):
        """Tracked HEAD request"""
        return _track_request('HEAD', url, self.agent_type, **kwargs)
    
    def request(self, method: str, url: str, **kwargs):
        """Tracked generic request"""
        return _track_request(method, url, self.agent_type, **kwargs)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get API call summary from the tracker."""
        return self.tracker.get_summary()
    
    def get_detailed_calls(self) -> list:
        """Get detailed call records from the tracker."""
        return self.tracker.get_detailed_calls()
    
    def clear_records(self):
        """Clear all tracking records."""
        self.tracker.clear_records()


# Convenience functions for different agent types
def get_maestro_requests():
    """Get tracked requests instance for maestro agent"""
    return TrackedRequests('maestro')

def get_baseline_react_requests():
    """Get tracked requests instance for baseline react agent"""
    return TrackedRequests('baseline_react')

def get_planning_requests():
    """Get tracked requests instance for planning agent"""
    return TrackedRequests('planning')

def get_infra_action_requests():
    """Get tracked requests instance for infra action agent"""
    return TrackedRequests('infra_action')

def get_observability_requests():
    """Get tracked requests instance for observability agent"""
    return TrackedRequests('observability')


# Direct function alternatives for quick replacement
def tracked_get(url: str, agent_type: str, **kwargs):
    """Direct tracked GET function"""
    return _track_request('GET', url, agent_type, **kwargs)

def tracked_post(url: str, agent_type: str, **kwargs):
    """Direct tracked POST function"""
    return _track_request('POST', url, agent_type, **kwargs)

def tracked_put(url: str, agent_type: str, **kwargs):
    """Direct tracked PUT function"""
    return _track_request('PUT', url, agent_type, **kwargs)

def tracked_delete(url: str, agent_type: str, **kwargs):
    """Direct tracked DELETE function"""
    return _track_request('DELETE', url, agent_type, **kwargs) 