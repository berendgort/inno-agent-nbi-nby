import re
import os
import logging
import time
from typing import Dict, Any, Optional, Union

logger = logging.getLogger("MAESTRO.SimpleIntentAgent.Utils")

def create_error_response(error_msg: str, error_type: str, start_time: float) -> Dict[str, Any]:
    """Create a standardized error response dictionary."""
    return {
        "success": False,
        "error": error_msg,
        "error_type": error_type,
        "processing_time": time.time() - start_time
    }

def normalize_service_type(service_type: str) -> str:
    """Normalize service type to a consistent format."""
    if not service_type:
        return "nginx"  # Default fallback
    
    service_type = service_type.lower()
    
    # Map generic service types to specific implementations
    if service_type == "database" or service_type == "db":
        return "mysql"
    elif service_type == "web" or service_type == "webserver":
        return "nginx"
    elif service_type == "queue" or service_type == "message queue":
        return "rabbitmq"
    elif service_type == "cache":
        return "redis"
    
    return service_type