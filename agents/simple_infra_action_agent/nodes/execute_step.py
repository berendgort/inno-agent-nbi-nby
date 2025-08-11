import logging
import time
import json
import traceback
import requests
import os
from typing import Dict, Any, List, Optional, Tuple

from agents.infra_action_agent.state import InfraActionState
from agents.agent_utils import parse_resource_value

# Configure logging
logger = logging.getLogger("MAESTRO.InfraActionAgent.ExecuteStep")

# Get simulator URL from environment or use default
SIMULATOR_URL = os.getenv("SIMULATOR_URL", "http://localhost:8004")

async def execute_step(state: InfraActionState, llm) -> InfraActionState:
    """
    Execute the next step in the orchestration plan.
    Enhanced to properly detect API failures and trigger ReAct fallback only when needed.
    
    Args:
        state: Current execution state
        llm: The language model
        
    Returns:
        Updated state with step execution result
    """
    
    try:
        logger.info("🚀 Executing next orchestration step")
        
        # Check for error states from previous nodes
        if hasattr(state, "error") and state.error:
            logger.info(f"❌ Error detected, routing to error handler")
            return InfraActionState(**{
                **state.model_dump(),
                "current_step": "error_handler"
            })
        
        # Check if we have remaining steps to execute
        if not state.remaining_steps:
            logger.info("No remaining steps to execute")
            return InfraActionState(**{
                **state.model_dump(),
                "current_step": "check_complete"
            })
        
        # Get the next step to execute
        current_step = state.remaining_steps[0]
        step_number = getattr(current_step, 'step_number', len(state.past_steps) + 1)
        
        # Validate step structure
        if not isinstance(current_step, dict) and not hasattr(current_step, '__dict__'):
            error_msg = f"Step execution failed: Invalid step format for step {step_number}"
            logger.error(f"❌ {error_msg}")
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        logger.info(f"Executing step {step_number}: {current_step}")
        
        # Add reasoning step for execution
        reasoning_step = {
            "step": len(state.all_reasoning_steps) + 1,
            "focus": f"Executing Step {step_number}",
            "details": f"Executing orchestration step: {json.dumps(current_step.__dict__ if hasattr(current_step, '__dict__') else current_step, indent=2)}"
        }
        state.all_reasoning_steps.append(reasoning_step)
        
        # Execute the step and handle API failures
        try:
            step_result, api_failure = await _execute_single_step(current_step, state)
        except Exception as e:
            # Categorize execution errors
            error_category = _categorize_execution_error(e)
            error_msg = f"{error_category} during step {step_number}: {str(e)}"
            logger.error(f"❌ {error_msg}")
            logger.error(traceback.format_exc())
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Check if we encountered an API failure
        if api_failure:
            logger.warning(f"🔥 API failure detected during step {step_number}: {step_result.get('error', 'Unknown API error')}")
            
            # Check if this is the same step failing again or a new step
            current_failed_step = current_step.__dict__ if hasattr(current_step, '__dict__') else current_step
            previous_failed_step = getattr(state, 'failed_step', None)
            
            # If it's the same step failing again, increment attempt counter
            if (previous_failed_step and 
                previous_failed_step.get('step_number') == current_failed_step.get('step_number')):
                # Same step failing again, keep the existing attempt counter (will be incremented in routing)
                pass
            else:
                # New step failing, reset attempt counter
                state.fallback_attempts = 0
            
            # Set the failed step and error context for fallback
            state.failed_step = current_failed_step
            state.last_error = step_result.get('error', 'API failure during step execution')
            state.fallback_needed = True
            
            # Add reasoning step for API failure
            current_attempts = getattr(state, 'fallback_attempts', 0)
            max_attempts = getattr(state, 'max_fallback_attempts', 3)
            failure_reasoning = {
                "step": len(state.all_reasoning_steps) + 1,
                "focus": "API Failure Detected",
                "details": f"API failure in step {step_number}: {state.last_error}. Will attempt ReAct fallback (attempt {current_attempts + 1}/{max_attempts})."
            }
            state.all_reasoning_steps.append(failure_reasoning)
            
            logger.info("🔄 Triggering ReAct fallback due to API failure")
            return InfraActionState(**{
                **state.model_dump(),
                "current_step": "react_fallback"
            })
        
        # Validate step result
        if not isinstance(step_result, dict):
            error_msg = f"Step execution failed: Invalid result format from step {step_number}"
            logger.error(f"❌ {error_msg}")
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Store the result
        state.results[step_number] = step_result
        
        # Move the step from remaining to past
        state.past_steps.append((current_step, step_result))
        state.remaining_steps = state.remaining_steps[1:]
        
        # Log the result
        if step_result.get("success"):
            logger.info(f"✅ Step {step_number} completed successfully")
        else:
            logger.warning(f"⚠️ Step {step_number} failed: {step_result.get('message', 'Unknown error')}")
        
        # Add reasoning step for completion
        completion_reasoning = {
            "step": len(state.all_reasoning_steps) + 1,
            "focus": f"Step {step_number} Result",
            "details": f"Step completed with result: {step_result.get('message', 'No message')}"
        }
        state.all_reasoning_steps.append(completion_reasoning)
        
        # Return updated state with proper current_step
        return InfraActionState(**{
            **state.model_dump(),
            "current_step": "check_complete"
        })
        
    except Exception as e:
        # Enhanced error categorization for top-level exceptions
        error_category = _categorize_execution_error(e)
        error_msg = f"{error_category} in orchestration execution: {str(e)}"
        logger.error(f"❌ {error_msg}")
        logger.error(traceback.format_exc())
        
        # Ensure current_step is set for error path
        return InfraActionState(**{
            **state.model_dump(),
            "error": error_msg,
            "current_step": "error_handler"
        })

async def _execute_single_step(step, state: InfraActionState) -> Tuple[Dict[str, Any], bool]:
    """
    Execute a single orchestration step and detect API failures.
    
    Args:
        step: The orchestration step to execute
        state: Current execution state
        
    Returns:
        Tuple of (step_result, is_api_failure)
    """
    
    try:
        # Extract step details
        if hasattr(step, '__dict__'):
            step_dict = step.__dict__
        else:
            step_dict = step if isinstance(step, dict) else {}
        
        action = step_dict.get("action", "unknown")
        service_id = step_dict.get("service_id", "unknown")
        
        logger.info(f"Executing {action} for service {service_id}")
        
        # Get simulator URL from state or use default
        simulator_url = getattr(state, 'simulator_url', "http://localhost:8004")
        
        # Execute different actions based on the step type
        if action == "deploy":
            return await _execute_deploy_step(step_dict, simulator_url)
        elif action == "migrate":
            return await _execute_migrate_step(step_dict, simulator_url)
        elif action == "scale":
            return await _execute_scale_step(step_dict, simulator_url)
        elif action == "delete":
            return await _execute_delete_step(step_dict, simulator_url)
        elif action == "update_node_status":
            return await _execute_node_status_step(step_dict, simulator_url)
        elif action in ["set_low_power", "low_power"]:
            return await _execute_set_low_power_step(step_dict, simulator_url)
        else:
            logger.warning(f"Unknown action type: {action}")
            return {
                "success": False,
                "message": f"Unknown action type: {action}",
                "action": action,
                "service_id": service_id
            }, False
            
    except Exception as e:
        logger.error(f"Error executing step: {str(e)}")
        return {
            "success": False,
            "message": f"Error executing step: {str(e)}",
            "error": str(e)
        }, False

async def _execute_deploy_step(step_dict: Dict[str, Any], simulator_url: str) -> Tuple[Dict[str, Any], bool]:
    """Execute a deployment step with API failure detection"""
    try:
        service_id = step_dict.get("service_id", "unknown")
        node_id = step_dict.get("node_id", step_dict.get("target_node", "unknown"))
        resources = step_dict.get("resources", {})
        
        # Extract resource requirements using unified resource parser - SIMULATOR COMPATIBLE!
        cores = parse_resource_value(resources.get("cores", resources.get("cpu_cores", resources.get("cpu", 1.0))), resource_type="cpu")
        memory = parse_resource_value(resources.get("memory", 0.128), resource_type="memory")
        storage = parse_resource_value(resources.get("storage", 0.512), resource_type="storage")
        
        # Infer tier from node_id
        tier = "cloud"  # default
        if "-" in node_id:
            tier_part = node_id.split("-")[0]
            if tier_part in ["edge", "fog", "cloud"]:
                tier = tier_part
        
        # Infer service type from service_id
        service_type = "web"  # default
        if "database" in service_id.lower() or "db" in service_id.lower():
            service_type = "database"
        elif "api" in service_id.lower():
            service_type = "api"
        
        # Construct deployment plan
        deployment_plan = {
            "service_config": {
                "service_type": service_type,
                "resources": {
                    "cores": cores,
                    "memory": memory,
                    "storage": storage
                }
            },
            "placement_info": {
                "tier": tier,
                "node_id": node_id,
                "service_id": service_id
            }
        }
        
        # Make API call with timeout and error handling
        response = requests.post(
            f"{simulator_url}/deploy",
            json=deployment_plan,
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get('success'):
            return {
                "success": True,
                "message": f"Service {service_id} deployed successfully on {node_id}",
                "service_id": service_id,
                "node_id": node_id,
                "action": "deploy"
            }, False
        else:
            # This is a logical error, not an API failure
            error_msg = result.get('error', result.get('message', 'Deployment failed'))
            return {
                "success": False,
                "message": f"Deployment failed: {error_msg}",
                "service_id": service_id,
                "action": "deploy"
            }, False
            
    except (requests.exceptions.ConnectionError, 
            requests.exceptions.Timeout, 
            requests.exceptions.HTTPError) as e:
        # These are API failures - trigger fallback
        logger.warning(f"API failure during deployment: {str(e)}")
        return {
            "success": False,
            "message": f"API failure during deployment: {str(e)}",
            "error": str(e),
            "service_id": step_dict.get("service_id", "unknown"),
            "action": "deploy"
        }, True
        
    except Exception as e:
        # Unexpected error - not an API failure
        logger.error(f"Unexpected error during deployment: {str(e)}")
        return {
            "success": False,
            "message": f"Unexpected error during deployment: {str(e)}",
            "error": str(e),
            "service_id": step_dict.get("service_id", "unknown"),
            "action": "deploy"
        }, False

async def _execute_migrate_step(step_dict: Dict[str, Any], simulator_url: str) -> Tuple[Dict[str, Any], bool]:
    """Execute a migration step with API failure detection"""
    try:
        service_id = step_dict.get("service_id", "unknown")
        target_node = step_dict.get("target_node", step_dict.get("node_id", "unknown"))
        
        # Make API call with timeout and error handling
        response = requests.post(
            f"{simulator_url}/service/{service_id}/migrate",
            json={"target_node": target_node},
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get('success'):
            return {
                "success": True,
                "message": f"Service {service_id} migrated to {target_node} successfully",
                "service_id": service_id,
                "target_node": target_node,
                "action": "migrate"
            }, False
        else:
            # This is a logical error, not an API failure
            error_msg = result.get('error', result.get('message', 'Migration failed'))
            return {
                "success": False,
                "message": f"Migration failed: {error_msg}",
                "service_id": service_id,
                "action": "migrate"
            }, False
            
    except (requests.exceptions.ConnectionError, 
            requests.exceptions.Timeout, 
            requests.exceptions.HTTPError) as e:
        # These are API failures - trigger fallback
        logger.warning(f"API failure during migration: {str(e)}")
        return {
            "success": False,
            "message": f"API failure during migration: {str(e)}",
            "error": str(e),
            "service_id": step_dict.get("service_id", "unknown"),
            "action": "migrate"
        }, True
        
    except Exception as e:
        # Unexpected error - not an API failure
        logger.error(f"Unexpected error during migration: {str(e)}")
        return {
            "success": False,
            "message": f"Unexpected error during migration: {str(e)}",
            "error": str(e),
            "service_id": step_dict.get("service_id", "unknown"),
            "action": "migrate"
        }, False

async def _execute_scale_step(step_dict: Dict[str, Any], simulator_url: str) -> Tuple[Dict[str, Any], bool]:
    """Execute a scaling step with API failure detection"""
    try:
        service_id = step_dict.get("service_id", "unknown")
        resources = step_dict.get("resources", {})
        
        # Extract new resource requirements using unified resource parser - SIMULATOR COMPATIBLE!
        cores = parse_resource_value(resources.get("cores", resources.get("cpu_cores", resources.get("cpu", 1.0))), resource_type="cpu")
        # Ensure cores is numeric for calculations
        cores_numeric = float(cores) if isinstance(cores, (int, float, str)) and str(cores).replace('.', '').isdigit() else 1.0
        memory = parse_resource_value(resources.get("memory", max(0.128, cores_numeric * 0.1)), resource_type="memory")
        storage = parse_resource_value(resources.get("storage", max(0.512, cores_numeric * 0.25)), resource_type="storage")
        
        resource_update = {
            "resources": {
                "cores": cores,
                "memory": memory,
                "storage": storage
            }
        }
        
        # Make API call with timeout and error handling
        response = requests.put(
            f"{simulator_url}/services/{service_id}/scale",
            json=resource_update,
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get('success'):
            return {
                "success": True,
                "message": f"Service {service_id} scaled successfully to {cores} cores",
                "service_id": service_id,
                "cores": cores,
                "action": "scale"
            }, False
        else:
            # This is a logical error, not an API failure
            error_msg = result.get('error', result.get('message', 'Scaling failed'))
            return {
                "success": False,
                "message": f"Scaling failed: {error_msg}",
                "service_id": service_id,
                "action": "scale"
            }, False
            
    except (requests.exceptions.ConnectionError, 
            requests.exceptions.Timeout, 
            requests.exceptions.HTTPError) as e:
        # These are API failures - trigger fallback
        logger.warning(f"API failure during scaling: {str(e)}")
        return {
            "success": False,
            "message": f"API failure during scaling: {str(e)}",
            "error": str(e),
            "service_id": step_dict.get("service_id", "unknown"),
            "action": "scale"
        }, True
        
    except Exception as e:
        # Unexpected error - not an API failure
        logger.error(f"Unexpected error during scaling: {str(e)}")
        return {
            "success": False,
            "message": f"Unexpected error during scaling: {str(e)}",
            "error": str(e),
            "service_id": step_dict.get("service_id", "unknown"),
            "action": "scale"
        }, False

async def _execute_delete_step(step_dict: Dict[str, Any], simulator_url: str) -> Tuple[Dict[str, Any], bool]:
    """Execute a deletion step with API failure detection"""
    try:
        service_id = step_dict.get("service_id", "unknown")
        
        # Make API call with timeout and error handling
        response = requests.delete(
            f"{simulator_url}/services/{service_id}",
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get('success'):
            return {
                "success": True,
                "message": f"Service {service_id} deleted successfully",
                "service_id": service_id,
                "action": "delete"
            }, False
        else:
            # This is a logical error, not an API failure
            error_msg = result.get('error', result.get('message', 'Deletion failed'))
            return {
                "success": False,
                "message": f"Deletion failed: {error_msg}",
                "service_id": service_id,
                "action": "delete"
            }, False
            
    except (requests.exceptions.ConnectionError, 
            requests.exceptions.Timeout, 
            requests.exceptions.HTTPError) as e:
        # These are API failures - trigger fallback
        logger.warning(f"API failure during deletion: {str(e)}")
        return {
            "success": False,
            "message": f"API failure during deletion: {str(e)}",
            "error": str(e),
            "service_id": step_dict.get("service_id", "unknown"),
            "action": "delete"
        }, True
        
    except Exception as e:
        # Unexpected error - not an API failure
        logger.error(f"Unexpected error during deletion: {str(e)}")
        return {
            "success": False,
            "message": f"Unexpected error during deletion: {str(e)}",
            "error": str(e),
            "service_id": step_dict.get("service_id", "unknown"),
            "action": "delete"
        }, False

async def _execute_node_status_step(step_dict: Dict[str, Any], simulator_url: str) -> Tuple[Dict[str, Any], bool]:
    """Execute a node status update step with API failure detection"""
    try:
        node_id = step_dict.get("node_id", "unknown")
        status = step_dict.get("status", "online")
        
        # Prepare the request payload
        payload = {
            "status": status
        }
        
        # Make API call with timeout and error handling
        response = requests.put(
            f"{simulator_url}/node/{node_id}/status",
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get('success'):
            return {
                "success": True,
                "message": f"Node {node_id} status updated to {status} successfully",
                "node_id": node_id,
                "status": status,
                "action": "update_node_status"
            }, False
        else:
            # This is a logical error, not an API failure
            error_msg = result.get('error', result.get('message', 'Status update failed'))
            return {
                "success": False,
                "message": f"Status update failed: {error_msg}",
                "node_id": node_id,
                "action": "update_node_status"
            }, False
            
    except (requests.exceptions.ConnectionError, 
            requests.exceptions.Timeout, 
            requests.exceptions.HTTPError) as e:
        # These are API failures - trigger fallback
        logger.warning(f"API failure during node status update: {str(e)}")
        return {
            "success": False,
            "message": f"API failure during node status update: {str(e)}",
            "error": str(e),
            "node_id": step_dict.get("node_id", "unknown"),
            "action": "update_node_status"
        }, True
        
    except Exception as e:
        # Unexpected error - not an API failure
        logger.error(f"Unexpected error during node status update: {str(e)}")
        return {
            "success": False,
            "message": f"Unexpected error during node status update: {str(e)}",
            "error": str(e),
            "node_id": step_dict.get("node_id", "unknown"),
            "action": "update_node_status"
        }, False

async def _execute_set_low_power_step(step_dict: Dict[str, Any], simulator_url: str) -> Tuple[Dict[str, Any], bool]:
    """Execute a set low power step with API failure detection"""
    try:
        node_id = step_dict.get("node_id", step_dict.get("target_node", "unknown"))
        enable_low_power = step_dict.get("enable_low_power", True)
        
        # Prepare the request payload
        payload = {
            "status": "low-power" if enable_low_power else "online"
        }
        
        # Make API call with timeout and error handling
        response = requests.put(
            f"{simulator_url}/node/{node_id}/status",
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get('success'):
            status_text = "low power" if enable_low_power else "online"
            return {
                "success": True,
                "message": f"Node {node_id} set to {status_text} successfully",
                "node_id": node_id,
                "status": payload["status"],
                "action": "set_low_power"
            }, False
        else:
            # This is a logical error, not an API failure
            error_msg = result.get('error', result.get('message', 'Set low power failed'))
            return {
                "success": False,
                "message": f"Set low power failed for node {node_id}: {error_msg}",
                "node_id": node_id,
                "action": "set_low_power"
            }, False
            
    except (requests.exceptions.ConnectionError, 
            requests.exceptions.Timeout, 
            requests.exceptions.HTTPError) as e:
        # These are API failures - trigger fallback
        logger.warning(f"API failure during set low power: {str(e)}")
        return {
            "success": False,
            "message": f"API failure during set low power: {str(e)}",
            "error": str(e),
            "node_id": step_dict.get("node_id", step_dict.get("target_node", "unknown")),
            "action": "set_low_power"
        }, True
        
    except Exception as e:
        # Unexpected error - not an API failure
        logger.error(f"Unexpected error during set low power: {str(e)}")
        return {
            "success": False,
            "message": f"Unexpected error during set low power: {str(e)}",
            "error": str(e),
            "node_id": step_dict.get("node_id", step_dict.get("target_node", "unknown")),
            "action": "set_low_power"
        }, False 

def _categorize_execution_error(error: Exception) -> str:
    """Categorize execution errors for better debugging"""
    error_str = str(error).lower()
    error_type = type(error).__name__
    
    if "timeout" in error_str:
        return "Timeout Error"
    elif "connection" in error_str:
        return "Connection Error"
    elif "network" in error_str or "request" in error_str:
        return "Network Error"
    elif "json" in error_str or "decode" in error_str:
        return "API Response Error"
    elif "simulator" in error_str or "api" in error_str:
        return "Simulator API Error"
    elif "validation" in error_str or "invalid" in error_str:
        return "Step Validation Error"
    elif "keyerror" in error_type.lower():
        return "Step Configuration Error"
    else:
        return f"Step Execution Error ({error_type})" 