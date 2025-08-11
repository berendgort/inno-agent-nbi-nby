import os
import logging
import inspect
from typing import Any, Union, Dict, Optional, List
import uuid
import time
import random
from .base_models import ReasoningStep, ReasoningEffort
import json

def setup_agent_seed(agent_name: str = "agent") -> Optional[int]:
    """
    Setup and apply the MAESTRO_RUN_SEED environment variable to this agent.
    This ensures all agents use the same randomness seed for a given measurement run.
    
    Args:
        agent_name: Name of the agent for logging purposes
        
    Returns:
        The seed that was applied, or None if no seed was set
    """
    maestro_seed = os.environ.get("MAESTRO_RUN_SEED")
    
    if maestro_seed:
        try:
            # Convert to integer
            seed = int(maestro_seed)
            
            # Set Python random seed
            random.seed(seed)
            
            # Also set numpy seed if available (some agents might use numpy)
            try:
                import numpy as np
                np.random.seed(seed % (2**32))  # Numpy needs 32-bit seed
            except ImportError:
                pass
            
            # Log that we set the seed
            logging.info(f"🎲 {agent_name}: Applied MAESTRO_RUN_SEED={seed}")
            
            return seed
            
        except ValueError:
            logging.warning(f"⚠️ {agent_name}: Invalid MAESTRO_RUN_SEED value: {maestro_seed}")
            return None
    else:
        # No seed set - log this for debugging
        logging.debug(f"🎲 {agent_name}: No MAESTRO_RUN_SEED environment variable set")
        return None

def get_random_choice_with_seed(choices: list, default_index: int = 0):
    """
    Make a random choice from a list, using the agent seed if available.
    Falls back to the default_index if no randomness is desired.
    
    Args:
        choices: List of choices to select from
        default_index: Index to use if no random selection should be made
        
    Returns:
        Selected choice from the list
    """
    if not choices:
        return None
        
    # Check if we should use randomness
    maestro_seed = os.environ.get("MAESTRO_RUN_SEED")
    
    if maestro_seed and len(choices) > 1:
        # Use random selection
        return random.choice(choices)
    else:
        # Use deterministic default
        return choices[min(default_index, len(choices) - 1)]

def extract_reasoning_effort(llm_client) -> Optional[ReasoningEffort]:
    """
    Extract reasoning effort metrics from an LLM client that supports token tracking.
    
    Args:
        llm_client: The LLM client instance (e.g., GroqChat)
        
    Returns:
        ReasoningEffort object with token usage metrics, or None if not available
    """
    try:
        # Check if the client has token usage tracking
        if hasattr(llm_client, 'get_token_usage'):
            token_usage = llm_client.get_token_usage()
            
            return ReasoningEffort(
                total_reasoning_tokens=getattr(token_usage, 'reasoning_tokens', 0),
                total_tokens=getattr(token_usage, 'total_tokens', 0),
                prompt_tokens=getattr(token_usage, 'prompt_tokens', 0),
                completion_tokens=getattr(token_usage, 'completion_tokens', 0)
            )
        else:
            logging.warning(f"LLM client {type(llm_client).__name__} does not support token usage tracking")
            return None
    except Exception as e:
        logging.error(f"Error extracting reasoning effort from LLM client: {str(e)}")
        return None



def create_tool_usage_tracker():
    """
    Creates a tool usage tracking system that records when tools are used,
    with what parameters, and their timestamps.
    
    Returns:
        A tuple of (tool_usage_list, wrap_function)
    """
    tool_usage = []
    
    def wrap_function(func_name, original_function):
        """
        Wraps a function to track its usage.
        
        Args:
            func_name: Name of the function being wrapped
            original_function: The original function to wrap
            
        Returns:
            A wrapped function that records its usage when called
        """
        def tracked_function(*args, **kwargs):
            # Call the original function
            result = original_function(*args, **kwargs)
            
            # Record tool usage with parameters
            tool_usage.append({
                "tool": func_name,
                "parameters": kwargs,
                "timestamp": import_time_module().time()
            })
            
            return result
        
        return tracked_function
    
    return tool_usage, wrap_function

def wrap_functions_for_tracking(functions_dict):
    """
    Wraps a dictionary of functions to track their usage.
    
    Args:
        functions_dict: Dictionary mapping function names to functions
        
    Returns:
        Tuple of (tracked_functions_dict, tool_usage_list)
    """
    tool_usage, wrap_function = create_tool_usage_tracker()
    
    tracked_functions = {}
    for func_name, func in functions_dict.items():
        tracked_functions[func_name] = wrap_function(func_name, func)
    
    return tracked_functions, tool_usage


def parse_resource_value(value, max_value=None, resource_type=None):
    """
    Parse a resource value exactly as the simulator.py expects.
    This matches the resource parsing logic used throughout the infrastructure simulator.
    
    Args:
        value: The resource value to parse (numeric, string, or dict)
        max_value: The maximum value for percentage calculations
        resource_type: Type of resource ("cpu", "memory", "storage") for context-aware parsing
        
    Returns:
        Parsed value as a float, following simulator.py conventions
    """
    import re
    
    if value is None:
        return 0
    
    # Handle nested dictionaries - EXACTLY like simulator.py
    if isinstance(value, dict):
        if resource_type == "cpu":
            # For CPU: look for "cores" key first, then fallback to other CPU keys
            return parse_resource_value(value.get("cores", value.get("cpu_cores", value.get("cpu", 0))), max_value, resource_type)
        elif resource_type == "memory":
            # For memory: look for "gb" key first, then other memory keys
            return parse_resource_value(value.get("gb", value.get("memory", value.get("mem", 0))), max_value, resource_type)
        elif resource_type == "storage":
            # For storage: look for "gb" key first, then other storage keys
            return parse_resource_value(value.get("gb", value.get("storage", value.get("disk", 0))), max_value, resource_type)
        else:
            # Generic handling when resource_type is not specified
            for cpu_key in ['cpu_cores', 'cores', 'cpu', 'vcpu', 'cpus']:
                if cpu_key in value:
                    return parse_resource_value(value[cpu_key], max_value, resource_type)
            for mem_key in ['gb', 'memory', 'mem', 'ram', 'mb']:
                if mem_key in value:
                    return parse_resource_value(value[mem_key], max_value, resource_type)
            # If no known keys found, return 0
            return 0
    
    # Already a numeric value
    if isinstance(value, (int, float)):
        parsed_value = float(value)
        
        # SIMULATOR COMPATIBILITY: Convert memory from MB to GB if value > 10
        # This matches the logic in simulator.py deploy_service and _update_node_resources
        if resource_type == "memory" and parsed_value > 10:
            # If value is large (like 128, 256, etc.), it's likely in MB, convert to GB
            parsed_value = parsed_value / 1024
        
        return parsed_value
    
    # String value with possible units
    if isinstance(value, str):
        # Remove all whitespace
        value = value.strip()
        
        # Return 0 for empty strings
        if not value:
            return 0
        
        # Check for percentage (e.g., "75%")
        if value.endswith('%'):
            percentage = float(value.rstrip('%'))
            if max_value is not None:
                return (percentage / 100.0) * max_value
            return percentage / 100.0
        
        # Check for "cores" suffix (e.g., "2.5 cores")
        cores_match = re.search(r'(\d+\.?\d*)\s*cores?', value, re.IGNORECASE)
        if cores_match:
            return float(cores_match.group(1))
        
        # Check for memory units - handles "2Gi", "256Mi", "4GB", "512MB"
        mem_match = re.search(r'(\d+\.?\d*)\s*(Gi|Mi|GB|MB|G|M)i?', value, re.IGNORECASE)
        if mem_match:
            amount = float(mem_match.group(1))
            unit = mem_match.group(2).upper()
            
            # Convert to GB following simulator.py logic
            if unit.startswith('M'):  # MB, Mi
                return amount / 1024  # Convert MB to GB
            elif unit.startswith('G'):  # GB, Gi
                return amount  # Already in GB
            else:
                return amount  # Default to GB
        
        # If it's just a numeric string, convert directly
        try:
            parsed_value = float(value)
            
            # Apply the same MB->GB conversion as for numeric values
            if resource_type == "memory" and parsed_value > 10:
                parsed_value = parsed_value / 1024
                
            return parsed_value
        except ValueError:
            # If all else fails, return 0
            return 0
    
    # Unknown type, return 0
    return 0


def parse_reasoning_steps(reasoning_text: str) -> List[Dict[str, Any]]:
    """
    Parse a text block formatted in ReAct-style into reasoning steps.
    
    Args:
        reasoning_text: The ReAct-formatted reasoning text
        
    Returns:
        List of ReasoningStep objects (as dictionaries)
    """
    from agents.base_models import ReasoningStep
    
    reasoning_steps = []
    
    # Split by paragraphs
    paragraphs = reasoning_text.split('\n\n')
    
    # Create steps from non-empty paragraphs
    for i, paragraph in enumerate(paragraphs):
        if paragraph.strip():
            reasoning_steps.append(
                ReasoningStep(
                    step=i+1,
                    focus=f"Step {i+1}",
                    details=paragraph.strip()
                ).model_dump()
            )
    
    return reasoning_steps

def import_time_module():
    """Import time module to avoid circular imports."""
    import time
    return time

def track_tool_usage(
    tool_name: str, 
    parameters: Dict[str, Any], 
    tool_usage_list: list,
    logger: logging.Logger,
    agent_name: str = "agent"
) -> None:
    """
    Track the usage of tools for observability and debugging.
    
    Args:
        tool_name: Name of the tool being used
        parameters: Parameters passed to the tool
        tool_usage_list: List to append the tool usage entry to
        logger: Logger instance to use for logging
        agent_name: Name of the agent using the tool (for logging)
    """
    tool_usage_entry = {
        "tool": tool_name,
        "parameters": parameters,
        "timestamp": import_time_module().time()
    }
    
    # Add to the tool_usage list
    tool_usage_list.append(tool_usage_entry)
    
    # Create a visually distinctive log entry for tool usage
    separator = "=" * 50
    logger.info(f"\n{separator}\n📌 TOOL EXECUTION: {tool_name.upper()}")
    logger.info(f"📊 Parameters: \n{json.dumps(parameters, indent=2)}")
    logger.info(f"{separator}")

def read_planning_log(max_lines: int = 500, log_path: Optional[str] = None) -> str:
    """
    Read the planning log file and extract relevant information about deadlocks.
    
    Args:
        max_lines: Maximum number of lines to extract
        log_path: Path to the log file (defaults to logs/planning.log)
        
    Returns:
        String containing filtered log lines relevant to deadlock detection
    """
    import os
    import logging
    
    logger = logging.getLogger(__name__)
    log_path = log_path or os.path.join("logs", "planning.log")
    
    if not os.path.exists(log_path):
        return "Planning log file not found."
    
    try:
        with open(log_path, 'r') as f:
            # Read all lines and get the last max_lines
            lines = f.readlines()
            
        # Extract the most recent planning request
        request_marker = "STARTING PLANNING REQUEST:"
        deadlock_marker = "POTENTIAL ORCHESTRATION DEADLOCK DETECTED"
        cyclic_marker = "CYCLIC REJECTIONS DETECTED"
        
        # Find the last planning request and related deadlock information
        request_lines = []
        for i in range(len(lines) - 1, -1, -1):
            line = lines[i]
            if request_marker in line:
                # Found the start of the most recent request
                request_id = line.split(request_marker)[1].strip()
                # Collect all lines for this request
                for j in range(i, len(lines)):
                    if j < len(lines):
                        request_lines.append(lines[j])
                break
        
        # Filter out less relevant information to focus on the deadlock
        filtered_lines = []
        for line in request_lines:
            # Keep lines with important markers
            if any(marker in line for marker in [
                "DEADLOCK", "REJECT", "STEP ACCEPT", "ACTION SELECTED", 
                "INTENT STATUS", "SIMULATION COMPLETED", cyclic_marker
            ]):
                filtered_lines.append(line)
                
        # Ensure we don't exceed max_lines
        if len(filtered_lines) > max_lines:
            filtered_lines = filtered_lines[-max_lines:]
            
        return "".join(filtered_lines)
        
    except Exception as e:
        logger.error(f"Error reading planning log: {str(e)}")
        return f"Error reading planning log: {str(e)}"

def clear_agent_logs(agent_name: str, project_root: Optional[str] = None):
    """
    Clear existing log files for a specific agent at startup to prevent log pollution.
    
    Args:
        agent_name: Name of the agent (e.g., "intent", "planning", "observability", "infra_action")
        project_root: Optional project root path. If not provided, will be auto-detected.
    """
    try:
        # Auto-detect project root if not provided
        if project_root is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        
        logs_dir = os.path.join(project_root, "logs")
        
        # Ensure logs directory exists
        os.makedirs(logs_dir, exist_ok=True)
        
        # Define log files for this agent
        log_files = [
            f"{agent_name}.log",
            f"{agent_name}_server.log"
        ]
        
        cleared_files = []
        for log_file in log_files:
            log_path = os.path.join(logs_dir, log_file)
            if os.path.exists(log_path):
                try:
                    # Clear the file by truncating it
                    with open(log_path, 'w') as f:
                        f.write("")  # Clear the file
                    cleared_files.append(log_file)
                except Exception as e:
                    print(f"Warning: Could not clear log file {log_file}: {e}")
        
        if cleared_files:
            print(f"🧹 Cleared {len(cleared_files)} log file(s) for {agent_name} agent: {', '.join(cleared_files)}")
        else:
            print(f"📝 No existing log files found for {agent_name} agent (fresh start)")
            
    except Exception as e:
        print(f"⚠️ Error clearing logs for {agent_name} agent: {e}")
        # Don't raise the exception - log clearing failure shouldn't prevent agent startup

def setup_agent_with_seed_and_llm(
    agent_name: str = "agent",
    llm_provider: str = "openrouter",
    model: Optional[str] = None,
    temperature: float = 0.0,  # Default to deterministic for reproducibility
    **llm_kwargs
) -> tuple:
    """
    Setup an agent with proper seed configuration and an LLM client that tracks the seed.
    This is the recommended way to initialize agents for reproducible experiments.
    
    Args:
        agent_name: Name of the agent for logging purposes
        llm_provider: LLM provider to use ('groq', 'cerebras', 'fireworks')
        model: Optional model override
        temperature: Temperature for LLM calls (0.0 for deterministic, default)
        **llm_kwargs: Additional arguments for the LLM provider
        
    Returns:
        Tuple of (seed_used, llm_client, None)
    """
    # Set up the seed first
    seed = setup_agent_seed(agent_name)
    
    # If no model specified, check MAESTRO_MODEL_NAME environment variable
    if model is None:
        model = os.getenv("MAESTRO_MODEL_NAME")
        if model:
            logging.info(f"🎯 {agent_name}: Using model from MAESTRO_MODEL_NAME: {model}")
    
    # Get the LLM client with seed tracking
    from llm_api_providers.base_chat import get_chat_provider
    
    llm_client = get_chat_provider(
        provider=llm_provider,
        model=model,
        temperature=temperature,
        agent_name=agent_name,
        **llm_kwargs
    )
    
    # Log the complete setup
    logging.info(f"🚀 {agent_name}: Agent initialized with seed={seed}, provider={llm_provider}, model={model or 'default'}")
    
    return seed, llm_client, None

def ensure_deterministic_llm_calls(llm_client, temperature: float = 0.0):
    """
    Ensure that LLM calls are as deterministic as possible by setting temperature to 0.
    
    Args:
        llm_client: The LLM client instance
        temperature: Temperature to set (0.0 for maximum determinism)
        
    Note:
        This only provides pseudo-determinism as most LLM APIs don't support true seeds.
        Real determinism requires the API provider to support seed parameters.
    """
    if hasattr(llm_client, 'temperature'):
        original_temp = llm_client.temperature
        llm_client.temperature = temperature
        
        agent_name = getattr(llm_client, 'agent_name', 'unknown_agent')
        logging.info(f"🎯 {agent_name}: Set temperature from {original_temp} to {temperature} for deterministic calls")
    else:
        logging.warning("LLM client does not support temperature adjustment")

def get_optimization_constants():
    """
    Centralized optimization constants for easy adjustment.
    All optimization-related thresholds and penalties in one place.
    
    Used by both batch_actions.py and evaluate_intent.py to ensure consistency.
    """
    return {
        # UTILIZATION ANALYSIS THRESHOLDS - Based on enterprise infrastructure best practices
        'LOW_UTILIZATION_THRESHOLD': 0.5,      # 50% - industry standard for server consolidation candidates (ENERGY STAR)
        'UNDERUTILIZED_THRESHOLD': 0.75,       # 75% - safe operational threshold (Site24x7, Middleware.io)  
        'HIGH_UTILIZATION_TARGET': 0.7,        # 70% - optimal efficiency target (Data Center Knowledge, AWS)
        'CONSOLIDATION_EFFICIENCY': 0.8,       # 80% - maximum safe utilization before performance risk
        'MINIMUM_SERVICES_PER_NODE': 1.5,      # 1.5 - target services per node for good consolidation
        
        # SCORING PENALTIES AND THRESHOLDS - Progressive scoring aligned values
        'SIGNIFICANT_POTENTIAL_THRESHOLD': 50, # Score below this = significant optimization potential (progressive scoring threshold)
        'EMPTY_NODE_PENALTY': 8,               # Higher penalty for empty nodes (major energy waste per ENERGY STAR)
        'LOW_UTIL_PENALTY': 4,                 # Increased penalty for underutilized nodes
        'HIGH_UTILIZATION_PENALTY': 25,        # Higher penalty for very poor utilization (<30%)
        'MEDIUM_UTILIZATION_PENALTY': 15,      # Higher penalty for moderate utilization issues (<50%)
        'MAX_EMPTY_PENALTY': 60,               # Increased maximum penalty for empty nodes
        'MAX_LOW_UTIL_PENALTY': 40,            # Increased maximum penalty for low utilization
        'LOW_OVERALL_UTIL_THRESHOLD_1': 30,    # Below 30% = high penalty (ENERGY STAR: 12-18% is typical waste)
        'LOW_OVERALL_UTIL_THRESHOLD_2': 50,    # Below 50% = medium penalty (consolidation threshold)
        
        # EVALUATION DECISION THRESHOLDS - Progressive scoring thresholds
        'REASONABLE_OPTIMIZATION_THRESHOLD': 50,  # Score >= 50 = reasonable optimization achieved, let LLM decide
        'FALLBACK_COMPLETION_THRESHOLD': 75,      # Score >= 75 for fallback completion decision when LLM fails
    }