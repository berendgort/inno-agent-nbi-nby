import logging
import json
import re
import traceback
from typing import Dict, Any, List, Optional

from agents.base_models import ReasoningStep
from agents.simple_intent_agent.state import SimpleIntentState
from agents.agent_utils import extract_reasoning_effort

# Configure logging
logger = logging.getLogger("MAESTRO.SimpleIntentAgent.extract_entities")

def extract_entities(state: SimpleIntentState, llm) -> SimpleIntentState:
    """
    Extract named entities from user request using simple regex patterns.
    Simplified version - no complex LLM prompting, just basic pattern matching.
    
    Args:
        state: The current state
        llm: The language model (available but not used in this simplified version)
        
    Returns:
        Updated state with extracted entities
    """
    # Enhanced logging with separators (same pattern as original)
    separator = "=" * 70
    logger.info(f"\n\n{separator}")
    logger.info(f"🔍 SIMPLE ENTITY EXTRACTION")
    logger.info(f"{separator}")
    
    user_request = state.user_request if hasattr(state, "user_request") else ""
    
    # Log the request we're processing
    logger.info(f"📝 User Request: \"{user_request}\"")

    # Get current total reasoning effort from state
    current_effort = state.total_reasoning_effort or {}
    
    try:
        # Log what we're about to do
        logger.info(f"🔍 Extracting entities using simple regex patterns")
        
        # Simple entity extraction using regex patterns
        entities = {}
        text = user_request.lower()
        
        # Extract service names (simple patterns)
        service_patterns = [
            r"service[- ]?(\w+)",
            r"(\w+)[- ]?service",
            r"deploy\s+(\w+)",
            r"start\s+(\w+)"
        ]
        
        for pattern in service_patterns:
            matches = re.findall(pattern, text)
            if matches:
                entities["services"] = matches
                break
        
        # Extract node names
        node_patterns = [
            r"(?:node|server)[- ]?(\w+)",
            r"(\w+)[- ]?(?:node|server)",
            r"on\s+(\w+)",
            r"to\s+(\w+)"
        ]
        
        for pattern in node_patterns:
            matches = re.findall(pattern, text)
            if matches:
                entities["nodes"] = matches
                break
        
        # Extract resource requirements
        resources = {}
        
        # CPU extraction
        cpu_patterns = [
            r"(\d+(?:\.\d+)?)\s*(?:cpu|cores?|vcpus?)",
            r"(\d+(?:\.\d+)?)\s*cores?"
        ]
        
        for pattern in cpu_patterns:
            match = re.search(pattern, text)
            if match:
                resources["cpu_cores"] = float(match.group(1))
                break
        
        # Memory extraction
        memory_patterns = [
            r"(\d+(?:\.\d+)?)\s*(?:gb|gib)\s*(?:memory|ram)?",
            r"(\d+)\s*(?:mb|mib)\s*(?:memory|ram)?"
        ]
        
        for pattern in memory_patterns:
            match = re.search(pattern, text)
            if match:
                value = float(match.group(1))
                # Convert MB to GB if needed
                if "mb" in pattern or "mib" in pattern:
                    value = value / 1024
                resources["memory_gb"] = value
                break
        
        # Replica count extraction
        replica_pattern = r"(\d+)\s*(?:replicas?|instances?|copies)"
        replica_match = re.search(replica_pattern, text)
        if replica_match:
            entities["replicas"] = int(replica_match.group(1))
        
        if resources:
            entities["resources"] = resources
        
        # Log extracted entities
        logger.info(f"✅ Extracted entities: {json.dumps(entities, indent=2)}")
        
        # Create reasoning step
        reasoning_step = ReasoningStep(
            step=1,
            focus="Entity Extraction",
            details=f"Used regex patterns to extract entities from '{user_request}': {json.dumps(entities)}"
        ).model_dump()
        
        # Update reasoning steps
        new_reasoning_steps = state.reasoning_steps + [reasoning_step]
        
        # Create entity extraction summary
        entity_summary = []
        if "services" in entities:
            entity_summary.append(f"Services: {', '.join(entities['services'])}")
        if "nodes" in entities:
            entity_summary.append(f"Nodes: {', '.join(entities['nodes'])}")
        if "resources" in entities:
            entity_summary.append(f"Resources: {entities['resources']}")
        if "replicas" in entities:
            entity_summary.append(f"Replicas: {entities['replicas']}")
            
        summary = f"Entity extraction completed. Found: {'; '.join(entity_summary) if entity_summary else 'No specific entities'}"
        
        logger.info(f"📊 Entity extraction summary: {summary}")
        
        # Set next step
        next_step = "identify_intent"
        
        logger.info(f"➡️ Next step: {next_step}")
        
        return SimpleIntentState(**{
            **state.dict(),
            "entities": entities,
            "reasoning_steps": new_reasoning_steps,
            "summary": summary,
            "current_step": next_step,
            "total_reasoning_effort": current_effort
        })
        
    except Exception as e:
        error_msg = f"Entity extraction failed: {str(e)}"
        logger.error(f"❌ {error_msg}")
        logger.error(traceback.format_exc())
        
        # Set error state
        return SimpleIntentState(**{
            **state.dict(),
            "error": error_msg,
            "current_step": "error_handler",
            "total_reasoning_effort": current_effort
        })