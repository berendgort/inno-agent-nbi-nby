import logging
import json
import traceback
from typing import Dict, Any, List, Optional

from agents.simple_intent_agent.state import SimpleIntentState
from agents.base_models import ReasoningStep
from agents.agent_utils import extract_reasoning_effort

# Configure logging
logger = logging.getLogger("MAESTRO.SimpleIntentAgent.create_intent_config")

def create_intent_config(state: SimpleIntentState, llm) -> SimpleIntentState:
    """
    Create intent configuration based on classified intent and entities.
    Simplified version - basic service config creation without complex logic.
    
    Args:
        state: The current state
        llm: The language model (available but not used in this simplified version)
        
    Returns:
        Updated state with service configuration
    """
    separator = "=" * 70
    logger.info(f"\n\n{separator}")
    logger.info(f"⚙️ SIMPLE INTENT CONFIGURATION CREATION")
    logger.info(f"{separator}")
    
    # Get variables from state
    user_request = state.user_request if hasattr(state, "user_request") else ""
    intent_type = state.intent_type if hasattr(state, "intent_type") else "unknown"
    entities = state.entities if hasattr(state, "entities") else {}
    confidence = state.llm_confidence if hasattr(state, "llm_confidence") else 0.0
    
    # Log what we're processing
    logger.info(f"Intent type: {intent_type}")
    logger.info(f"Entities: {json.dumps(entities, default=str)}")
    
    # Get current total reasoning effort from state
    current_effort = state.total_reasoning_effort or {}
    
    try:
        # Create simple service configuration
        logger.info(f"🔧 Creating service configuration for {intent_type}")
        
        # Basic service config based on intent type
        service_config = {
            "service_type": intent_type,
            "operation": intent_type
        }
        
        # Add service name from entities
        if "services" in entities and entities["services"]:
            service_config["service_name"] = entities["services"][0]
        else:
            # Default service name based on intent
            service_config["service_name"] = f"{intent_type}-service"
        
        # Add target node if specified
        if "nodes" in entities and entities["nodes"]:
            service_config["target_node"] = entities["nodes"][0]
        
        # Add resource requirements if specified
        if "resources" in entities:
            service_config["resources"] = entities["resources"]
        else:
            # Default resource requirements
            service_config["resources"] = {
                "cpu_cores": 1.0,
                "memory_gb": 2.0
            }
        
        # Add replica count if specified
        if "replicas" in entities:
            service_config["replicas"] = entities["replicas"]
        
        # Determine next agent based on intent type
        next_agent = "complete"  # Default to completion
        
        if intent_type in ["deploy", "scale", "migrate"]:
            next_agent = "planning"
        elif intent_type == "monitor":
            next_agent = "observability"
        
        # Create final response
        response = {
            "intent_type": intent_type,
            "service_config": service_config,
            "next_agent": next_agent,
            "llm_confidence": confidence,
            "summary": f"Created configuration for {intent_type} operation",
            "entities_used": entities
        }
        
        logger.info(f"✅ Service configuration created: {json.dumps(service_config, indent=2)}")
        logger.info(f"➡️ Next agent: {next_agent}")
        
        # Create reasoning step
        reasoning_step = ReasoningStep(
            step=len(state.reasoning_steps) + 1,
            focus="Configuration Creation",
            details=f"Created service configuration for {intent_type}: {json.dumps(service_config)}"
        ).model_dump()
        
        # Update reasoning steps
        new_reasoning_steps = state.reasoning_steps + [reasoning_step]
        
        # Create final summary
        summary = f"Intent configuration completed: {intent_type} -> {next_agent}"
        
        logger.info(f"🏆 Configuration creation summary: {summary}")
        
        return SimpleIntentState(**{
            **state.dict(),
            "service_config": service_config,
            "next_agent": next_agent,
            "response": response,
            "reasoning_steps": new_reasoning_steps,
            "summary": summary,
            "current_step": "complete",
            "total_reasoning_effort": current_effort
        })
        
    except Exception as e:
        error_msg = f"Configuration creation failed: {str(e)}"
        logger.error(f"❌ {error_msg}")
        logger.error(traceback.format_exc())
        
        # Set error state
        return SimpleIntentState(**{
            **state.dict(),
            "error": error_msg,
            "current_step": "error_handler",
            "total_reasoning_effort": current_effort
        })