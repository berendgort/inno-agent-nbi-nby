import logging
import time
import json
import traceback
from typing import Dict, Any, Optional

from langchain_core.messages import HumanMessage

logger = logging.getLogger("MAESTRO.InfraActionAgent.ReactFallback")

async def react_fallback(state, llm) -> Dict[str, Any]:
    """
    Enhanced ReAct fallback node that triggers only on API failures.
    This is now a simplified wrapper since the main ReAct logic is in the agent class.
    Enhanced with better error handling and validation.
    
    Args:
        state: Current execution state
        llm: Language model client
        
    Returns:
        Updated state with fallback results
    """
    
    try:
        logger.info("🔄 ReAct fallback triggered due to API failure")
        
        # Get base state dict
        if hasattr(state, 'model_dump'):
            base_state = state.model_dump()
        else:
            base_state = dict(state)
        
        # Check for error states (though fallback is usually triggered by errors)
        if hasattr(state, "error") and state.error and not getattr(state, 'fallback_needed', False):
            logger.info(f"❌ Error detected without fallback flag, routing to error handler")
            base_state["current_step"] = "error_handler"
            return base_state
        
        # Validate required state fields
        if not hasattr(state, "orchestration_plan") or not state.orchestration_plan:
            error_msg = "ReAct fallback failed: No orchestration plan available"
            logger.error(f"❌ {error_msg}")
            base_state["error"] = error_msg
            base_state["current_step"] = "error_handler"
            return base_state
        
        # Extract context for fallback
        orchestration_plan = getattr(state, "orchestration_plan", {})
        failed_step = getattr(state, 'failed_step', None)
        error_context = getattr(state, 'last_error', 'API failure during orchestration execution')
        
        # Log the fallback context
        logger.info(f"Fallback context: {error_context}")
        if failed_step:
            logger.info(f"Failed step: {json.dumps(failed_step, indent=2)}")
        
        # Increment fallback attempts counter
        fallback_attempts = getattr(state, 'fallback_attempts', 0) + 1
        max_fallback_attempts = getattr(state, 'max_fallback_attempts', 3)
        
        logger.info(f"🔄 ReAct fallback attempt {fallback_attempts}/{max_fallback_attempts}")
        
        # Check if we've exceeded maximum fallback attempts (this should now be handled in routing)
        if fallback_attempts > max_fallback_attempts:
            error_msg = f"ReAct fallback failed: Maximum fallback attempts ({max_fallback_attempts}) exceeded"
            logger.error(f"❌ {error_msg}")
            base_state["error"] = error_msg
            base_state["current_step"] = "error_handler"
            return base_state
        
        # Mark that we're using the enhanced fallback mechanism
        fallback_result = {
            "success": True,
            "method": "react_fallback_enhanced",
            "triggered_by": "api_failure",
            "context": error_context,
            "attempt": fallback_attempts
        }
        
        # Add a reasoning step for the fallback
        reasoning_step = {
            "step": len(getattr(state, 'all_reasoning_steps', [])) + 1,
            "focus": f"ReAct Fallback (Attempt {fallback_attempts})",
            "details": f"Triggering ReAct fallback due to API failure: {error_context}"
        }
        
        # Update state with fallback information
        base_state["fallback_result"] = fallback_result
        base_state["fallback_needed"] = False
        base_state["fallback_attempts"] = fallback_attempts
        base_state["current_step"] = "check_complete"  # Continue with normal flow after fallback
        
        # Add reasoning step if all_reasoning_steps exists
        if hasattr(state, 'all_reasoning_steps'):
            all_reasoning_steps = getattr(state, 'all_reasoning_steps', [])
            all_reasoning_steps.append(reasoning_step)
            base_state["all_reasoning_steps"] = all_reasoning_steps
        
        logger.info(f"✅ ReAct fallback completed (attempt {fallback_attempts}/{max_fallback_attempts})")
        return base_state
        
    except Exception as e:
        # Enhanced error categorization
        error_category = _categorize_fallback_error(e)
        error_msg = f"{error_category} in ReAct fallback: {str(e)}"
        logger.error(f"❌ {error_msg}")
        logger.error(traceback.format_exc())
        
        # Get base state for error return
        if hasattr(state, 'model_dump'):
            base_state = state.model_dump()
        else:
            base_state = dict(state)
        
        base_state["error"] = error_msg
        base_state["current_step"] = "error_handler"
        return base_state

def _categorize_fallback_error(error: Exception) -> str:
    """Categorize fallback errors for better debugging"""
    error_str = str(error).lower()
    error_type = type(error).__name__
    
    if "validation" in error_str or "invalid" in error_str:
        return "Fallback Validation Error"
    elif "timeout" in error_str:
        return "Fallback Timeout Error"
    elif "llm" in error_str or "model" in error_str:
        return "Fallback LLM Error"
    elif "limit" in error_str or "attempts" in error_str:
        return "Fallback Limit Error"
    elif "keyerror" in error_type.lower():
        return "Fallback Configuration Error"
    else:
        return f"Fallback Error ({error_type})"

 