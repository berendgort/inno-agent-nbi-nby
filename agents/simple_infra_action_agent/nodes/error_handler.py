import logging
import time
import traceback
from typing import Dict, Any

from agents.base_models import AgentResult, Decision
from agents.infra_action_agent.state import InfraActionState

# Configure logging
logger = logging.getLogger("MAESTRO.InfraActionAgent.error_handler")

def error_handler(state: InfraActionState, llm) -> InfraActionState:
    """
    Handle errors that occur during the execution of the infra action agent.
    Enhanced with detailed error information for MAESTRO validation.
    
    Args:
        state: The current state
        llm: The language model (not used in this node)
        
    Returns:
        Updated state with error response
    """
    separator = "=" * 50
    logger.info(f"\n{separator}")
    logger.info("❌ ERROR HANDLER")
    
    # Extract error information with better details
    error_message = getattr(state, "error", "Unknown error occurred")
    orchestration_plan = getattr(state, "orchestration_plan", {})
    
    # Create detailed error message for technical debugging
    technical_details = []
    
    # Analyze current execution state
    if hasattr(state, "remaining_steps") and state.remaining_steps:
        technical_details.append(f"{len(state.remaining_steps)} steps remaining unexecuted")
    if hasattr(state, "past_steps") and state.past_steps:
        failed_past_steps = sum(1 for _, result in state.past_steps if not result.get("success", False))
        if failed_past_steps > 0:
            technical_details.append(f"{failed_past_steps} previous steps failed")
    if hasattr(state, "failed_step") and state.failed_step:
        technical_details.append(f"Failed during step: {state.failed_step}")
    if hasattr(state, "last_error") and state.last_error:
        technical_details.append(f"Last error: {state.last_error}")
    if hasattr(state, "api_failure_count") and state.api_failure_count > 0:
        technical_details.append(f"API failures: {state.api_failure_count}")
    if hasattr(state, "fallback_attempts") and state.fallback_attempts > 0:
        technical_details.append(f"Fallback attempts: {state.fallback_attempts}")
    
    # Combine error message with technical details
    if technical_details:
        technical_error = f"{error_message}; {'; '.join(technical_details)}"
    else:
        technical_error = error_message
    
    logger.info(f"  └─ Error: {error_message}")
    if technical_details:
        logger.info(f"  └─ Technical details: {'; '.join(technical_details)}")
    
    try:
        # Calculate processing time
        processing_time = 0.0
        if hasattr(state, 'start_time') and state.start_time:
            processing_time = time.time() - state.start_time
        
        # Prepare comprehensive error response
        error_response = AgentResult(
            status="error",
            summary=f"Infrastructure action failed: {error_message}",
            agent_name="infra_action",
            reasoning_steps=[],
            decision=Decision(
                selected_option="error",
                key_factor=f"Error: {error_message}",
                llm_confidence=0.0
            ),
            quantitative_metrics={
                "processing_time": processing_time,
                "timestamp": time.time(),
                "completed_steps": len(state.past_steps) if hasattr(state, 'past_steps') else 0,
                "remaining_steps": len(state.remaining_steps) if hasattr(state, 'remaining_steps') else 0,
                "api_failures": getattr(state, 'api_failure_count', 0),
                "fallback_attempts": getattr(state, 'fallback_attempts', 0)
            },
            output={
                "error": error_message,
                "status": "error",
                "completed_steps": len(state.past_steps) if hasattr(state, 'past_steps') else 0,
                "remaining_steps": len(state.remaining_steps) if hasattr(state, 'remaining_steps') else 0,
                "orchestration_plan": orchestration_plan,
                "technical_details": technical_details,
                "execution_state": {
                    "fallback_needed": getattr(state, 'fallback_needed', False),
                    "react_fallback_enabled": getattr(state, 'react_fallback_enabled', False),
                    "failed_step": getattr(state, 'failed_step', None)
                }
            }
        )
        
        # Convert to dict and add message and technical_error fields for MAESTRO validation
        response_dict = error_response.model_dump()
        response_dict["message"] = error_response.summary
        response_dict["technical_error"] = technical_error
        
        logger.info(f"  └─ Error response prepared with technical details")
        logger.info(f"  └─ Processing time: {processing_time:.2f}s")
        logger.info(f"{separator}")
        
        # Return updated state with error response and ensure current_step is set
        return InfraActionState(**{
            **state.model_dump(),
            "final_result": response_dict,
            "current_step": "complete"
        })
        
    except Exception as e:
        critical_error = f"Critical error in error handler: {str(e)}"
        logger.critical(f"🔥 {critical_error}")
        logger.critical(traceback.format_exc())
        
        # Return minimal error state with MAESTRO-compatible fields
        minimal_response = {
            "message": "A critical error occurred in the infrastructure action system. Please contact support.",
            "technical_error": f"Critical Error Handler Failure: {str(e)}",
            "status": "critical_error",
            "agent_name": "infra_action",
            "error": critical_error
        }
        
        return InfraActionState(**{
            **state.model_dump(),
            "error": critical_error,
            "final_result": minimal_response,
            "current_step": "complete"
        }) 