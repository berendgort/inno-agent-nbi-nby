import logging
from typing import Dict, Any

from agents.base_models import ReasoningStep
from agents.simple_intent_agent.state import SimpleIntentState

# Configure logging
logger = logging.getLogger("MAESTRO.SimpleIntentAgent.error_handler")

def error_handler(state: SimpleIntentState, llm) -> SimpleIntentState:
    """
    Handle errors in the simple intent process.
    
    Args:
        state: The current state with error information
        llm: The language model (not used in this node)
        
    Returns:
        Updated state with error response
    """

    error_msg = state.error if hasattr(state, "error") and state.error else "Unknown error occurred in simple intent processing"
    
    logger.error(f"❌ SIMPLE INTENT ERROR HANDLER: Processing error - {error_msg}")
    
    try:
        # Create a standardized error response
        response = {
            "intent_type": "error",
            "service_config": {"service_type": "error"},
            "next_agent": "complete",  # End the flow
            "error": error_msg,
            "failed_at": "simple_intent_processing",
            "reasoning_steps": [
                ReasoningStep(
                    step=1,
                    focus="Simple Intent Processing Error",
                    details=error_msg or "Unknown error in simple intent processing"
                ).model_dump()
            ],
            "summary": f"Simple intent processing failed: {error_msg}"
        }
        
        logger.info(f"✅ Error response prepared: {error_msg}")
        
        return SimpleIntentState(**{
            **state.dict(),
            "response": response,
            "next_agent": "complete",
            "current_step": "complete"  # CRITICAL: Ensure current_step is set
        })
    except Exception as e:
        critical_error = f"Critical error in simple intent error handler: {str(e)}"
        logger.critical(critical_error)
        
        # Return minimal state with critical error
        return SimpleIntentState(**{
            **state.dict(),
            "response": {
                "intent_type": "error",
                "service_config": {"service_type": "error"},
                "next_agent": "complete",
                "error": critical_error,
                "failed_at": "error_handler",
                "summary": f"Critical simple intent processing error: {critical_error}"
            },
            "current_step": "complete"  # CRITICAL: Always set current_step
        })