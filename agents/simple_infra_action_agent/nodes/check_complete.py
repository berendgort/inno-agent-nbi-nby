import logging
import traceback
from typing import Dict, Any, Set

from agents.infra_action_agent.state import InfraActionState

# Configure logging
logger = logging.getLogger("MAESTRO.InfraActionAgent.check_complete")

def check_complete(state: InfraActionState, llm) -> InfraActionState:
    """
    Check if the orchestration plan execution is complete.
    Enhanced with better error handling and validation.
    
    Args:
        state: The current state
        llm: The language model (not used in this node)
        
    Returns:
        Updated state with completion status
    """
    separator = "=" * 50
    logger.info(f"\n{separator}")
    logger.info("🔍 CHECKING COMPLETION STATUS")
    
    # Check for error states from previous nodes
    if hasattr(state, "error") and state.error:
        logger.info(f"  └─ ❌ Error detected, routing to error handler")
        logger.info(f"{separator}")
        return InfraActionState(**{
            **state.model_dump(),
            "current_step": "error_handler"
        })
    
    try:
        # Validate state has required fields
        if not hasattr(state, "remaining_steps"):
            error_msg = "Completion check failed: No remaining_steps field in state"
            logger.error(f"  └─ ❌ {error_msg}")
            logger.info(f"{separator}")
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Validate remaining_steps format
        remaining_steps = getattr(state, "remaining_steps", [])
        if not isinstance(remaining_steps, list):
            error_msg = f"Completion check failed: remaining_steps has invalid format (expected list, got {type(remaining_steps).__name__})"
            logger.error(f"  └─ ❌ {error_msg}")
            logger.info(f"{separator}")
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Check if we have any remaining steps
        if not remaining_steps:
            completed_steps = len(getattr(state, "past_steps", []))
            logger.info(f"  └─ No remaining steps, execution is complete")
            logger.info(f"  └─ Total completed steps: {completed_steps}")
            logger.info(f"{separator}")
            
            # Return updated state indicating completion
            return InfraActionState(**{
                **state.model_dump(),
                "current_step": "generate_result"
            })
        else:
            remaining_count = len(remaining_steps)
            completed_count = len(getattr(state, "past_steps", []))
            logger.info(f"  └─ {remaining_count} steps remaining, continuing execution")
            logger.info(f"  └─ {completed_count} steps completed so far")
            logger.info(f"{separator}")
            
            # Return updated state indicating more work needed
            return InfraActionState(**{
                **state.model_dump(),
                "current_step": "execute_step"
            })
            
    except Exception as e:
        # Enhanced error categorization
        error_category = _categorize_completion_error(e)
        error_msg = f"{error_category}: {str(e)}"
        logger.error(f"  └─ ❌ {error_msg}")
        logger.error(traceback.format_exc())
        logger.info(f"{separator}")
        
        # Ensure current_step is set for error path
        return InfraActionState(**{
            **state.model_dump(),
            "error": error_msg,
            "current_step": "error_handler"
        })

def _categorize_completion_error(error: Exception) -> str:
    """Categorize completion check errors for better debugging"""
    error_str = str(error).lower()
    error_type = type(error).__name__
    
    if "validation" in error_str or "invalid" in error_str:
        return "Completion Validation Error"
    elif "format" in error_str or "type" in error_str:
        return "State Format Error"
    elif "keyerror" in error_type.lower():
        return "State Field Error"
    elif "attribute" in error_type.lower():
        return "State Attribute Error"
    else:
        return f"Completion Check Error ({error_type})" 