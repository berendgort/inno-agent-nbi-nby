import logging
import traceback
from agents.infra_action_agent.state import InfraActionState

# Configure logging
logger = logging.getLogger("MAESTRO.InfraActionAgent.extract_plan")

def extract_plan(state: InfraActionState, llm) -> InfraActionState:
    """
    Extract the orchestration plan from the state and prepare for execution.
    Enhanced with better error handling and validation.
    
    Args:
        state: The current state
        llm: The language model (not used in this node)
        
    Returns:
        Updated state with extracted plan
    """
    separator = "=" * 50
    logger.info(f"\n{separator}")
    logger.info("📋 EXTRACTING ORCHESTRATION PLAN")
    
    # Check for error states from previous nodes
    if hasattr(state, "error") and state.error:
        logger.info(f"  └─ ❌ Error detected, routing to error handler")
        logger.info(f"{separator}")
        return InfraActionState(**{
            **state.model_dump(),
            "current_step": "error_handler"
        })
    
    # Extract state information with validation
    orchestration_plan = getattr(state, "orchestration_plan", None)
    
    try:
        # Validate orchestration plan exists
        if not orchestration_plan:
            error_msg = "Plan extraction failed: No orchestration plan provided"
            logger.error(f"  └─ ❌ {error_msg}")
            logger.info(f"{separator}")
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Validate orchestration plan structure
        if not isinstance(orchestration_plan, dict):
            error_msg = f"Plan extraction failed: Invalid orchestration plan format (expected dict, got {type(orchestration_plan).__name__})"
            logger.error(f"  └─ ❌ {error_msg}")
            logger.info(f"{separator}")
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Extract steps from the orchestration plan
        steps = orchestration_plan.get("steps", [])
        if not steps:
            error_msg = "Plan extraction failed: No steps found in orchestration plan"
            logger.error(f"  └─ ❌ {error_msg}")
            logger.info(f"{separator}")
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Validate steps format
        if not isinstance(steps, list):
            error_msg = f"Plan extraction failed: Steps must be a list (got {type(steps).__name__})"
            logger.error(f"  └─ ❌ {error_msg}")
            logger.info(f"{separator}")
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Validate individual steps
        for i, step in enumerate(steps):
            if not isinstance(step, dict):
                error_msg = f"Plan extraction failed: Step {i+1} has invalid format (expected dict, got {type(step).__name__})"
                logger.error(f"  └─ ❌ {error_msg}")
                logger.info(f"{separator}")
                
                return InfraActionState(**{
                    **state.model_dump(),
                    "error": error_msg,
                    "current_step": "error_handler"
                })
            
            # Check for required step fields
            if "action" not in step:
                error_msg = f"Plan extraction failed: Step {i+1} missing required 'action' field"
                logger.error(f"  └─ ❌ {error_msg}")
                logger.info(f"{separator}")
                
                return InfraActionState(**{
                    **state.model_dump(),
                    "error": error_msg,
                    "current_step": "error_handler"
                })
        
        # Log the plan summary
        total_steps = len(steps)
        step_types = [step.get("action", "unknown") for step in steps]
        unique_actions = set(step_types)
        
        logger.info(f"  └─ Found {total_steps} steps in orchestration plan")
        logger.info(f"  └─ Step types: {', '.join(unique_actions)}")
        
        # Set up the remaining steps for execution
        remaining_steps = steps.copy()
        
        logger.info(f"  └─ Plan extraction completed successfully")
        logger.info(f"{separator}")
        
        # Return updated state with extracted plan and proper current_step
        return InfraActionState(**{
            **state.model_dump(),
            "remaining_steps": remaining_steps,
            "current_step": "check_complete"
        })
        
    except Exception as e:
        # Enhanced error categorization
        error_category = _categorize_plan_error(e)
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

def _categorize_plan_error(error: Exception) -> str:
    """Categorize plan extraction errors for better debugging"""
    error_str = str(error).lower()
    error_type = type(error).__name__
    
    if "validation" in error_str or "invalid" in error_str:
        return "Plan Validation Error"
    elif "format" in error_str or "structure" in error_str:
        return "Plan Format Error"
    elif "missing" in error_str or "required" in error_str:
        return "Plan Configuration Error"
    elif "json" in error_str or "parse" in error_str:
        return "Plan Parsing Error"
    elif "keyerror" in error_type.lower():
        return "Plan Field Error"
    else:
        return f"Plan Extraction Error ({error_type})" 