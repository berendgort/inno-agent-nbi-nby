import logging
import time
import traceback
from typing import Dict, Any, List

from agents.base_models import AgentResult, Decision, ReasoningStep
from agents.infra_action_agent.state import InfraActionState

# Configure logging
logger = logging.getLogger("MAESTRO.InfraActionAgent.generate_result")

def generate_result(state: InfraActionState, llm) -> InfraActionState:
    """
    Generate the final result after all steps have been completed.
    Enhanced with better error handling and validation.
    
    Args:
        state: The current state with completed execution
        llm: The language model (not used in this node)
        
    Returns:
        Updated state with final result
    """
    separator = "=" * 50
    logger.info(f"\n{separator}")
    logger.info("🎯 GENERATING FINAL RESULT")
    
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
        if not hasattr(state, "past_steps"):
            error_msg = "Result generation failed: No past_steps field in state"
            logger.error(f"  └─ ❌ {error_msg}")
            logger.info(f"{separator}")
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        # Calculate total processing time
        processing_time = 0.0
        if hasattr(state, 'start_time') and state.start_time:
            processing_time = time.time() - state.start_time
        
        # Count completed steps
        past_steps = getattr(state, "past_steps", [])
        if not isinstance(past_steps, list):
            error_msg = f"Result generation failed: past_steps has invalid format (expected list, got {type(past_steps).__name__})"
            logger.error(f"  └─ ❌ {error_msg}")
            logger.info(f"{separator}")
            
            return InfraActionState(**{
                **state.model_dump(),
                "error": error_msg,
                "current_step": "error_handler"
            })
        
        completed_steps = len(past_steps)
        successful_steps = 0
        failed_steps = 0
        
        # Analyze step results
        step_summaries = []
        for step, result in past_steps:
            if not isinstance(result, dict):
                logger.warning(f"Invalid result format for step: {step}")
                continue
                
            step_success = result.get("success", False)
            if step_success:
                successful_steps += 1
            else:
                failed_steps += 1
                
            step_summary = {
                "step_number": step.get("step_number", 0) if isinstance(step, dict) else 0,
                "action": step.get("action", "unknown") if isinstance(step, dict) else "unknown",
                "success": step_success,
                "message": result.get("message", "No message")
            }
            step_summaries.append(step_summary)
        
        # Determine overall status
        if failed_steps == 0 and successful_steps > 0:
            status = "success"
            summary = f"Infrastructure action completed successfully. Executed {successful_steps} steps."
        elif failed_steps > 0 and successful_steps > 0:
            status = "partial_success"
            summary = f"Infrastructure action partially completed. {successful_steps} successful, {failed_steps} failed."
        elif failed_steps > 0:
            status = "error"
            summary = f"Infrastructure action failed. {failed_steps} steps failed."
        elif successful_steps == 0 and failed_steps == 0:
            # CRITICAL FIX: No steps executed should be an error, not success
            status = "error"
            summary = "Infrastructure action failed: No steps were successfully executed."
        else:
            # Fallback case - should rarely reach here
            status = "error" 
            summary = f"Infrastructure action status unclear: {successful_steps} successful, {failed_steps} failed."
        
        # Create reasoning steps
        reasoning_steps = [
            ReasoningStep(
                step=1,
                focus="Execution Summary",
                details=f"Completed {completed_steps} total steps: {successful_steps} successful, {failed_steps} failed"
            )
        ]
        
        # Add fallback information if applicable
        if hasattr(state, 'fallback_attempts') and state.fallback_attempts > 0:
            reasoning_steps.append(
                ReasoningStep(
                    step=2,
                    focus="Fallback Usage",
                    details=f"ReAct fallback triggered {state.fallback_attempts} times during execution"
                )
            )
        
        # Create decision
        decision = Decision(
            selected_option=status,
            key_factor="Step execution results",
            llm_confidence=1.0 if failed_steps == 0 else 0.8
        )
        
        # Create final agent result
        agent_result = AgentResult(
            status=status,
            summary=summary,
            agent_name="infra_action",
            reasoning_steps=reasoning_steps,
            decision=decision,
            quantitative_metrics={
                "processing_time": processing_time,
                "total_steps": completed_steps,
                "successful_steps": successful_steps,
                "failed_steps": failed_steps,
                "timestamp": time.time(),
                "api_failures": getattr(state, 'api_failure_count', 0),
                "fallback_attempts": getattr(state, 'fallback_attempts', 0)
            },
            output={
                "orchestration_plan": getattr(state, "orchestration_plan", {}),
                "step_results": step_summaries,
                "service_ids": getattr(state, "service_ids", {}),
                "system_state": getattr(state, "system_state", {}),
                "total_reasoning_effort": getattr(state, "total_reasoning_effort", {}),
                "execution_summary": {
                    "total_steps": completed_steps,
                    "successful_steps": successful_steps,
                    "failed_steps": failed_steps,
                    "fallback_used": getattr(state, 'fallback_attempts', 0) > 0
                }
            }
        )
        
        # Convert to dict and add message field for MAESTRO validation
        result_dict = agent_result.model_dump()
        result_dict["message"] = agent_result.summary
        
        logger.info(f"  └─ Final result generated: {status}")
        logger.info(f"  └─ Processing time: {processing_time:.2f}s")
        logger.info(f"  └─ Steps: {successful_steps} successful, {failed_steps} failed")
        if hasattr(state, 'fallback_attempts') and state.fallback_attempts > 0:
            logger.info(f"  └─ Fallback attempts: {state.fallback_attempts}")
        logger.info(f"{separator}")
        
        # Return updated state with final result and ensure current_step is complete
        return InfraActionState(**{
            **state.model_dump(),
            "final_result": result_dict,
            "current_step": "complete"
        })
        
    except Exception as e:
        # Enhanced error categorization
        error_category = _categorize_result_error(e)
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

def _categorize_result_error(error: Exception) -> str:
    """Categorize result generation errors for better debugging"""
    error_str = str(error).lower()
    error_type = type(error).__name__
    
    if "validation" in error_str or "invalid" in error_str:
        return "Result Validation Error"
    elif "format" in error_str or "type" in error_str:
        return "Result Format Error"
    elif "processing" in error_str or "calculation" in error_str:
        return "Result Processing Error"
    elif "keyerror" in error_type.lower():
        return "Result Field Error"
    elif "json" in error_str or "serialize" in error_str:
        return "Result Serialization Error"
    else:
        return f"Result Generation Error ({error_type})" 