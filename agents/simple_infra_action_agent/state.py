from typing import Dict, Any, List, Optional, Tuple, Union, Annotated
from pydantic import BaseModel, Field
import operator

# Define the shared state for all nodes in the infra action agent graph
class InfraActionState(BaseModel):
    """State for the infrastructure action agent graph."""
    # Input parameters
    orchestration_plan: Optional[Dict[str, Any]] = None
    service_config: Optional[Dict[str, Any]] = None
    placement_info: Optional[Dict[str, Any]] = None
    system_state: Optional[Dict[str, Any]] = None
    
    # Processing state
    current_step: Optional[str] = None
    past_steps: List[Tuple[Dict[str, Any], Dict[str, Any]]] = Field(default_factory=list)
    remaining_steps: List[Dict[str, Any]] = Field(default_factory=list)
    results: Dict[int, Dict[str, Any]] = Field(default_factory=dict)
    service_ids: Dict[str, str] = Field(default_factory=dict)
    error: Optional[str] = None
    start_time: Optional[float] = None  # Track processing start time
    
    # Reasoning effort tracking
    reasoning_effort: Dict[str, Any] = Field(default_factory=dict)
    total_reasoning_effort: Dict[str, Any] = Field(default_factory=lambda: {
        "total_reasoning_tokens": 0,
        "total_tokens": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0
    })
    all_reasoning_steps: List[Dict[str, Any]] = Field(default_factory=list)
    
    # ReAct fallback state
    react_fallback_enabled: bool = Field(default=False)
    react_fallback_attempts: int = Field(default=0)
    api_failure_count: int = Field(default=0)
    max_api_failures: int = Field(default=3)
    
    # Fallback-specific fields
    fallback_needed: bool = Field(default=False)
    failed_step: Optional[Dict[str, Any]] = None
    fallback_attempts: int = Field(default=0)
    max_fallback_attempts: int = Field(default=3)
    fallback_context: Optional[Dict[str, Any]] = None
    
    # Output
    final_result: Optional[Dict[str, Any]] = None
    response: Optional[Union[str, Dict[str, Any]]] = None
    
    # ReAct fallback results
    fallback_result: Optional[Dict[str, Any]] = None
    last_error: Optional[str] = None 
    
    # Agent info
    current_agent: str = "infra_action"
    
    # LangGraph requires explicit support for message appending
    # Annotated to allow message addition operations
    messages: Annotated[List[Dict[str, Any]], operator.add] = Field(default_factory=list)
    
    # Runtime tracking
    step_processing_times: Dict[str, float] = Field(default_factory=dict)
    
    class Config:
        arbitrary_types_allowed = True
        
    def get_current_orchestration_step(self) -> Optional[Dict[str, Any]]:
        """Get the current orchestration step being processed."""
        if self.remaining_steps:
            return self.remaining_steps[0]
        return None
    
    def mark_step_complete(self, step: Dict[str, Any], result: Dict[str, Any]):
        """Mark a step as completed and move it to past_steps."""
        if self.remaining_steps and self.remaining_steps[0] == step:
            self.past_steps.append((step, result))
            self.remaining_steps.pop(0) 