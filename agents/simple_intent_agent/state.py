from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field

# Simplified state model for the simple intent agent graph
class SimpleIntentState(BaseModel):
    """Simplified state for the simple intent agent graph."""
    # Input
    user_request: str
    
    # Processing state
    entities: Optional[Dict[str, Any]] = None
    intent_type: Optional[str] = None
    llm_confidence: Optional[float] = None
    current_step: str = "extract_entities"
    error: Optional[str] = None
    
    # Output state
    service_config: Optional[Dict[str, Any]] = None
    next_agent: Optional[str] = None
    response: Optional[Dict[str, Any]] = None
    
    # Output for API response
    reasoning_steps: List[Dict[str, Any]] = Field(default_factory=list)
    summary: Optional[str] = None
    
    # Reasoning effort tracking
    total_reasoning_effort: Dict[str, Any] = Field(default_factory=dict, description="Track reasoning effort across all LLM calls")