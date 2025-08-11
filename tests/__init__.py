"""
Simple Agent Testing Suite

Educational test suite for the simplified agents demonstrating:
- Infrastructure simulator integration
- Real API calls and responses
- Agent lifecycle management
- Basic functional testing patterns

Tests follow the same pattern as p1_model_selection.py but much simpler.
Uses OpenRouter + Qwen 3 235B A22B for testing.

Run individual tests:
    python tests/test_simple_intent_agent.py
    python tests/test_simple_infra_action_agent.py

Both tests will:
1. Start the infrastructure simulator
2. Start the specific agent being tested
3. Make real API calls to test functionality
4. Show results and clean up
"""

__version__ = "1.0.0"