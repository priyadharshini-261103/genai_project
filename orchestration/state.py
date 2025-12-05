"""
State definition for the Telecom Service Assistant LangGraph workflow.

This module defines the shared state structure that flows through all nodes
in the orchestration graph.
"""

from typing import TypedDict, Dict, Any, List, Optional


class GraphState(TypedDict):
    """
    State structure for the Telecom Service Assistant workflow.
    
    This state is passed between all nodes in the LangGraph workflow and contains
    all the necessary information for query processing and response generation.
    """
    
    # Core query information
    query: str  # The original user query
    classification: Optional[str]  # Query classification (billing_account, network_troubleshooting, etc.)
    
    # Customer information (if available)
    customer_info: Optional[Dict[str, Any]]  # Customer ID and related data
    
    # Processing results
    intermediate_responses: Optional[Dict[str, str]]  # Responses from each agent subsystem
    final_response: Optional[str]  # The final formatted response to the user
    
    # Conversation context
    chat_history: Optional[List[Dict[str, Any]]]  # Previous conversations and context
    agent_used: Optional[str]  # Which agent system processed the query
    
    # Metadata
    execution_metadata: Optional[Dict[str, Any]]  # Timing, errors, etc.
