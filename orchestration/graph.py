"""
LangGraph Orchestration for Telecom Service Assistant.

This module provides the central orchestration logic that routes queries to the 
appropriate AI agent subsystems: CrewAI (billing), AutoGen (network), LangChain 
(service recommendations), and LlamaIndex (knowledge retrieval).
"""

import logging
from typing import Dict, Any, Literal
from langgraph.graph import StateGraph, END

# Import state definition
from orchestration.state import GraphState

# Import all agent modules
from agents.billing_agents import process_billing_query
from agents.network_agents import process_network_query
from agents.service_agents import process_recommendation_query
from agents.knowledge_agents import process_knowledge_query

# Import location utilities
from utils.location_utils import extract_location_from_query, validate_and_normalize_location, get_customer_location

# Configure logging
logger = logging.getLogger(__name__)


def classify_query(state: GraphState) -> Dict[str, Any]:
    """
    Classify the user query to determine which AI subsystem should handle it.
    Also extract location information from the query for location-aware responses.
    
    Uses enhanced keyword matching with priority rules:
    - billing_account: bill, charge, payment, invoice, due, statement, addon
    - network_troubleshooting: network, signal, no service, call drop, data, slow, 5g speed  
    - service_recommendation: plan, recommend, best, family, roaming, upgrade, unlimited
    - knowledge_retrieval: how do I, configure, setup, apn, volte, technical, coverage
    
    Args:
        state: Current graph state containing the user query
        
    Returns:
        Updated state with classification and location information
    """
    try:
        query = state["query"].lower()
        logger.info(f"Classifying query: {query[:100]}...")
        
        # Extract location information from query
        location = extract_location_from_query(state["query"])
        if location:
            location, is_valid = validate_and_normalize_location(location)
            logger.info(f"Extracted location: {location} (valid: {is_valid})")
        
        # If no location in query, try to get customer location
        if not location:
            customer_info = state.get("customer_info", {})
            if customer_info and customer_info.get("customer_id"):
                customer_location = get_customer_location(customer_info["customer_id"])
                if customer_location:
                    location = customer_location
                    logger.info(f"Using customer's registered location: {location}")
        
        # Define high-priority patterns that override keyword scoring
        priority_patterns = {
            "billing_account": [
                "why is my bill", "bill higher", "bill increase", "explain bill",
                "billing question", "account charges", "payment due", "charges on statement",
                "current usage", "my usage this month", "usage in current plan", "usage this month",
                "how much usage", "data used", "minutes used", "current month usage",
                "charge for", "charged for", "see a charge", "roaming charge", "international roaming charge",
                "overcharged", "bill amount", "why did my bill", "didn't travel", "haven't traveled",
                "current plan details", "my current plan", "what plan am i", "what is my plan",
                "my plan details", "current plan status", "plan am i using", "billing summary",
                "my bill", "current bill", "bill details", "account summary", "my account"
            ],
            "service_recommendation": [
                "list plans", "available plans", "list the plans", "show plans", "what plans",
                "best plan", "which plan", "what plan", "recommend plan", "family plan", 
                "plan for family", "need a plan", "upgrade plan", "change plan",
                "suggest plan", "suggest me", "suggest a plan", "better plan", "plan recommendation",
                "plans based on usage", "suggest based on", "recommend based on",
                "unlimited plan", "data plan", "suggest plan", "plan comparison",
                "plans available", "plan options", "choose plan", "streaming plan"
            ],
            "network_troubleshooting": [
                "can't make calls", "cannot make calls", "calls not working", "no signal",
                "call drop", "calls dropping", "network issue", "connection problem",
                "can't connect", "poor signal", "no service", "slow internet",
                "network connectivity", "connectivity in", "network in my area",
                "network in", "coverage in", "5g coverage", "4g coverage", "network slow",
                "make calls from", "calls from home", "signal at home", "connection at home"
            ],
            "knowledge_retrieval": [
                "how do i", "how to", "how can i", "steps to", "configure", "setup",
                "enable volte", "enable wifi", "apn settings", "what is volte",
                "benefits of", "what are the benefits", "what are the apn settings"
            ]
        }
        
        # Check priority patterns first
        for category, patterns in priority_patterns.items():
            if any(pattern in query for pattern in patterns):
                logger.info(f"Priority pattern match: {category}")
                return {**state, "classification": category, "location": location}
        
        # Define classification keywords for scoring (refined to avoid conflicts)
        billing_keywords = [
            "bill", "billing", "charge", "payment", "invoice", "due", "statement", 
            "account", "cost", "fee", "balance", "owe", "paid", 
            "subscription", "overcharge"
        ]
        
        network_keywords = [
            "network", "signal", "connection", "coverage", "4g", "5g", 
            "connectivity", "wifi calling", "dropped calls", "no bars", 
            "tower", "basement", "underground", "internet", "speed"
        ]
        
        recommendation_keywords = [
            "plan", "plans", "recommend", "best", "family", "upgrade", "unlimited", "pricing", 
            "choose", "suitable", "comparison", "business", "international", 
            "cheapest", "most expensive", "addon", "add-on", "add on",
            "additional service", "extra service", "suggestion"
        ]
        
        knowledge_keywords = [
            "technical", "guide", "tutorial", "install", "activate", "settings", 
            "manual", "instructions", "steps", "enable", "disable", "troubleshoot",
            "what is", "explain", "difference", "features", "benefits", "configure"
        ]
        
        # Score each category based on keyword matches
        billing_score = sum(1 for keyword in billing_keywords if keyword in query)
        network_score = sum(1 for keyword in network_keywords if keyword in query)  
        recommendation_score = sum(1 for keyword in recommendation_keywords if keyword in query)
        knowledge_score = sum(1 for keyword in knowledge_keywords if keyword in query)
        
        # Create scores dictionary
        scores = {
            "billing_account": billing_score,
            "network_troubleshooting": network_score,
            "service_recommendation": recommendation_score,
            "knowledge_retrieval": knowledge_score
        }
        
        # Find the category with highest score
        max_score = max(scores.values())
        
        # If no clear match (score 0), use fallback
        if max_score == 0:
            classification = "fallback"
        else:
            # Get all categories with max score
            top_categories = [k for k, v in scores.items() if v == max_score]
            
            # If there's a tie, use intelligent priority order based on context
            if len(top_categories) > 1:
                # Priority: service > network > knowledge > billing (for ties)
                priority_order = ["service_recommendation", "network_troubleshooting", 
                                "knowledge_retrieval", "billing_account"]
                for category in priority_order:
                    if category in top_categories:
                        classification = category
                        break
            else:
                classification = top_categories[0]
        
        logger.info(f"Query classified as: {classification} (scores: {scores})")
        
        return {
            **state,
            "classification": classification,
            "location": location
        }
        
    except Exception as e:
        logger.error(f"Error in query classification: {str(e)}")
        return {
            **state,
            "classification": "fallback"
        }


def route_query(state: GraphState) -> Literal["crew_ai_node", "autogen_node", "langchain_node", "llamaindex_node", "fallback_handler"]:
    """
    Route the query to the appropriate AI subsystem based on classification.
    
    Args:
        state: Current graph state with classification
        
    Returns:
        Node name to route to
    """
    classification = state.get("classification", "fallback")
    
    routing_map = {
        "billing_account": "crew_ai_node",
        "network_troubleshooting": "autogen_node", 
        "service_recommendation": "langchain_node",
        "knowledge_retrieval": "llamaindex_node"
    }
    
    target_node = routing_map.get(classification, "fallback_handler")
    logger.info(f"Routing {classification} query to {target_node}")
    
    return target_node


def crew_ai_node(state: GraphState) -> Dict[str, Any]:
    """
    Handle billing and account queries using CrewAI agents.
    
    Calls process_billing_query(customer_id/email, query, location) as specified.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state with CrewAI response
    """
    try:
        logger.info("Processing query with CrewAI billing agents")
        
        # Extract customer info (if available) - try multiple formats
        customer_info = state.get("customer_info", {})
        customer_id = None
        
        if customer_info:
            # Try to get customer_id or email
            customer_id = customer_info.get("customer_id") or customer_info.get("email")
            
        # Log for debugging
        logger.info(f"Customer info extracted: {customer_info}")
        logger.info(f"Customer ID for billing: {customer_id}")
        
        query = state["query"]
        location = state.get("location")
        
        # Call CrewAI billing agents with customer_id (can be None) and location context
        response = process_billing_query(customer_id, query, location)
        
        # Ensure response is a clean string
        if hasattr(response, 'raw') and hasattr(response, 'content'):
            # Handle CrewAI response object
            response = str(response.raw if response.raw else response.content)
        else:
            response = str(response)
        
        response = response.strip()
        
        logger.info("CrewAI processing completed successfully")
        
        return {
            **state,
            "intermediate_responses": {
                **state.get("intermediate_responses", {}),
                "crew_ai": response
            }
        }
        
    except Exception as e:
        logger.error(f"Error in CrewAI node: {str(e)}")
        error_response = (
            "I encountered an issue while analyzing your billing question. "
            "Please try again or contact customer support for assistance."
        )
        return {
            **state,
            "intermediate_responses": {
                **state.get("intermediate_responses", {}),
                "crew_ai": error_response
            }
        }


def autogen_node(state: GraphState) -> Dict[str, Any]:
    """
    Handle network troubleshooting queries using AutoGen agents.
    
    Calls process_network_query(query, location) as specified.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state with AutoGen response
    """
    try:
        logger.info("Processing query with AutoGen network agents")
        
        query = state["query"]
        location = state.get("location")
        
        # Call AutoGen network agents with location context
        response = process_network_query(query, location)
        
        # Ensure response is a clean string
        response = str(response).strip()
        
        logger.info("AutoGen processing completed successfully")
        
        return {
            **state,
            "intermediate_responses": {
                **state.get("intermediate_responses", {}),
                "autogen": response
            }
        }
        
    except Exception as e:
        logger.error(f"Error in AutoGen node: {str(e)}")
        error_response = (
            "I encountered an issue while diagnosing your network problem. "
            "Please try basic troubleshooting steps like restarting your device "
            "or contact technical support."
        )
        return {
            **state,
            "intermediate_responses": {
                **state.get("intermediate_responses", {}),
                "autogen": error_response
            }
        }


def langchain_node(state: GraphState) -> Dict[str, Any]:
    """
    Handle service recommendation queries using LangChain agents.
    
    Calls process_recommendation_query(query) as specified.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state with LangChain response
    """
    try:
        logger.info("Processing query with LangChain service agents")
        
        query = state["query"]
        
        # Call LangChain service agents
        response = process_recommendation_query(query)
        
        # Ensure response is a clean string
        response = str(response).strip()
        
        logger.info("LangChain processing completed successfully")
        
        return {
            **state,
            "intermediate_responses": {
                **state.get("intermediate_responses", {}),
                "langchain": response
            }
        }
        
    except Exception as e:
        logger.error(f"Error in LangChain node: {str(e)}")
        error_response = (
            "I encountered an issue while analyzing your plan requirements. "
            "Please try again or speak with our sales team for personalized recommendations."
        )
        return {
            **state,
            "intermediate_responses": {
                **state.get("intermediate_responses", {}),
                "langchain": error_response
            }
        }


def llamaindex_node(state: GraphState) -> Dict[str, Any]:
    """
    Handle knowledge and technical queries using LlamaIndex agents.
    
    Calls process_knowledge_query(query) as specified.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state with LlamaIndex response
    """
    try:
        logger.info("Processing query with LlamaIndex knowledge agents")
        
        query = state["query"]
        
        # Call LlamaIndex knowledge agents
        response = process_knowledge_query(query)
        
        # Ensure response is a clean string
        response = str(response).strip()
        
        logger.info("LlamaIndex processing completed successfully")
        
        return {
            **state,
            "intermediate_responses": {
                **state.get("intermediate_responses", {}),
                "llamaindex": response
            }
        }
        
    except Exception as e:
        logger.error(f"Error in LlamaIndex node: {str(e)}")
        error_response = (
            "I encountered an issue while searching for technical information. "
            "Please try rephrasing your question or check our help documentation."
        )
        return {
            **state,
            "intermediate_responses": {
                **state.get("intermediate_responses", {}),
                "llamaindex": error_response
            }
        }


def fallback_handler(state: GraphState) -> Dict[str, Any]:
    """
    Handle queries that couldn't be classified or routed properly.
    
    Provides helpful suggestions for billing, network issues, plan recommendations, 
    and technical support as specified in requirements.
    
    Args:
        state: Current graph state
        
    Returns:
        Updated state with fallback response
    """
    logger.info("Processing query with fallback handler")
    
    fallback_response = """I'm sorry, I couldn't understand your question clearly. 

I can help you with:

🧾 **Billing & Account Questions**
- "Why is my bill higher this month?"
- "Explain the charges on my statement"
- "What addons do I have?"

📶 **Network Issues** 
- "I have no service in my area"
- "My calls keep dropping"
- "Data connection is slow"

📱 **Plan Recommendations**
- "What's the best family plan?"
- "I need unlimited data"
- "Best plan for international roaming"

🔧 **Technical Support**
- "How do I configure APN settings?"
- "What is VoLTE and how to enable it?"
- "5G coverage in my area"

Please try rephrasing your question using one of these topics, or ask about billing, network issues, plan recommendations, or technical support!"""
    
    return {
        **state,
        "intermediate_responses": {
            **state.get("intermediate_responses", {}),
            "fallback": fallback_response
        }
    }


def formulate_response(state: GraphState) -> Dict[str, Any]:
    """
    Formulate the final response from agent outputs and update conversation history.
    
    Ensures proper key reading from intermediate_responses and maintains chat history.
    The final_response will be exactly what Streamlit displays to the user.
    
    Args:
        state: Current graph state with intermediate responses
        
    Returns:
        Updated state with final response and updated chat history
    """
    try:
        logger.info("Formulating final response")
        
        intermediate_responses = state.get("intermediate_responses", {})
        classification = state.get("classification", "unknown")
        
        # Map classification to the correct intermediate response key
        response_key_map = {
            "billing_account": "crew_ai",
            "network_troubleshooting": "autogen",
            "service_recommendation": "langchain", 
            "knowledge_retrieval": "llamaindex",
            "fallback": "fallback"
        }
        
        # Get the correct response key based on classification
        expected_key = response_key_map.get(classification)
        
        # Find the response from the correct agent
        final_response = ""
        agent_used = "unknown"
        
        if expected_key and expected_key in intermediate_responses:
            final_response = intermediate_responses[expected_key]
            agent_map = {
                "crew_ai": "CrewAI Billing",
                "autogen": "AutoGen Network", 
                "langchain": "LangChain Service",
                "llamaindex": "LlamaIndex Knowledge",
                "fallback": "Fallback Handler"
            }
            agent_used = agent_map.get(expected_key, "Unknown Agent")
        else:
            # Fallback: check any available response
            if "crew_ai" in intermediate_responses:
                final_response = intermediate_responses["crew_ai"]
                agent_used = "CrewAI Billing"
            elif "autogen" in intermediate_responses:
                final_response = intermediate_responses["autogen"]
                agent_used = "AutoGen Network"
            elif "langchain" in intermediate_responses:
                final_response = intermediate_responses["langchain"]
                agent_used = "LangChain Service"
            elif "llamaindex" in intermediate_responses:
                final_response = intermediate_responses["llamaindex"]
                agent_used = "LlamaIndex Knowledge"
            elif "fallback" in intermediate_responses:
                final_response = intermediate_responses["fallback"]
                agent_used = "Fallback Handler"
            else:
                final_response = "I apologize, but I couldn't process your request properly. Please try again."
                agent_used = "Error Handler"
        
        # Clean and format the response - ensure it's a clean string
        final_response = str(final_response).strip()
        
        # Ensure we don't return empty responses
        if not final_response:
            final_response = "I apologize, but I couldn't generate a proper response. Please try rephrasing your question."
            agent_used = "Error Handler"
        
        # Get existing chat history and preserve it
        chat_history = list(state.get("chat_history", []))
        
        # Create new chat entry
        new_chat_entry = {
            "role": "user",
            "content": state["query"]
        }
        
        new_assistant_entry = {
            "role": "assistant", 
            "content": final_response,
            "agent_used": agent_used,
            "classification": classification
        }
        
        # Add to chat history
        chat_history.append(new_chat_entry)
        chat_history.append(new_assistant_entry)
        
        logger.info(f"Final response formulated using {agent_used} (classification: {classification})")
        logger.info(f"Response length: {len(final_response)} characters")
        
        return {
            **state,
            "final_response": final_response,
            "chat_history": chat_history,
            "agent_used": agent_used
        }
        
    except Exception as e:
        logger.error(f"Error in formulating response: {str(e)}")
        error_response = (
            "I apologize, but I encountered an issue while processing your request. "
            "Please try again or contact customer support for assistance."
        )
        
        # Preserve existing chat history even on error
        chat_history = list(state.get("chat_history", []))
        chat_history.append({"role": "user", "content": state.get("query", "")})
        chat_history.append({"role": "assistant", "content": error_response, "agent_used": "error_handler"})
        
        return {
            **state,
            "final_response": error_response,
            "chat_history": chat_history,
            "agent_used": "error_handler"
        }


def create_telecom_graph():
    """
    Create and return the complete LangGraph workflow for the Telecom Service Assistant.
    
    Returns:
        Compiled StateGraph ready for execution
    """
    logger.info("Creating Telecom Service Assistant graph")
    
    # Initialize the graph
    workflow = StateGraph(GraphState)
    
    # Add all nodes
    workflow.add_node("classify_query", classify_query)
    workflow.add_node("crew_ai_node", crew_ai_node)
    workflow.add_node("autogen_node", autogen_node)
    workflow.add_node("langchain_node", langchain_node)
    workflow.add_node("llamaindex_node", llamaindex_node)
    workflow.add_node("fallback_handler", fallback_handler)
    workflow.add_node("formulate_response", formulate_response)
    
    # Set entry point
    workflow.set_entry_point("classify_query")
    
    # Add conditional routing from classification to appropriate agent
    workflow.add_conditional_edges(
        "classify_query",
        route_query,
        {
            "crew_ai_node": "crew_ai_node",
            "autogen_node": "autogen_node", 
            "langchain_node": "langchain_node",
            "llamaindex_node": "llamaindex_node",
            "fallback_handler": "fallback_handler"
        }
    )
    
    # All agent nodes lead to response formulation
    workflow.add_edge("crew_ai_node", "formulate_response")
    workflow.add_edge("autogen_node", "formulate_response")
    workflow.add_edge("langchain_node", "formulate_response")
    workflow.add_edge("llamaindex_node", "formulate_response")
    workflow.add_edge("fallback_handler", "formulate_response")
    
    # Final response leads to end
    workflow.add_edge("formulate_response", END)
    
    # Compile the graph
    graph = workflow.compile()
    
    logger.info("Telecom Service Assistant graph created successfully")
    return graph


# Export the graph creation function
__all__ = ["create_telecom_graph"]
