"""
Telecom Service Assistant - AI Agents Package

This package contains specialized AI agents for different aspects of telecom customer service:

- knowledge_agents: Knowledge retrieval using LlamaIndex RouterQueryEngine
- billing_agents: Billing and payment assistance (implemented with intelligent data gathering)
- network_agents: Network and technical support (implemented with location-aware analysis)
- service_agents: Service plan and account management (implemented)
"""

# Temporarily comment out to avoid LlamaIndex dependency issues
# from .knowledge_agents import process_knowledge_query, create_knowledge_engine

# Import working agents
from .billing_agents import process_billing_query
from .network_agents import process_network_query, analyze_network_speed_from_database

__all__ = [
    # 'process_knowledge_query',
    # 'create_knowledge_engine',
    'process_billing_query',
    'process_network_query',
    'analyze_network_speed_from_database'
]
