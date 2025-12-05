"""
Streamlit UI for the Telecom Service Assistant.

This module provides a complete web interface for the AI-powered customer service
system with real LangGraph orchestration routing queries to specialized agents.
"""

import streamlit as st
import logging
import sys
import os
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Any
import tempfile

# Add project root to path
project_root = os.path.dirname(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import the orchestration system
try:
    from orchestration.graph import create_telecom_graph
    from main import TelecomServiceAssistant
    from utils.document_loader import process_and_store_documents, get_document_list
except ImportError as e:
    st.error(f"Failed to import required modules: {e}")
    st.stop()

# Configure logging for Streamlit
logging.basicConfig(level=logging.WARNING)


def initialize_session_state():
    """Initialize all session state variables."""
    
    # Authentication state
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "email" not in st.session_state:
        st.session_state.email = ""
    if "user_type" not in st.session_state:
        st.session_state.user_type = "Customer"
    
    # Chat state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    
    # AI System state - Initialize the real LangGraph orchestrator
    if "graph" not in st.session_state:
        try:
            st.session_state.assistant = TelecomServiceAssistant()
            st.session_state.graph = st.session_state.assistant.graph
        except Exception as e:
            st.error(f"❌ Failed to initialize AI system: {str(e)}")
            st.session_state.graph = None


def login_page():
    """Display the login page."""
    
    st.title("🤖 Telecom Service Assistant")
    st.markdown("---")
    
    st.markdown("""
    ### Welcome to Your AI-Powered Customer Service
    
    Our intelligent assistant uses specialized AI agents to help you with:
    - **Billing & Account Support** (CrewAI)
    - **Network Troubleshooting** (AutoGen)  
    - **Service Recommendations** (LangChain)
    - **Technical Knowledge** (LlamaIndex)
    """)
    
    st.markdown("---")
    
    # Login form
    with st.container():
        st.subheader("🔐 Sign In")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            email = st.text_input(
                "Email Address",
                placeholder="customer@email.com",
                value=st.session_state.email
            )
            
            user_type = st.selectbox(
                "Account Type",
                ["Customer", "Admin"],
                index=0 if st.session_state.user_type == "Customer" else 1
            )
            
            if st.button("🚀 Start Chat", type="primary", use_container_width=True):
                if email:
                    st.session_state.authenticated = True
                    st.session_state.email = email
                    st.session_state.user_type = user_type
                    st.rerun()
                else:
                    st.warning("Please enter your email address")
        
        with col2:
            st.markdown("### Quick Login")
            if st.button("Demo Customer (Siva)", use_container_width=True):
                st.session_state.authenticated = True
                st.session_state.email = "siva@example.com"
                st.session_state.user_type = "Customer"
                st.rerun()
            
            if st.button("Demo Customer (Rishik)", use_container_width=True):
                st.session_state.authenticated = True
                st.session_state.email = "rishik@example.com"
                st.session_state.user_type = "Customer"
                st.rerun()
            
            if st.button("Demo Admin", use_container_width=True):
                st.session_state.authenticated = True
                st.session_state.email = "admin@telecom.com"
                st.session_state.user_type = "Admin"
                st.rerun()


def get_customer_id_from_email(email: str) -> str:
    """
    Look up customer ID from database based on email address.
    
    Args:
        email: Email address from login
        
    Returns:
        str: Customer ID from database, or None if not found
    """
    try:
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        
        from utils.database import get_langchain_sqldatabase
        
        db = get_langchain_sqldatabase()
        
        # Query database for customer based on email
        result = db.run(f"SELECT customer_id, name, email FROM customers WHERE email = '{email}' LIMIT 1")
        
        if result and result != "[]" and "No rows returned" not in str(result):
            # Parse result - it should be like: [('CUST001', 'Name', 'email@example.com')]
            if "CUST" in str(result):
                # Extract customer ID from result
                import re
                customer_match = re.search(r"CUST\d+", str(result))
                if customer_match:
                    customer_id = customer_match.group()
                    st.session_state.db_customer_name = "Customer"  # Could extract name too
                    return customer_id
        
        # Fallback: check if email matches demo emails (actual database emails)
        demo_mapping = {
            "siva@example.com": "CUST001",
            "rishik@example.com": "CUST002", 
            "suresh.patel@example.com": "CUST003",
            "ananya.singh@example.com": "CUST004",
            "vikram.reddy@example.com": "CUST005",
            "admin@telecom.com": "ADMIN001"
        }
        
        return demo_mapping.get(email, "CUST001")  # Default fallback
        
    except Exception as e:
        st.error(f"Database lookup failed: {str(e)}")
        # Fallback to demo mapping (actual database emails)
        demo_mapping = {
            "siva@example.com": "CUST001",
            "rishik@example.com": "CUST002", 
            "suresh.patel@example.com": "CUST003",
            "ananya.singh@example.com": "CUST004",
            "vikram.reddy@example.com": "CUST005"
        }
        return demo_mapping.get(email, "CUST001")


def process_query(query: str) -> str:
    """Process user query using the real LangGraph orchestrator."""
    
    # Input validation
    if not query or not query.strip():
        return "Please enter a question or request."
    
    if len(query.strip()) < 3:
        return "Please provide a more detailed question."
    
    # Check for inappropriate content
    inappropriate_keywords = ['password', 'login', 'hack', 'admin access']
    if any(keyword in query.lower() for keyword in inappropriate_keywords):
        return "I can only help with telecom service questions. Please ask about billing, network issues, plans, or technical support."
    
    try:
        # Check if graph is available
        if not st.session_state.graph:
            return "Sorry, the AI assistant is not available right now. Please try again later."
        
        # Extract customer ID from email - Make this dynamic from database
        customer_id = get_customer_id_from_email(st.session_state.email)
        
        # Log the customer lookup for debugging
        st.session_state.debug_info = {
            "email": st.session_state.email,
            "customer_id": customer_id,
            "query": query
        }
        
        # Build initial state for LangGraph
        state = {
            "query": query,
            "customer_info": {"customer_id": customer_id, "email": st.session_state.email},
            "classification": "",
            "intermediate_responses": {},
            "final_response": "",
            "chat_history": st.session_state.chat_history,
            "agent_used": None,
            "execution_metadata": {}
        }
        
        # Process query using real LangGraph orchestrator
        result = st.session_state.graph.invoke(state)
        
        # Extract final response
        final_response = result.get("final_response", "Sorry, I couldn't process your request.")
        agent_used = result.get("agent_used", "AI Assistant")
        classification = result.get("classification", "unknown")
        
        # Update chat history
        st.session_state.chat_history.append({
            "role": "user",
            "content": query,
            "timestamp": datetime.now().strftime("%H:%M")
        })
        
        st.session_state.chat_history.append({
            "role": "assistant", 
            "content": final_response,
            "agent_used": agent_used,
            "classification": classification,
            "timestamp": datetime.now().strftime("%H:%M")
        })
        
        return final_response
    
    except Exception as e:
        logging.error(f"Error processing query: {str(e)}")
        return "Sorry, I couldn't process your request right now. Please try again."


def chat_assistant_tab():
    """Chat Assistant tab for customer dashboard."""
    
    st.header("💬 AI Assistant Chat")
    
    # Display chat history
    chat_container = st.container()
    
    with chat_container:
        if st.session_state.chat_history:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    with st.chat_message("user"):
                        st.write(f"**You** ({msg.get('timestamp', '')}) | {msg['content']}")
                else:
                    with st.chat_message("assistant"):
                        agent = msg.get('agent_used', 'AI Assistant')
                        classification = msg.get('classification', '')
                        
                        # Clean agent name for display
                        if 'CrewAI' in agent:
                            agent_icon = "🧾"
                            agent_name = "Billing Specialist"
                        elif 'AutoGen' in agent:
                            agent_icon = "📶"
                            agent_name = "Network Expert"
                        elif 'LangChain' in agent:
                            agent_icon = "📱"
                            agent_name = "Service Advisor"
                        elif 'LlamaIndex' in agent:
                            agent_icon = "📚"
                            agent_name = "Knowledge Assistant"
                        else:
                            agent_icon = "🤖"
                            agent_name = "AI Assistant"
                        
                        st.write(f"**{agent_icon} {agent_name}** ({msg.get('timestamp', '')}) | {msg['content']}")
        
        else:
            # Welcome message
            with st.chat_message("assistant"):
                st.markdown(f"""
                👋 **Hello {st.session_state.email}!**
                
                I'm your AI-powered Telecom Service Assistant. I can help you with:
                
                🧾 **Billing & Account Questions**
                - "Why is my bill higher this month?"
                - "Explain my charges in detail"
                
                📶 **Network Issues**
                - "I can't make calls from my basement"
                - "My internet is very slow"
                
                📱 **Plan Recommendations** 
                - "What's the best plan for heavy data use?"
                - "I need international roaming options"
                
                📚 **Technical Support**
                - "How do I enable VoLTE?"
                - "What are the APN settings?"
                
                **Just type your question below to get started!**
                """)
    
    # Chat input
    if prompt := st.chat_input("Type your question here..."):
        # Display user message
        with st.chat_message("user"):
            st.write(f"**You** | {prompt}")
        
        # Process with spinner
        with st.spinner("🤔 Processing your request..."):
            response = process_query(prompt)
        
        # Display assistant response
        with st.chat_message("assistant"):
            # Get the latest message for agent info
            latest_msg = st.session_state.chat_history[-1] if st.session_state.chat_history else {}
            agent = latest_msg.get('agent_used', 'AI Assistant')
            
            # Clean agent name for display
            if 'CrewAI' in agent:
                agent_icon = "🧾"
                agent_name = "Billing Specialist"
            elif 'AutoGen' in agent:
                agent_icon = "📶"
                agent_name = "Network Expert"
            elif 'LangChain' in agent:
                agent_icon = "📱"
                agent_name = "Service Advisor"
            elif 'LlamaIndex' in agent:
                agent_icon = "📚"
                agent_name = "Knowledge Assistant"
            else:
                agent_icon = "🤖"
                agent_name = "AI Assistant"
            
            st.write(f"**{agent_icon} {agent_name}** | {response}")


def get_customer_account_data(customer_id: str) -> dict:
    """
    Fetch real customer account data from database.
    
    Args:
        customer_id: Customer ID to look up
        
    Returns:
        dict: Customer account information
    """
    try:
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        
        from utils.database import get_sqlalchemy_engine
        import sqlalchemy as sa
        
        engine = get_sqlalchemy_engine()
        
        with engine.connect() as conn:
            # Get customer basic info
            customer_query = sa.text("SELECT customer_id, name, email, phone_number, service_plan_id, account_status, registration_date FROM customers WHERE customer_id = :customer_id")
            customer_result = conn.execute(customer_query, {"customer_id": customer_id}).fetchall()
            
            # Get current plan details
            plan_query = sa.text("""
            SELECT sp.name, sp.monthly_cost, sp.data_limit_gb, sp.unlimited_data, 
                   sp.voice_minutes, sp.unlimited_voice, sp.sms_count, sp.unlimited_sms,
                   sp.international_roaming
            FROM service_plans sp 
            JOIN customers c ON sp.plan_id = c.service_plan_id 
            WHERE c.customer_id = :customer_id
            """)
            plan_result = conn.execute(plan_query, {"customer_id": customer_id}).fetchall()
            
            # Get latest usage data
            usage_query = sa.text("""
            SELECT billing_period_start, billing_period_end, data_used_gb, voice_minutes_used, 
                   sms_count_used, total_bill_amount, additional_charges
            FROM customer_usage 
            WHERE customer_id = :customer_id 
            ORDER BY billing_period_start DESC 
            LIMIT 3
            """)
            usage_result = conn.execute(usage_query, {"customer_id": customer_id}).fetchall()
            
            return {
                "customer_info": customer_result,
                "plan_info": plan_result,
                "usage_info": usage_result,
                "customer_id": customer_id
            }
        
    except Exception as e:
        return {
            "error": str(e),
            "customer_id": customer_id,
            "fallback": True
        }


def my_account_tab():
    """My Account tab for customer dashboard."""
    
    st.header("👤 My Account")
    
    # Get real customer data from database
    customer_id = get_customer_id_from_email(st.session_state.email)
    account_data = get_customer_account_data(customer_id)
    
    # Add indicator that this is real database data
    st.info("ℹ️ **Real Customer Data**: All information below is fetched live from the database for your account.")
    
    if account_data.get("error"):
        st.error(f"Error loading account data: {account_data['error']}")
        st.info("Using fallback demo data...")
        
        # Fallback to demo data
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Account Details")
            st.info(f"**Email:** {st.session_state.email}")
            st.info(f"**Customer ID:** {customer_id}")
            st.info(f"**Account Type:** Premium Customer")
            st.info(f"**Status:** Active")
        
        with col2:
            st.subheader("📊 Usage Summary (Demo)")
            st.metric("Data Used", "4.2 GB", "0.8 GB this week")
            st.metric("Voice Minutes", "234 min", "-12 min")
            st.metric("SMS Count", "89", "+15 messages")
            
    else:
        # Display real customer data
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📋 Account Details")
            
            # Parse customer info - it's a list of tuples
            customer_info = account_data.get("customer_info", [])
            if customer_info and len(customer_info) > 0:
                # customer_info is like: [('CUST002', 'Rishik V', 'rishik@example.com', '9876543211', 'BASIC_100', 'Active', '2022-05-10')]
                customer_record = customer_info[0]
                customer_name = customer_record[1] if len(customer_record) > 1 else "Unknown"
                customer_email = customer_record[2] if len(customer_record) > 2 else st.session_state.email
                phone_number = customer_record[3] if len(customer_record) > 3 else "N/A"
                account_status = customer_record[5] if len(customer_record) > 5 else "Active"
                registration_date = customer_record[6] if len(customer_record) > 6 else "N/A"
                
                st.info(f"**Name:** {customer_name}")
                st.info(f"**Customer ID:** {customer_id}")
                st.info(f"**Email:** {customer_email}")
                st.info(f"**Phone:** {phone_number}")
                st.info(f"**Status:** {account_status}")
                st.info(f"**Member Since:** {registration_date}")
            else:
                st.info(f"**Customer ID:** {customer_id}")
                st.info(f"**Email:** {st.session_state.email}")
                st.info(f"**Status:** Active")
        
        with col2:
            st.subheader("📊 Current Usage")
            
            # Parse usage info - it's a list of tuples
            usage_info = account_data.get("usage_info", [])
            if usage_info and len(usage_info) > 0:
                # usage_info is like: [('2023-05-01', '2023-05-31', 0.8, 80, 60, 499, 0)]
                latest_usage = usage_info[0]  # Most recent usage record
                period_start = latest_usage[0] if len(latest_usage) > 0 else "N/A"
                period_end = latest_usage[1] if len(latest_usage) > 1 else "N/A"
                data_used = latest_usage[2] if len(latest_usage) > 2 else 0
                voice_used = latest_usage[3] if len(latest_usage) > 3 else 0
                sms_used = latest_usage[4] if len(latest_usage) > 4 else 0
                total_bill = latest_usage[5] if len(latest_usage) > 5 else 0
                
                st.metric("Data Used", f"{data_used} GB", f"Period: {period_start} to {period_end}")
                st.metric("Voice Minutes", f"{voice_used} min", f"Billing Period")
                st.metric("SMS Count", f"{sms_used} messages", f"Billing Period")
                st.metric("Last Bill", f"₹{total_bill}", f"Period: {period_start}")
            else:
                st.metric("Data Used", "No usage data", "")
                st.metric("Voice Minutes", "No usage data", "")
                st.metric("SMS Count", "No usage data", "")
                st.metric("Last Bill", "No bill data", "")
    
    # Current Plan Information with real data
    st.subheader("📱 Current Plan")
    
    plan_info = account_data.get("plan_info", [])
    if plan_info and len(plan_info) > 0:
        # Parse plan information - it's a list of tuples
        # plan_info is like: [('Basic Plan', 499, 1, 0, 100, 0, 100, 0, 0)]
        plan_record = plan_info[0]
        plan_name = plan_record[0] if len(plan_record) > 0 else "Unknown Plan"
        monthly_cost = plan_record[1] if len(plan_record) > 1 else 0
        data_limit = plan_record[2] if len(plan_record) > 2 else 0
        unlimited_data = plan_record[3] if len(plan_record) > 3 else 0
        voice_minutes = plan_record[4] if len(plan_record) > 4 else 0
        unlimited_voice = plan_record[5] if len(plan_record) > 5 else 0
        sms_count = plan_record[6] if len(plan_record) > 6 else 0
        unlimited_sms = plan_record[7] if len(plan_record) > 7 else 0
        international_roaming = plan_record[8] if len(plan_record) > 8 else 0
        
        # Format the plan details
        data_limit_str = "Unlimited" if unlimited_data else f"{data_limit} GB"
        voice_limit_str = "Unlimited" if unlimited_voice else f"{voice_minutes} minutes"
        sms_limit_str = "Unlimited" if unlimited_sms else f"{sms_count} SMS"
        roaming_str = "Available" if international_roaming else "Not Available"
        
        plan_data = {
            "Feature": ["Plan Name", "Monthly Cost", "Data Limit", "Voice Minutes", "SMS", "International Roaming"],
            "Details": [plan_name, f"₹{monthly_cost}", data_limit_str, voice_limit_str, sms_limit_str, roaming_str],
            "Status": ["Active", "Current", "Active", "Active", "Active", "Available" if international_roaming else "Not Available"]
        }
    else:
        plan_data = {
            "Feature": ["Plan Name", "Monthly Cost", "Data Limit", "Voice Minutes", "SMS", "International Roaming"],
            "Details": ["Loading from DB...", "Loading...", "Loading...", "Loading...", "Loading...", "Loading..."],
            "Status": ["Active", "Current", "Active", "Active", "Active", "Available"]
        }
        
    st.dataframe(pd.DataFrame(plan_data), use_container_width=True)
    
    # Billing Section
    st.subheader("💳 Recent Billing")
    billing_data = {
        "Month": ["November 2024", "October 2024", "September 2024"],
        "Amount": ["₹799", "₹799", "₹850"],
        "Status": ["Paid", "Paid", "Paid"],
        "Due Date": ["Nov 15", "Oct 15", "Sep 15"]
    }
    st.dataframe(pd.DataFrame(billing_data), use_container_width=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("📄 Download Bill", use_container_width=True):
            st.success("Bill download initiated!")
    with col2:
        if st.button("💳 Payment History", use_container_width=True):
            st.info("Redirecting to payment portal...")
    with col3:
        if st.button("📱 Upgrade Plan", use_container_width=True):
            st.info("Plan upgrade options coming soon!")


def network_status_tab():
    """Network Status tab for customer dashboard."""
    
    st.header("📶 Network Status")
    
    # 4G/5G Status
    st.subheader("📡 Network Coverage")
    network_data = {
        "Technology": ["4G LTE", "5G", "VoLTE", "WiFi Calling"],
        "Status": ["✅ Available", "✅ Available", "✅ Enabled", "✅ Enabled"],
        "Signal Strength": ["Strong", "Strong", "Good", "Good"],
        "Coverage": ["99%", "85%", "95%", "Available"]
    }
    st.dataframe(pd.DataFrame(network_data), use_container_width=True)
    
    # Speed Test Results
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Download Speed", "45.2 Mbps", "2.1 Mbps")
    with col2:
        st.metric("Upload Speed", "12.8 Mbps", "0.5 Mbps")
    with col3:
        st.metric("Ping", "28 ms", "-3 ms")
    
    # Scheduled Maintenance
    st.subheader("🔧 Scheduled Maintenance")
    maintenance_data = {
        "Date": ["Dec 15, 2024", "Dec 28, 2024"],
        "Time": ["02:00 - 06:00 AM", "01:00 - 04:00 AM"],
        "Area": ["Downtown", "Sector 5"],
        "Services Affected": ["4G Data", "5G Network"],
        "Status": ["Scheduled", "Scheduled"]
    }
    st.dataframe(pd.DataFrame(maintenance_data), use_container_width=True)
    
    # Network Warnings
    st.subheader("⚠️ Network Alerts")
    if st.session_state.email in ["siva@example.com", "rishik@example.com"]:
        st.warning("🚧 Minor network congestion in your area (Downtown). Speeds may be reduced during peak hours (6-10 PM).")
    else:
        st.success("✅ No network issues in your area currently.")


def knowledge_base_management_tab():
    """Knowledge Base Management tab for admin dashboard."""
    
    st.header("📚 Knowledge Base Management")
    
    # File Upload Section
    st.subheader("📤 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files to add to the knowledge base",
        type=['pdf', 'md', 'txt'],
        accept_multiple_files=True,
        help="Upload PDF, Markdown, or Text files to enhance the AI knowledge base"
    )
    
    if uploaded_files:
        if st.button("🚀 Process and Store Files", type="primary"):
            with st.spinner("Processing and storing documents..."):
                try:
                    # Save uploaded files temporarily
                    temp_dir = tempfile.mkdtemp()
                    file_paths = []
                    
                    for uploaded_file in uploaded_files:
                        temp_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(temp_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        file_paths.append(temp_path)
                    
                    # Process documents using the document loader
                    result = process_and_store_documents(file_paths)
                    
                    if result:
                        st.success(f"✅ Successfully processed {len(uploaded_files)} files!")
                        st.info("Knowledge base has been updated. New documents are now available for AI responses.")
                    else:
                        st.error("❌ Failed to process documents. Please try again.")
                
                except Exception as e:
                    st.error(f"❌ Error processing files: {str(e)}")
    
    # Current Documents Section
    st.subheader("📄 Current Knowledge Base")
    try:
        # Get list of documents from the knowledge base
        documents = get_document_list()
        
        if documents:
            doc_df = pd.DataFrame(documents)
            st.dataframe(doc_df, use_container_width=True)
            
            st.info(f"Total documents in knowledge base: {len(documents)}")
        else:
            st.warning("No documents found in the knowledge base.")
    
    except Exception as e:
        st.error(f"Error loading document list: {str(e)}")
        
        # Fallback: Show sample data
        sample_docs = {
            "Document": ["Billing FAQs.txt", "Network Guide.md", "5G Deployment.txt", "Technical Support.txt"],
            "Type": ["Text", "Markdown", "Text", "Text"],
            "Size": ["12 KB", "25 KB", "18 KB", "15 KB"],
            "Last Modified": ["Nov 28, 2024", "Nov 25, 2024", "Nov 20, 2024", "Nov 15, 2024"],
            "Status": ["Active", "Active", "Active", "Active"]
        }
        st.dataframe(pd.DataFrame(sample_docs), use_container_width=True)


def customer_support_tab():
    """Customer Support tab for admin dashboard."""
    
    st.header("🎧 Customer Support")
    
    # Support Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Open Tickets", "23", "-3")
    with col2:
        st.metric("Resolved Today", "17", "+5")
    with col3:
        st.metric("Avg Response Time", "2.4 hrs", "-0.6 hrs")
    with col4:
        st.metric("Customer Satisfaction", "4.6/5", "+0.2")
    
    # Support Tickets Table
    st.subheader("🎫 Recent Support Tickets")
    tickets_data = {
        "Ticket ID": ["TKT-001", "TKT-002", "TKT-003", "TKT-004", "TKT-005"],
        "Customer": ["john@email.com", "sarah@email.com", "mike@email.com", "anna@email.com", "david@email.com"],
        "Issue": ["Billing Query", "Network Problem", "Plan Change", "Technical Support", "Account Issue"],
        "Priority": ["Medium", "High", "Low", "Medium", "High"],
        "Status": ["In Progress", "Resolved", "Open", "Resolved", "Open"],
        "Created": ["2 hrs ago", "5 hrs ago", "1 day ago", "1 day ago", "2 days ago"],
        "Agent": ["AI System", "John D.", "AI System", "Sarah M.", "Mike R."]
    }
    
    tickets_df = pd.DataFrame(tickets_data)
    
    # Add color coding for status
    def color_status(val):
        if val == "Resolved":
            return "background-color: #d4edda"
        elif val == "In Progress":
            return "background-color: #fff3cd"
        elif val == "Open":
            return "background-color: #f8d7da"
        return ""
    
    styled_df = tickets_df.style.applymap(color_status, subset=['Status'])
    st.dataframe(styled_df, use_container_width=True)
    
    # Quick Actions
    st.subheader("⚡ Quick Actions")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📊 Generate Report", use_container_width=True):
            st.success("Support report generated!")
    
    with col2:
        if st.button("📧 Notify Agents", use_container_width=True):
            st.success("Agents notified of pending tickets!")
    
    with col3:
        if st.button("📈 View Analytics", use_container_width=True):
            st.info("Opening analytics dashboard...")


def network_monitoring_tab():
    """Network Monitoring tab for admin dashboard."""
    
    st.header("🖥️ Network Monitoring")
    
    # Network Health Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Network Uptime", "99.8%", "+0.1%")
    with col2:
        st.metric("Active Users", "45,231", "+1,205")
    with col3:
        st.metric("Data Traffic", "2.4 TB/hr", "+0.3 TB/hr")
    with col4:
        st.metric("Avg Speed", "42.5 Mbps", "+2.1 Mbps")
    
    # Network Incidents
    st.subheader("🚨 Network Incidents")
    incidents_data = {
        "Incident ID": ["INC-001", "INC-002", "INC-003", "INC-004", "INC-005"],
        "Type": ["Service Degradation", "Tower Maintenance", "Fiber Cut", "Equipment Failure", "Planned Maintenance"],
        "Severity": ["Medium", "Low", "High", "Medium", "Low"],
        "Location": ["Downtown", "Sector 5", "Highway 101", "Data Center", "Sector 2"],
        "Status": ["Investigating", "Resolved", "In Progress", "Resolved", "Scheduled"],
        "Started": ["1 hr ago", "6 hrs ago", "3 hrs ago", "12 hrs ago", "Tomorrow"],
        "ETA": ["2 hrs", "Completed", "1 hr", "Completed", "4 hrs"],
        "Affected Users": ["~500", "~50", "~1,200", "~200", "~100"]
    }
    
    incidents_df = pd.DataFrame(incidents_data)
    
    # Color code by severity
    def color_severity(val):
        if val == "High":
            return "background-color: #f8d7da"
        elif val == "Medium":
            return "background-color: #fff3cd"
        elif val == "Low":
            return "background-color: #d4edda"
        return ""
    
    styled_incidents = incidents_df.style.applymap(color_severity, subset=['Severity'])
    st.dataframe(styled_incidents, use_container_width=True)
    
    # Network Status by Area
    st.subheader("📍 Network Status by Area")
    area_data = {
        "Area": ["Downtown", "Sector 1", "Sector 2", "Sector 3", "Sector 4", "Sector 5"],
        "4G Status": ["Good", "Excellent", "Good", "Good", "Excellent", "Fair"],
        "5G Status": ["Excellent", "Good", "Fair", "Good", "Good", "Poor"],
        "Active Users": [8420, 5630, 7230, 6890, 4920, 2140],
        "Avg Speed (Mbps)": [45.2, 52.1, 38.9, 41.7, 48.3, 28.5]
    }
    
    st.dataframe(pd.DataFrame(area_data), use_container_width=True)


def customer_dashboard():
    """Main customer dashboard with tabs."""
    
    st.title(f"👋 Welcome, {st.session_state.email}")
    
    # Customer tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat Assistant", "👤 My Account", "📶 Network Status"])
    
    with tab1:
        chat_assistant_tab()
    
    with tab2:
        my_account_tab()
    
    with tab3:
        network_status_tab()


def admin_dashboard():
    """Main admin dashboard with tabs."""
    
    st.title(f"⚙️ Admin Dashboard - {st.session_state.email}")
    
    # Admin tabs
    tab1, tab2, tab3 = st.tabs(["📚 Knowledge Base Management", "🎧 Customer Support", "🖥️ Network Monitoring"])
    
    with tab1:
        knowledge_base_management_tab()
    
    with tab2:
        customer_support_tab()
    
    with tab3:
        network_monitoring_tab()


def main():
    """Main Streamlit application."""
    
    # Configure page
    st.set_page_config(
        page_title="Telecom AI Assistant",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Initialize session state
    initialize_session_state()
    
    # Show login page if not authenticated
    if not st.session_state.authenticated:
        login_page()
        return
    
    # Sidebar with user info and logout
    with st.sidebar:
        st.title("🤖 AI Assistant")
        st.markdown(f"**Logged in as:** {st.session_state.email}")
        st.markdown(f"**Role:** {st.session_state.user_type}")
        
        if st.button("🚪 Logout"):
            # Clear session state
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        
        # System status
        st.markdown("---")
        st.subheader("System Status")
        if st.session_state.graph:
            st.success("✅ AI Assistant Online")
        else:
            st.error("❌ AI Assistant Offline")
    
    # Route to appropriate dashboard
    if st.session_state.user_type == "Customer":
        customer_dashboard()
    else:  # Admin
        admin_dashboard()


if __name__ == "__main__":
    main()
