"""
Billing and Account Support Agents using CrewAI.

This module provides billing analysis and plan optimization capabilities for the 
Telecom Service Assistant using CrewAI multi-agent coordination with SQL database access.
"""

import logging
from typing import Optional

# CrewAI imports
from crewai import Agent, Task, Crew, Process
from crewai.tools import BaseTool

# LangChain imports
from langchain_openai import ChatOpenAI

# Local imports
from config.config import OPENAI_MODEL, OPENAI_API_KEY
from utils.database import get_langchain_sqldatabase

# Configure logging
logger = logging.getLogger(__name__)


class PlanDocumentationTool(BaseTool):
    """Tool for accessing plan documentation and billing explanations."""
    
    name: str = "plan_documentation_tool"
    description: str = (
        "Access plan documentation to explain billing charges, fees, and terms. "
        "Use this to explain early termination fees, Value Added Services, "
        "plan features, and other billing-related questions."
    )
    
    def _run(self, query: str) -> str:
        """Get plan documentation for billing explanations."""
        try:
            # Plan documentation for billing explanations
            billing_knowledge = {
                "early_termination": {
                    "Basic Plan": "Early termination fee: ₹999 (12-month contract)",
                    "Standard Plan": "Early termination fee: ₹999 (12-month contract)", 
                    "Premium Unlimited": "Early termination fee: ₹999 (12-month contract)",
                    "Family Share": "Early termination fee: ₹999 (12-month contract)",
                    "Business Essential": "Early termination fee: ₹999 (12-month contract)",
                    "general": "Early termination fees apply if canceling before contract completion. Fee varies by plan and remaining contract period."
                },
                "value_added_services": {
                    "common_vas": [
                        "Caller Tune Service: ₹30/month",
                        "SMS Pack (100 SMS): ₹50/month", 
                        "Mobile Insurance: ₹99/month",
                        "Entertainment Pack: ₹149/month",
                        "News/Weather Updates: ₹25/month"
                    ],
                    "explanation": "Value Added Services (VAS) are optional services that enhance your mobile experience. These may include caller tunes, SMS packs, insurance, entertainment subscriptions, or information services."
                },
                "billing_increases": {
                    "common_reasons": [
                        "Data overage charges (₹50/100MB for Basic, ₹40/100MB for Standard)",
                        "Voice minute overages (₹1/minute for plans with limited minutes)",
                        "SMS overages (₹1/SMS for plans with limited SMS)",
                        "International roaming charges",
                        "Value Added Services activation",
                        "Plan upgrade mid-cycle"
                    ]
                },
                "roaming_charges": {
                    "domestic": "Domestic roaming is free on all plans within India",
                    "international": {
                        "Basic Plan": "International roaming not included - charges apply",
                        "Standard Plan": "International roaming not included - charges apply",
                        "Premium Unlimited": "International roaming available with activation",
                        "rates": "International roaming rates vary by country (₹15-₹50 per minute, ₹5-₹20 per SMS, ₹500-₹2000 per GB)"
                    }
                }
            }
            
            query_lower = query.lower()
            
            if "early termination" in query_lower or "cancel" in query_lower:
                info = billing_knowledge["early_termination"]
                return f"Early Termination Information:\n{info['general']}\n\nFees by Plan:\n" + \
                       "\n".join([f"• {plan}: {fee}" for plan, fee in info.items() if plan != "general"])
                       
            elif "value added" in query_lower or "vas" in query_lower:
                info = billing_knowledge["value_added_services"]
                return f"Value Added Services Explanation:\n{info['explanation']}\n\nCommon VAS Charges:\n" + \
                       "\n".join([f"• {service}" for service in info['common_vas']])
                       
            elif "bill increase" in query_lower or "higher" in query_lower:
                reasons = billing_knowledge["billing_increases"]["common_reasons"]
                return "Common Reasons for Bill Increases:\n" + \
                       "\n".join([f"• {reason}" for reason in reasons])
                       
            elif "roaming" in query_lower:
                roaming = billing_knowledge["roaming_charges"]
                return f"Roaming Information:\n• {roaming['domestic']}\n• International roaming varies by plan\n• {roaming['international']['rates']}"
                
            else:
                return "Plan documentation available for: early termination fees, Value Added Services, billing increases, roaming charges."
                
        except Exception as e:
            return f"Error accessing plan documentation: {str(e)}"


class SQLQueryTool(BaseTool):
    """Custom SQL query tool compatible with CrewAI."""
    
    name: str = "sql_query_tool"
    description: str = (
        "Execute SQL queries against the telecom database. "
        "Use this to fetch customer billing data, plan information, "
        "usage statistics, and any other database information needed "
        "for billing analysis and plan optimization."
    )
    
    def _run(self, query: str) -> str:
        """Execute SQL query and return results."""
        try:
            sql_db = get_langchain_sqldatabase()
            result = sql_db.run(query)
            return str(result) if result else "No results found"
        except Exception as e:
            return f"Error executing query: {str(e)}"


def create_billing_crew(customer_id: str | None, query: str, location_factors: dict = None) -> Crew:
    """
    Creates a CrewAI crew for billing analysis and plan optimization.
    
    Args:
        customer_id: Customer ID for specific billing queries (can be None for generic queries)
        query: Natural language billing/account query
        location_factors: Location-specific billing factors (optional)
        
    Returns:
        Crew: Configured CrewAI crew with billing specialist and service advisor agents
    """
    try:
        logger.info(f"Creating billing crew for customer {customer_id}")
        
        # Initialize LLM
        llm = ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=0.1,  # Low temperature for factual billing information
            openai_api_key=OPENAI_API_KEY
        )
        
        # Initialize database tool
        sql_tool = SQLQueryTool()
        plan_doc_tool = PlanDocumentationTool()
        
        # Build location context for agent backstory
        location_context = ""
        if location_factors:
            location_context = f"""
            You also have access to location-specific billing information:
            - Location: {location_factors.get('location', 'Unknown')}
            - Coverage type: {location_factors.get('coverage_type', 'Standard')}
            - Roaming risk: {'Yes' if location_factors.get('roaming_risk', False) else 'No'}
            - Location notes: {', '.join(location_factors.get('notes', []))}
            Consider these factors when analyzing bills, especially for location-based charges.
            """
        
        # Create Billing Specialist Agent
        billing_specialist = Agent(
            role="Telecom Billing Specialist", 
            goal=(
                "Execute SQL queries to fetch actual customer billing data from the database and "
                "provide detailed analysis of bills, charges, and usage patterns. Always use the "
                "sql_query_tool to get real data before providing any analysis."
            ),
            backstory=(
                "You are a senior billing analyst with 10+ years of experience in telecom billing "
                "and database analysis. You MUST use the sql_query_tool to fetch actual customer data "
                "from the telecom database before providing any analysis. You have direct access to "
                "tables: customers, customer_usage, service_plans. You never provide analysis without "
                "first querying the database. You always start by running SQL queries to get real data. "
                "You also have access to plan documentation to explain billing terms and charges."
                + location_context
            ),
            tools=[sql_tool, plan_doc_tool],
            llm=llm,
            verbose=True,
            allow_delegation=False,
            max_iter=5,  # Allow multiple tool uses
            memory=True
        )
        
        # Create Service Advisor Agent  
        service_advisor = Agent(
            role="Telecom Service Advisor",
            goal=(
                "Analyze customer usage patterns against their current plan to identify opportunities "
                "for cost savings, better value plans, or service improvements. Recommend specific "
                "plan changes with clear financial benefits."
            ),
            backstory=(
                "You are an expert customer service advisor specializing in plan optimization. "
                "You help customers maximize value by analyzing their usage data and matching it "
                "with the most suitable plans. You know all available service plans, 5G options, "
                "family plans, business plans, and promotional offers. You provide clear ROI "
                "calculations and explain the benefits of plan changes in monetary terms."
            ),
            tools=[sql_tool],
            llm=llm,
            verbose=False,  # Prevent internal thoughts from leaking to user
            allow_delegation=False
        )
        
        # Task 1: Analyze Current vs Previous Bill
        bill_analysis_task = Task(
            description=(
                f"TASK 1: Get actual billing data for customer {customer_id or 'CUST001'} and analyze changes.\n"
                f"Customer Query: '{query}'\n\n"
                "CRITICAL - EXECUTE THESE SQL QUERIES IN EXACT ORDER:\n"
                f"1. Get customer info: SELECT customer_id, name, email, phone_number, service_plan_id, account_status, registration_date FROM customers WHERE customer_id = '{customer_id or 'CUST001'}'\n"
                f"2. Get latest billing: SELECT * FROM customer_usage WHERE customer_id = '{customer_id or 'CUST001'}' ORDER BY billing_period_start DESC LIMIT 3\n"
                f"3. Get current plan details: SELECT sp.plan_id, sp.name, sp.monthly_cost, sp.data_limit_gb, sp.unlimited_data, sp.voice_minutes, sp.unlimited_voice, sp.sms_count, sp.unlimited_sms, sp.international_roaming FROM service_plans sp JOIN customers c ON sp.plan_id = c.service_plan_id WHERE c.customer_id = '{customer_id or 'CUST001'}'\n\n"
                "RESPONSE REQUIREMENTS - MUST INCLUDE:\n"
                "1. Start response with: '## 🧾 Personalized Analysis for Customer {customer_id or '[Customer ID]'}'\n"
                "2. Display customer name, email, phone from database\n"
                "3. Show current plan name and monthly cost from service_plans table\n"
                "4. For billing queries, include:\n"
                "   - Most recent bill amount and period\n"
                "   - Previous bill comparison if available (state 'only current month' if no history)\n"
                "   - Specific usage details (data, voice, SMS)\n"
                "   - Breakdown of any additional charges\n"
                "5. For billing increase disputes ('bill higher', 'increase by'):\n"
                "   - Compare current vs previous bills (if available)\n"
                "   - Check additional_charges column for extra fees\n"
                "   - Analyze usage patterns for overages\n"
                "   - Identify specific reason for increase\n"
                "6. For roaming disputes ('roaming charge', 'haven't traveled'):\n"
                "   - Check additional_charges column for roaming fees\n"
                "   - Verify if customer's plan includes international roaming\n"
                "   - Show exact charge amount and billing period\n"
                "   - State if no roaming charges found\n"
                "7. For Value Added Services charges:\n"
                "   - Check additional_charges for VAS fees\n"
                "   - Use plan_documentation_tool to explain VAS charges\n"
                "   - List common VAS services and costs\n"
                "8. For early termination queries:\n"
                "   - Check service_plans table for early_termination_fee\n"
                "   - Use plan_documentation_tool for termination policies\n"
                "   - Show contract duration from contract_duration_months\n"
                "   - Calculate remaining contract period if possible\n"
                "9. For billing increase explanations:\n"
                "   - Use plan_documentation_tool to explain overage charges\n"
                "   - Compare usage vs plan limits to identify overages\n"
                "   - Provide specific rates for additional charges\n"
                "10. For plan status queries:\n"
                "   - EXACT current plan features and limits from service_plans table\n"
                "   - Current usage vs plan allowances\n"
                "   - Registration date and account status\n\n"
                "CRITICAL DATABASE ACCURACY RULES:\n"
                "- ONLY use data returned from SQL queries above\n"
                "- Use EXACT plan limits from service_plans table - NEVER hallucinate\n"
                "- SERVICE PLANS TABLE COLUMN ORDER: (plan_id, name, monthly_cost, data_limit_gb, unlimited_data, voice_minutes, unlimited_voice, sms_count, unlimited_sms, contract_duration_months, early_termination_fee, international_roaming, description)\n"
                "- For BASIC_100 plan: data_limit_gb=1GB, voice_minutes=100, sms_count=100\n"
                "- The contract_duration_months=12 means 12-month contract, NOT data allowance\n"
                "- If customer not found: 'Customer {customer_id or '[ID]'} not found in database'\n"
                "- If billing history empty: 'No billing history available'\n"
                "- If only 1 billing record: 'Only current month data available - cannot compare with previous months'\n"
                "- Use EXACT amounts and dates from database\n"
                "- NEVER mention plans not in service_plans table\n"
                "- NEVER invent plan features - only use database values\n"
                "- ALWAYS verify data_limit_gb value - for BASIC_100 it should be 1GB, not 12GB"
            ),
            agent=billing_specialist,
            expected_output="Detailed personalized billing analysis using customer's actual database records with specific amounts and dates"
        )
        
        # Task 2: Analyze Plan vs Usage and Alternatives
        plan_optimization_task = Task(
            description=(
                f"TASK 2: Analyze current plan vs usage for customer {customer_id or 'general case'} "
                f"and identify better alternatives.\n\n"
                "CRITICAL - ONLY RECOMMEND EXISTING PLANS:\n"
                "- Query service_plans table first: SELECT * FROM service_plans\n"
                "- ONLY recommend plans that exist in the database\n"
                "- Available plans are: BASIC_100, STD_500, PREM_UNL, FAMILY_S, BIZ_ESSEN\n"
                "- NEVER recommend non-existent plans like 'Basic Lite Plan'\n\n"
                "INSTRUCTIONS:\n"
                "1. Get customer's current plan details from service_plans table\n"
                "2. Analyze their actual usage patterns from customer_usage table:\n"
                "   - Data consumption vs plan limits\n"
                "   - Voice minutes usage vs allowance\n"
                "   - SMS usage patterns\n"
                "   - International roaming frequency\n"
                "3. Compare with ALL available service plans to find:\n"
                "   - Plans offering better value for their usage\n"
                "   - Plans that could prevent overages\n"
                "   - Plans with features they're not utilizing\n"
                "4. Calculate potential monthly savings or additional benefits\n"
                "5. Consider customer profile (individual, family, business)\n\n"
                "DATABASE SCHEMA REMINDER:\n"
                "- service_plans: plan_id, name, monthly_cost, data_limit_gb, unlimited_data, voice_minutes, unlimited_voice, sms_count, unlimited_sms\n"
                "- customer_usage: customer_id, billing_period_start, billing_period_end, data_used_gb, voice_minutes_used, sms_count_used, additional_charges, total_bill_amount\n"
                "- customers: customer_id, name, service_plan_id\n\n"
                "OUTPUT FORMAT:\n"
                "## Plan & Usage Review\n"
                "[Current plan details and usage analysis]\n\n"
                "## Recommendations\n"
                "[Only recommend plans that exist in service_plans table]\n\n"
                "Use the billing analysis from the previous task as context."
            ),
            agent=service_advisor,
            expected_output=(
                "Plan optimization analysis with:\n"
                "- Current plan efficiency assessment\n"
                "- Usage pattern analysis\n"
                "- Recommendations from existing service_plans table ONLY\n"
                "- Quantified savings or benefits\n"
                "- Clear reasoning for each recommendation"
            )
        )
        
        # Task 3: Combine Both Analyses into Final Response
        final_synthesis_task = Task(
            description=(
                "TASK 3: Combine the billing analysis and plan optimization into a comprehensive, "
                "well-structured response for the customer.\n\n"
                "INSTRUCTIONS:\n"
                "1. Take the outputs from both previous tasks\n"
                "2. Create a cohesive, customer-friendly response with clear sections:\n"
                "   - Bill Summary (from billing analysis)\n"
                "   - Reason(s) for Bill Increase/Key Charges (from billing analysis)\n"
                "   - Plan & Usage Review (from plan optimization)\n"
                "   - Recommendations (from plan optimization)\n"
                "3. Ensure all sections flow logically and reference specific data\n"
                "4. Use clear, non-technical language while being precise with numbers\n"
                "5. End with actionable next steps for the customer\n\n"
                "IMPORTANT: This should be the FINAL response that gets returned to the user. "
                "Make it complete, professional, and ready for display in Streamlit."
            ),
            agent=service_advisor,  # Service advisor handles final customer communication
            expected_output=(
                "A comprehensive, well-structured billing response with:\n"
                "- Clear section headers\n"
                "- Specific amounts and explanations\n"
                "- Actionable recommendations\n"
                "- Professional, customer-friendly tone\n"
                "- Ready for direct display to user"
            )
        )
        
        # Create the crew with all three tasks
        crew = Crew(
            agents=[billing_specialist, service_advisor],
            tasks=[bill_analysis_task, plan_optimization_task, final_synthesis_task],
            process=Process.sequential,
            verbose=False  # Prevent internal reasoning from showing to user
        )
        
        logger.info("Billing crew created successfully with 3 sequential tasks")
        return crew
        
    except Exception as e:
        logger.error(f"Failed to create billing crew: {str(e)}")
        raise RuntimeError(f"Could not create billing crew: {str(e)}")


def process_billing_query(customer_id: str | None, query: str, location: str = None) -> str:
    """
    Process a billing or account query using intelligent data gathering and tailored response generation.
    
    This function follows the comprehensive data-driven approach:
    1. Analyzes query to determine what data is needed
    2. Gathers relevant user data from database 
    3. Retrieves relevant documents
    4. Creates tailored CrewAI crew with the specific data context
    5. Returns perfectly personalized response based on actual user data
    
    Args:
        customer_id: Customer ID for specific queries (None for generic queries)
        query: Natural language billing/account question
        location: Location context for location-specific billing analysis
        
    Returns:
        str: Perfectly tailored response based on user's actual data and relevant documents
    """
    try:
        logger.info(f"Processing billing query for customer {customer_id}: {query[:100]}...")
        
        # Step 1: Analyze query to determine data requirements
        data_requirements = _analyze_query_data_needs(query)
        logger.info(f"Query analysis - Data needs: {data_requirements}")
        
        # Step 2: Gather relevant user data from database
        user_context = _gather_user_data(customer_id, data_requirements, location)
        logger.info(f"Gathered user context with {len(user_context)} data points")
        
        # Step 3: Retrieve relevant documents
        document_context = _gather_relevant_documents(query, data_requirements)
        logger.info(f"Retrieved {len(document_context)} relevant documents")
        
        # Step 4: Determine response strategy based on data availability
        response_strategy = _determine_response_strategy(data_requirements, user_context, document_context)
        logger.info(f"Response strategy: {response_strategy}")
        
        # Step 5: Generate tailored response
        if response_strategy == "data_driven_personal":
            return _generate_personalized_response(customer_id, query, user_context, document_context)
        elif response_strategy == "require_customer_id":
            return _generate_customer_id_required_response(query)
        elif response_strategy == "data_driven_generic":
            return _generate_data_based_response(query, user_context, document_context)
        elif response_strategy == "document_driven":
            return _generate_document_based_response(query, document_context)
        elif response_strategy == "generic_fallback":
            return _generate_generic_fallback(query)
        else:
            return _generate_out_of_context_response(query)
        
    except Exception as e:
        logger.error(f"Error processing billing query: {str(e)}")
        return _generate_fallback_response(customer_id, query, str(e))


def _analyze_query_data_needs(query: str) -> dict:
    """
    Analyze the query to determine what type of data is needed for a perfect response.
    
    Args:
        query: User's natural language query
        
    Returns:
        dict: Data requirements with categories and priorities
    """
    query_lower = query.lower()
    
    data_needs = {
        "query_type": "unknown",
        "needs_user_data": False,
        "needs_billing_data": False,
        "needs_plan_data": False,
        "needs_usage_data": False,
        "needs_location_data": False,
        "needs_network_data": False,
        "needs_documents": False,
        "document_categories": [],
        "priority": "medium"
    }
    
    # Billing/Payment/Plan related queries
    if any(keyword in query_lower for keyword in ["bill", "payment", "charge", "cost", "plan", "recharge", "balance", "due", "invoice", "fee"]):
        data_needs.update({
            "query_type": "billing",
            "needs_user_data": True,
            "needs_billing_data": True,
            "needs_plan_data": True,
            "needs_usage_data": True,
            "needs_documents": True,
            "document_categories": ["billing", "plans", "payments"],
            "priority": "high"
        })
    
    # Network/Technical issues
    elif any(keyword in query_lower for keyword in ["network", "signal", "slow", "internet", "connectivity", "coverage", "speed", "outage", "4g", "5g"]):
        data_needs.update({
            "query_type": "network",
            "needs_user_data": True,
            "needs_plan_data": True,
            "needs_location_data": True,
            "needs_network_data": True,
            "needs_documents": True,
            "document_categories": ["network", "troubleshooting", "technical"],
            "priority": "high"
        })
    
    # Troubleshooting/Guidelines
    elif any(keyword in query_lower for keyword in ["how to", "setup", "configure", "install", "troubleshoot", "fix", "guide", "help"]):
        data_needs.update({
            "query_type": "troubleshooting",
            "needs_user_data": False,
            "needs_plan_data": True,
            "needs_documents": True,
            "document_categories": ["technical", "guides", "troubleshooting"],
            "priority": "medium"
        })
    
    # Service/Plan information
    elif any(keyword in query_lower for keyword in ["service", "feature", "addon", "upgrade", "downgrade", "available", "offer"]):
        data_needs.update({
            "query_type": "service_info",
            "needs_user_data": True,
            "needs_plan_data": True,
            "needs_documents": True,
            "document_categories": ["plans", "services"],
            "priority": "medium"
        })
    
    # Account/Profile related
    elif any(keyword in query_lower for keyword in ["account", "profile", "details", "information", "update", "change"]):
        data_needs.update({
            "query_type": "account",
            "needs_user_data": True,
            "needs_billing_data": True,
            "needs_documents": True,
            "document_categories": ["account", "support"],
            "priority": "high"
        })
    
    # Generic telecom questions
    elif any(keyword in query_lower for keyword in ["telecom", "mobile", "phone", "sim", "roaming"]):
        data_needs.update({
            "query_type": "general_telecom",
            "needs_user_data": True,
            "needs_plan_data": True,
            "needs_documents": True,
            "document_categories": ["general", "support"],
            "priority": "low"
        })
    
    # Non-telecom queries
    else:
        data_needs.update({
            "query_type": "out_of_context",
            "priority": "none"
        })
    
    return data_needs


def _gather_user_data(customer_id: str | None, data_requirements: dict, location: str = None) -> dict:
    """
    Gather relevant user data from database based on query requirements.
    
    Args:
        customer_id: Customer ID
        data_requirements: What data is needed
        location: User location
        
    Returns:
        dict: Comprehensive user context with all relevant data
    """
    user_context = {
        "customer_found": False,
        "customer_info": None,
        "current_plan": None,
        "billing_history": [],
        "usage_data": [],
        "location_info": None,
        "network_data": None,
        "available_plans": []
    }
    
    if not customer_id or not data_requirements["needs_user_data"]:
        return user_context
    
    try:
        sql_tool = SQLQueryTool()
        
        # Get customer information
        if data_requirements["needs_user_data"]:
            customer_result = sql_tool._run(f"""
            SELECT customer_id, name, email, phone_number, service_plan_id, registration_date, account_status 
            FROM customers 
            WHERE customer_id = '{customer_id}' OR email = '{customer_id}'
            """)
            
            if customer_result and "Error" not in customer_result and customer_result != "No results found":
                user_context["customer_found"] = True
                user_context["customer_info"] = customer_result
        
        # Get current plan details
        if data_requirements["needs_plan_data"] and user_context["customer_found"]:
            plan_result = sql_tool._run(f"""
            SELECT sp.plan_id, sp.name, sp.monthly_cost, sp.data_limit_gb, sp.unlimited_data, 
                   sp.voice_minutes, sp.unlimited_voice, sp.sms_count, sp.unlimited_sms,
                   sp.contract_duration_months, sp.early_termination_fee, sp.international_roaming, sp.description
            FROM service_plans sp
            JOIN customers c ON sp.plan_id = c.service_plan_id
            WHERE c.customer_id = '{customer_id}'
            """)
            
            # Format plan data clearly to prevent AI confusion
            if plan_result and "Error" not in plan_result and plan_result != "No results found":
                # Add column headers for clarity
                formatted_plan = f"PLAN DATA (plan_id, name, monthly_cost, data_limit_gb, unlimited_data, voice_minutes, unlimited_voice, sms_count, unlimited_sms, contract_duration_months, early_termination_fee, international_roaming, description):\n{plan_result}"
                user_context["current_plan"] = formatted_plan
            else:
                user_context["current_plan"] = plan_result
            
            # Also get all available plans for comparison
            all_plans_result = sql_tool._run("SELECT * FROM service_plans")
            user_context["available_plans"] = all_plans_result
        
        # Get billing history
        if data_requirements["needs_billing_data"]:
            billing_result = sql_tool._run(f"""
            SELECT * FROM customer_usage 
            WHERE customer_id = '{customer_id}' 
            ORDER BY billing_period_start DESC 
            LIMIT 6
            """)
            user_context["billing_history"] = billing_result
        
        # Get usage patterns
        if data_requirements["needs_usage_data"]:
            usage_result = sql_tool._run(f"""
            SELECT 
                AVG(data_used_gb) as avg_data_usage,
                AVG(voice_minutes_used) as avg_voice_usage,
                AVG(sms_count_used) as avg_sms_usage,
                AVG(total_bill_amount) as avg_bill_amount
            FROM customer_usage 
            WHERE customer_id = '{customer_id}'
            """)
            user_context["usage_data"] = usage_result
        
        # Get location and network data
        if data_requirements["needs_location_data"] and location:
            location_result = sql_tool._run(f"""
            SELECT * FROM service_areas 
            WHERE city LIKE '%{location}%' OR district LIKE '%{location}%'
            """)
            user_context["location_info"] = location_result
        
        if data_requirements["needs_network_data"] and location:
            network_result = sql_tool._run(f"""
            SELECT sa.city, sa.district, cq.technology, cq.signal_strength_category, 
                   cq.avg_download_speed_mbps, cq.avg_upload_speed_mbps, cq.avg_latency_ms,
                   ni.incident_type, ni.status, ni.description
            FROM service_areas sa
            LEFT JOIN coverage_quality cq ON sa.area_id = cq.area_id
            LEFT JOIN network_incidents ni ON ni.location LIKE CONCAT('%', sa.city, '%')
            WHERE sa.city LIKE '%{location}%'
            LIMIT 10
            """)
            user_context["network_data"] = network_result
        
        logger.info(f"Gathered comprehensive user data for {customer_id}")
        return user_context
        
    except Exception as e:
        logger.error(f"Error gathering user data: {str(e)}")
        return user_context


def _gather_relevant_documents(query: str, data_requirements: dict) -> dict:
    """
    Retrieve relevant documents based on query and data requirements.
    
    Args:
        query: User's query
        data_requirements: What type of documents are needed
        
    Returns:
        dict: Relevant document content organized by category
    """
    documents = {
        "billing_docs": "",
        "network_docs": "",
        "technical_docs": "",
        "plan_docs": "",
        "general_docs": ""
    }
    
    if not data_requirements["needs_documents"]:
        return documents
    
    try:
        # For now, provide static document references
        # In a real system, this would use vector search on document store
        
        if "billing" in data_requirements["document_categories"]:
            documents["billing_docs"] = """
            Billing Documentation:
            - Monthly charges are calculated based on plan subscription and usage
            - Overage charges apply when exceeding plan limits
            - Additional services are billed separately
            - Taxes and regulatory fees are added to base charges
            - Bill cycles run from 1st to last day of month
            """
        
        if "network" in data_requirements["document_categories"]:
            documents["network_docs"] = """
            Network Documentation:
            - 4G LTE coverage available in all major cities
            - 5G coverage expanding in urban areas
            - Network maintenance windows: 2-5 AM daily
            - Signal strength depends on location and device
            - Speed may vary during peak hours (7-9 PM)
            """
        
        if "technical" in data_requirements["document_categories"]:
            documents["technical_docs"] = """
            Technical Support Guide:
            - Device restart resolves 80% of connectivity issues
            - APN settings: internet.telecom.com
            - Network selection should be set to automatic
            - Clear cache if experiencing app-specific issues
            - Contact support for persistent problems
            """
        
        if "plans" in data_requirements["document_categories"]:
            documents["plan_docs"] = """
            Service Plans Information:
            - Basic Plan: 100GB data, unlimited voice, 100 SMS
            - Standard Plan: 500GB data, unlimited voice/SMS
            - Premium Plan: Unlimited everything with priority access
            - Family Plans: Multiple lines with shared data
            - Business Plans: Enhanced support and features
            """
        
        logger.info(f"Retrieved relevant documents for categories: {data_requirements['document_categories']}")
        return documents
        
    except Exception as e:
        logger.error(f"Error gathering documents: {str(e)}")
        return documents


def _determine_response_strategy(data_requirements: dict, user_context: dict, document_context: dict) -> str:
    """
    Determine the best response strategy based on available data.
    
    Args:
        data_requirements: What data was requested
        user_context: Available user data
        document_context: Available documents
        
    Returns:
        str: Response strategy to use
    """
    
    # Out of context queries
    if data_requirements["query_type"] == "out_of_context":
        return "out_of_context"
    
    # Personal data-driven responses (user found + relevant data)
    if (data_requirements["needs_user_data"] and 
        user_context["customer_found"] and
        (user_context["billing_history"] or user_context["current_plan"])):
        return "data_driven_personal"
    
    # If no customer but billing query, ask for customer ID
    if (data_requirements["query_type"] in ["billing", "account"] and 
        not user_context["customer_found"]):
        return "require_customer_id"
    
    # Generic data-driven responses (no user but have general data)
    if (not user_context["customer_found"] and 
        (user_context["available_plans"] or user_context["network_data"])):
        return "data_driven_generic"
    
    # Document-driven responses (mainly troubleshooting/guides)
    if (data_requirements["needs_documents"] and 
        any(doc for doc in document_context.values() if doc.strip())):
        return "document_driven"
    
    # Generic fallback for common questions
    if data_requirements["query_type"] in ["general_telecom", "service_info"]:
        return "generic_fallback"
    
    return "generic_fallback"


def _generate_personalized_response(customer_id: str, query: str, user_context: dict, document_context: dict) -> str:
    """
    Generate highly personalized response using user's actual data and CrewAI.
    
    Args:
        customer_id: Customer ID
        query: User query
        user_context: User's actual data from database
        document_context: Relevant documents
        
    Returns:
        str: Personalized response based on user's actual data
    """
    try:
        logger.info(f"Generating personalized response for {customer_id}")
        
        # Enhanced task descriptions that include actual user data
        enhanced_bill_task = f"""
        TASK 1: Analyze billing for customer {customer_id} using their ACTUAL DATABASE DATA.
        
        CUSTOMER DATA AVAILABLE:
        Customer Info: {user_context['customer_info']}
        Current Plan: {user_context['current_plan']}
        Billing History: {user_context['billing_history']}
        Usage Data: {user_context['usage_data']}
        
        QUERY: {query}
        
        INSTRUCTIONS:
        1. Use ONLY the actual data provided above
        2. For "brief about my plan and billing details" queries:
           - Summarize their current plan (name, cost, features)
           - Show latest billing period usage
           - Compare usage vs plan limits
           - Highlight any overages or unused allowances
        
        3. For "bill higher" or "charge" queries:
           - Compare last 2 billing periods if available
           - Calculate exact difference in total_bill_amount
           - Identify specific reasons for changes
           - Explain any additional_charges
        
        4. For roaming charge disputes:
           - Check for roaming-related additional_charges
           - Explain common roaming billing scenarios
           - Provide dispute resolution steps
           - Reference billing FAQ about roaming
        
        5. Always use exact amounts, dates, and data from the customer records
        6. If insufficient data, clearly state what information is missing
        
        OUTPUT FORMAT:
        ## 🧾 Personal Account Summary for {customer_id}
        [Customer's plan details and current status]
        
        ## 💰 Latest Billing Analysis  
        [Most recent billing period details with usage vs limits]
        
        ## 📊 Key Findings
        [Specific observations about their account]
        """
        
        # Create crew with enhanced task
        llm = ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=0.1,
            openai_api_key=OPENAI_API_KEY
        )
        
        sql_tool = SQLQueryTool()
        
        # Create billing specialist with data context
        billing_specialist = Agent(
            role="Telecom Billing Specialist",
            goal="Provide detailed billing analysis using the customer's actual database records",
            backstory=(
                f"You are analyzing the account for customer {customer_id}. "
                "You have access to their complete billing history, current plan details, and usage data. "
                "Always use exact amounts, dates, and usage figures from their actual records. "
                "Never fabricate or estimate data - only use what's provided in the customer data context. "
                "If asked about plan recommendations, focus on their usage patterns vs current plan."
            ),
            tools=[sql_tool],
            llm=llm,
            verbose=True,
            allow_delegation=False
        )
        
        bill_analysis_task = Task(
            description=enhanced_bill_task,
            agent=billing_specialist,
            expected_output="Personalized billing analysis using actual customer data with specific amounts and usage details"
        )
        
        # Create crew and execute
        crew = Crew(
            agents=[billing_specialist],
            tasks=[bill_analysis_task],
            process=Process.sequential,
            verbose=False  # Prevent internal reasoning from showing
        )
        
        result = crew.kickoff()
        
        # Clean up response to remove any leaked internal reasoning
        if hasattr(result, 'raw'):
            response = str(result.raw).strip()
        else:
            response = str(result).strip()
        
        # Remove any "Thought:" leakage from the response
        response = _clean_response_content(response)
        
        return _add_response_header(response, customer_id)
        
    except Exception as e:
        logger.error(f"Error in personalized response: {str(e)}")
        return _generate_fallback_response(customer_id, query, str(e))


def _generate_customer_id_required_response(query: str) -> str:
    """
    Generate response when customer ID is required for billing queries.
    
    Args:
        query: User query
        
    Returns:
        str: Response requesting customer identification
    """
    return """# 🔍 Account Access Required

I'd be happy to help you with your billing question, but I need to access your account first.

## 🆔 How to Get Personalized Help

Please provide one of the following to access your account:
- **Customer ID** (e.g., CUST001, CUST002)
- **Registered Email Address**
- **Phone Number** associated with your account

## 💡 Why We Need This

For billing questions like yours, I need to:
- Access your current plan details
- Review your actual usage history
- Check your billing records
- Provide accurate account-specific information

## 🤝 What I Can Help With Once Identified

- Detailed bill analysis and explanations
- Usage vs plan limit comparisons
- Billing period summaries
- Charge explanations and disputes
- Plan optimization recommendations

**Example**: "I'm CUST001 and want to know why my bill is higher this month"

Please provide your account information and ask your question again!

---
💡 **Privacy Note**: We only access account information you provide and never store or share your personal details.
"""


def _generate_data_based_response(query: str, user_context: dict, document_context: dict) -> str:
    """
    Generate response based on general database data without specific user.
    
    Args:
        query: User query
        user_context: General data context
        document_context: Relevant documents
        
    Returns:
        str: Response based on available database data
    """
    try:
        logger.info("Generating data-based response without specific user")
        
        response = f"# 📊 General Information\n\n"
        
        # Use available plans data
        if user_context.get("available_plans"):
            response += "## 📱 Available Service Plans\n"
            response += f"Here are the current service plans based on our database:\n{user_context['available_plans']}\n\n"
        
        # Use network data if available
        if user_context.get("network_data"):
            response += "## 📶 Network Information\n"
            response += f"Current network status in your area:\n{user_context['network_data']}\n\n"
        
        # Add relevant documents
        if document_context.get("plan_docs"):
            response += "## 📋 Plan Details\n"
            response += document_context["plan_docs"] + "\n\n"
        
        if document_context.get("billing_docs"):
            response += "## 💰 Billing Information\n"
            response += document_context["billing_docs"] + "\n\n"
        
        response += "## 💡 Personalized Assistance\n"
        response += "For personalized recommendations and account-specific information, please provide your customer ID.\n"
        
        return response
        
    except Exception as e:
        logger.error(f"Error in data-based response: {str(e)}")
        return _generate_generic_fallback(query)


def _generate_document_based_response(query: str, document_context: dict) -> str:
    """
    Generate response primarily based on documentation (for troubleshooting/guides).
    
    Args:
        query: User query
        document_context: Available documents
        
    Returns:
        str: Document-based response
    """
    try:
        logger.info("Generating document-based response")
        
        response = "# 📚 Support Guide\n\n"
        
        # Technical documentation
        if document_context.get("technical_docs"):
            response += "## 🔧 Technical Support\n"
            response += document_context["technical_docs"] + "\n\n"
        
        # Network documentation
        if document_context.get("network_docs"):
            response += "## 📶 Network Information\n"
            response += document_context["network_docs"] + "\n\n"
        
        # General documentation
        if document_context.get("general_docs"):
            response += "## 📋 General Information\n"
            response += document_context["general_docs"] + "\n\n"
        
        response += "## 💡 Need More Help?\n"
        response += "- Contact customer support for personalized assistance\n"
        response += "- Visit our online support portal for detailed guides\n"
        response += "- Provide your customer ID for account-specific help\n"
        
        return response
        
    except Exception as e:
        logger.error(f"Error in document-based response: {str(e)}")
        return _generate_generic_fallback(query)


def _generate_generic_fallback(query: str) -> str:
    """
    Generate generic fallback response for common telecom questions.
    
    Args:
        query: User query
        
    Returns:
        str: Generic but helpful response
    """
    query_lower = query.lower()
    
    response = "# 🤖 General Assistance\n\n"
    
    if any(word in query_lower for word in ["bill", "payment", "charge"]):
        response += """## 💰 Billing Information

**Common Billing Components:**
- Monthly plan charges
- Usage overages (data, voice, SMS)
- Add-on services and features
- Taxes and regulatory fees
- One-time charges (device, activation)

**Tips for Managing Your Bill:**
- Monitor usage regularly to avoid overages
- Consider plan upgrades if consistently exceeding limits
- Set up autopay for convenience
- Review bill monthly for unexpected charges

"""
    
    elif any(word in query_lower for word in ["plan", "service", "upgrade"]):
        response += """## 📱 Service Plans

**Typical Plan Types:**
- Basic: Essential data and calling
- Standard: Higher data limits
- Premium: Unlimited data and premium features
- Family: Multiple lines with shared benefits
- Business: Enhanced features for organizations

**Choosing the Right Plan:**
- Assess your monthly data usage
- Consider voice and SMS needs
- Factor in international requirements
- Review family/business discounts

"""
    
    elif any(word in query_lower for word in ["network", "signal", "speed"]):
        response += """## 📶 Network Support

**Common Network Solutions:**
- Restart your device
- Check signal strength (need 2+ bars)
- Switch airplane mode on/off
- Update carrier settings
- Remove and reinsert SIM card

**Speed Optimization:**
- Use Wi-Fi when available
- Close background apps
- Clear device cache
- Check for network congestion during peak hours

"""
    
    else:
        response += """## 📞 General Support

**How We Can Help:**
- Billing and account questions
- Plan recommendations and changes
- Technical support and troubleshooting
- Network coverage information
- Device setup assistance

**Getting Personalized Help:**
- Provide your customer ID for account-specific assistance
- Contact customer support for detailed analysis
- Use our online portal for self-service options

"""
    
    response += """## 💡 Next Steps
For personalized assistance based on your specific account and usage:
1. Provide your customer ID or registered phone number
2. Contact our customer support team
3. Visit our online support portal
4. Ask specific questions about your account or services
"""
    
    return response


def _generate_out_of_context_response(query: str) -> str:
    """
    Generate response for queries outside telecom context.
    
    Args:
        query: User query
        
    Returns:
        str: Polite redirect to telecom-related topics
    """
    return """# 🤖 Telecom Service Assistant

I'm specifically designed to help with telecom-related questions such as:

## 📞 What I Can Help With:
- **Billing & Payments**: Bill analysis, payment issues, plan costs
- **Service Plans**: Plan recommendations, upgrades, feature comparisons  
- **Network Support**: Connectivity issues, speed problems, coverage
- **Account Management**: Profile updates, service changes, usage tracking
- **Technical Support**: Device setup, troubleshooting, network configuration

## 💡 How to Get Started:
Please ask me about any telecom services, billing questions, network issues, or account-related topics. For the best assistance, you can provide your customer ID.

**Examples of questions I can help with:**
- "Why is my bill higher this month?"
- "What's the best plan for my usage?"
- "How do I fix slow internet speed?"
- "What services are available in my area?"

How can I assist you with your telecom needs today?
"""


def _add_response_header(response: str, customer_id: str | None) -> str:
    """Add appropriate header and footer to the response."""
    
    # Header
    if customer_id:
        header = f"# 🧾 Personalized Analysis for Customer {customer_id}\n\n"
    else:
        header = "# 🧾 Telecom Service Analysis\n\n"
    
    # Footer
    footer = (
        "\n\n---\n"
        "💡 **Need More Help?**\n"
        "- Contact our support team for detailed assistance\n"
        "- Visit your account portal for complete information\n"
        "- Ask about current promotions and service upgrades"
    )
    
    return header + response + footer


def _generate_fallback_response(customer_id: str | None, query: str, error: str) -> str:
    """Generate helpful fallback response when processing fails."""
    
    logger.warning(f"Generating fallback response for error: {error}")
    
    if customer_id:
        response = f"# 🧾 Service Update for Customer {customer_id}\n\n"
        response += "## 📋 Temporary Service Issue\n"
        response += "I encountered a temporary issue while analyzing your specific account details. "
        response += "This might be due to system maintenance or connectivity.\n\n"
        response += "## 💡 Common Solutions\n"
        response += "While I work on accessing your account, here are common solutions for typical issues:\n"
        response += "- **Billing Questions**: Check your latest statement for detailed charges\n"
        response += "- **Plan Changes**: Review your current plan in the account portal\n"
        response += "- **Network Issues**: Try restarting your device and checking signal strength\n"
        response += "- **Service Problems**: Contact customer support for immediate assistance\n\n"
        response += f"## 🎯 Next Steps\n"
        response += f"Please try again in a few minutes, or contact customer support with reference: {customer_id}"
    else:
        response = "# 🧾 General Telecom Assistance\n\n"
        response += "## 📋 Service Information\n"
        response += "I'm experiencing a temporary issue accessing detailed information. "
        response += "Here's general guidance for common telecom questions:\n\n"
        response += "**For Account-Specific Help:**\n"
        response += "- Provide your customer ID for personalized assistance\n"
        response += "- Contact customer support for account access\n"
        response += "- Use the account portal for self-service options\n\n"
        response += "**For General Questions:**\n"
        response += "- Ask about plans, services, or features\n"
        response += "- Request troubleshooting guidance\n"
        response += "- Inquire about coverage or network status"
    
    return response


def _clean_response_content(response: str) -> str:
    """
    Clean up response content to remove internal reasoning leakage.
    
    Args:
        response: Raw response from CrewAI
        
    Returns:
        str: Cleaned response without internal thoughts
    """
    try:
        # Remove "Thought:" lines and similar internal reasoning
        lines = response.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line_lower = line.lower().strip()
            # Skip lines that contain internal reasoning
            if any(keyword in line_lower for keyword in [
                'thought:', 'thinking:', 'action:', 'observation:', 'final answer:',
                'i need to', 'let me', 'first, i', 'next, i', 'now i',
                'action input:', 'action_input:', 'plan:', 'step 1:', 'step 2:'
            ]):
                continue
            # Skip empty lines created by filtering
            if line.strip():
                cleaned_lines.append(line)
        
        cleaned_response = '\n'.join(cleaned_lines).strip()
        return cleaned_response if cleaned_response else response
        
    except Exception:
        # If cleaning fails, return original response
        return response
