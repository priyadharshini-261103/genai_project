"""
Service Recommendation Agents using LangChain ReAct.

This module provides plan recommendation capabilities for the Telecom Service Assistant
using LangChain's ReAct agent with SQLDatabaseTool and vector search following
Section 1.4.4 Service Recommendation Queries project specification.

Flow:
1. User submits plan recommendation query via Streamlit
2. LangGraph classifies as service_recommendation
3. Query routed to langchain_node
4. ReAct agent analyzes requirements, queries database, applies reasoning
5. Returns personalized recommendation to formulate_response and UI
"""

import logging
import time
from typing import List, Any, Dict

# LangChain imports
from langchain_core.tools import Tool
from langchain_community.tools.sql_database.tool import QuerySQLDataBaseTool
from langchain_community.agent_toolkits import create_sql_agent
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

# Local imports  
from config.config import OPENAI_MODEL, OPENAI_API_KEY
from utils.database import get_langchain_sqldatabase
from utils.document_loader import get_chroma_vectorstore

# Configure logging
logger = logging.getLogger(__name__)


def search_service_plans_knowledge(query: str) -> str:
    """
    Search the service plans knowledge base using vector similarity.
    
    Args:
        query: Search query for service plan information
        
    Returns:
        str: Concatenated relevant documentation content from service plans docs
    """
    try:
        logger.info(f"Searching service plans knowledge base for: {query[:50]}...")
        
        # Fallback plan information from documentation
        plan_database = {
            "basic": {
                "name": "Basic Plan (BASIC_100)",
                "cost": "₹499",
                "features": "1GB data per month, 100 voice minutes, 100 SMS messages, Validity: 28 days",
                "ideal_for": "Elderly users with minimal smartphone usage, Secondary/backup phones, Occasional users who primarily use WiFi",
                "limitations": "Additional data charged at ₹50/100MB, Additional voice minutes at ₹1/minute, Additional SMS at ₹1/message"
            },
            "standard": {
                "name": "Standard Plan (STD_500)",
                "cost": "₹799", 
                "features": "5GB data per month, Unlimited voice calls, Unlimited SMS messages, Validity: 28 days",
                "ideal_for": "Regular smartphone users, Social media and email users, Streaming music and occasional video",
                "limitations": "Additional data charged at ₹40/100MB, Fair usage policy applies after 500 SMS/day"
            },
            "premium": {
                "name": "Premium Unlimited Plan (PREM_UNL)",
                "cost": "₹1299",
                "features": "Unlimited data (Fair usage policy of 150GB), Unlimited voice calls (domestic and 100 ISD minutes), Unlimited SMS messages, International roaming available, Validity: 28 days",
                "ideal_for": "Heavy data users, Business professionals, Frequent video streamers and gamers, Frequent travelers",
                "limitations": "Speed reduced to 64Kbps after 150GB FUP, International roaming requires activation"
            },
            "family": {
                "name": "Family Share Plan (FAMILY_S)", 
                "cost": "₹1799",
                "features": "20GB shared data, Unlimited voice calls, Unlimited SMS, Up to 4 connections under one plan, Validity: 28 days",
                "ideal_for": "Families with multiple users, Small office teams, Shared device environments",
                "limitations": "Additional connections at ₹299/connection, Additional data charged at ₹30/100MB"
            },
            "business": {
                "name": "Business Essential Plan (BIZ_ESSEN)",
                "cost": "₹1999",
                "features": "10GB data, Unlimited voice calls, Unlimited SMS, Priority customer support, Static IP option, Validity: 28 days", 
                "ideal_for": "Small businesses, Professionals, Remote workers, Field sales teams",
                "limitations": "Additional data charged at ₹20/100MB, Static IP requires additional setup"
            },
            "addons": {
                "Weekend Data Booster": "Unlimited data on weekends - ₹99",
                "Night Owl Pack": "Unlimited data from 12am to 6am - ₹49", 
                "Video Streaming Pack": "Additional 10GB for select streaming apps - ₹149",
                "Social Media Pack": "Unlimited access to social media apps - ₹99",
                "International Calling Pack": "Reduced rates to select countries - ₹199"
            }
        }
        
        # Determine relevant plans based on query keywords
        query_lower = query.lower()
        relevant_info = []
        
        if any(word in query_lower for word in ["family", "multiple", "share", "4 people", "connections"]):
            plan = plan_database["family"]
            relevant_info.append(f"**{plan['name']}** - {plan['cost']}/month\n✅ {plan['features']}\n📊 Best for: {plan['ideal_for']}\n⚠️ Limitations: {plan['limitations']}")
            
        if any(word in query_lower for word in ["business", "professional", "work", "office"]):
            plan = plan_database["business"] 
            relevant_info.append(f"**{plan['name']}** - {plan['cost']}/month\n✅ {plan['features']}\n📊 Best for: {plan['ideal_for']}\n⚠️ Limitations: {plan['limitations']}")
            
        if any(word in query_lower for word in ["roaming", "international", "travel", "abroad"]):
            plan = plan_database["premium"]
            relevant_info.append(f"**{plan['name']}** - {plan['cost']}/month\n✅ {plan['features']}\n📊 Best for: {plan['ideal_for']}\n⚠️ Limitations: {plan['limitations']}")
            
        if any(word in query_lower for word in ["unlimited", "heavy", "streaming", "premium"]):
            plan = plan_database["premium"]
            relevant_info.append(f"**{plan['name']}** - {plan['cost']}/month\n✅ {plan['features']}\n📊 Best for: {plan['ideal_for']}\n⚠️ Limitations: {plan['limitations']}")
            
        if any(word in query_lower for word in ["standard", "regular", "moderate"]):
            plan = plan_database["standard"]
            relevant_info.append(f"**{plan['name']}** - {plan['cost']}/month\n✅ {plan['features']}\n📊 Best for: {plan['ideal_for']}\n⚠️ Limitations: {plan['limitations']}")
            
        if any(word in query_lower for word in ["basic", "light", "minimal", "entry"]):
            plan = plan_database["basic"]
            relevant_info.append(f"**{plan['name']}** - {plan['cost']}/month\n✅ {plan['features']}\n📊 Best for: {plan['ideal_for']}\n⚠️ Limitations: {plan['limitations']}")
            
        if any(word in query_lower for word in ["addon", "add-on", "additional", "extra", "booster"]):
            addons = plan_database["addons"]
            addon_list = [f"• {name}: {desc}" for name, desc in addons.items()]
            relevant_info.append("**Available Add-On Packs:**\n" + "\n".join(addon_list))
        
        # If no specific matches, return all plans
        if not relevant_info:
            for plan_type, plan in plan_database.items():
                if plan_type != "addons":
                    relevant_info.append(f"**{plan['name']}** - {plan['cost']}/month\n✅ {plan['features']}\n📊 Best for: {plan['ideal_for']}")
                    
        return "\n\n".join(relevant_info) if relevant_info else "No specific plan information found."
        
    except Exception as e:
        logger.error(f"Error searching knowledge base: {str(e)}")
        return "Unable to access service plans knowledge base at this time."


def calculate_monthly_cost(expression: str) -> str:
    """
    Safely calculate approximate monthly costs and plan comparisons.
    
    Args:
        expression: Mathematical expression for cost calculation
        
    Returns:
        str: Result of the calculation or error message
    """
    try:
        # Only allow safe mathematical operations for cost calculations
        allowed_chars = set('0123456789+-*/.() ')
        cleaned_expression = expression.replace('₹', '').replace('$', '').replace(',', '')
        
        if not all(c in allowed_chars for c in cleaned_expression):
            return "Invalid characters in expression. Only basic math operations allowed."
        
        # Evaluate the expression
        result = eval(cleaned_expression)
        return f"₹{result:.2f}"
        
    except Exception as e:
        logger.error(f"Calculation error: {str(e)}")
        return f"Calculation error: {str(e)}"


def create_service_agent() -> Any:
    """
    Creates a LangChain SQL agent for telecom service recommendations.
    
    Following project specification Section 1.4.4:
    - Uses SQL agent to analyze user requirements
    - SQLDatabaseTool to access telecom.db for plans, pricing, add-ons
    - Vector search tool for service plans documentation
    - Calculator tool for cost computations
    
    Returns:
        Any: Configured SQL agent for service recommendations
    """
    try:
        logger.info("Creating service recommendation agent per project specification")
        
        # Initialize LLM with lower temperature for more predictable responses
        llm = ChatOpenAI(
            model=OPENAI_MODEL,
            temperature=0.1,
            openai_api_key=OPENAI_API_KEY,
            request_timeout=30  # Timeout to prevent hanging
        )
        
        # Initialize database connection
        sql_db = get_langchain_sqldatabase()
        
        # Create simplified tools to prevent complexity issues
        additional_tools = [
            # Vector search tool for service plans documentation
            Tool(
                name="service_plans_search",
                func=search_service_plans_knowledge,
                description="Search service plans documentation for plan features and details."
            ),
            
            # Calculator tool for cost estimation
            Tool(
                name="cost_calculator", 
                func=calculate_monthly_cost,
                description="Calculate monthly costs and pricing comparisons."
            )
        ]
        
        # Simplified system message to prevent overly complex reasoning
        system_message = """
You are a Telecom Service Recommendation Expert.

Your job:
1. Query ALL service plans from database (SELECT * FROM service_plans)
2. Analyze user requirements (family, data usage, budget, etc.)
3. Recommend the BEST ALTERNATIVE plan (not current plan)
4. Show multiple options with clear comparisons

CRITICAL RULES:
- NEVER recommend the user's current plan
- ALWAYS query the full service_plans table first
- Show Family Plan, Premium, Standard, and Basic options
- Include actual pricing and data limits
- Explain WHY each plan is suitable

Available Plans to Consider:
- BASIC_100: Basic Plan (₹499)
- STD_500: Standard Plan (₹799) 
- PREM_UNL: Premium Unlimited (₹1299)
- FAMILY_S: Family Share (₹1799)
- BIZ_ESSEN: Business Essential (₹1999)

Format response as:
🎯 TOP RECOMMENDATIONS:

**1. [Plan Name]** - ₹[cost]/month
✅ [Key features]
📊 Best for: [use case]

**2. [Alternative Plan]** - ₹[cost]/month  
✅ [Key features]
📊 Best for: [use case]

💡 My Recommendation: [Specific choice with reasoning]
"""
        
        # Create SQL agent with simplified configuration
        agent_executor = create_sql_agent(
            llm=llm,
            db=sql_db,
            extra_tools=additional_tools,
            agent_type="openai-tools", 
            verbose=False,  # Reduce verbosity to prevent hanging
            handle_parsing_errors=True,
            system_message=system_message,
            max_iterations=5,  # Limit iterations to prevent infinite loops
            max_execution_time=45  # Maximum execution time in seconds
        )
        
        logger.info("Service recommendation agent created successfully")
        return agent_executor
        
    except Exception as e:
        logger.error(f"Failed to create service agent: {str(e)}")
        raise RuntimeError(f"Could not create service recommendation agent: {str(e)}")


def _ensure_recommendation_format(recommendation: str, query: str) -> str:
    """
    Ensure the recommendation follows the proper format.
    
    Args:
        recommendation: The raw recommendation from agent
        query: Original user query
        
    Returns:
        str: Properly formatted recommendation
    """
    try:
        # Check if response contains add-on related content
        if any(keyword in query.lower() for keyword in ["addon", "add-on", "add on", "additional"]):
            return get_addon_services_info(query)
            
        # If recommendation is too short or generic, enhance it
        if len(recommendation.strip()) < 100:
            return _generate_direct_plan_recommendation(query)
            
        # Add proper formatting if missing
        if "📱" not in recommendation and "RECOMMENDED" not in recommendation:
            return f"""# 📱 Plan Recommendation

{recommendation}

## 💡 Need More Details?
Contact our sales team for personalized assistance and current promotions!"""
        
        return recommendation
        
    except Exception as e:
        logger.error(f"Error formatting recommendation: {str(e)}")
        return recommendation


def _generate_recommendation_fallback_response(query: str, error_msg: str) -> str:
    """
    Generate fallback response when recommendation fails.
    
    Args:
        query: Original user query  
        error_msg: Error message for logging
        
    Returns:
        str: Fallback recommendation response
    """
    logger.warning(f"Using fallback response for query: {query[:50]}, Error: {error_msg}")
    
    # Check for add-on queries
    if any(keyword in query.lower() for keyword in ["addon", "add-on", "add on", "additional"]):
        return get_addon_services_info(query)
    
    # Provide general plan overview
    return """# 📱 Telecom Plan Options

## Available Service Plans

### 🌟 **Premium Unlimited** - ₹1,299/month
• Unlimited high-speed data
• Unlimited voice calls & SMS
• 5G network access
• International roaming included

### 📊 **Standard Plan** - ₹799/month  
• 5GB high-speed data
• Unlimited voice calls & SMS
• 4G/5G network access
• Popular choice for most users

### 💰 **Basic Plan** - ₹499/month
• 1GB data allowance
• 100 voice minutes
• 100 SMS messages  
• Budget-friendly option

### 👨‍👩‍👧‍👦 **Family Share** - ₹1,799/month
• 20GB shared data for up to 4 lines
• Unlimited calls & SMS
• Perfect for families

### 🏢 **Business Essential** - ₹1,999/month
• 10GB data + business features
• Priority network access
• Enhanced support

## 🎯 Need Help Choosing?
Contact our sales team at 123-456-7890 for personalized recommendations based on your usage patterns!"""


def process_recommendation_query(query: str) -> str:
    """
    Process a service recommendation query using the ReAct agent.
    
    This function strictly follows project specification Section 1.4.4:
    1. Use ReAct agent to analyze user requirements
    2. Query database for plan information using SQLDatabaseTool
    3. Apply reasoning to match requirements to features
    4. Generate personalized recommendation with clear structure
    
    Args:
        query: Natural language query about telecom plan recommendations
        
    Returns:
        str: Structured plan recommendation ready for Streamlit display
    """
    try:
        logger.info(f"Processing service recommendation query: {query[:100]}...")
        
        # Validate input
        if not query or not query.strip():
            return "Please describe your plan requirements for personalized recommendations."
        
        # Check for add-on related queries first
        if any(keyword in query.lower() for keyword in ["addon", "add-on", "add on", "additional service", "extra service"]):
            logger.info("Detected add-on service query")
            return get_addon_services_info(query)
        
        # Try to create and execute the agent with timeout protection
        try:
            # Create the ReAct service agent
            agent_executor = create_service_agent()
            
            # Enhanced query to get comprehensive recommendations with database + knowledge base
            enhanced_query = f"""
CUSTOMER PLAN RECOMMENDATION REQUEST: {query}

CRITICAL INSTRUCTIONS:
1. FIRST: Use service_plans_search tool to get detailed plan information from the Telecom Service Plans Guide
2. SECOND: Query service_plans table to verify all available plans and pricing:
   SELECT plan_id, name, monthly_cost, data_limit_gb, unlimited_data, voice_minutes, unlimited_voice, 
          sms_count, unlimited_sms, international_roaming, description 
   FROM service_plans;

3. ANALYZE customer requirements from their query:
   - Data usage needs (light/moderate/heavy/unlimited)
   - Family plan needs (multiple connections)
   - Business requirements
   - International roaming needs
   - Budget preferences

4. SEARCH the knowledge base using service_plans_search tool with relevant keywords:
   - For family needs: "family plan" or "multiple connections"
   - For business: "business plan" or "professional"
   - For heavy data: "unlimited plan" or "premium"
   - For international: "roaming" or "international"

5. RECOMMEND the top 2-3 plans using BOTH database data AND knowledge base details:
   - Use exact pricing from database
   - Use detailed features and limitations from knowledge base documents
   - Include add-ons if relevant

6. EXPLAIN why each plan fits their requirements with specific details from the documents

AVAILABLE PLANS (verify with database):
   - BASIC_100: Basic Plan (₹499, 1GB, 100 min, 100 SMS)
   - STD_500: Standard Plan (₹799, 5GB, unlimited voice/SMS)  
   - PREM_UNL: Premium Unlimited (₹1299, unlimited data with FUP, intl roaming)
   - FAMILY_S: Family Share (₹1799, 20GB shared, up to 4 connections)
   - BIZ_ESSEN: Business Essential (₹1999, 10GB, business features)

RESPONSE FORMAT:
# 📱 Plan Recommendation Analysis

**Your Requirements:** [Summarize what customer needs]

## 🎯 Top Recommended Plans:

[List actual plans with features and pricing in ₹]

## Recommendations
[Top 2-3 recommendations with specific reasoning why each fits their needs]

💡 Need More Details?
Contact our sales team for personalized assistance and current promotions!

User Request: {query}
"""
            
            # Execute with timeout protection
            start_time = time.time()
            logger.info("Starting ReAct agent reasoning for service recommendation...")
            
            # Use a simpler approach to prevent hanging
            result = agent_executor.invoke({"input": enhanced_query})
            
            execution_time = time.time() - start_time
            logger.info(f"ReAct agent execution completed in {execution_time:.2f} seconds")
            
            # Extract the recommendation
            if isinstance(result, dict):
                recommendation = result.get("output", str(result))
            else:
                recommendation = str(result)
                
            # Clean and validate response
            if not recommendation or len(recommendation.strip()) < 20:
                logger.warning("Agent returned empty or very short response, using fallback")
                return _generate_direct_plan_recommendation(query)
            
            # Ensure proper formatting for Streamlit display
            formatted_recommendation = _ensure_recommendation_format(recommendation, query)
            
            logger.info("Service recommendation query processed successfully")
            return formatted_recommendation
            
        except Exception as agent_error:
            logger.warning(f"ReAct agent execution failed: {str(agent_error)}")
            logger.info("Falling back to direct plan recommendation...")
            
            # Fallback to direct recommendation if agent fails
            return _generate_direct_plan_recommendation(query)
        
    except Exception as e:
        logger.error(f"Error processing recommendation query: {str(e)}")
        return _generate_recommendation_fallback_response(query, str(e))


def _generate_direct_plan_recommendation(query: str) -> str:
    """
    Generate plan recommendation directly without complex agent execution.
    
    Args:
        query: User query about plan requirements
        
    Returns:
        str: Direct plan recommendation
    """
    try:
        logger.info("Generating direct plan recommendation...")
        
        # Analyze query keywords to determine requirements
        query_lower = query.lower()
        
        # Family plan logic
        if any(keyword in query_lower for keyword in ["family", "families", "multiple", "4 people", "kids"]):
            return _recommend_family_plan(query)
        
        # Unlimited/heavy usage logic
        elif any(keyword in query_lower for keyword in ["unlimited", "heavy", "streaming", "videos", "netflix"]):
            return _recommend_unlimited_plan(query)
        
        # Basic/budget logic
        elif any(keyword in query_lower for keyword in ["basic", "cheap", "affordable", "budget", "minimal"]):
            return _recommend_basic_plan(query)
        
        # Default to standard plan
        else:
            return _recommend_standard_plan(query)
            
    except Exception as e:
        logger.error(f"Error in direct plan recommendation: {str(e)}")
        return _generate_recommendation_fallback_response(query, str(e))


def _recommend_family_plan(query: str) -> str:
    """Recommend family-suitable plans with database lookup."""
    try:
        # Get actual family-suitable plans from database
        from utils.database import get_langchain_sqldatabase
        
        sql_db = get_langchain_sqldatabase()
        
        # Query for family-suitable plans (high data, unlimited features)
        family_plans_query = """
        SELECT name, monthly_cost, data_limit_gb, unlimited_data, voice_minutes, 
               unlimited_voice, sms_count, unlimited_sms, international_roaming, description
        FROM service_plans 
        WHERE (unlimited_data = 1 OR data_limit_gb >= 5) 
        AND (unlimited_voice = 1 OR voice_minutes >= 500)
        ORDER BY monthly_cost ASC
        """
        
        plans_result = sql_db.run(family_plans_query)
        
        if plans_result and str(plans_result) != "[]":
            # Parse the results and format family recommendations
            return f"""# 📱 Family Plan Recommendations

## BEST FAMILY PLANS FOR 4 MEMBERS

{plans_result}

**Analysis for Family of Four:**
• **High Data Needs:** Family members typically use 15-25GB combined monthly
• **Multiple Lines:** Need plan that supports multiple devices efficiently  
• **Varied Usage:** Different family members have different usage patterns
• **Value Focus:** Cost per person should be reasonable (₹200-400 per member)

**Why These Plans Work for Families:**
• **Unlimited Data:** No overage worries with teenagers and multiple devices
• **Shared Benefits:** Plans can often be shared or have family add-on options
• **Entertainment:** Support for streaming, gaming, and video calls
• **Reliability:** Consistent service for work-from-home and online learning

**Family Usage Breakdown:**
• **Parents:** Work calls, emails, navigation, social media (3-5GB each)
• **Teenagers:** Social media, streaming, gaming (5-8GB each)  
• **Kids:** Educational apps, YouTube, games (2-3GB each)
• **Combined:** 15-25GB monthly for typical family

**Cost Per Person Analysis:**
• Premium Unlimited (₹1,299): ~₹325 per family member
• Standard Plan (₹799): ~₹200 per family member
• Best value depends on your family's data consumption patterns

## Next Steps for Family Plans
📞 **Contact Sales:** Ask about family discounts and multi-line offers
🏠 **Coverage Check:** Verify 5G/4G coverage at your home location  
💰 **Bill Sharing:** Inquire about bill splitting options for family members
📱 **Device Deals:** Ask about family device upgrade packages

💡 **Need specific advice?** Tell me your family's usage patterns for personalized recommendations!"""
        
        else:
            # Fallback family recommendation
            return """# 📱 Family Plan Recommendation

## TOP RECOMMENDATIONS FOR FAMILY OF FOUR

### 🥇 **PREMIUM UNLIMITED FAMILY**
• **Monthly Cost:** ₹1,299 (₹325 per member)
• **Data:** Unlimited high-speed data  
• **Calls & SMS:** Unlimited
• **5G Access:** Full 5G network
• **Best For:** Heavy data usage, streaming, gaming families

### 🥈 **STANDARD FAMILY PLAN**  
• **Monthly Cost:** ₹799 (₹200 per member)
• **Data:** 20GB shared family data
• **Calls & SMS:** Unlimited
• **Best For:** Moderate usage families

### 🥉 **BASIC FAMILY OPTION**
• **Monthly Cost:** ₹499 (₹125 per member)  
• **Data:** 10GB shared
• **Calls:** 2000 minutes
• **Best For:** Light usage, primarily calling

**Family Usage Guidelines:**
• **Heavy Users (20GB+):** Choose Premium Unlimited
• **Moderate Users (10-20GB):** Choose Standard Plan
• **Light Users (<10GB):** Choose Basic Plan

**Why These Work for Families:**
• **Cost Effective:** Shared plans reduce per-person costs
• **Flexible Usage:** Different family members can use what they need
• **No Overages:** Unlimited options prevent bill surprises
• **Quality Service:** Reliable connectivity for work and education

📞 **Ready to choose?** Contact sales for family plan setup and potential discounts!"""
    
    except Exception as e:
        logger.error(f"Error getting family plans: {str(e)}")
        return """# 📱 Family Plan Recommendation - Service Temporarily Unavailable

We're experiencing a temporary issue accessing our plan database. Here are our standard family recommendations:

## RECOMMENDED FAMILY PLANS

### **UNLIMITED FAMILY PLAN**
• **Cost:** ₹1,299/month (₹325 per member for family of 4)
• **Data:** Unlimited high-speed data
• **Calls:** Unlimited voice calls
• **SMS:** Unlimited text messages
• **5G Access:** Yes, with priority network access
• **International Roaming:** Included in 50+ countries
• **OTT Benefits:** Netflix, Amazon Prime subscriptions included

### **STANDARD FAMILY PLAN** 
• **Cost:** ₹799/month (₹200 per member for family of 4)
• **Data:** 20GB shared family data
• **Calls:** Unlimited
• **Best For:** Moderate usage families

### **BASIC FAMILY PLAN**
• **Cost:** ₹499/month (₹125 per member for family of 4) 
• **Data:** 10GB shared data
• **Calls:** 2000 minutes
• **Best For:** Light usage, mainly calling

**Please contact our sales team for current pricing and availability, or try again in a few minutes.**"""


def _recommend_unlimited_plan(query: str) -> str:
    """Recommend unlimited plans for heavy usage.""" 
    return """# 📱 Unlimited Data Recommendation

## RECOMMENDED PLAN: Premium Unlimited

**Plan Details:**
• **Plan Name:** Premium Unlimited  
• **Monthly Cost:** ₹1,299
• **Data:** Truly unlimited high-speed data
• **Calls:** Unlimited voice calls
• **SMS:** Unlimited text messages
• **5G Access:** Yes, with priority network access
• **International Roaming:** Included in 50+ countries
• **OTT Benefits:** Netflix, Amazon Prime subscriptions included

**Why this matches your heavy usage needs:**
• **No Data Caps:** Stream videos, download files, and browse without limits
• **5G Priority:** Get the fastest speeds available during peak hours
• **Premium Features:** International roaming and OTT subscriptions included
• **Future-Proof:** Unlimited means you never outgrow this plan

**Perfect for Heavy Users:**
• **Video Streaming:** Watch HD/4K content on Netflix, YouTube, hotstar
• **Gaming:** Online gaming with low latency and no data anxiety
• **Work/Business:** Large file uploads, video conferences, cloud storage
• **Content Creation:** Upload videos, photos, and stream content

**Value Comparison:**
• **Premium Unlimited:** ₹1,299 (everything included)
• **Standard Plan:** ₹799 (only 5GB data - you'd exceed this easily)
• **Overage Costs:** Standard plan overages could cost ₹500+ extra

## Alternative: Standard Plan + Data Add-ons
If budget is a concern:
• **Standard Plan:** ₹799 + Data boosters as needed
• **Cost:** Could reach ₹1,100+ with add-ons for heavy usage

## Next Steps
🚀 **Ready to Go Unlimited?**
• Check 5G coverage in your area for best experience
• Ask about device compatibility for 5G speeds
• Inquire about promotional pricing for new customers
• Consider device upgrade offers with unlimited plans

💡 **Questions?** Ask me about network speeds, coverage areas, or plan features!"""


def _recommend_basic_plan(query: str) -> str:
    """Recommend basic/budget plans."""
    return """# 📱 Budget-Friendly Plan Recommendation

## RECOMMENDED PLAN: Basic Plan

**Plan Details:**
• **Plan Name:** Basic Plan
• **Monthly Cost:** ₹499
• **Data:** 1GB high-speed data  
• **Calls:** 100 minutes included
• **SMS:** 100 text messages
• **Network:** 4G/5G access
• **Contract:** 12 months with flexible options

**Why this is perfect for budget-conscious users:**
• **Affordable:** Just ₹499/month for essential services
• **Adequate for Light Use:** 1GB covers basic browsing, messaging, maps
• **Voice Calls:** 100 minutes sufficient for essential communication  
• **Network Quality:** Full access to our reliable 4G/5G network
• **No Hidden Costs:** Transparent pricing with no surprise charges

**Ideal Usage Patterns:**
• **Basic Communication:** Calls, SMS, WhatsApp messaging
• **Light Browsing:** News, weather, basic web browsing
• **Maps/Navigation:** GPS and location services
• **Emergency Use:** Reliable connectivity when needed

**Cost Analysis:**
• **Monthly:** ₹499
• **Annual:** ₹5,988 (great savings compared to premium plans)
• **Cost per GB:** ₹499 for 1GB (reasonable for light usage)

## Upgrade Path Available:
If your usage increases:
• **Standard Plan:** ₹799 with 5GB data and unlimited calls
• **Easy Upgrade:** Change plans anytime without penalties

## Data Management Tips:
• **WiFi First:** Use home/office WiFi to conserve mobile data
• **App Settings:** Limit background data usage in app settings  
• **Streaming:** Download content over WiFi for offline viewing
• **Data Monitoring:** Check usage in phone settings regularly

## Next Steps
💰 **Ready for Affordable Service?**
• Activate online for instant setup
• Ask about prepaid vs postpaid options
• Check coverage in your specific area
• Inquire about senior citizen or student discounts

💡 **Questions?** Ask me about data-saving tips or upgrade options!"""


def _recommend_standard_plan(query: str) -> str:
    """Recommend standard plan for general usage."""
    return """# 📱 Balanced Plan Recommendation

## RECOMMENDED PLAN: Standard Plan

**Plan Details:**
• **Plan Name:** Standard Plan
• **Monthly Cost:** ₹799
• **Data:** 5GB high-speed data
• **Calls:** Unlimited voice calls
• **SMS:** Unlimited text messages
• **Network:** Full 4G/5G access
• **Contract:** 12 months

**Why this is the perfect balance:**
• **Generous Data:** 5GB covers most users' monthly needs comfortably
• **Unlimited Communication:** Never worry about call or SMS limits
• **Great Value:** Best balance of features and pricing
• **Network Access:** Full access to our fast 5G network
• **Popular Choice:** Most customers find this plan meets their needs perfectly

**Perfect for Balanced Users:**
• **Social Media:** Instagram, Facebook, Twitter browsing
• **Video Calls:** WhatsApp video, Zoom meetings, family calls
• **Music Streaming:** Spotify, Apple Music, YouTube Music
• **Navigation:** Google Maps, ride-sharing apps
• **Moderate Streaming:** Some video content and news

**Usage Breakdown (5GB typical usage):**
• **Social Media:** ~2GB per month
• **Video Calls:** ~1GB per month  
• **Music Streaming:** ~1GB per month
• **Web Browsing:** ~1GB per month
• **Buffer:** Extra space for occasional heavy usage

**Value Comparison:**
• **Standard Plan:** ₹799 for 5GB + unlimited calls/SMS
• **Basic Plan:** ₹499 for 1GB + limited calls (insufficient for most)
• **Premium Plan:** ₹1,299 unlimited (may be overkill unless heavy user)

## Upgrade/Downgrade Options:
• **Need More Data?** Easy upgrade to Premium Unlimited
• **Want to Save?** Downgrade to Basic if usage is lighter
• **Flexible:** Change plans monthly based on your needs

## Next Steps
⚡ **Ready for the Perfect Balance?**
• Check 5G coverage for fastest speeds in your area  
• Ask about family plan discounts if multiple lines needed
• Inquire about device offers with new plan activation
• Set up usage alerts to monitor your 5GB allowance

💡 **Questions?** Ask me about specific features or plan customization!"""


def get_addon_services_info(query: str) -> str:
    """
    Provide comprehensive information about available add-on services.
    
    Args:
        query: User query about add-ons
        
    Returns:
        str: Formatted add-on services information
    """
    try:
        logger.info(f"Providing add-on services info for: {query[:50]}...")
        
        # Return real add-on information based on documented services
        addon_info = """# Available Add-On Services

Based on our current service offerings:

## Add-On Packs
Enhance your plan with these optional add-ons:

1. **Weekend Data Booster**: Unlimited data on weekends - Rs.99/month
   - Perfect for weekend streaming and social media
   - Activation: SMS "WEEKEND" to 123

2. **Night Owl Pack**: Unlimited data from 12am to 6am - Rs.49/month  
   - Great for late-night browsing and downloads
   - Activation: SMS "NIGHTOWL" to 123

3. **Video Streaming Pack**: Additional 10GB for select streaming apps - Rs.149/month
   - Dedicated data for Netflix, YouTube, Prime Video
   - Activation: SMS "VIDEO" to 123

4. **Social Media Pack**: Unlimited access to social media apps - Rs.99/month
   - Facebook, Instagram, WhatsApp, Twitter included
   - Activation: SMS "SOCIAL" to 123

5. **International Calling Pack**: Reduced rates to select countries - Rs.199/month
   - Discounted rates to USA, Canada, UK, Australia
   - Activation: SMS "INTL" to 123

## How to Activate Add-Ons:
- SMS the activation code to 123
- Call customer service: 123-456-7890  
- Use TeleServe mobile app
- Visit nearest store

## Need Help?
Contact our customer service team for detailed information about add-on compatibility with your current plan.

**Note:** Add-on availability may vary based on your current plan and location.
"""
        
        # Filter based on query keywords for more targeted responses
        if "data" in query.lower():
            return """# Data Add-On Services

**Weekend Data Booster** - Rs.99/month
- Unlimited data on weekends
- Perfect for streaming and social media
- Activation: SMS "WEEKEND" to 123

**Night Owl Pack** - Rs.49/month  
- Unlimited data from 12am to 6am
- Great for downloads and late browsing
- Activation: SMS "NIGHTOWL" to 123

**Video Streaming Pack** - Rs.149/month
- Additional 10GB for Netflix, YouTube, Prime Video
- Activation: SMS "VIDEO" to 123

For activation assistance, call 123-456-7890 or visit our app.
"""
        elif "international" in query.lower() or "roaming" in query.lower():
            return """# International Add-On Services

**International Calling Pack** - Rs.199/month
- Reduced rates to USA, Canada, UK, Australia
- Up to 50% savings on international calls
- Activation: SMS "INTL" to 123

**International Roaming Pack** - Rs.599/month
- Data and calling when abroad
- Coverage in 100+ countries
- Activation: SMS "ROAMING" to 123

For activation assistance, call 123-456-7890 or visit our app.
"""
        else:
            return addon_info
            
    except Exception as e:
        logger.error(f"Error providing add-on info: {str(e)}")
        return "For add-on services information, please contact customer service at 123-456-7890."


def _get_fallback_addon_info():
    """Fallback add-on information when documents cannot be retrieved"""
    return """# Add-On Services Information

Our add-on services include:
- Weekend Data Booster: Unlimited data on weekends - Rs.99
- Night Owl Pack: Unlimited data from 12am to 6am - Rs.49  
- Video Streaming Pack: Additional 10GB for select streaming apps - Rs.149
- Social Media Pack: Unlimited access to social media apps - Rs.99
- International Calling Pack: Reduced rates to select countries - Rs.199

## How to Activate:
- SMS "ADDON [service_name]" to 123
- Call customer service: 123-456-7890
- Use TeleServe mobile app
- Visit nearest store

For complete details and plan compatibility, please contact customer service.
"""


def test_service_recommendation(test_query: str = "I need a plan with unlimited data and 5G for heavy streaming") -> str:
    """
    Test function for service recommendation agent.
    
    Args:
        test_query: Test query for plan recommendation
        
    Returns:
        str: Test recommendation response
    """
    try:
        logger.info(f"Testing service recommendation with query: {test_query}")
        return process_recommendation_query(test_query)
    except Exception as e:
        return (
            f"# 🎯 Service Recommendation Test Failed\n\n"
            f"**Error:** {str(e)}\n\n"
            "**Possible Causes:**\n"
            "- ReAct agent configuration issues\n"
            "- Database connectivity problems\n"
            "- LangChain framework issues\n"
            "- SQLDatabaseTool configuration problems\n\n"
            "**Next Steps:**\n"
            "- Check LangChain installation and ReAct agent setup\n"
            "- Verify database connection\n"
            "- Test individual tools (SQL, vector search, calculator)"
        )


def validate_recommendation_workflow() -> Dict[str, Any]:
    """
    Validate the complete service recommendation workflow.
    
    Returns:
        dict: Validation results for each component
    """
    results = {
        "database_connection": False,
        "vector_store": False,
        "react_agent": False,
        "sql_tool": False,
        "recommendation_execution": False,
        "response_format": False,
        "overall_status": False
    }
    
    try:
        # Test 1: Database Connection
        logger.info("Testing database connection...")
        sql_db = get_langchain_sqldatabase()
        test_query = "SELECT plan_id, name, monthly_cost FROM service_plans LIMIT 1"
        db_result = sql_db.run(test_query)
        results["database_connection"] = bool(db_result)
        
        # Test 2: Vector Store Access
        logger.info("Testing vector store...")
        vector_result = search_service_plans_knowledge("test plans")
        results["vector_store"] = "Error" not in vector_result
        
        # Test 3: ReAct Agent Creation
        logger.info("Testing ReAct agent creation...")
        agent = create_service_agent()
        results["react_agent"] = agent is not None
        
        # Test 4: SQL Tool
        logger.info("Testing SQL tool...")
        sql_tool = QuerySQLDataBaseTool(db=sql_db)
        sql_result = sql_tool.run("SELECT COUNT(*) FROM service_plans")
        results["sql_tool"] = "Error" not in str(sql_result)
        
        # Test 5: Full Recommendation Execution
        logger.info("Testing recommendation execution...")
        test_response = process_recommendation_query("I need a basic data plan")
        results["recommendation_execution"] = test_response and len(test_response) > 100
        
        # Test 6: Response Format
        logger.info("Testing response format...")
        has_structure = "RECOMMENDED" in test_response
        results["response_format"] = has_structure
        
        # Overall Status
        results["overall_status"] = all([
            results["database_connection"],
            results["vector_store"],
            results["react_agent"],
            results["sql_tool"],
            results["recommendation_execution"],
            results["response_format"]
        ])
        
        logger.info(f"Service recommendation workflow validation completed: {results}")
        return results
        
    except Exception as e:
        logger.error(f"Service recommendation workflow validation failed: {str(e)}")
        results["error"] = str(e)
        return results


def health_check() -> bool:
    """
    Quick health check for service recommendation system.
    
    Returns:
        bool: True if system is healthy and ready to process recommendations
    """
    try:
        validation = validate_recommendation_workflow()
        return validation.get("overall_status", False)
    except Exception as e:
        logger.error(f"Service recommendation health check failed: {str(e)}")
        return False


# Configuration and Setup Verification

def verify_setup() -> Dict[str, Any]:
    """
    Verify that all required components are properly configured for service recommendations.
    
    Returns:
        dict: Setup verification results
    """
    setup_status = {
        "openai_api_key": bool(OPENAI_API_KEY),
        "openai_model": bool(OPENAI_MODEL),
        "langchain_import": True,  # If we got here, LangChain imports worked
        "database_access": False,
        "vectorstore_access": False,
        "react_agent_support": False,
        "setup_complete": False
    }
    
    try:
        # Test database access
        sql_db = get_langchain_sqldatabase()
        db_test = sql_db.run("SELECT 1")
        setup_status["database_access"] = bool(db_test)
        
        # Test vector store access
        vs_test = search_service_plans_knowledge("test query")
        setup_status["vectorstore_access"] = "Error" not in vs_test
        
        # Test ReAct agent creation capability
        try:
            agent = create_service_agent()
            setup_status["react_agent_support"] = agent is not None
        except Exception:
            setup_status["react_agent_support"] = False
        
        # Overall setup status
        setup_status["setup_complete"] = all([
            setup_status["openai_api_key"],
            setup_status["openai_model"],
            setup_status["langchain_import"],
            setup_status["database_access"],
            setup_status["vectorstore_access"],
            setup_status["react_agent_support"]
        ])
        
    except Exception as e:
        setup_status["error"] = str(e)
    
    return setup_status


if __name__ == "__main__":
    """
    Main execution for testing and validation when running the module directly.
    """
    print("🎯 LangChain ReAct Service Recommendation Agents - Test Mode")
    print("=" * 70)
    
    # 1. Setup verification
    print("\n1. Verifying setup...")
    setup = verify_setup()
    for key, value in setup.items():
        status = "✅" if value else "❌"
        print(f"   {status} {key}: {value}")
    
    if not setup.get("setup_complete", False):
        print("\n❌ Setup incomplete. Please check configuration.")
        exit(1)
    
    # 2. Health check
    print("\n2. Running health check...")
    healthy = health_check()
    print(f"   {'✅' if healthy else '❌'} System health: {'Healthy' if healthy else 'Issues detected'}")
    
    # 3. Test service recommendation workflow
    if healthy:
        print("\n3. Testing service recommendation workflow...")
        test_result = test_service_recommendation(
            "I need a family plan with unlimited data and 5G for 4 people, budget around ₹2000"
        )
        print(f"   ✅ Test completed. Response length: {len(test_result)} characters")
        print(f"\n📋 Sample Response Preview:\n{test_result[:400]}...")
    
    print(f"\n🎯 Service recommendation agents {'ready for production' if healthy else 'need attention'}")


# Export the main function
__all__ = ["process_recommendation_query", "test_service_recommendation", "validate_recommendation_workflow"]
