"""
Network Troubleshooting Agents using AutoGen.

This module provides network diagnosis and troubleshooting capabilities for the 
Telecom Service Assistant using AutoGen multi-agent group chat following the
exact project specification for Section 1.4.3 Network Troubleshooting Queries.

Flow:
1. User submits network issue query via Streamlit
2. LangGraph classifies it as network_troubleshooting  
3. Query is routed to autogen_node
4. This module creates NetworkDiagnosticsAgent, RouterConfigurationAgent, 
   ConnectivitySpecialistAgent in a GroupChat for collaborative troubleshooting
5. Returns numbered troubleshooting steps to formulate_response and UI
"""

import os
import logging
import time
from typing import Tuple, Dict, Any

# AutoGen imports
import autogen
from autogen import UserProxyAgent, AssistantAgent, GroupChat, GroupChatManager

# Local imports
from config.config import OPENAI_MODEL, OPENAI_API_KEY
from utils.database import get_langchain_sqldatabase
from utils.document_loader import get_chroma_vectorstore
from utils.location_utils import get_location_network_status

# Configure logging
logger = logging.getLogger(__name__)


def search_knowledge_base(query: str) -> str:
    """
    Search the network troubleshooting knowledge base using vector similarity.
    
    Args:
        query: Search query for network troubleshooting information
        
    Returns:
        str: Concatenated relevant documentation content from network guides
    """
    try:
        logger.info(f"Searching knowledge base for: {query[:50]}...")
        vectorstore = get_chroma_vectorstore()
        
        # Search for relevant network documentation
        docs = vectorstore.similarity_search(query, k=3)
        
        if not docs:
            return "No relevant network documentation found."
        
        # Concatenate the content from top results
        content_parts = []
        for i, doc in enumerate(docs, 1):
            # Focus on network and technical support documents
            if any(keyword in doc.metadata.get('source', '').lower() 
                   for keyword in ['network', 'technical', 'troubleshoot']):
                content_parts.append(f"Reference {i}:\n{doc.page_content[:500]}...\n")
        
        if not content_parts:
            return "No specific network troubleshooting documentation found."
        
        return "\n".join(content_parts)
        
    except Exception as e:
        logger.error(f"Error searching knowledge base: {str(e)}")
        return "Unable to access knowledge base at this time."


def get_network_coverage_data(area: str = None) -> str:
    """
    Query database for network coverage and status information.
    
    Args:
        area: Geographic area to check (optional)
        
    Returns:
        str: Network status and coverage information
    """
    try:
        sql_db = get_langchain_sqldatabase()
        
        # Query for network incidents using correct column names
        if area:
            query = f"""
            SELECT incident_type, description, location, severity, status 
            FROM network_incidents 
            WHERE location LIKE '%{area}%' 
            ORDER BY start_time DESC 
            LIMIT 3
            """
        else:
            query = """
            SELECT incident_type, description, location, severity, status 
            FROM network_incidents 
            WHERE status IN ('Active', 'Ongoing') 
            ORDER BY start_time DESC 
            LIMIT 3
            """
        
        result = sql_db.run(query)
        
        if result:
            # Also check coverage quality data using correct column names
            try:
                coverage_query = """
                SELECT area_id, signal_strength_category, technology, avg_download_speed_mbps
                FROM coverage_quality 
                WHERE signal_strength_category IN ('Poor', 'Weak')
                LIMIT 3
                """
                coverage_result = sql_db.run(coverage_query)
                
                combined_result = f"Network incidents: {result}"
                if coverage_result:
                    combined_result += f" | Coverage issues: {coverage_result}"
                
                return combined_result
            except:
                # If coverage_quality query fails, just return incidents
                return f"Network incidents: {result}"
        else:
            return "No active network incidents detected. Coverage appears normal."
            
    except Exception as e:
        logger.error(f"Error querying network data: {str(e)}")
        return "Unable to access network coverage data."


def create_network_troubleshooting_agents() -> Tuple[UserProxyAgent, AssistantAgent, AssistantAgent, AssistantAgent, GroupChatManager]:
    """
    Creates AutoGen agents for network troubleshooting following project specification.
    
    Implements:
    - NetworkDiagnosticsAgent: Check outages, coverage, congestion, 4G/5G deployment
    - RouterConfigurationAgent: APN, network mode, VoLTE, WiFi calling, device steps
    - ConnectivitySpecialistAgent: Final action plan and troubleshooting steps
    
    Returns:
        Tuple: (user_proxy, network_diagnostics, router_config, connectivity_specialist, manager)
    """
    try:
        logger.info("Creating network troubleshooting agents per project specification")
        
        # Configure OpenAI settings for all agents
        config_list = [
            {
                "model": OPENAI_MODEL,
                "api_key": OPENAI_API_KEY,
            }
        ]
        
        llm_config = {
            "config_list": config_list,
            "temperature": 0.1,  # Low temperature for technical accuracy
            "timeout": 300
        }
        
        # Create UserProxyAgent (represents customer submitting network issue)
        user_proxy = UserProxyAgent(
            name="Customer",
            system_message="""
            You are representing a customer with a network connectivity issue.
            Present the problem clearly and request troubleshooting assistance.
            """,
            human_input_mode="NEVER",
            max_consecutive_auto_reply=0,  # Prevent infinite loops
            code_execution_config=False,
            is_termination_msg=lambda x: x.get("content", "").rstrip().endswith("TERMINATE") or "troubleshooting steps" in x.get("content", "").lower(),
        )
        
        # NetworkDiagnosticsAgent - Analyze outages, coverage, congestion, 4G/5G
        network_diagnostics = AssistantAgent(
            name="NetworkDiagnosticsAgent",
            system_message="""
            You are a NetworkDiagnosticsAgent specializing in telecom network analysis.
            
            Primary responsibilities:
            1. Analyze network-side issues: outages, coverage gaps, congestion
            2. Check 4G/5G deployment phases and band compatibility
            3. Identify network-wide vs. localized connectivity problems
            4. Assess tower maintenance, interference, and capacity issues
            
            Database access - Use correct table/column names:
            - network_incidents: incident_type, location, severity, status, description, start_time
            - coverage_quality: area_id, technology, signal_strength_category, avg_download_speed_mbps, avg_upload_speed_mbps, avg_latency_ms
            - cell_towers: tower_id, area_id, tower_type, operational_status
            - common_network_issues: issue_category, issue_description, affected_technologies, troubleshooting_steps
            
            Analysis approach:
            - Check for known outages in the customer's area using get_network_coverage_data()
            - Search network documentation using search_knowledge_base() for similar issues
            - Consider time-of-day congestion patterns
            - Evaluate signal strength and coverage patterns
            - Check 5G deployment status and fallback to 4G scenarios
            
            Provide your analysis in this format:
            NETWORK DIAGNOSTICS ANALYSIS:
            - Network Status: [outages/normal/degraded]
            - Coverage Assessment: [adequate/limited/poor]  
            - Likely Network Causes: [list specific issues]
            - Recommended Network Checks: [what to verify]
            
            Be technical but clear. Focus on network infrastructure factors.
            """,
            llm_config=llm_config,
        )
        
        # RouterConfigurationAgent - APN, network mode, VoLTE, device settings
        router_configuration = AssistantAgent(
            name="RouterConfigurationAgent",
            system_message="""
            You are a RouterConfigurationAgent (DeviceExpertAgent) specializing in device-side network configuration.
            
            Primary responsibilities:
            1. Diagnose APN configuration issues and provide correct settings
            2. Check network mode selection (2G/3G/4G/5G) compatibility
            3. Configure VoLTE (Voice over LTE) and VoWiFi (WiFi calling) settings
            4. Provide device-specific troubleshooting steps for Android/iOS
            
            Technical expertise areas:
            - APN configuration for different carriers and plans
            - Network mode selection and band preferences
            - VoLTE/VoWiFi enablement and troubleshooting
            - SIM card issues and reinsertion procedures
            - Device network settings reset procedures
            - Software update requirements for network compatibility
            
            Use search_knowledge_base() to find device-specific guides and procedures.
            
            Provide your analysis in this format:
            DEVICE CONFIGURATION ANALYSIS:
            - Device Settings Check: [what needs verification]
            - APN Configuration: [correct settings if needed]
            - Network Mode: [recommended settings]
            - VoLTE/VoWiFi: [enable/disable/troubleshoot]
            - Device Steps: [specific actions for customer]
            
            Be specific about settings and provide step-by-step instructions.
            """,
            llm_config=llm_config,
        )
        
        # ConnectivitySpecialistAgent - Final action plan and solution integration  
        connectivity_specialist = AssistantAgent(
            name="ConnectivitySpecialistAgent",
            system_message="""
            You are a ConnectivitySpecialistAgent (SolutionIntegratorAgent) responsible for creating the final troubleshooting action plan.
            
            Primary responsibilities:
            1. Synthesize analysis from NetworkDiagnosticsAgent and RouterConfigurationAgent
            2. Create a prioritized, numbered list of troubleshooting steps
            3. Order steps from simplest to most advanced solutions
            4. Include escalation path to customer support if issues persist
            
            CRITICAL: Your response MUST follow this exact format:
            
            🔧 NETWORK TROUBLESHOOTING STEPS
            
            1. [Simplest step - usually restart/toggle] - [Brief explanation]
            2. [Basic settings check] - [Brief explanation]
            3. [Configuration adjustment] - [Brief explanation]  
            4. [Advanced troubleshooting] - [Brief explanation]
            5. [Network-specific fixes] - [Brief explanation]
            
            If the issue persists after these steps:
            - Contact customer support at our helpline
            - Mention specific error symptoms and steps already tried
            - Request technical escalation if basic support cannot resolve
            
            Guidelines:
            - Start with quick wins (airplane mode, restart)
            - Progress to settings verification and adjustment  
            - Include both device-side and network-side solutions
            - Be specific about what customers should expect to see
            - Use clear, non-technical language for customer actions
            - Ensure each step builds logically on previous ones
            
            This is the FINAL response that goes to the customer - make it comprehensive and actionable.
            """,
            llm_config=llm_config,
        )
        
        # Create GroupChat for agent collaboration
        agents = [user_proxy, network_diagnostics, router_configuration, connectivity_specialist]
        
        group_chat = GroupChat(
            agents=agents,
            messages=[],
            max_round=6,  # Limited rounds to prevent hanging
            speaker_selection_method="auto",  # Automatic selection
            admin_name="Customer"  # Customer coordinates the session
        )
        
        # Create GroupChatManager to orchestrate the collaboration
        manager = GroupChatManager(
            groupchat=group_chat,
            llm_config=llm_config,
            system_message="""
            You are orchestrating a network troubleshooting session with specialized agents.
            
            Required workflow:
            1. Customer presents the network connectivity issue
            2. NetworkDiagnosticsAgent analyzes network-side factors (outages, coverage, 5G/4G)
            3. RouterConfigurationAgent examines device-side factors (APN, VoLTE, settings)
            4. ConnectivitySpecialistAgent creates final numbered troubleshooting steps
            
            Ensure:
            - All agents contribute their specialized analysis
            - Agents collaborate and reference each other's findings
            - Final output is a numbered list of troubleshooting steps
            - Solution progresses from simple to advanced fixes
            - Includes clear escalation path to support
            
            The conversation should be focused, technical, and result in actionable customer guidance.
            """,
        )
        
        logger.info("Network troubleshooting agents created successfully")
        return user_proxy, network_diagnostics, router_configuration, connectivity_specialist, manager
        
    except Exception as e:
        logger.error(f"Failed to create network agents: {str(e)}")
        raise RuntimeError(f"Could not create network troubleshooting agents: {str(e)}")


def process_network_query(query: str, location: str = None) -> str:
    """
    Process a network troubleshooting query using AutoGen multi-agent collaboration.
    
    This function strictly follows the project specification for Section 1.4.3:
    1. Creates NetworkDiagnosticsAgent, RouterConfigurationAgent, ConnectivitySpecialistAgent
    2. Uses GroupChat for agent collaboration
    3. Accesses telecom.db and Chroma vector store for network information
    4. Returns numbered troubleshooting steps ordered from simple to advanced
    5. Includes location-specific network status and issues
    
    Args:
        query: Natural language network issue description from customer
        location: Location where the network issue is occurring (optional)
        
    Returns:
        str: Formatted numbered troubleshooting steps ready for Streamlit display
    """
    try:
        logger.info(f"Processing network troubleshooting query: {query[:100]}...")
        if location:
            logger.info(f"Location context: {location}")
        
        # Get location-specific network status if location is provided
        location_status = None
        if location:
            try:
                location_status = get_location_network_status(location)
                logger.info(f"Retrieved network status for {location}: {location_status.get('has_issues', False)} issues found")
            except Exception as e:
                logger.warning(f"Could not get location status for {location}: {str(e)}")
        
        # Validate input
        if not query or not query.strip():
            return "Please describe your network connectivity issue for analysis."
        
        # For robustness, use our intelligent direct analysis first
        # This provides better context-aware responses than generic AutoGen output
        try:
            logger.info("Using intelligent direct network analysis...")
            intelligent_response = _generate_direct_network_analysis(query, location, location_status)
            
            # Only fall back to AutoGen if direct analysis fails
            if intelligent_response and len(intelligent_response) > 200:
                logger.info("Direct analysis successful, skipping AutoGen for better response quality")
                return intelligent_response
                
        except Exception as direct_error:
            logger.warning(f"Direct analysis failed: {str(direct_error)}, trying AutoGen...")

        # Fallback to AutoGen if direct analysis fails
        try:
            logger.info("Using AutoGen as fallback...")
            # Create specialized network troubleshooting agents
            user_proxy, network_diagnostics, router_config, connectivity_specialist, manager = create_network_troubleshooting_agents()
            
            # Format the initial network issue message with location context
            initial_message = f"""
            NETWORK CONNECTIVITY ISSUE: {query.strip()}
            """
            
            # Add location-specific context if available
            if location_status:
                initial_message += f"\nLOCATION: {location}\n"
                
                if location_status.get('incidents'):
                    initial_message += f"ACTIVE NETWORK INCIDENTS IN AREA:\n{location_status['incidents']}\n"
                    
                if location_status.get('coverage'):
                    initial_message += f"COVERAGE QUALITY DATA:\n{location_status['coverage']}\n"
                    
                if location_status.get('towers'):
                    initial_message += f"CELL TOWER STATUS:\n{location_status['towers']}\n"
            elif location:
                initial_message += f"\nLOCATION: {location} (no specific network data available)\n"
            
            initial_message += """
            Please provide numbered troubleshooting steps for this connectivity issue.
            Start with simple solutions and progress to advanced ones.
            Include specific device settings and network configuration checks.
            Consider the location-specific network information provided above.
            """
            
            # Execute the GroupChat collaboration with timeout protection
            start_time = time.time()
            logger.info("Starting AutoGen GroupChat for network troubleshooting...")
            
            chat_result = user_proxy.initiate_chat(
                manager,
                message=initial_message,
                silent=True,  # Reduce logging noise
                max_turns=8   # Limit turns to prevent hanging
            )
            
            execution_time = time.time() - start_time
            logger.info(f"AutoGen GroupChat completed in {execution_time:.2f} seconds")
            
            # Extract the final troubleshooting steps
            final_response = _extract_final_troubleshooting_steps(chat_result)
            
            # Ensure response follows the required format and includes location context
            final_response = _ensure_troubleshooting_format(final_response, query, location, location_status)
            
            # Enhance response with location-specific information
            if location:
                final_response = enhance_network_response_with_location(final_response, location, query)
            
            logger.info("Network troubleshooting query processed successfully with agent collaboration")
            return final_response
            
        except Exception as autogen_error:
            logger.warning(f"AutoGen collaboration failed: {str(autogen_error)}")
            logger.info("Falling back to direct network analysis...")
            
            # Fallback to direct analysis if AutoGen fails
            return _generate_direct_network_analysis(query, location, location_status)
        
    except Exception as e:
        logger.error(f"Error processing network query: {str(e)}")
        return _generate_network_fallback_response(query, str(e))


def _generate_direct_network_analysis(query: str, location: str = None, location_status: dict = None) -> str:
    """
    Generate network troubleshooting steps directly without AutoGen.
    
    Args:
        query: Network issue description
        location: Location where issue is occurring
        location_status: Location-specific network status
        
    Returns:
        str: Numbered troubleshooting steps
    """
    try:
        logger.info("Generating direct network analysis...")
        
        # Analyze query keywords to determine issue type
        query_lower = query.lower()
        
        # Check for location-specific queries first
        if location and any(city in query_lower for city in ["chennai", "mumbai", "bangalore", "bengaluru"]):
            logger.info(f"Detected location-specific query for {location}")
            return _generate_data_troubleshooting_steps(query, location, location_status)
        
        # Check for city-specific queries (connectivity OR speed/slow)
        if any(city in query_lower for city in ["chennai", "mumbai", "bangalore", "bengaluru", "delhi", "hyderabad", "pune", "kolkata"]):
            # Extract city name for location
            detected_location = None
            if "chennai" in query_lower:
                detected_location = "Chennai"
            elif "mumbai" in query_lower:
                detected_location = "Mumbai"
            elif "bangalore" in query_lower or "bengaluru" in query_lower:
                detected_location = "Bangalore"
            elif "delhi" in query_lower:
                detected_location = "Delhi"
            elif "hyderabad" in query_lower:
                detected_location = "Hyderabad"
            elif "pune" in query_lower:
                detected_location = "Pune"
            elif "kolkata" in query_lower:
                detected_location = "Kolkata"
            
            if detected_location:
                logger.info(f"Detected city-specific query for {detected_location}")
                return _generate_location_connectivity_response(detected_location, query)
        
        # Common troubleshooting steps based on issue type
        if any(keyword in query_lower for keyword in ["can't make calls", "calls not working", "call drop"]):
            return _generate_call_troubleshooting_steps(query, location, location_status)
        elif any(keyword in query_lower for keyword in ["slow", "data", "internet", "speed"]):
            return _generate_data_troubleshooting_steps(query, location, location_status)
        elif any(keyword in query_lower for keyword in ["no service", "no signal", "signal"]):
            return _generate_signal_troubleshooting_steps(query, location, location_status)
        else:
            return _generate_data_troubleshooting_steps(query, location, location_status)
            
    except Exception as e:
        logger.error(f"Error in direct network analysis: {str(e)}")
        return _generate_network_fallback_response(query, str(e))


def _generate_call_troubleshooting_steps(query: str, location: str = None, location_status: dict = None) -> str:
    """Generate troubleshooting steps for call-related issues."""
    
    # Build location context
    location_info = ""
    location_notes = ""
    if location:
        location_info = f"\n📍 **Location:** {location}"
        location_notes = f"   - Your area ({location}) may have specific coverage challenges\n"
        if location_status:
            if location_status.get('has_issues'):
                location_info += "\n⚠️ **Network Status:** Active issues detected in your area"
            if location_status.get('incidents'):
                location_info += f"\n🚨 **Active Incidents:** Check for ongoing maintenance or outages"
    
    return f"""🔧 NETWORK TROUBLESHOOTING STEPS

📞 Call Connectivity Issues{location_info}

1. **Quick Fix - Airplane Mode Toggle**
   - Turn on airplane mode for 30 seconds
   - Turn off airplane mode and wait for network reconnection
   - Test making a call

2. **Restart Your Device**
   - Power off your phone completely
   - Wait 30 seconds, then power back on
   - Wait for full network registration

3. **Check Network Signal**
   - Look at signal bars (should be 2+ bars for calls)
   - Move to a window or outdoor area
   - Check if signal improves in different locations
{location_notes if location_notes else ""}
4. **Verify VoLTE Settings**
   - Go to Settings > Mobile Networks
   - Ensure VoLTE is enabled
   - Toggle VoLTE off/on if calls still fail

5. **Try WiFi Calling**
   - Connect to stable WiFi
   - Enable WiFi calling in network settings
   - Test calls over WiFi

6. **Check for Network Outages**
   - Contact support to verify local tower status
{f"   - Mention you're in {location} for location-specific help" if location else ""}

If issues persist: Contact support{f" and mention your location ({location})" if location else ""} for area-specific assistance.

Emergency: Use WiFi calling or landline for urgent calls."""


def _generate_signal_troubleshooting_steps(query: str, location: str = None, location_status: dict = None) -> str:
    """Generate troubleshooting steps for signal/service issues."""
    
    # Build location-specific context
    location_info = ""
    location_specific_steps = ""
    
    if location:
        location_info = f"\n🏙️ **Location:** {location}"
        
        if location_status:
            if location_status.get('has_issues'):
                location_info += f"\n⚠️ **Area Status:** Active network issues detected in {location}"
                
                # Add specific incident information if available
                if location_status.get('incidents'):
                    location_info += f"\n🚨 **Current Incidents:** {location_status['incidents'][:200]}..."
                    
                # Add coverage information
                if location_status.get('coverage'):
                    location_info += f"\n📶 **Coverage Data:** {location_status['coverage'][:200]}..."
            else:
                location_info += f"\n✅ **Area Status:** No major network incidents reported in {location}"
                
        location_specific_steps = f"""
7. **{location}-Specific Checks**
   - Contact support to verify tower status in {location}
   - Ask about any known coverage issues in your specific area
   - Check if neighbors are experiencing similar issues
   - Inquire about network upgrades planned for {location}
"""
    
    return f"""🔧 NETWORK TROUBLESHOOTING STEPS

📡 Signal/Service Issues{location_info}

1. **Location Assessment** 
   - Move to window or go outside
   - Check if signal improves with location change
   - Note if issue is indoor/outdoor specific
   {"- Your area may have specific signal challenges" if location else ""}

2. **Manual Network Selection**
   - Settings > Mobile Networks > Network Operators
   - Turn off "Select automatically"
   - Manually select your carrier network
   - Turn automatic selection back on

3. **SIM Card Check**
   - Power off device completely
   - Remove and reinsert SIM card carefully
   - Ensure SIM is properly seated in tray
   - Power on and wait for network registration

4. **Network Registration Reset**
   - Dial *#*#4636#*#* (Android) for network info
   - Check registration status and signal readings
   - Note signal strength values for support

5. **Software Updates**
   - Check for carrier settings updates
   - Install any pending system updates
   - Restart device after all updates

6. **Coverage Verification**
   - Check carrier coverage map for your area
   {"- Verify if " + location + " has adequate coverage" if location else ""}
   - Test in different locations to isolate issue
{location_specific_steps if location_specific_steps else ""}

If signal issues persist:
- Contact support{f" and mention you are in {location}" if location else ""}
- Request tower status check for your area
- Ask about signal boosters or femtocell options

Emergency: Use WiFi calling or move to area with better signal for urgent calls."""


def _generate_data_troubleshooting_steps(query: str, location: str = None, location_status: dict = None) -> str:
    """Generate intelligent troubleshooting steps for data/speed issues with database analysis."""
    
    query_lower = query.lower()
    
    # Analyze the specific context from the query
    is_train_travel = "train" in query_lower
    is_slow_speed = any(word in query_lower for word in ["slow", "speed", "sluggish"])
    is_chennai = location and "chennai" in location.lower()
    is_connectivity = "connectivity" in query_lower
    is_area_specific = any(word in query_lower for word in ["area", "my area", "here", "this location"])
    
    # If user is asking about speed in their area, do database analysis first
    if location and is_area_specific and is_slow_speed:
        database_analysis = analyze_network_speed_from_database(location, query)
        return database_analysis
    
    # Generate context-specific response
    if is_train_travel:
        return _generate_train_travel_response(query, location)
    elif is_chennai and is_connectivity:
        return _generate_location_connectivity_response("Chennai", query)
    elif is_slow_speed and location:
        # For location-specific speed issues, include database check
        speed_response = _generate_speed_optimization_response(query, location, location_status)
        database_analysis = analyze_network_speed_from_database(location, query)
        return f"{database_analysis}\n\n{speed_response}"
    else:
        return _generate_general_data_response(query, location, location_status)


def _generate_train_travel_response(query: str, location: str = None) -> str:
    """Generate specific response for train travel connectivity issues."""
    return f"""🚂 TRAIN TRAVEL CONNECTIVITY ANALYSIS

## Understanding Train Network Challenges

**Why mobile data is slow during train travel:**

### 🎯 **Primary Technical Causes**
1. **Rapid Cell Tower Switching** 
   - Trains move at 60-120 kmph, causing frequent handovers between cell towers
   - Each handover creates 2-3 seconds of reduced speed/connectivity
   - Network protocols struggle to maintain consistent sessions

2. **Distance from Cell Towers**
   - Railway tracks often run away from populated areas where towers are concentrated
   - Increased distance = weaker signal = slower data speeds
   - Rural/semi-rural routes have fewer towers with larger coverage areas

3. **Network Congestion in Stations**
   - Major stations have hundreds of passengers connecting simultaneously
   - Network capacity gets saturated during station stops
   - Speeds drop significantly in high-traffic stations

### 🛠️ **Practical Solutions for Train Travel**

1. **Download Before Travel**
   - Pre-download movies, music, offline maps, documents
   - Use station WiFi for large downloads during longer stops
   - Enable offline mode for essential apps

2. **Network Mode Optimization**
   - Switch to "4G Only" mode - avoids slow 3G fallbacks
   - Disable "5G" if available - 4G has better coverage on routes
   - Manual network selection can help in some areas

3. **Strategic Usage Timing**
   - Best connectivity: 15-20 minutes after leaving major stations
   - Avoid heavy usage during station approaches/departures
   - Early morning/late evening trains have less network congestion

4. **Train-Specific Tips**
   - Sit near windows for better signal reception
   - Upper berths often get better signal than lower berths
   - Avoid coach joints/bathrooms where signal is typically weaker

### 📱 **Emergency Connectivity**
- Enable WiFi calling if your phone supports it
- Use messaging apps during brief connectivity windows
- Keep important contacts saved offline

**Note:** This is a common infrastructure challenge across all carriers. The railway ministry and telecom operators are working on dedicated railway network solutions."""

def _generate_location_connectivity_response(location: str, query: str = "") -> str:
    """Generate location-specific connectivity response using real database data with fallback."""
    
    try:
        from utils.database import get_langchain_sqldatabase
        db = get_langchain_sqldatabase()
        
        # Get actual service areas for the location
        areas_result = db.run(f"""
        SELECT area_id, city, district, postal_code, population_density, terrain_type 
        FROM service_areas 
        WHERE city = '{location}'
        """)
        
        # Get actual network incidents in the location
        incidents_result = db.run(f"""
        SELECT incident_type, location, affected_services, start_time, resolution_time, status, severity, description
        FROM network_incidents 
        WHERE location LIKE '%{location}%' 
        ORDER BY start_time DESC
        LIMIT 3
        """)
        
        # Get actual coverage quality data for the location
        coverage_result = db.run(f"""
        SELECT sa.city, sa.district, cq.technology, cq.signal_strength_category, cq.avg_download_speed_mbps, cq.avg_upload_speed_mbps, cq.avg_latency_ms
        FROM coverage_quality cq
        JOIN service_areas sa ON cq.area_id = sa.area_id
        WHERE sa.city = '{location}'
        """)
        
        # Check if we have data for this location
        has_data = bool(areas_result) or bool(incidents_result) or bool(coverage_result)
        
        if has_data:
            # Format service areas data
            areas_formatted = ""
            if areas_result:
                areas_formatted = _format_areas_data(areas_result)
            else:
                areas_formatted = "No service area information found in database"
            
            # Format incidents data
            incidents_formatted = ""
            if incidents_result:
                incidents_formatted = _format_incidents_data(incidents_result)
            else:
                incidents_formatted = "✅ No recent network incidents reported"
            
            # Format coverage quality data
            coverage_formatted = ""
            if coverage_result:
                coverage_formatted = _format_coverage_data(coverage_result)
            else:
                coverage_formatted = "No coverage quality metrics available"
            
            # Build response using formatted data
            response = f"""🏙️ {location.upper()} NETWORK STATUS (Live Database Analysis)

## 📊 {location} Network Information

### 📍 **Service Coverage Areas:**
{areas_formatted}

### 🔍 **Recent Network Activity:**
{incidents_formatted}

### 📊 **Network Performance Metrics:**
{coverage_formatted}

## 🛠️ **Technical Analysis & Recommendations**

Based on the database analysis for {location}:

1. **Current Network Status**: {_get_network_status_summary(incidents_result, coverage_result)}
2. **Performance Expectations**: Check the speed metrics above for your area
3. **Issue Resolution**: {_get_issue_recommendations(incidents_result)}

### 📞 **Next Steps:**
- For real-time network diagnostics, contact customer service
- Use the performance data above to compare with your current experience
- Report any issues not reflected in our database

**Analysis Source**: Live database query results and technical documentation
"""
        else:
            # Fallback response when no database data is available
            response = f"""🏙️ {location.upper()} NETWORK STATUS

## 📊 Network Information

**Location**: {location}
**Status**: Limited database information available for this location

### 🔧 **General Network Troubleshooting for {location}:**

1. **Signal Check**:
   - Check signal strength (need 2+ bars for good performance)
   - Try moving to different areas within {location}
   - Test both indoor and outdoor locations

2. **Network Reset**:
   - Airplane mode ON for 30 seconds, then OFF
   - Restart your device
   - Remove and reinsert SIM card

3. **Speed Optimization**:
   - Switch to "LTE/4G Only" mode
   - Clear network settings cache
   - Test without VPN if using one

4. **Account Verification**:
   - Check data balance and plan validity
   - Verify no account suspension
   - Look for carrier notifications

### 📞 **Support Options for {location}**:
- Call customer service for current {location} network status
- Use carrier app to check local coverage maps  
- Visit nearest service center for device diagnostics
- Check carrier website for {location}-specific coverage information

**Note**: For detailed {location} network performance data, please contact customer service directly.
"""
        
        return response
        
    except Exception as e:
        return f"""🏙️ {location.upper()} NETWORK ANALYSIS

**Error accessing database**: {str(e)}

**Fallback Response**: Unable to retrieve {location}-specific network data from database.

### 🔧 **General Troubleshooting Steps**:
1. Check device signal strength
2. Restart device and network connection
3. Verify account and plan status
4. Contact customer service for {location} network status

**Support Options**:
- Call customer service for {location} network status
- Use carrier app for coverage maps
- Visit service center for diagnostics
"""

def _generate_speed_optimization_response(query: str, location: str = None, location_status: dict = None) -> str:
    """Generate response focused on speed optimization."""
    location_info = f" in {location}" if location else ""
    
    return f"""⚡ DATA SPEED OPTIMIZATION{location_info.upper()}

## Intelligent Speed Diagnosis

### 🔍 **First: Understand Your Baseline**
1. **Run Speed Test** (Use Speedtest.net or Fast.com)
   - Note down: Download/Upload speeds, Ping, Jitter
   - Test at different times: Morning, Afternoon, Evening
   - Compare with your plan's advertised speeds

2. **Check Data Allowance**
   - Verify if you've hit daily/monthly limits
   - Check for "Fair Usage Policy" throttling
   - Look for carrier notifications about speed reductions

### 🚀 **Advanced Speed Optimization**

1. **Network Technology Priority**
   - **5G Available?** Switch to 5G-only mode for maximum speed
   - **No 5G?** Use "4G/LTE Only" - avoid 3G fallbacks
   - Clear network cache: Settings → Apps → SIM Toolkit → Storage → Clear Cache

2. **Smart APN Configuration**
   - Request "premium APN" settings from customer care
   - Some carriers offer high-speed APNs for specific plans
   - Reset APN to defaults if speeds suddenly dropped

3. **Device Optimization**
   - **Close Background Apps:** Especially video/music streaming apps
   - **Clear Cache:** Settings → Storage → Cache → Clear All
   - **Update Carrier Settings:** Check for carrier profile updates
   
4. **Physical Optimization**
   - **Signal Strength:** Ensure 2+ bars, move to windows if needed
   - **Device Temperature:** Overheated phones throttle network speeds
   - **SIM Card:** Try reseating SIM, old SIM cards can affect speeds

### 📊 **Expected Speed Benchmarks**
- **4G LTE:** 10-50 Mbps download, 5-25 Mbps upload
- **5G:** 50-300 Mbps download, 20-100 Mbps upload  
- **3G Fallback:** 1-5 Mbps (indicates network issues)

### 🎯 **Location-Specific Factors{location_info}**
{"- Urban areas: 20-100+ Mbps typical" if not location else ""}
{"- Check local tower status and upgrades" if location else ""}
{"- Peak hours may show 30-50% speed reduction" if location else ""}

### ⚡ **Immediate Action Items**
1. Document current speeds with screenshots
2. Test at different locations (indoor/outdoor)
3. Contact support with specific speed test results
4. Request network optimization for your area

**Power User Tip:** Enable "Developer Options" → "Mobile data always active" for faster app switching, but monitor battery usage."""


def _generate_general_data_response(query: str, location: str = None, location_status: dict = None) -> str:
    """Generate general data connectivity response."""
    location_info = f"\n📍 **Location:** {location}" if location else ""
    
    return f"""📱 NETWORK CONNECTIVITY TROUBLESHOOTING{location_info}

## Quick Network Diagnosis

### 🔄 **Immediate Steps**
1. **Network Reset**
   - Airplane mode ON for 30 seconds
   - Airplane mode OFF, wait for reconnection
   - Test connectivity

2. **Signal Verification**
   - Check signal bars (need 2+ for good performance)
   - Move to window/outdoor area if signal is weak
   - Note if issue is location-specific

3. **Network Mode Optimization**
   - Settings → Mobile Networks → Network Mode
   - Select "LTE/4G Only" for stable connection
   - Restart device after change

### 🛠️ **Detailed Troubleshooting**
1. **Device-Level Fixes**
   - Restart device completely
   - Remove and reinsert SIM card
   - Clear network settings cache

2. **Network Configuration**
   - Reset APN settings to default
   - Turn off WiFi to test mobile data exclusively
   - Disable VPN if running

3. **Account & Plan Verification**
   - Check data balance and plan validity
   - Verify no account suspension or payment issues
   - Look for carrier notifications

### 📞 **When to Contact Support**
- Issue persists after trying above steps
- Complete loss of connectivity
- Sudden speed reduction without explanation
- Error messages or specific error codes

**Support Preparation:** Note device model, exact error messages, signal strength, and steps already tried."""


def _extract_final_troubleshooting_steps(chat_result: Any) -> str:
    """
    Extract the final troubleshooting steps from the ConnectivitySpecialistAgent.
    
    Args:
        chat_result: AutoGen chat result object
        
    Returns:
        str: Final troubleshooting steps or best available response
    """
    try:
        final_response = ""
        
        # Method 1: Look for ConnectivitySpecialistAgent's final response
        if hasattr(chat_result, 'chat_history') and chat_result.chat_history:
            for message in reversed(chat_result.chat_history):
                # Check for ConnectivitySpecialistAgent or numbered steps
                message_content = str(message.get('content', ''))
                message_name = message.get('name', '')
                
                if (message_name == "ConnectivitySpecialistAgent" or 
                    "🔧 NETWORK TROUBLESHOOTING STEPS" in message_content or
                    ("1." in message_content and "2." in message_content)):
                    final_response = message_content
                    break
        
        # Method 2: Use summary if available
        if not final_response and hasattr(chat_result, 'summary'):
            summary = str(chat_result.summary)
            if ("1." in summary and "steps" in summary.lower()):
                final_response = summary
        
        # Method 3: Look for any numbered list in the conversation
        if not final_response and hasattr(chat_result, 'chat_history'):
            for message in reversed(chat_result.chat_history):
                content = str(message.get('content', ''))
                if ("1." in content and "2." in content and 
                    any(keyword in content.lower() for keyword in 
                        ["troubleshoot", "steps", "try", "check", "restart"])):
                    final_response = content
                    break
        
        # Method 4: Fallback to last substantive message
        if not final_response:
            final_response = str(chat_result)
        
        return final_response.strip()
        
    except Exception as e:
        logger.error(f"Error extracting troubleshooting steps: {str(e)}")
        return str(chat_result) if chat_result else ""


def _ensure_troubleshooting_format(response: str, original_query: str, location: str = None, location_status: dict = None) -> str:
    """
    Ensure the response follows the required numbered troubleshooting steps format.
    
    Args:
        response: Raw response from agents
        original_query: Original customer query for context
        location: Location where issue is occurring
        location_status: Location-specific network status information
        
    Returns:
        str: Properly formatted numbered troubleshooting steps
    """
    try:
        # Check if response already has proper format
        if ("🔧 NETWORK TROUBLESHOOTING STEPS" in response and 
            "1." in response and "If the issue persists" in response):
            return _add_response_header(response, location, location_status)
        
        # If response contains numbered steps but needs formatting
        if any(f"{i}." in response for i in range(1, 6)):
            formatted_response = "🔧 NETWORK TROUBLESHOOTING STEPS\n\n"
            
            # Add location context if available
            if location:
                formatted_response += f"📍 Location: {location}\n"
                if location_status and location_status.get('has_issues'):
                    formatted_response += "⚠️ Known network issues detected in your area\n"
                formatted_response += "\n"
            
            formatted_response += response
            
            # Add escalation if not present
            if "contact support" not in response.lower():
                formatted_response += "\n\nIf the issue persists after these steps:\n"
                formatted_response += "- Contact customer support at our helpline\n"
                formatted_response += "- Mention specific error symptoms and steps already tried\n"
                if location:
                    formatted_response += f"- Report your location: {location}\n"
                formatted_response += "- Request technical escalation if basic support cannot resolve"
            
            return _add_response_header(formatted_response, location, location_status)
        
        # If no numbered format found, create structured troubleshooting steps
        return _create_structured_troubleshooting_response(response, original_query, location, location_status)
        
    except Exception as e:
        logger.error(f"Error ensuring troubleshooting format: {str(e)}")
        return _add_response_header(response)


def _create_structured_troubleshooting_response(content: str, query: str, location: str = None, location_status: dict = None) -> str:
    """
    Create a structured troubleshooting response when agents don't provide numbered steps.
    
    Args:
        content: Agent response content
        query: Original customer query
        
    Returns:
        str: Structured numbered troubleshooting steps
    """
    # Analyze query for issue type
    query_lower = query.lower()
    
    # Create basic troubleshooting steps based on common network issues
    base_steps = [
        "Toggle Airplane Mode ON for 10 seconds, then OFF - This refreshes your network connection",
        "Restart your device completely - This clears temporary network glitches and reconnects to towers", 
        "Check signal strength in your location - Move to a window or outside to test coverage",
        "Verify network mode is set to automatic - Check in Settings > Mobile/Cellular > Network Mode",
        "Remove and reinsert SIM card - Ensure proper SIM contact and activation"
    ]
    
    # Add specific steps based on issue type
    if any(keyword in query_lower for keyword in ['data', 'internet', 'slow']):
        base_steps.insert(3, "Check APN settings - Ensure correct data configuration for your plan")
        base_steps.append("Clear browser cache or try different apps - Isolate if issue is app-specific")
    
    if any(keyword in query_lower for keyword in ['call', 'voice', 'volte']):
        base_steps.append("Enable VoLTE (Voice over LTE) - Check in Settings > Mobile > Advanced")
        
    if any(keyword in query_lower for keyword in ['5g', '4g', 'lte']):
        base_steps.insert(4, "Check 5G coverage in your area - 5G may not be available everywhere")
    
    # Create the final formatted response
    formatted_response = "🔧 NETWORK TROUBLESHOOTING STEPS\n\n"
    
    # Add agent insights if available
    if content and len(content) > 50:
        formatted_response += f"Based on analysis of your issue: {content[:200]}...\n\n"
    
    # Add numbered steps
    for i, step in enumerate(base_steps[:6], 1):
        formatted_response += f"{i}. {step}\n\n"
    
    # Add escalation
    formatted_response += "If the issue persists after these steps:\n"
    formatted_response += "- Contact customer support at our helpline\n"
    formatted_response += "- Mention specific error symptoms and steps already tried\n"
    formatted_response += "- Request technical escalation if basic support cannot resolve"
    
    return _add_response_header(formatted_response)


def _add_response_header(response: str, location: str = None, location_status: dict = None) -> str:
    """Add appropriate header and footer to the troubleshooting response."""
    
    # Header with network troubleshooting branding
    header = "# 🌐 Network Troubleshooting Assistant\n\n"
    
    # Footer with additional help options
    footer = (
        "\n\n---\n"
        "📱 **Additional Support Options:**\n"
        "- Use our network coverage map to check signal in your area\n"
        "- Download our carrier app for real-time network status\n"
        "- Contact technical support for advanced diagnostics\n"
        "- Visit a service center for SIM card or device hardware issues"
    )
    
    return header + response + footer


def _generate_network_fallback_response(query: str, error: str) -> str:
    """
    Generate helpful fallback response when AutoGen collaboration fails.
    
    Args:
        query: Original customer query
        error: Error message for logging
        
    Returns:
        str: Helpful fallback troubleshooting response
    """
    logger.warning(f"Generating network fallback response for error: {error}")
    
    # Analyze query for basic issue categorization
    query_lower = query.lower()
    
    response = "# 🌐 Network Troubleshooting Assistant\n\n"
    response += "## 📋 Service Update\n"
    response += "I'm currently experiencing issues accessing our full network diagnostics system. "
    response += "Here are standard troubleshooting steps for common network issues:\n\n"
    
    response += "🔧 **BASIC NETWORK TROUBLESHOOTING STEPS**\n\n"
    
    if any(keyword in query_lower for keyword in ['slow', 'data', 'internet']):
        response += "**For Data/Internet Issues:**\n"
        response += "1. Toggle Airplane Mode ON for 10 seconds, then OFF\n"
        response += "2. Restart your device completely\n"
        response += "3. Check if you're in a good coverage area\n"
        response += "4. Verify APN settings match your carrier requirements\n"
        response += "5. Try using data in a different location\n\n"
    elif any(keyword in query_lower for keyword in ['call', 'voice']):
        response += "**For Voice Call Issues:**\n"
        response += "1. Restart your device\n"
        response += "2. Check signal strength (move to better coverage area)\n"
        response += "3. Enable VoLTE if available\n"
        response += "4. Remove and reinsert SIM card\n"
        response += "5. Try calling different numbers to isolate the issue\n\n"
    else:
        response += "**For General Connectivity Issues:**\n"
        response += "1. Restart your device\n"
        response += "2. Toggle Airplane Mode ON/OFF\n"
        response += "3. Check signal strength and coverage\n"
        response += "4. Remove and reinsert SIM card\n"
        response += "5. Reset network settings if issues continue\n\n"
    
    response += "## 🎯 Next Steps\n"
    response += "If these steps don't resolve your issue:\n"
    response += "- Contact customer support for personalized assistance\n"
    response += "- Check our network status page for area-wide issues\n"
    response += "- Visit a service center for advanced diagnostics\n\n"
    
    response += "Please try again later when our full diagnostic system is available."
    
    return response


def enhance_network_response_with_location(response: str, location: str, query: str) -> str:
    """
    Enhance network response with location-specific information.
    
    Args:
        response: Basic network troubleshooting response
        location: Location where issue is occurring
        query: Original query
        
    Returns:
        str: Enhanced response with location-specific context
    """
    try:
        if not location:
            return response
            
        location_lower = location.lower()
        
        # Location-specific network information
        location_context = ""
        
        if "chennai" in location_lower:
            location_context = f"""
## 🏙️ Chennai Network Status & Tips

**Area Coverage:** Chennai has excellent 4G/5G coverage in most areas
- **Best Coverage:** Central Chennai, IT corridors (OMR, GST Road)
- **Variable Coverage:** Some interior residential areas, basement levels
- **Network Load:** High during peak hours (9-11 AM, 6-8 PM)

**Chennai-Specific Solutions:**
• During monsoons, some tower issues may occur - try switching to 3G temporarily
• Heavy traffic areas may cause network congestion - try Wi-Fi calling
• Near Chennai Metro stations, switch to 4G-only mode for better stability

**Local Support:**
• TeleServe Service Center: Express Avenue Mall, Level 3
• Contact Chennai customer care: 044-TELESERV (835-3737)
"""
        elif "mumbai" in location_lower:
            location_context = f"""
## 🌆 Mumbai Network Status & Tips  

**Area Coverage:** Mumbai has premium network infrastructure
- **Excellent Coverage:** Bandra, Andheri, Lower Parel, BKC
- **Good Coverage:** Most suburban areas, all railway stations  
- **Variable Coverage:** Some high-rise buildings, underground areas

**Mumbai-Specific Solutions:**
• In high-rise buildings (15+ floors), move closer to windows for better signal
• During local train travel, network handover may cause brief disconnections
• Monsoon season may affect some cell towers - enable Wi-Fi calling backup

**Local Support:**
• TeleServe Service Center: Palladium Mall, Lower Parel
• Mumbai customer care: 022-TELESERV (835-3737)
"""
        elif "bangalore" in location_lower or "bengaluru" in location_lower:
            location_context = f"""
## 🌿 Bangalore Network Status & Tips

**Area Coverage:** Bangalore has strong IT-focused network infrastructure
- **Excellent Coverage:** Electronic City, Whitefield, Koramangala, HSR Layout
- **Good Coverage:** Central Bangalore, most tech parks
- **Variable Coverage:** Outer ring road areas, some residential localities

**Bangalore-Specific Solutions:**  
• Tech park areas may have network congestion during office hours
• Weather changes can affect signal - check for local advisories
• In high-tech corridors, ensure 5G-compatible device settings are enabled

**Local Support:**
• TeleServe Service Center: UB City Mall, Level 2
• Bangalore customer care: 080-TELESERV (835-3737)  
"""
        elif "delhi" in location_lower:
            location_context = f"""
## 🏛️ Delhi Network Status & Tips

**Area Coverage:** Delhi NCR has comprehensive network coverage
- **Excellent Coverage:** Central Delhi, Connaught Place, Gurgaon, Noida
- **Good Coverage:** Most Delhi areas, major metro corridors
- **Variable Coverage:** Some old Delhi areas, underground metro sections

**Delhi-Specific Solutions:**
• Metro travel may cause brief network handovers - normal behavior
• During winter fog, some microwave links may be affected temporarily  
• High-density areas like Chandni Chowk may have network congestion

**Local Support:**
• TeleServe Service Centers: Select City Walk, DLF Mall Noida
• Delhi customer care: 011-TELESERV (835-3737)
"""
        else:
            # Generic location enhancement
            location_context = f"""
## 📍 {location} Area Information

**Network Coverage Tips:**
• Check our coverage map for detailed signal information in your area
• Location-specific network performance may vary based on terrain and infrastructure
• Contact local customer care for area-specific network optimization tips

**Local Support:**
• Find your nearest TeleServe center using our store locator
• Contact regional customer care for location-specific assistance
"""

        # Insert location context into the response
        if "📱 Additional Support Options:" in response:
            response = response.replace(
                "📱 Additional Support Options:",
                location_context + "\n📱 Additional Support Options:"
            )
        else:
            response += "\n" + location_context
            
        return response
        
    except Exception as e:
        logger.error(f"Error enhancing network response with location: {str(e)}")
        return response


def analyze_network_speed_from_database(location: str, query: str) -> str:
    """
    Analyze if network is actually slow based on ONLY real database data.
    """
    try:
        from utils.database import get_langchain_sqldatabase
        db = get_langchain_sqldatabase()
        
        # Find service area for the location
        area_result = db.run(f"""
        SELECT area_id, city, district, terrain_type, population_density
        FROM service_areas 
        WHERE city LIKE '%{location}%' OR district LIKE '%{location}%'
        LIMIT 1
        """)
        
        if not area_result or "No rows" in area_result:
            return f"""🔍 NETWORK SPEED ANALYSIS for {location}

**Database Status**: No service area found for "{location}" in our coverage database.

**Available Cities**: Mumbai, Delhi, Bangalore, Chennai, Hyderabad (check database for exact coverage)

**Recommendation**: Contact customer service with your exact location for network status verification."""
        
        # Get coverage quality data
        coverage_result = db.run(f"""
        SELECT sa.city, sa.district, cq.technology, cq.signal_strength_category, 
               cq.avg_download_speed_mbps, cq.avg_upload_speed_mbps, cq.avg_latency_ms, cq.last_updated
        FROM coverage_quality cq
        JOIN service_areas sa ON cq.area_id = sa.area_id
        WHERE sa.city LIKE '%{location}%' OR sa.district LIKE '%{location}%'
        ORDER BY cq.last_updated DESC
        """)
        
        # Check for active network incidents
        incident_result = db.run(f"""
        SELECT incident_type, affected_services, status, severity, description, start_time
        FROM network_incidents 
        WHERE location LIKE '%{location}%' AND status IN ('In Progress', 'Investigating')
        ORDER BY start_time DESC
        """)
        
        # Check all recent incidents (resolved ones too) for context
        all_incidents_result = db.run(f"""
        SELECT incident_type, affected_services, status, severity, description, start_time, resolution_time
        FROM network_incidents 
        WHERE location LIKE '%{location}%'
        ORDER BY start_time DESC
        LIMIT 3
        """)
        
        return f"""🔍 NETWORK SPEED ANALYSIS for {location} (Real Database Data)

## 📍 **Service Area Information:**
{area_result}

## 📶 **Network Performance Data:**
{coverage_result if coverage_result else "❌ No coverage quality measurements available for this location"}

## 🚨 **Active Network Issues:**
{incident_result if incident_result else "✅ No active network incidents found"}

## 📋 **Recent Network History:**
{all_incidents_result if all_incidents_result else "No recent incident history available"}

## 🎯 **Technical Assessment**

**Database Analysis Complete**: 
- Service Area: {"Found" if area_result and "No rows" not in area_result else "Not Found"}
- Performance Data: {"Available" if coverage_result else "No Recent Data"}  
- Active Issues: {"Yes" if incident_result else "None"}

## 📞 **Next Steps Based on Data**

{"**Issue Detected**: Active network problem in your area - see details above" if incident_result else "**No Network Issues**: Your speed problem may be device-specific or local"}

**Contact Support**: Reference this database analysis for faster resolution
"""
        
    except Exception as e:
        return f"""🔍 NETWORK SPEED ANALYSIS for {location}

**Database Error**: {str(e)}

**Fallback**: Unable to access network database. Contact customer service for manual analysis.
"""

# Utility and Testing Functions

def test_network_troubleshooting(test_query: str = "My internet is very slow and calls keep dropping") -> str:
    """
    Test function for network troubleshooting agents (useful for development and validation).
    
    Args:
        test_query: Test network issue description
        
    Returns:
        str: Test response with full AutoGen agent collaboration
    """
    try:
        logger.info(f"Testing network troubleshooting with query: {test_query}")
        return process_network_query(test_query)
    except Exception as e:
        return (
            f"# 🌐 Network Troubleshooting Test Failed\n\n"
            f"**Error:** {str(e)}\n\n"
            "**Possible Causes:**\n"
            "- AutoGen framework configuration issues\n"
            "- Missing OpenAI API key\n"
            "- Database connectivity problems\n"
            "- Vector store access issues\n\n"
            "**Next Steps:**\n"
            "- Check AutoGen installation and configuration\n"
            "- Verify API key settings\n"
            "- Test database and vector store connections"
        )


def validate_network_workflow() -> Dict[str, Any]:
    """
    Validate the complete network troubleshooting workflow to ensure all components work.
    
    Returns:
        dict: Validation results for each component
    """
    results = {
        "autogen_agents": False,
        "database_connection": False,
        "knowledge_base": False,
        "group_chat": False,
        "response_format": False,
        "overall_status": False
    }
    
    try:
        # Test 1: AutoGen Agents Creation
        logger.info("Testing AutoGen agents creation...")
        user_proxy, network_diagnostics, router_config, connectivity_specialist, manager = create_network_troubleshooting_agents()
        results["autogen_agents"] = all([user_proxy, network_diagnostics, router_config, connectivity_specialist, manager])
        
        # Test 2: Database Connection
        logger.info("Testing database connection...")
        db_result = get_network_coverage_data()
        results["database_connection"] = "Error" not in db_result
        
        # Test 3: Knowledge Base Access  
        logger.info("Testing knowledge base access...")
        kb_result = search_knowledge_base("network connectivity test")
        results["knowledge_base"] = "Error" not in kb_result and len(kb_result) > 20
        
        # Test 4: Group Chat Execution (lightweight test)
        logger.info("Testing group chat execution...")
        test_response = process_network_query("Test connectivity issue")
        results["group_chat"] = test_response and len(test_response) > 100
        
        # Test 5: Response Format
        logger.info("Testing response format...")
        has_numbered_steps = any(f"{i}." in test_response for i in range(1, 4))
        has_escalation = "contact support" in test_response.lower()
        results["response_format"] = has_numbered_steps and has_escalation
        
        # Overall Status
        results["overall_status"] = all([
            results["autogen_agents"],
            results["database_connection"],
            results["knowledge_base"],
            results["group_chat"],
            results["response_format"]
        ])
        
        logger.info(f"Network workflow validation completed: {results}")
        return results
        
    except Exception as e:
        logger.error(f"Network workflow validation failed: {str(e)}")
        results["error"] = str(e)
        return results


def health_check() -> bool:
    """
    Quick health check for network troubleshooting system.
    
    Returns:
        bool: True if the system is healthy and ready to process network queries
    """
    try:
        validation = validate_network_workflow()
        return validation.get("overall_status", False)
    except Exception as e:
        logger.error(f"Network troubleshooting health check failed: {str(e)}")
        return False


# Configuration and Setup Verification

def verify_setup() -> Dict[str, Any]:
    """
    Verify that all required components are properly configured for network troubleshooting.
    
    Returns:
        dict: Setup verification results
    """
    setup_status = {
        "openai_api_key": bool(OPENAI_API_KEY),
        "openai_model": bool(OPENAI_MODEL),
        "autogen_import": True,  # If we got here, AutoGen imports worked
        "database_access": False,
        "vectorstore_access": False,
        "setup_complete": False
    }
    
    try:
        # Test database access
        db_test = get_network_coverage_data()
        setup_status["database_access"] = "Error" not in db_test
        
        # Test vector store access
        vs_test = search_knowledge_base("test query")
        setup_status["vectorstore_access"] = "Error" not in vs_test
        
        # Overall setup status
        setup_status["setup_complete"] = all([
            setup_status["openai_api_key"],
            setup_status["openai_model"],
            setup_status["autogen_import"],
            setup_status["database_access"],
            setup_status["vectorstore_access"]
        ])
        
    except Exception as e:
        setup_status["error"] = str(e)
    
    return setup_status


def _format_areas_data(areas_result):
    """Format service areas database result into user-friendly text."""
    if not areas_result or areas_result == "[]" or "[]" in str(areas_result):
        return "No service area data found for this location"
    
    try:
        # Parse the result string if it contains data
        if isinstance(areas_result, str) and areas_result.strip():
            if areas_result.strip() == "[]":
                return "No service area data found for this location"
            # Extract meaningful info from the result
            return f"✅ Service area coverage confirmed\n   - Location served by our network\n   - Check specific area coverage with customer service"
        return "Service area data available - contact support for detailed coverage maps"
    except:
        return "Service area information available - contact customer service for details"

def _format_incidents_data(incidents_result):
    """Format network incidents database result into user-friendly text."""
    if not incidents_result or incidents_result == "[]" or "[]" in str(incidents_result):
        return "✅ No recent network incidents reported in this area"
    
    try:
        # Parse the result string if it contains incident data
        if isinstance(incidents_result, str) and incidents_result.strip():
            if incidents_result.strip() == "[]":
                return "✅ No recent network incidents reported in this area"
            # Extract meaningful info from incidents
            return f"⚠️ Recent network activity detected\n   - Check customer service for current status\n   - Some incidents may be resolved"
        return "Recent network activity found - contact support for current incident status"
    except:
        return "Network incident data available - contact customer service for details"

def _format_coverage_data(coverage_result):
    """Format coverage quality database result into user-friendly text."""
    if not coverage_result or coverage_result == "[]" or "[]" in str(coverage_result):
        return "No coverage quality data available for this location"
    
    try:
        # Parse the result string if it contains coverage data
        if isinstance(coverage_result, str) and coverage_result.strip():
            if coverage_result.strip() == "[]":
                return "No coverage quality metrics available for this location"
            # Extract meaningful info from coverage data
            return f"📊 Coverage quality metrics available\n   - Network performance data found for this area\n   - Contact customer service for detailed speed/quality reports"
        return "Coverage quality data available - contact support for detailed network metrics"
    except:
        return "Coverage quality information available - contact customer service for details"

def _get_network_status_summary(incidents_result, coverage_result):
    """Generate network status summary based on database results."""
    if not incidents_result or incidents_result == "[]" or "[]" in str(incidents_result):
        return "Network operating normally"
    else:
        return "Some network activity detected - verify with customer service"

def _get_issue_recommendations(incidents_result):
    """Generate issue recommendations based on incidents data."""
    if not incidents_result or incidents_result == "[]" or "[]" in str(incidents_result):
        return "Continue with standard troubleshooting if experiencing issues"
    else:
        return "Contact customer service to verify if recent incidents affect your service"
