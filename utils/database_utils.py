"""
Database utility functions for the Streamlit UI.
Handles fetching real customer data from the SQLite database.
"""

import sqlite3
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from config.config import DB_PATH

logger = logging.getLogger(__name__)


def get_customer_by_email(email: str) -> Optional[Dict]:
    """
    Get customer information by email address.
    
    Args:
        email: Customer email address
        
    Returns:
        Dict with customer information or None if not found
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # First, try to find customer by exact email match
        cursor.execute("""
            SELECT customer_id, name, email, phone_number, address, 
                   service_plan_id, account_status, registration_date, last_billing_date
            FROM customers 
            WHERE email = ?
        """, (email,))
        
        result = cursor.fetchone()
        
        if result:
            return {
                "customer_id": result[0],
                "name": result[1],
                "email": result[2],
                "phone_number": result[3],
                "address": result[4],
                "service_plan_id": result[5],
                "account_status": result[6],
                "registration_date": result[7],
                "last_billing_date": result[8]
            }
        
        # If no exact match, try to map demo emails to existing customers
        email_mappings = {
            "demo@customer.com": "CUST001",
            "john@email.com": "CUST001",
            "sarah@email.com": "CUST002",
            "mike@email.com": "CUST003",
            "anna@email.com": "CUST004",
            "david@email.com": "CUST005"
        }
        
        customer_id = email_mappings.get(email)
        if customer_id:
            cursor.execute("""
                SELECT customer_id, name, email, phone_number, address, 
                       service_plan_id, account_status, registration_date, last_billing_date
                FROM customers 
                WHERE customer_id = ?
            """, (customer_id,))
            
            result = cursor.fetchone()
            if result:
                return {
                    "customer_id": result[0],
                    "name": result[1],
                    "email": email,  # Use the login email instead of stored email
                    "phone_number": result[3],
                    "address": result[4],
                    "service_plan_id": result[5],
                    "account_status": result[6],
                    "registration_date": result[7],
                    "last_billing_date": result[8]
                }
        
        conn.close()
        return None
        
    except Exception as e:
        logger.error(f"Error fetching customer by email: {e}")
        return None


def get_service_plan_by_id(plan_id: str) -> Optional[Dict]:
    """
    Get service plan information by plan ID.
    
    Args:
        plan_id: Service plan ID
        
    Returns:
        Dict with service plan information or None if not found
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT plan_id, name, monthly_cost, data_limit_gb, unlimited_data,
                   voice_minutes, unlimited_voice, sms_count, unlimited_sms,
                   contract_duration_months, early_termination_fee, 
                   international_roaming, description
            FROM service_plans 
            WHERE plan_id = ?
        """, (plan_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                "plan_id": result[0],
                "name": result[1],
                "monthly_cost": result[2],
                "data_limit_gb": result[3],
                "unlimited_data": bool(result[4]),
                "voice_minutes": result[5],
                "unlimited_voice": bool(result[6]),
                "sms_count": result[7],
                "unlimited_sms": bool(result[8]),
                "contract_duration_months": result[9],
                "early_termination_fee": result[10],
                "international_roaming": bool(result[11]),
                "description": result[12]
            }
        
        return None
        
    except Exception as e:
        logger.error(f"Error fetching service plan: {e}")
        return None


def get_customer_usage(customer_id: str) -> Optional[Dict]:
    """
    Get customer usage information for the latest billing period.
    
    Args:
        customer_id: Customer ID
        
    Returns:
        Dict with usage information or None if not found
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT usage_id, customer_id, billing_period_start, billing_period_end,
                   data_used_gb, voice_minutes_used, sms_count_used, 
                   additional_charges, total_bill_amount
            FROM customer_usage 
            WHERE customer_id = ?
            ORDER BY billing_period_end DESC
            LIMIT 1
        """, (customer_id,))
        
        result = cursor.fetchone()
        conn.close()
        
        if result:
            return {
                "usage_id": result[0],
                "customer_id": result[1],
                "billing_period_start": result[2],
                "billing_period_end": result[3],
                "data_used_gb": float(result[4]) if result[4] else 0.0,
                "voice_minutes_used": result[5] if result[5] else 0,
                "sms_count_used": result[6] if result[6] else 0,
                "additional_charges": float(result[7]) if result[7] else 0.0,
                "total_bill_amount": float(result[8]) if result[8] else 0.0
            }
        
        return None
        
    except Exception as e:
        logger.error(f"Error fetching customer usage: {e}")
        return None


def get_recent_billing_history(customer_id: str, limit: int = 3) -> List[Dict]:
    """
    Get recent billing history for a customer.
    
    Args:
        customer_id: Customer ID
        limit: Number of recent bills to fetch
        
    Returns:
        List of billing records
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT billing_period_start, billing_period_end, total_bill_amount, additional_charges
            FROM customer_usage 
            WHERE customer_id = ?
            ORDER BY billing_period_end DESC
            LIMIT ?
        """, (customer_id, limit))
        
        results = cursor.fetchall()
        conn.close()
        
        billing_history = []
        for result in results:
            billing_history.append({
                "period_start": result[0],
                "period_end": result[1],
                "amount": float(result[2]) if result[2] else 0.0,
                "additional_charges": float(result[3]) if result[3] else 0.0,
                "status": "Paid"  # Assuming all historical records are paid
            })
        
        return billing_history
        
    except Exception as e:
        logger.error(f"Error fetching billing history: {e}")
        return []


def get_network_status_by_area(customer_location: str) -> Dict:
    """
    Get network status information based on customer location.
    
    Args:
        customer_location: Customer address/location
        
    Returns:
        Dict with network status information
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Extract city from customer location
        city = None
        if customer_location:
            # Try to extract city from address
            location_parts = customer_location.split(',')
            for part in location_parts:
                part = part.strip()
                if any(city_name in part for city_name in ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad']):
                    city = next(city_name for city_name in ['Mumbai', 'Delhi', 'Bangalore', 'Chennai', 'Hyderabad'] if city_name in part)
                    break
        
        # Default to Mumbai if no city found
        if not city:
            city = 'Mumbai'
        
        # Get coverage quality for the city
        cursor.execute("""
            SELECT cq.technology, cq.signal_strength_category, 
                   cq.avg_download_speed_mbps, cq.avg_upload_speed_mbps, cq.avg_latency_ms
            FROM coverage_quality cq
            JOIN service_areas sa ON cq.area_id = sa.area_id
            WHERE sa.city = ?
        """, (city,))
        
        results = cursor.fetchall()
        
        # Get network incidents for the city
        cursor.execute("""
            SELECT incident_type, status, severity, description
            FROM network_incidents
            WHERE location LIKE ? AND status != 'Resolved'
            ORDER BY start_time DESC
            LIMIT 3
        """, (f'%{city}%',))
        
        incidents = cursor.fetchall()
        
        conn.close()
        
        # Format network status
        network_status = {
            "4G_status": "Good",
            "5G_status": "Available",
            "download_speed": 45.2,
            "upload_speed": 12.8,
            "ping": 28,
            "incidents": []
        }
        
        # Update with real data if available
        for result in results:
            tech, strength, down_speed, up_speed, latency = result
            if tech == '4G':
                network_status["4G_status"] = strength if strength else "Good"
                if down_speed:
                    network_status["download_speed"] = float(down_speed)
                if up_speed:
                    network_status["upload_speed"] = float(up_speed)
                if latency:
                    network_status["ping"] = int(latency)
            elif tech == '5G':
                network_status["5G_status"] = strength if strength else "Available"
        
        # Add incidents
        for incident in incidents:
            network_status["incidents"].append({
                "type": incident[0],
                "status": incident[1],
                "severity": incident[2],
                "description": incident[3]
            })
        
        return network_status
        
    except Exception as e:
        logger.error(f"Error fetching network status: {e}")
        return {
            "4G_status": "Good",
            "5G_status": "Available", 
            "download_speed": 45.2,
            "upload_speed": 12.8,
            "ping": 28,
            "incidents": []
        }


def get_all_service_plans() -> List[Dict]:
    """
    Get all available service plans.
    
    Returns:
        List of all service plans
    """
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT plan_id, name, monthly_cost, data_limit_gb, unlimited_data,
                   voice_minutes, unlimited_voice, sms_count, unlimited_sms,
                   description
            FROM service_plans
            ORDER BY monthly_cost
        """)
        
        results = cursor.fetchall()
        conn.close()
        
        plans = []
        for result in results:
            plans.append({
                "plan_id": result[0],
                "name": result[1],
                "monthly_cost": float(result[2]),
                "data_limit_gb": result[3],
                "unlimited_data": bool(result[4]),
                "voice_minutes": result[5],
                "unlimited_voice": bool(result[6]),
                "sms_count": result[7], 
                "unlimited_sms": bool(result[8]),
                "description": result[9]
            })
        
        return plans
        
    except Exception as e:
        logger.error(f"Error fetching service plans: {e}")
        return []
