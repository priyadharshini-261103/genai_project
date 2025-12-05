"""
Location utilities for the Telecom Service Assistant.

This module provides location extraction, validation, and database lookup 
functionality to enable location-aware responses for network and billing queries.
"""

import re
import logging
from typing import Optional, Dict, Any, List, Tuple
from utils.database import get_langchain_sqldatabase

logger = logging.getLogger(__name__)


def extract_location_from_query(query: str) -> Optional[str]:
    """
    Extract location information from user query using keyword matching.
    
    Args:
        query: User's natural language query
        
    Returns:
        Extracted location string or None if no location found
    """
    try:
        query_lower = query.lower()
        
        # Common location keywords and patterns
        location_patterns = [
            r'in\s+([a-zA-Z\s]+?)(?:\s+(?:area|district|city|region|zone))?(?:\s|$|,|\.)',
            r'at\s+([a-zA-Z\s]+?)(?:\s+(?:area|district|city|region|zone))?(?:\s|$|,|\.)', 
            r'from\s+([a-zA-Z\s]+?)(?:\s+(?:area|district|city|region|zone))?(?:\s|$|,|\.)',
            r'near\s+([a-zA-Z\s]+?)(?:\s+(?:area|district|city|region|zone))?(?:\s|$|,|\.)',
            r'around\s+([a-zA-Z\s]+?)(?:\s+(?:area|district|city|region|zone))?(?:\s|$|,|\.)',
            r'location\s+([a-zA-Z\s]+?)(?:\s|$|,|\.)',
            r'area\s+([a-zA-Z\s]+?)(?:\s|$|,|\.)'
        ]
        
        # Try to extract location using patterns
        for pattern in location_patterns:
            matches = re.findall(pattern, query_lower)
            if matches:
                location = matches[0].strip()
                # Clean up common words
                location = re.sub(r'\b(is|was|my|the|a|an|and|or|but)\b', '', location).strip()
                if len(location) > 2:  # Must be meaningful
                    logger.info(f"Extracted location: {location}")
                    return location.title()
        
        # Check for direct city/area mentions without prepositions
        # Look for capitalized words that might be location names
        words = query.split()
        for i, word in enumerate(words):
            if word[0].isupper() and len(word) > 3:
                # Check if it's followed by area/city/district keywords
                if i + 1 < len(words) and words[i + 1].lower() in ['area', 'city', 'district', 'region', 'zone']:
                    return f"{word} {words[i + 1]}"
                # Check if it looks like a place name (simple heuristic)
                elif not word.lower() in ['I', 'My', 'The', 'And', 'Or', 'But', 'Is', 'Was', 'Network', 'Service', 'Plan', 'Bill']:
                    return word
        
        return None
        
    except Exception as e:
        logger.error(f"Error extracting location: {str(e)}")
        return None


def get_customer_location(customer_id: str) -> Optional[str]:
    """
    Get customer's registered address from the database.
    
    Args:
        customer_id: Customer ID to look up
        
    Returns:
        Customer's address/location or None if not found
    """
    try:
        sql_db = get_langchain_sqldatabase()
        query = f"SELECT address FROM customers WHERE customer_id = '{customer_id}'"
        result = sql_db.run(query)
        
        if result and result.strip():
            logger.info(f"Found customer location: {result}")
            return result.strip()
        
        return None
        
    except Exception as e:
        logger.error(f"Error getting customer location: {str(e)}")
        return None


def find_matching_service_areas(location: str) -> List[Dict[str, Any]]:
    """
    Find service areas that match the given location.
    
    Args:
        location: Location string to search for
        
    Returns:
        List of matching service area records
    """
    try:
        sql_db = get_langchain_sqldatabase()
        
        # Try exact matches first, then partial matches
        queries = [
            f"SELECT * FROM service_areas WHERE LOWER(city) LIKE '%{location.lower()}%'",
            f"SELECT * FROM service_areas WHERE LOWER(district) LIKE '%{location.lower()}%'", 
            f"SELECT * FROM service_areas WHERE LOWER(region) LIKE '%{location.lower()}%'",
            f"SELECT * FROM service_areas WHERE LOWER(postal_code) = '{location.lower()}'"
        ]
        
        all_results = []
        for query in queries:
            try:
                result = sql_db.run(query)
                if result and result.strip() and result != "[]":
                    all_results.append(result)
            except:
                continue
        
        logger.info(f"Found {len(all_results)} service area matches for {location}")
        return all_results
        
    except Exception as e:
        logger.error(f"Error finding service areas: {str(e)}")
        return []


def get_location_network_status(location: str) -> Dict[str, Any]:
    """
    Get comprehensive network status for a location including incidents,
    coverage quality, and cell tower information.
    
    Args:
        location: Location to check network status for
        
    Returns:
        Dictionary with network status information
    """
    try:
        sql_db = get_langchain_sqldatabase()
        location_lower = location.lower()
        
        # Get active network incidents for the location
        incidents_query = f"""
        SELECT incident_type, location, affected_services, start_time, status, severity, description 
        FROM network_incidents 
        WHERE LOWER(location) LIKE '%{location_lower}%' 
        AND status IN ('Active', 'In Progress')
        ORDER BY start_time DESC
        LIMIT 5
        """
        
        # Get coverage quality for the area
        coverage_query = f"""
        SELECT sa.city, sa.district, cq.technology, cq.signal_strength_category,
               cq.avg_download_speed_mbps, cq.avg_upload_speed_mbps, cq.avg_latency_ms
        FROM service_areas sa
        JOIN coverage_quality cq ON sa.area_id = cq.area_id
        WHERE LOWER(sa.city) LIKE '%{location_lower}%' 
           OR LOWER(sa.district) LIKE '%{location_lower}%'
           OR LOWER(sa.region) LIKE '%{location_lower}%'
        ORDER BY cq.last_updated DESC
        """
        
        # Get cell tower status in the area
        towers_query = f"""
        SELECT ct.tower_id, ct.tower_type, ct.operational_status,
               sa.city, sa.district, COUNT(tt.technology) as tech_count
        FROM cell_towers ct
        JOIN service_areas sa ON ct.area_id = sa.area_id
        LEFT JOIN tower_technologies tt ON ct.tower_id = tt.tower_id AND tt.active = 1
        WHERE LOWER(sa.city) LIKE '%{location_lower}%' 
           OR LOWER(sa.district) LIKE '%{location_lower}%'
           OR LOWER(sa.region) LIKE '%{location_lower}%'
        GROUP BY ct.tower_id
        ORDER BY ct.operational_status, tech_count DESC
        """
        
        status = {
            'location': location,
            'incidents': [],
            'coverage': [],
            'towers': [],
            'has_issues': False
        }
        
        # Execute queries and collect results
        try:
            incidents_result = sql_db.run(incidents_query)
            if incidents_result and incidents_result.strip() and incidents_result != "[]":
                status['incidents'] = incidents_result
                status['has_issues'] = True
        except Exception as e:
            logger.warning(f"Error getting incidents: {str(e)}")
        
        try:
            coverage_result = sql_db.run(coverage_query)
            if coverage_result and coverage_result.strip() and coverage_result != "[]":
                status['coverage'] = coverage_result
        except Exception as e:
            logger.warning(f"Error getting coverage: {str(e)}")
            
        try:
            towers_result = sql_db.run(towers_query)
            if towers_result and towers_result.strip() and towers_result != "[]":
                status['towers'] = towers_result
        except Exception as e:
            logger.warning(f"Error getting towers: {str(e)}")
        
        logger.info(f"Retrieved network status for {location}: {status['has_issues']} issues found")
        return status
        
    except Exception as e:
        logger.error(f"Error getting location network status: {str(e)}")
        return {'location': location, 'incidents': [], 'coverage': [], 'towers': [], 'has_issues': False}


def get_location_billing_factors(location: str, customer_id: str = None) -> Dict[str, Any]:
    """
    Get location-specific billing factors that might affect customer bills.
    
    Args:
        location: Location to analyze
        customer_id: Optional customer ID for specific analysis
        
    Returns:
        Dictionary with location-based billing factors
    """
    try:
        sql_db = get_langchain_sqldatabase()
        location_lower = location.lower()
        
        # Get service area information for billing context
        area_query = f"""
        SELECT area_id, city, district, region, population_density, terrain_type
        FROM service_areas 
        WHERE LOWER(city) LIKE '%{location_lower}%' 
           OR LOWER(district) LIKE '%{location_lower}%'
           OR LOWER(region) LIKE '%{location_lower}%'
        LIMIT 3
        """
        
        billing_factors = {
            'location': location,
            'area_info': [],
            'roaming_risk': False,
            'coverage_type': 'Standard',
            'notes': []
        }
        
        try:
            area_result = sql_db.run(area_query)
            if area_result and area_result.strip() and area_result != "[]":
                billing_factors['area_info'] = area_result
                
                # Analyze for billing implications
                if 'rural' in area_result.lower() or 'low density' in area_result.lower():
                    billing_factors['coverage_type'] = 'Extended Coverage'
                    billing_factors['roaming_risk'] = True
                    billing_factors['notes'].append('Rural area - may incur extended coverage or roaming charges')
                
                if 'mountainous' in area_result.lower() or 'remote' in area_result.lower():
                    billing_factors['notes'].append('Challenging terrain - may affect service quality and charges')
                    
        except Exception as e:
            logger.warning(f"Error getting area billing factors: {str(e)}")
        
        # If customer ID provided, get their billing history for this location context
        if customer_id:
            try:
                customer_query = f"""
                SELECT cu.billing_period_start, cu.billing_period_end, cu.additional_charges,
                       cu.total_bill_amount, c.address
                FROM customer_usage cu
                JOIN customers c ON cu.customer_id = c.customer_id
                WHERE cu.customer_id = '{customer_id}'
                ORDER BY cu.billing_period_start DESC
                LIMIT 3
                """
                
                customer_result = sql_db.run(customer_query)
                if customer_result and customer_result.strip() and customer_result != "[]":
                    billing_factors['customer_history'] = customer_result
                    
            except Exception as e:
                logger.warning(f"Error getting customer billing history: {str(e)}")
        
        logger.info(f"Retrieved billing factors for {location}")
        return billing_factors
        
    except Exception as e:
        logger.error(f"Error getting location billing factors: {str(e)}")
        return {'location': location, 'area_info': [], 'roaming_risk': False, 'coverage_type': 'Standard', 'notes': []}


def validate_and_normalize_location(location: str) -> Tuple[str, bool]:
    """
    Validate and normalize a location string against the database.
    
    Args:
        location: Raw location string
        
    Returns:
        Tuple of (normalized_location, is_valid)
    """
    try:
        if not location or len(location.strip()) < 2:
            return "", False
        
        location = location.strip().title()
        
        # Check if location exists in our service areas
        areas = find_matching_service_areas(location)
        
        if areas:
            # Location found in database
            return location, True
        else:
            # Try some common variations
            variations = [
                location.upper(),
                location.lower(),
                location.replace(' Area', '').replace(' City', '').replace(' District', '')
            ]
            
            for variation in variations:
                areas = find_matching_service_areas(variation)
                if areas:
                    return variation.title(), True
            
            # Location not found but we'll still try to work with it
            logger.warning(f"Location '{location}' not found in service areas")
            return location, False
            
    except Exception as e:
        logger.error(f"Error validating location: {str(e)}")
        return location if location else "", False
