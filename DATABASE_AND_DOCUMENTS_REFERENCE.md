# Telecom Service Assistant - Database & Documents Reference

## Overview
This document provides comprehensive details about the database schema and document structure used by the Telecom Service Assistant. This information is essential for understanding how the system gathers and processes user data to provide personalized responses.

---

## 🗄️ Database Schema

### Table: `customers`
**Purpose**: Store customer profile and account information
**Usage**: Customer identification, plan assignment, account status tracking

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `customer_id` | VARCHAR | Unique customer identifier | CUST001, CUST002, CUST003 |
| `name` | VARCHAR | Full customer name | John Doe, Jane Smith |
| `email` | VARCHAR | Customer email address | john.doe@email.com |
| `phone_number` | VARCHAR | Primary contact number | +1234567890 |
| `service_plan_id` | VARCHAR | Current service plan (FK to service_plans) | BASIC_100, STD_500, PREM_UNL |
| `registration_date` | DATE | Account creation date | 2023-01-15 |
| `account_status` | VARCHAR | Current account status | Active, Suspended, Inactive |

**Sample Data**:
```
CUST001 | John Doe | john.doe@email.com | +1234567890 | PREM_UNL | 2023-01-15 | Active
CUST002 | Jane Smith | jane.smith@email.com | +9876543210 | STD_500 | 2023-02-20 | Active
```

---

### Table: `service_plans`
**Purpose**: Define available telecom service plans with features and pricing
**Usage**: Plan recommendations, feature comparisons, cost analysis

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `plan_id` | VARCHAR | Unique plan identifier | BASIC_100, STD_500, PREM_UNL |
| `name` | VARCHAR | Marketing name of the plan | Basic Plan, Standard Plan, Premium Unlimited |
| `monthly_cost` | DECIMAL | Monthly subscription fee | 299.00, 799.00, 1299.00 |
| `data_limit_gb` | INTEGER | Data allowance in GB (NULL for unlimited) | 5, 50, NULL |
| `unlimited_data` | BOOLEAN | Whether data is unlimited | FALSE, FALSE, TRUE |
| `voice_minutes` | INTEGER | Voice call minutes (NULL for unlimited) | 300, 1000, NULL |
| `unlimited_voice` | BOOLEAN | Whether voice calls are unlimited | FALSE, TRUE, TRUE |
| `sms_count` | INTEGER | SMS allowance (NULL for unlimited) | 100, 1000, NULL |
| `unlimited_sms` | BOOLEAN | Whether SMS is unlimited | FALSE, TRUE, TRUE |
| `international_roaming` | BOOLEAN | International roaming included | FALSE, FALSE, TRUE |
| `description` | TEXT | Plan description and features | Detailed plan benefits |

**Sample Data**:
```
BASIC_100 | Basic Plan | 299.00 | 5 | FALSE | 300 | FALSE | 100 | FALSE | FALSE
STD_500 | Standard Plan | 799.00 | 50 | FALSE | 1000 | TRUE | 1000 | TRUE | FALSE
PREM_UNL | Premium Unlimited | 1299.00 | NULL | TRUE | NULL | TRUE | NULL | TRUE | TRUE
FAMILY_S | Family Share | 1799.00 | 20 | FALSE | 1000 | TRUE | NULL | TRUE | FALSE
BIZ_ESSEN | Business Essential | 2499.00 | 100 | FALSE | NULL | TRUE | NULL | TRUE | TRUE
```

---

### Table: `customer_usage`
**Purpose**: Track monthly usage and billing data for each customer
**Usage**: Bill analysis, usage pattern identification, plan optimization

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `customer_id` | VARCHAR | Customer identifier (FK to customers) | CUST001, CUST002 |
| `billing_period_start` | DATE | Start date of billing period | 2023-06-01 |
| `billing_period_end` | DATE | End date of billing period | 2023-06-30 |
| `data_used_gb` | DECIMAL | Data consumption in GB | 3.5, 45.2, 125.7 |
| `voice_minutes_used` | INTEGER | Voice minutes consumed | 250, 890, 1205 |
| `sms_count_used` | INTEGER | SMS messages sent | 85, 456, 234 |
| `additional_charges` | DECIMAL | Extra charges (overages, add-ons) | 0.00, 150.00, 75.50 |
| `total_bill_amount` | DECIMAL | Final bill amount | 299.00, 949.00, 1374.50 |

**Sample Data**:
```
CUST001 | 2023-06-01 | 2023-06-30 | 3.5 | 250 | 85 | 0.00 | 299.00
CUST001 | 2023-07-01 | 2023-07-31 | 7.2 | 310 | 95 | 150.00 | 449.00
CUST002 | 2023-06-01 | 2023-06-30 | 45.2 | 890 | 456 | 0.00 | 799.00
```

---

### Table: `service_areas`
**Purpose**: Define geographic coverage areas and their characteristics
**Usage**: Location-based service analysis, coverage verification

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `area_id` | VARCHAR | Unique area identifier | AREA001, AREA002, AREA006 |
| `city` | VARCHAR | Primary city name | Mumbai, Delhi, Chennai |
| `district` | VARCHAR | District/zone within city | West, Central, East |
| `postal_code` | VARCHAR | Representative postal code | 400050, 110015, 600041 |
| `population_density` | VARCHAR | Population density category | High, Medium, Low |
| `terrain_type` | VARCHAR | Geographic terrain type | Urban, Suburban, Rural |

**Sample Data**:
```
AREA001 | Mumbai | West | 400050 | High | Urban
AREA002 | Mumbai | Central | 400008 | High | Urban
AREA003 | Mumbai | East | 400070 | Medium | Suburban
AREA004 | Delhi | West | 110015 | High | Urban
AREA006 | Chennai | East | 600041 | Medium | Urban
AREA008 | Mumbai | Thane | 400601 | Medium | Suburban
```

---

### Table: `coverage_quality`
**Purpose**: Store network performance metrics for different areas and technologies
**Usage**: Speed analysis, network quality assessment, troubleshooting

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `area_id` | VARCHAR | Area identifier (FK to service_areas) | AREA001, AREA002 |
| `technology` | VARCHAR | Network technology type | 4G, 5G |
| `signal_strength_category` | VARCHAR | Signal strength rating | Excellent, Good, Fair, Poor |
| `avg_download_speed_mbps` | DECIMAL | Average download speed | 25.5, 150.3, 35.5 |
| `avg_upload_speed_mbps` | DECIMAL | Average upload speed | 10.2, 75.4, 15.2 |
| `avg_latency_ms` | INTEGER | Average network latency | 45, 20, 35 |

**Sample Data**:
```
AREA001 | 4G | Good | 25.5 | 10.2 | 45
AREA001 | 5G | Poor | 70.8 | 35.4 | 25
AREA002 | 4G | Excellent | 35.5 | 15.2 | 35
AREA002 | 5G | Good | 150.3 | 75.4 | 20
AREA006 | 4G | Good | 32.4 | 16.2 | 35
```

---

### Table: `network_incidents`
**Purpose**: Track network outages, maintenance, and service disruptions
**Usage**: Incident analysis, service status updates, troubleshooting context

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `incident_type` | VARCHAR | Type of network incident | Service Outage, Scheduled Maintenance, Equipment Failure |
| `location` | VARCHAR | Affected location/area | Mumbai Central, Delhi West, Chennai East |
| `affected_services` | VARCHAR | Services impacted | Voice, Data, SMS, Voice/Data/SMS |
| `start_time` | DATETIME | Incident start time | 2023-06-01 10:30:00 |
| `resolution_time` | DATETIME | Incident resolution time (NULL if ongoing) | 2023-06-01 14:45:00, NULL |
| `status` | VARCHAR | Current incident status | Resolved, In Progress, Active |
| `severity` | VARCHAR | Incident severity level | Low, Medium, High, Critical |
| `description` | TEXT | Detailed incident description | Complete service outage due to fiber cut |

**Sample Data**:
```
Service Outage | Mumbai Central | Voice, Data | 2023-06-01 10:30:00 | 2023-06-01 14:45:00 | Resolved | High | Complete service outage due to fiber cut
Scheduled Maintenance | Chennai East | Data | 2023-06-20 02:00:00 | 2023-06-20 05:00:00 | Resolved | Low | Planned network upgrade
Equipment Failure | Delhi West | Voice, Data, SMS | 2023-06-15 08:15:00 | NULL | In Progress | Critical | Complete service disruption due to tower equipment failure
```

---

## 📚 Document Categories

### 1. Billing Documents
**Category**: `billing_docs`
**Purpose**: Billing policies, charge explanations, payment procedures

**Content Includes**:
- Monthly billing cycle information
- Overage charge calculations
- Additional service billing
- Tax and regulatory fee explanations
- Bill proration policies

**Sample Content**:
```
Billing Documentation:
- Monthly charges are calculated based on plan subscription and usage
- Overage charges apply when exceeding plan limits
- Additional services are billed separately
- Taxes and regulatory fees are added to base charges
- Bill cycles run from 1st to last day of month
```

---

### 2. Network Documents
**Category**: `network_docs`
**Purpose**: Network coverage, technology information, performance details

**Content Includes**:
- 4G/5G coverage maps and availability
- Network maintenance schedules
- Signal strength optimization tips
- Speed performance expectations
- Technology upgrade information

**Sample Content**:
```
Network Documentation:
- 4G LTE coverage available in all major cities
- 5G coverage expanding in urban areas
- Network maintenance windows: 2-5 AM daily
- Signal strength depends on location and device
- Speed may vary during peak hours (7-9 PM)
```

---

### 3. Technical Documents
**Category**: `technical_docs`
**Purpose**: Device setup, configuration guides, troubleshooting steps

**Content Includes**:
- APN configuration settings
- Device troubleshooting procedures
- Network selection guidelines
- Cache clearing instructions
- Support contact procedures

**Sample Content**:
```
Technical Support Guide:
- Device restart resolves 80% of connectivity issues
- APN settings: internet.telecom.com
- Network selection should be set to automatic
- Clear cache if experiencing app-specific issues
- Contact support for persistent problems
```

---

### 4. Plan Documents
**Category**: `plan_docs`
**Purpose**: Service plan details, features, recommendations

**Content Includes**:
- Plan feature comparisons
- Data and voice allowances
- Family and business plan options
- International roaming details
- Plan upgrade/downgrade procedures

**Sample Content**:
```
Service Plans Information:
- Basic Plan: 100GB data, unlimited voice, 100 SMS
- Standard Plan: 500GB data, unlimited voice/SMS
- Premium Plan: Unlimited everything with priority access
- Family Plans: Multiple lines with shared data
- Business Plans: Enhanced support and features
```

---

### 5. Physical Documents Available

#### 5G Network Deployment.txt
**Content**: 5G rollout plans, coverage areas, deployment timeline
**Usage**: 5G availability queries, coverage information

#### Billing FAQs.txt
**Content**: Common billing questions and answers
**Usage**: Billing support, charge explanations

#### Network_Troubleshooting_Guide.txt
**Content**: Step-by-step network issue resolution
**Usage**: Technical support, connectivity problems

#### Technical Support Guide.txt
**Content**: Device configuration, setup procedures
**Usage**: Technical assistance, device help

#### Telecom Service Plans Guide.txt
**Content**: Detailed plan information, features, pricing
**Usage**: Plan recommendations, feature comparisons

---

## 🔄 Data Flow and Integration

### Query Processing Flow:
1. **Query Analysis**: System determines what data types are needed
2. **Data Gathering**: Relevant database tables are queried
3. **Document Retrieval**: Appropriate documents are selected
4. **Response Strategy**: Best approach is chosen based on available data
5. **Personalized Response**: Tailored answer using real user data + documents

### Data Integration Examples:

#### Billing Query Example:
- **Database**: customer_usage, service_plans, customers tables
- **Documents**: billing_docs, plan_docs
- **Response**: Personalized billing analysis with real usage data

#### Network Issue Example:
- **Database**: service_areas, coverage_quality, network_incidents tables
- **Documents**: network_docs, technical_docs
- **Response**: Location-specific network analysis with real performance data

#### Plan Recommendation Example:
- **Database**: service_plans, customer_usage, customers tables
- **Documents**: plan_docs
- **Response**: Personalized plan recommendations based on actual usage patterns

---

## 🎯 Usage Guidelines

### For Developers:
- Always use actual database data for personalized responses
- Fall back to documents for generic guidance
- Combine multiple data sources for comprehensive answers
- Validate data availability before making claims

### For System Integration:
- Database queries should be optimized for performance
- Document retrieval should be category-based
- Response generation should prioritize user data over generic information
- Error handling should provide helpful fallback responses

### For Data Analysis:
- customer_usage table contains billing and usage patterns
- coverage_quality table provides network performance metrics
- network_incidents table tracks service disruptions
- service_areas table enables location-based analysis

---

**Last Updated**: December 2, 2025
**Version**: 1.0
**Maintainer**: Telecom Service Assistant Development Team
