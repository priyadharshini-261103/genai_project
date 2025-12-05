"""
Database utilities for the Telecom Service Assistant project.
Provides SQLAlchemy engine and LangChain SQLDatabase integration.
"""

import sqlite3
from typing import Optional
from functools import lru_cache

import sqlalchemy as sa
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from langchain_community.utilities import SQLDatabase

from config.config import DB_PATH


# Module-level cache for engine
_engine_cache: Optional[Engine] = None


def get_sqlalchemy_engine() -> Engine:
    """
    Get or create a SQLAlchemy engine for the SQLite database.
    Uses module-level caching to reuse the same engine.
    
    Returns:
        Engine: SQLAlchemy engine connected to the telecom database
    """
    global _engine_cache
    
    if _engine_cache is None:
        connection_string = f"sqlite:///{DB_PATH}"
        _engine_cache = create_engine(
            connection_string,
            echo=False,
            future=True,
            pool_pre_ping=True,  # Validate connections before use
            connect_args={"check_same_thread": False}  # Allow multi-threading
        )
        print(f"Created SQLAlchemy engine for: {DB_PATH}")
    
    return _engine_cache


def get_langchain_sqldatabase() -> SQLDatabase:
    """
    Get a LangChain SQLDatabase wrapper for the telecom database.
    This will be used by agents for SQL query generation and execution.
    
    Returns:
        SQLDatabase: LangChain database wrapper
    """
    engine = get_sqlalchemy_engine()
    db = SQLDatabase(engine=engine)
    
    # Optionally set custom settings for the SQL database
    db._sample_rows_in_table_info = 3  # Limit sample rows for performance
    
    return db


def test_connection() -> bool:
    """
    Test the database connection by executing a simple query.
    
    Returns:
        bool: True if connection successful, False otherwise
        
    Raises:
        Exception: If connection fails with detailed error message
    """
    try:
        engine = get_sqlalchemy_engine()
        
        # Test connection with a simple query
        with engine.connect() as conn:
            result = conn.execute(sa.text("SELECT 1 as test"))
            test_value = result.fetchone()[0]
            
            if test_value == 1:
                print("Database connection test: SUCCESS")
                return True
            else:
                raise Exception(f"Unexpected test query result: {test_value}")
                
    except Exception as e:
        print(f"Database connection test: FAILED - {str(e)}")
        raise Exception(f"Failed to connect to database at {DB_PATH}: {str(e)}")


def get_table_info() -> dict:
    """
    Get information about all tables in the database.
    Useful for debugging and agent context.
    
    Returns:
        dict: Table names and their column information
    """
    try:
        db = get_langchain_sqldatabase()
        
        # Get table names
        table_names = db.get_usable_table_names()
        
        table_info = {}
        for table_name in table_names:
            # Get table schema
            try:
                schema = db.get_table_info([table_name])
                table_info[table_name] = schema
            except Exception as e:
                table_info[table_name] = f"Error getting schema: {str(e)}"
        
        return table_info
        
    except Exception as e:
        raise Exception(f"Failed to get table information: {str(e)}")


def execute_query(query: str, fetch_all: bool = True) -> list:
    """
    Execute a SQL query and return results.
    Use with caution - prefer using the LangChain SQLDatabase for agent interactions.
    
    Args:
        query: SQL query string
        fetch_all: If True, return all results; if False, return first result only
        
    Returns:
        list: Query results
        
    Raises:
        Exception: If query execution fails
    """
    try:
        engine = get_sqlalchemy_engine()
        
        with engine.connect() as conn:
            result = conn.execute(sa.text(query))
            
            if fetch_all:
                return result.fetchall()
            else:
                return result.fetchone()
                
    except Exception as e:
        raise Exception(f"Failed to execute query: {str(e)}")


def get_database_stats() -> dict:
    """
    Get basic statistics about the database.
    
    Returns:
        dict: Database statistics including table counts
    """
    try:
        db = get_langchain_sqldatabase()
        table_names = db.get_usable_table_names()
        
        stats = {
            "total_tables": len(table_names),
            "table_names": table_names,
            "database_path": str(DB_PATH),
            "database_exists": DB_PATH.exists(),
        }
        
        # Get row counts for each table
        table_counts = {}
        for table_name in table_names:
            try:
                count_result = execute_query(f"SELECT COUNT(*) FROM {table_name}", fetch_all=False)
                table_counts[table_name] = count_result[0] if count_result else 0
            except Exception:
                table_counts[table_name] = "Error getting count"
        
        stats["table_row_counts"] = table_counts
        
        return stats
        
    except Exception as e:
        return {"error": f"Failed to get database stats: {str(e)}"}


def test_database_connection() -> bool:
    """
    Test database connectivity and return success/failure status.
    
    Returns:
        bool: True if connection successful, False otherwise
    """
    try:
        engine = get_sqlalchemy_engine()
        with engine.connect() as conn:
            result = conn.execute(sa.text("SELECT name FROM sqlite_master WHERE type='table'"))
            tables = [row[0] for row in result]
            return len(tables) > 0
    except Exception:
        return False


if __name__ == "__main__":
    # Test the database connection when run directly
    print("Testing database connection...")
    try:
        test_connection()
        stats = get_database_stats()
        print("Database statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
    except Exception as e:
        print(f"Database test failed: {e}")
