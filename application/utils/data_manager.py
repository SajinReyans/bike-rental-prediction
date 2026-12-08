"""
Data Manager - SQLite database operations for BikeShare Demand Planner.

Handles all persistence operations including forecasts, actuals, and performance tracking.
"""

import sqlite3
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List
import shutil
import uuid


class DataManager:
    """
    Manages all database operations with transaction safety.
    """
    
    def __init__(self, db_path: str):
        """
        Initialize DataManager and create database if it doesn't exist.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create database schema if new
        self._initialize_database()

    def _initialize_database(self):
        """Create database tables if they don't exist."""
        
        schema = """
        -- Forecasts table
        CREATE TABLE IF NOT EXISTS forecasts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL,
            forecast_run_id TEXT NOT NULL,
            forecast_created_at DATETIME NOT NULL,
            timestamp DATETIME NOT NULL,
            predicted_cnt FLOAT NOT NULL,
            used_weather BOOLEAN NOT NULL DEFAULT 0,
            location_lat FLOAT,
            location_lon FLOAT,
            location_name TEXT,
            weather_temp FLOAT,
            weather_humidity FLOAT,
            weather_windspeed FLOAT,
            weather_precipitation FLOAT,
            weather_code INTEGER,
            UNIQUE(forecast_run_id, timestamp)
        );
        
        CREATE INDEX IF NOT EXISTS idx_forecasts_timestamp ON forecasts(timestamp);
        CREATE INDEX IF NOT EXISTS idx_forecasts_run ON forecasts(forecast_run_id);
        CREATE INDEX IF NOT EXISTS idx_forecasts_model ON forecasts(model);
        
        -- Actuals table
        CREATE TABLE IF NOT EXISTS actuals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME NOT NULL UNIQUE,
            actual_cnt INTEGER NOT NULL CHECK(actual_cnt >= 0),
            collected_at DATETIME NOT NULL,
            source TEXT NOT NULL DEFAULT 'manual_entry',
            notes TEXT,
            validated BOOLEAN NOT NULL DEFAULT 0
        );
        
        CREATE INDEX IF NOT EXISTS idx_actuals_timestamp ON actuals(timestamp);
        CREATE INDEX IF NOT EXISTS idx_actuals_collected ON actuals(collected_at);
        
        -- Performance table
        CREATE TABLE IF NOT EXISTS performance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            model TEXT NOT NULL,
            forecast_run_id TEXT NOT NULL,
            evaluation_date DATE NOT NULL,
            mae FLOAT NOT NULL,
            rmse FLOAT NOT NULL,
            r2 FLOAT,
            mape FLOAT,
            total_predicted FLOAT,
            total_actual FLOAT,
            max_error FLOAT,
            max_error_hour DATETIME,
            num_observations INTEGER NOT NULL,
            calculated_at DATETIME NOT NULL
        );
        
        CREATE INDEX IF NOT EXISTS idx_performance_model ON performance(model);
        CREATE INDEX IF NOT EXISTS idx_performance_date ON performance(evaluation_date);
        
        -- Weather cache table
        CREATE TABLE IF NOT EXISTS weather_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            latitude FLOAT NOT NULL,
            longitude FLOAT NOT NULL,
            timestamp DATETIME NOT NULL,
            temperature FLOAT,
            humidity FLOAT,
            windspeed FLOAT,
            precipitation FLOAT,
            weather_code INTEGER,
            retrieved_at DATETIME NOT NULL,
            source TEXT NOT NULL DEFAULT 'open-meteo',
            UNIQUE(latitude, longitude, timestamp)
        );
        
        CREATE INDEX IF NOT EXISTS idx_weather_location_time 
            ON weather_cache(latitude, longitude, timestamp);
        
        -- System metadata table
        CREATE TABLE IF NOT EXISTS system_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at DATETIME NOT NULL
        );
        """
        
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript(schema)
            
            # Initialize metadata if empty
            cursor = conn.execute("SELECT COUNT(*) FROM system_metadata")
            if cursor.fetchone()[0] == 0:
                now = datetime.now()
                conn.execute("""
                    INSERT INTO system_metadata (key, value, updated_at) VALUES
                    ('db_version', '1.0', ?),
                    ('original_data_end', '2012-12-31 23:00:00', ?),
                    ('operational_data_start', '', ?),
                    ('last_forecast_run', '', ?)
                """, (now, now, now, now))
                conn.commit()

    def save_forecast(
        self, 
        predictions: pd.DataFrame,
        model: str,
        metadata: Dict
    ) -> str:
        """
        Save forecast to database.
        
        Args:
            predictions: DataFrame with columns [timestamp, predicted_cnt]
            model: Model name ('sarima', 'seasonal', 'lightgbm', 'lightgbm_weather')
            metadata: Dictionary with forecast configuration
                - used_weather: bool
                - location: dict (optional)
                - weather_data: DataFrame (optional)
        
        Returns:
            forecast_run_id: UUID for this forecast run
        """
        run_id = str(uuid.uuid4())
        created_at = datetime.now()
        
        records = []
        for _, row in predictions.iterrows():
            # Convert pandas Timestamp to Python datetime for SQLite compatibility
            timestamp_value = row['timestamp']
            if hasattr(timestamp_value, 'to_pydatetime'):
                timestamp_value = timestamp_value.to_pydatetime()
            elif isinstance(timestamp_value, str):
                timestamp_value = pd.to_datetime(timestamp_value).to_pydatetime()
            
            record = {
                'model': model,
                'forecast_run_id': run_id,
                'forecast_created_at': created_at,
                'timestamp': timestamp_value,
                'predicted_cnt': row['predicted_cnt'],
                'used_weather': int(metadata.get('used_weather', False)),
                'location_lat': None,
                'location_lon': None,
                'location_name': None,
                'weather_temp': None,
                'weather_humidity': None,
                'weather_windspeed': None,
                'weather_precipitation': None,
                'weather_code': None
            }
            
            # Add location if provided
            if 'location' in metadata:
                loc = metadata['location']
                record['location_lat'] = loc.get('lat')
                record['location_lon'] = loc.get('lon')
                record['location_name'] = loc.get('name')
            
            # Add weather if provided
            if 'weather_data' in metadata:
                weather = metadata['weather_data']
                ts = row['timestamp']
                if ts in weather.index:
                    w = weather.loc[ts]
                    record['weather_temp'] = w.get('temperature')
                    record['weather_humidity'] = w.get('humidity')
                    record['weather_windspeed'] = w.get('windspeed')
                    record['weather_precipitation'] = w.get('precipitation')
                    record['weather_code'] = w.get('weather_code')
            
            records.append(record)
        
        # Insert into database
        with sqlite3.connect(self.db_path) as conn:
            df = pd.DataFrame(records)
            df.to_sql('forecasts', conn, if_exists='append', index=False)
            
            # Update last forecast run
            conn.execute("""
                UPDATE system_metadata 
                SET value = ?, updated_at = ?
                WHERE key = 'last_forecast_run'
            """, (run_id, created_at))
            conn.commit()
        
        return run_id
    
    def save_actuals(
        self, 
        actuals: pd.DataFrame,
        source: str = 'manual_entry'
    ) -> None:
        """
        Save actual demand observations.
        
        Args:
            actuals: DataFrame with columns [timestamp, actual_cnt]
            source: Source of data ('manual_entry', 'csv_import', etc.)
        """
        collected_at = datetime.now()
        
        records = []
        for _, row in actuals.iterrows():
            # Convert pandas Timestamp to Python datetime or string for SQLite
            timestamp_value = row['timestamp']
            if hasattr(timestamp_value, 'to_pydatetime'):
                timestamp_value = timestamp_value.to_pydatetime()
            elif isinstance(timestamp_value, str):
                timestamp_value = pd.to_datetime(timestamp_value).to_pydatetime()
            
            records.append({
                'timestamp': timestamp_value,
                'actual_cnt': int(row['actual_cnt']),
                'collected_at': collected_at,
                'source': source,
                'notes': row.get('notes'),
                'validated': 1
            })
        
        with sqlite3.connect(self.db_path) as conn:
            # Use INSERT OR REPLACE to handle duplicates
            for record in records:
                conn.execute("""
                    INSERT OR REPLACE INTO actuals 
                    (timestamp, actual_cnt, collected_at, source, notes, validated)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    record['timestamp'],
                    record['actual_cnt'],
                    record['collected_at'],
                    record['source'],
                    record['notes'],
                    record['validated']
                ))
            conn.commit()
            
            # Update operational data start if first entry
            cursor = conn.execute("""
                SELECT value FROM system_metadata 
                WHERE key = 'operational_data_start'
            """)
            result = cursor.fetchone()
            if result and (not result[0] or result[0] == ''):
                min_timestamp = min(r['timestamp'] for r in records)
                conn.execute("""
                    UPDATE system_metadata 
                    SET value = ?, updated_at = ?
                    WHERE key = 'operational_data_start'
                """, (str(min_timestamp), datetime.now()))
                conn.commit()

    def get_latest_actuals(self, limit: Optional[int] = None) -> pd.DataFrame:
        """
        Retrieve most recent actual observations.
        
        Args:
            limit: Maximum number of records (None for all)
        
        Returns:
            DataFrame with columns [timestamp, actual_cnt]
        """
        query = """
            SELECT timestamp, actual_cnt, collected_at, source
            FROM actuals
            ORDER BY timestamp DESC
        """
        if limit:
            query += f" LIMIT {limit}"
        
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(query, conn, parse_dates=['timestamp', 'collected_at'])
        
        return df
    
    def get_all_actuals(self) -> pd.DataFrame:
        """Get all actual observations ordered by timestamp."""
        query = """
            SELECT timestamp, actual_cnt
            FROM actuals
            ORDER BY timestamp ASC
        """
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(query, conn, parse_dates=['timestamp'])
            df.set_index('timestamp', inplace=True)
        return df
    
    def get_forecast_by_run_id(self, run_id: str) -> pd.DataFrame:
        """
        Retrieve forecast by run ID.
        
        Args:
            run_id: Forecast run UUID
        
        Returns:
            DataFrame with forecast details
        """
        query = """
            SELECT * FROM forecasts
            WHERE forecast_run_id = ?
            ORDER BY timestamp ASC
        """
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(
                query, 
                conn, 
                params=(run_id,),
                parse_dates=['timestamp', 'forecast_created_at']
            )
        return df
    
    def calculate_and_save_performance(self, run_id: str) -> Optional[Dict]:
        """
        Calculate performance metrics for a forecast run and save to database.
        
        Args:
            run_id: Forecast run UUID
        
        Returns:
            Dictionary with performance metrics or None if insufficient data
        """
        # Get forecast
        forecast = self.get_forecast_by_run_id(run_id)
        if forecast.empty:
            return None
        
        # Get actuals for same timestamps
        timestamps = tuple(forecast['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S'))
        
        with sqlite3.connect(self.db_path) as conn:
            actuals_query = f"""
                SELECT timestamp, actual_cnt
                FROM actuals
                WHERE timestamp IN ({','.join(['?'] * len(timestamps))})
            """
            actuals = pd.read_sql_query(
                actuals_query,
                conn,
                params=timestamps,
                parse_dates=['timestamp']
            )
        
        if actuals.empty:
            return None
        
        # Merge forecast and actuals
        merged = forecast.merge(actuals, on='timestamp', how='inner')
        
        if len(merged) == 0:
            return None
        
        # Calculate metrics
        y_true = merged['actual_cnt'].values
        y_pred = merged['predicted_cnt'].values
        
        errors = y_pred - y_true
        abs_errors = abs(errors)
        
        mae = abs_errors.mean()
        rmse = (errors ** 2).mean() ** 0.5
        
        # R² score
        ss_res = ((y_true - y_pred) ** 2).sum()
        ss_tot = ((y_true - y_true.mean()) ** 2).sum()
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else None
        
        # MAPE (avoid division by zero)
        mape = (abs_errors / y_true).mean() * 100 if (y_true != 0).all() else None
        
        # Find max error
        max_error_idx = abs_errors.argmax()
        max_error = abs_errors[max_error_idx]
        max_error_hour = merged.iloc[max_error_idx]['timestamp']
        
        # Total predictions
        total_predicted = y_pred.sum()
        total_actual = y_true.sum()
        
        # Save to database
        model = forecast['model'].iloc[0]
        eval_date = merged['timestamp'].min().date()
        
        performance = {
            'model': model,
            'forecast_run_id': run_id,
            'evaluation_date': eval_date,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mape': mape,
            'total_predicted': total_predicted,
            'total_actual': total_actual,
            'max_error': max_error,
            'max_error_hour': max_error_hour,
            'num_observations': len(merged),
            'calculated_at': datetime.now()
        }
        
        with sqlite3.connect(self.db_path) as conn:
            pd.DataFrame([performance]).to_sql(
                'performance',
                conn,
                if_exists='append',
                index=False
            )
        
        return performance
    
    def get_performance_history(
        self, 
        model: Optional[str] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Get performance metrics history.
        
        Args:
            model: Filter by model name (None for all)
            limit: Maximum number of records
        
        Returns:
            DataFrame with performance history
        """
        query = "SELECT * FROM performance"
        params = []
        
        if model:
            query += " WHERE model = ?"
            params.append(model)
        
        query += " ORDER BY evaluation_date DESC"
        
        if limit:
            query += f" LIMIT {limit}"
        
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(
                query,
                conn,
                params=params if params else None,
                parse_dates=['evaluation_date', 'calculated_at', 'max_error_hour']
            )
        
        return df
    
    def get_all_forecasts(self, limit: Optional[int] = None) -> pd.DataFrame:
        """Get all forecasts with optional limit."""
        query = """
            SELECT forecast_run_id, model, forecast_created_at,
                   MIN(timestamp) as start_time,
                   MAX(timestamp) as end_time,
                   COUNT(*) as num_hours,
                   used_weather,
                   location_name
            FROM forecasts
            GROUP BY forecast_run_id
            ORDER BY forecast_created_at DESC
        """
        if limit:
            query += f" LIMIT {limit}"
        
        with sqlite3.connect(self.db_path) as conn:
            df = pd.read_sql_query(
                query,
                conn,
                parse_dates=['forecast_created_at', 'start_time', 'end_time']
            )
        return df
    
    def backup_database(self, backup_dir: Optional[str] = None) -> str:
        """
        Create database backup.
        
        Args:
            backup_dir: Directory for backup (default: application/data/backups/)
        
        Returns:
            Path to backup file
        """
        if backup_dir is None:
            backup_dir = self.db_path.parent / "backups"
        else:
            backup_dir = Path(backup_dir)
        
        backup_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_path = backup_dir / f"forecasts_backup_{timestamp}.db"
        
        shutil.copy2(self.db_path, backup_path)
        
        return str(backup_path)

    def get_system_metadata(self, key: str) -> Optional[str]:
        """Get system metadata value."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                "SELECT value FROM system_metadata WHERE key = ?",
                (key,)
            )
            result = cursor.fetchone()
            if result:
                value = result[0]
                # Return None for empty strings (representing NULL)
                return value if value else None
            return None
    
    def set_system_metadata(self, key: str, value: str):
        """Set system metadata value."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT OR REPLACE INTO system_metadata (key, value, updated_at)
                VALUES (?, ?, ?)
            """, (key, value, datetime.now()))
            conn.commit()

