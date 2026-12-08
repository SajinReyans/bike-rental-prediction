"""
Weather Service - Open-Meteo API Integration

Provides weather data retrieval from Open-Meteo API with caching.
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Tuple, Dict
import json
from pathlib import Path
import time


class WeatherService:
    """
    Open-Meteo API client for weather data retrieval.
    
    Free API, no key required. Subject to rate limits (10,000 calls/day).
    """
    
    # API endpoints
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    HISTORICAL_URL = "https://archive-api.open-meteo.com/v1/archive"
    GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
    
    # Washington, DC coordinates (original dataset location)
    WASHINGTON_DC = {
        'latitude': 38.9072,
        'longitude': -77.0369,
        'name': 'Washington, DC'
    }
    
    def __init__(self, cache_manager=None):
        """
        Initialize weather service.
        
        Args:
            cache_manager: Optional DataManager instance for caching
        """
        self.cache_manager = cache_manager
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'BikeShareDemandPlanner/1.0'
        })
        
        # Rate limiting
        self.last_request_time = 0
        self.min_request_interval = 0.1  # 100ms between requests
    
    def _rate_limit(self):
        """Enforce rate limiting between API calls."""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.min_request_interval:
            time.sleep(self.min_request_interval - elapsed)
        self.last_request_time = time.time()

def _make_request(self, url: str, params: dict) -> dict:
        """
        Make API request with error handling and rate limiting.
        
        Args:
            url: API endpoint
            params: Query parameters
        
        Returns:
            JSON response
        
        Raises:
            RuntimeError: If request fails
        """
        self._rate_limit()
        
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        
        except requests.exceptions.Timeout:
            raise RuntimeError("Weather API request timed out after 30 seconds")
        
        except requests.exceptions.ConnectionError:
            raise RuntimeError("Could not connect to weather API. Check internet connection.")
        
        except requests.exceptions.HTTPError as e:
            if response.status_code == 429:
                raise RuntimeError("Weather API rate limit exceeded. Try again later.")
            else:
                raise RuntimeError(f"Weather API error: {e}")
        
        except Exception as e:
            raise RuntimeError(f"Unexpected error fetching weather: {e}")

def geocode_location(self, location_name: str) -> Tuple[float, float, str]:
        """
        Convert location name to coordinates.
        
        Args:
            location_name: City name or address
        
        Returns:
            (latitude, longitude, formatted_name)
        
        Raises:
            ValueError: If location not found
        """
        params = {
            'name': location_name,
            'count': 1,
            'language': 'en',
            'format': 'json'
        }
        
        response = self._make_request(self.GEOCODING_URL, params)
        
        if 'results' not in response or len(response['results']) == 0:
            raise ValueError(f"Location not found: {location_name}")
        
        result = response['results'][0]
        
        return (
            result['latitude'],
            result['longitude'],
            f"{result['name']}, {result.get('admin1', result.get('country', ''))}"
        )

def get_current_weather(
        self,
        latitude: float,
        longitude: float
    ) -> Dict:
        """
        Get current weather conditions.
        
        Args:
            latitude: Latitude coordinate
            longitude: Longitude coordinate
        
        Returns:
            Dictionary with current weather data
        """
        params = {
            'latitude': latitude,
            'longitude': longitude,
            'current': [
                'temperature_2m',
                'relative_humidity_2m',
                'precipitation',
                'wind_speed_10m',
                'weather_code'
            ]
        }
        
        response = self._make_request(self.FORECAST_URL, params)
        
        current = response.get('current', {})
        
        return {
            'temperature': current.get('temperature_2m'),
            'humidity': current.get('relative_humidity_2m'),
            'windspeed': current.get('wind_speed_10m'),
            'precipitation': current.get('precipitation'),
            'weather_code': current.get('weather_code'),
            'timestamp': datetime.fromisoformat(current.get('time', ''))
        }
    
    def get_weather_forecast(
        self,
        latitude: float,
        longitude: float,
        hours: int = 24
    ) -> pd.DataFrame:
        """
        Get hourly weather forecast.
        
        Args:
            latitude: Latitude coordinate
            longitude: Longitude coordinate
            hours: Number of hours to forecast (up to 168)
        
        Returns:
            DataFrame with columns [timestamp, temperature, humidity, windspeed, precipitation, weather_code]
        """
        # Calculate forecast days needed
        forecast_days = min((hours // 24) + 1, 7)  # Max 7 days
        
        params = {
            'latitude': latitude,
            'longitude': longitude,
            'hourly': [
                'temperature_2m',
                'relative_humidity_2m',
                'precipitation',
                'wind_speed_10m',
                'weather_code'
            ],
            'forecast_days': forecast_days,
            'timezone': 'auto'
        }
        
        response = self._make_request(self.FORECAST_URL, params)
        
        return self._parse_hourly_response(response, hours)

def get_historical_weather(
        self,
        latitude: float,
        longitude: float,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """
        Get historical hourly weather data.
        
        Used to retrieve Washington, DC weather for 2011-2012
        to train weather-enhanced models.
        
        Args:
            latitude: Latitude coordinate
            longitude: Longitude coordinate
            start_date: Start date (inclusive)
            end_date: End date (inclusive)
        
        Returns:
            DataFrame with hourly weather data
        """
        # Check cache first
        if self.cache_manager:
            cached = self._check_cache(latitude, longitude, start_date, end_date)
            if cached is not None and len(cached) > 0:
                print(f" Using cached weather data ({len(cached)} hours)")
                return cached
        
        print(f"Fetching historical weather from {start_date.date()} to {end_date.date()}...")
        
        params = {
            'latitude': latitude,
            'longitude': longitude,
            'start_date': start_date.strftime('%Y-%m-%d'),
            'end_date': end_date.strftime('%Y-%m-%d'),
            'hourly': [
                'temperature_2m',
                'relative_humidity_2m',
                'precipitation',
                'wind_speed_10m',
                'weather_code'
            ],
            'timezone': 'UTC'
        }
        
        response = self._make_request(self.HISTORICAL_URL, params)
        
        df = self._parse_hourly_response(response)
        
        # Cache the results
        if self.cache_manager and len(df) > 0:
            self._save_to_cache(df, latitude, longitude)
            print(f" Cached {len(df)} weather observations")
        
        return df
    
    def _parse_hourly_response(
        self,
        response: dict,
        limit_hours: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Parse Open-Meteo hourly response into DataFrame.
        
        Args:
            response: API JSON response
            limit_hours: Optional limit on number of hours to return
        
        Returns:
            DataFrame with weather data
        """
        hourly = response.get('hourly', {})
        
        if 'time' not in hourly:
            return pd.DataFrame()
        
        # Parse timestamps
        timestamps = pd.to_datetime(hourly['time'])
        
        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': timestamps,
            'temperature': hourly.get('temperature_2m', [None] * len(timestamps)),
            'humidity': hourly.get('relative_humidity_2m', [None] * len(timestamps)),
            'windspeed': hourly.get('wind_speed_10m', [None] * len(timestamps)),
            'precipitation': hourly.get('precipitation', [None] * len(timestamps)),
            'weather_code': hourly.get('weather_code', [None] * len(timestamps))
        })
        
        # Set timestamp as index
        df.set_index('timestamp', inplace=True)
        
        # Limit hours if specified
        if limit_hours:
            df = df.head(limit_hours)
        
        return df
    
    def _check_cache(
        self,
        latitude: float,
        longitude: float,
        start_date: datetime,
        end_date: datetime
    ) -> Optional[pd.DataFrame]:
        """
        Check if weather data exists in cache.
        
        Args:
            latitude: Latitude coordinate
            longitude: Longitude coordinate
            start_date: Start date
            end_date: End date
        
        Returns:
            Cached DataFrame or None
        """
        if not self.cache_manager:
            return None
        
        try:
            # Query cache table
            query = """
                SELECT timestamp, temperature, humidity, windspeed, precipitation, weather_code
                FROM weather_cache
                WHERE latitude = ? AND longitude = ?
                AND timestamp BETWEEN ? AND ?
                ORDER BY timestamp
            """
            
            import sqlite3
            with sqlite3.connect(self.cache_manager.db_path) as conn:
                df = pd.read_sql_query(
                    query,
                    conn,
                    params=(latitude, longitude, start_date, end_date),
                    parse_dates=['timestamp']
                )
            
            if len(df) > 0:
                df.set_index('timestamp', inplace=True)
                return df
            
            return None
        
        except Exception as e:
            print(f"Cache check failed: {e}")
            return None
    
    def _save_to_cache(
        self,
        df: pd.DataFrame,
        latitude: float,
        longitude: float
    ):
        """
        Save weather data to cache.
        
        Args:
            df: Weather DataFrame with timestamp index
            latitude: Latitude coordinate
            longitude: Longitude coordinate
        """
        if not self.cache_manager:
            return
        
        try:
            records = []
            for timestamp, row in df.iterrows():
                records.append({
                    'latitude': latitude,
                    'longitude': longitude,
                    'timestamp': timestamp,
                    'temperature': row.get('temperature'),
                    'humidity': row.get('humidity'),
                    'windspeed': row.get('windspeed'),
                    'precipitation': row.get('precipitation'),
                    'weather_code': row.get('weather_code'),
                    'retrieved_at': datetime.now(),
                    'source': 'open-meteo'
                })
            
            import sqlite3
            with sqlite3.connect(self.cache_manager.db_path) as conn:
                cache_df = pd.DataFrame(records)
                cache_df.to_sql('weather_cache', conn, if_exists='append', index=False)
        
        except Exception as e:
            print(f"Cache save failed: {e}")
    
    @staticmethod
    def get_weather_description(weather_code: int) -> str:
        """
        Convert WMO weather code to human-readable description.
        
        Args:
            weather_code: WMO code (0-99)
        
        Returns:
            Weather description
        """
        codes = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Foggy",
            48: "Depositing rime fog",
            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Dense drizzle",
            61: "Slight rain",
            63: "Moderate rain",
            65: "Heavy rain",
            71: "Slight snow",
            73: "Moderate snow",
            75: "Heavy snow",
            77: "Snow grains",
            80: "Slight rain showers",
            81: "Moderate rain showers",
            82: "Violent rain showers",
            85: "Slight snow showers",
            86: "Heavy snow showers",
            95: "Thunderstorm",
            96: "Thunderstorm with slight hail",
            99: "Thunderstorm with heavy hail"
        }
        
        return codes.get(weather_code, f"Unknown ({weather_code})")
    
    @staticmethod
    def get_weather_emoji(weather_code: int) -> str:
        """Get emoji for weather code."""
        if weather_code == 0:
            return ""
        elif weather_code <= 3:
            return ""
        elif weather_code in [45, 48]:
            return ""
        elif weather_code in [51, 53, 55]:
            return ""
        elif weather_code in [61, 63, 65, 80, 81, 82]:
            return ""
        elif weather_code in [71, 73, 75, 77, 85, 86]:
            return ""
        elif weather_code >= 95:
            return ""
        else:
            return "[WEATHER]"

