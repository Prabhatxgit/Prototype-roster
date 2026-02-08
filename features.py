
import pandas as pd
import numpy as np
import re
import datetime

class FeatureEngineer:
    def __init__(self):
        self.shift_map = {'WO': 0, 'Day': 1, 'Night': 2}
        self.inv_shift_map = {0: 'WO', 1: 'Day', 2: 'Night'}
        
    def load_data(self, file_source):
        """Loads Excel/CSV and returns raw DataFrame"""
        try:
            if hasattr(file_source, 'name') and file_source.name.endswith('.csv'):
                df = pd.read_csv(file_source)
            else:
                df = pd.read_excel(file_source)
            # Normalize columns
            df.columns = [str(c).strip() for c in df.columns]
            return df, None
        except Exception as e:
            return None, str(e)

    def preprocess(self, df):
        """Melts wide format to long format (Employee, Date, Shift)"""
        # Identify Metadata columns
        id_col = next((c for c in df.columns if re.search(r'(id|employee)', c.lower())), None)
        name_col = next((c for c in df.columns if re.search(r'(name|staff)', c.lower())), None)
        
        # Identify Date columns
        date_cols = []
        for c in df.columns:
            if re.match(r'\d{4}-\d{2}-\d{2}', str(c)) or re.match(r'\d{2,4}[-/]\d{1,2}[-/]\d{2,4}', str(c)):
                date_cols.append(c)
                
        if not id_col or not date_cols:
            return None, "Invalid format: Missing Employee ID or Date columns"

        # Clean NaN IDs immediately
        df = df.dropna(subset=[id_col])
        # Also convert ID to string to avoid float/int mismatches
        df[id_col] = df[id_col].astype(str)

        # Melt
        df_long = df.melt(id_vars=[id_col, name_col], value_vars=date_cols, 
                          var_name='Date', value_name='Shift_Raw')
        
        # Standardize Shifts
        def clean_shift(val):
            s = str(val).strip().lower()
            if 'night' in s: return 'Night'
            if 'day' in s: return 'Day'
            if 'wo' in s or 'off' in s or 'nan' in s: return 'WO'
            return 'WO' # Default
            
        df_long['Shift'] = df_long['Shift_Raw'].apply(clean_shift)
        df_long['Shift_Enc'] = df_long['Shift'].map(self.shift_map)
        
        # Parse Dates
        df_long['Date'] = pd.to_datetime(df_long['Date'])
        df_long = df_long.sort_values(by=[id_col, 'Date'])
        
        return df_long, id_col

    def add_features(self, df_long, id_col):
        """Adds Lags, Streaks, and Date features"""
        df = df_long.copy()
        df = df.sort_values(by=[id_col, 'Date'])
        
        # 1. Date Features
        df['DayOfWeek'] = df['Date'].dt.dayofweek
        df['WeekOfMonth'] = df['Date'].apply(lambda d: (d.day - 1) // 7 + 1)
        df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)
        
        # 2. Lags (Past 7 days)
        for i in range(1, 8):
            df[f'Lag_{i}'] = df.groupby(id_col)['Shift_Enc'].shift(i).fillna(0).astype(int)
            
        # 3. Rolling Streaks (Iterative is slow using loops, let's use vectorized grouping)
        # We need "Consecutive Work Days" and "Consecutive WOs" *leading up to* this row.
        # Vectorized streak calculation is tricky.
        # We will use a custom apply or simplified logic.
        # For ML, "Last Shift" (Lag_1) and "Lag_2" is often enough to capture basic continuity.
        # To capture "5 days worked", we definitely need features up to Lag 5.
        # Let's derive 'Streak' from Lags for efficiency (avoiding slow python loops).
        
        # Work Streak: How many previous days were > 0 (Work)
        # We look at Lag_1..Lag_7.
        # If Lag_1=Work, Streak>=1. If Lag_1=Work & Lag_2=Work, Streak>=2...
        
        # Simple heuristic feature: specific "Streak" columns
        # Calculate streaks using comparison of Lags
        
        df['Rolling_Work_Streak'] = 0
        df['Rolling_WO_Streak'] = 0
        
        # Approximate streak using simple logic on lags (Vectorized)
        # This is strictly "past" streak based on lags, so no data leakage
        
        # Boolean masks for work (1 or 2) and WO (0)
        is_work_lags = [ (df[f'Lag_{i}'] > 0) for i in range(1, 8) ]
        is_wo_lags = [ (df[f'Lag_{i}'] == 0) for i in range(1, 8) ]
        
        # Sum consecutive
        # This is a bit rough, exact streaks are better computed by a rolling window
        # But for RF, just knowing Lags is often sufficient.
        # Let's add explicit "Consecutive_Work_Lag" feature? 
        # Actually, let's stick to Lags 1-7. Random Forest can learn "If Lag1=1 AND Lag2=1 ... then P(WO) is high".
        # We will Add "Workload_7d": Sum of shifts in last 7 days
        
        df['Workload_7d'] = df[[f'Lag_{i}' for i in range(1, 8)]].apply(lambda x: (x > 0).sum(), axis=1)
        
        # Consec WOs (just based on lags)
        # If Lag1=0, +1. If Lag1=0 and Lag2=0, +1...
        # We can perform a cumulative check
        c_wo = (df['Lag_1'] == 0).astype(int)
        for i in range(2, 8):
            c_wo += ((df[f'Lag_{i}'] == 0) & (c_wo == i-1)).astype(int)
        df['Recent_WO_Streak'] = c_wo
        
        c_work = (df['Lag_1'] > 0).astype(int)
        for i in range(2, 8):
            c_work += ((df[f'Lag_{i}'] > 0) & (c_work == i-1)).astype(int)
        df['Recent_Work_Streak'] = c_work

        return df.dropna() # Drop rows where we don't have full lag history? 
                           # Actually for generation we might have partial. 
                           # But for training, dropping nulls (first 7 days) is cleaner.
