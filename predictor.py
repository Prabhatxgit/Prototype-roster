
import pandas as pd
import numpy as np
import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from features import FeatureEngineer

class RosterPredictor:
    def __init__(self):
        self.fe = FeatureEngineer()
        self.model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        self.le_shift = LabelEncoder()
        self.is_trained = False
        
    def train(self, raw_df):
        """Feature Engineering + Training"""
        print("Preprocessing & Feature Engineering...")
        
        # 1. Preprocess (Wide -> Long)
        # Check if already long?
        if 'Date' not in raw_df.columns or 'Shift' not in raw_df.columns:
            df_long, result = self.fe.preprocess(raw_df)
            if df_long is None:
                raise ValueError(f"Preprocessing failed: {result}")
            id_col = result
        else:
            df_long = raw_df
            id_col = next((c for c in df_long.columns if 'ID' in c or 'Employee' in c), 'Employee ID')
        
        # Add Features
        df_train = self.fe.add_features(df_long, id_col)
        
        # Prepare X, y
        feature_cols = [c for c in df_train.columns if c.startswith('Lag_') or c in 
                        ['DayOfWeek', 'WeekOfMonth', 'IsWeekend', 'Workload_7d', 
                         'Recent_WO_Streak', 'Recent_Work_Streak']]
        
        X = df_train[feature_cols]
        y = df_train['Shift_Enc']
        
        print(f"Training Model on {len(X)} samples...")
        self.model.fit(X, y)
        self.is_trained = True
        self.feature_cols = feature_cols
        print("Training Complete.")
        return self.model.score(X, y), df_long

    def predict_next_month(self, history_df, year, month, days_to_predict, progress_callback=None):
        """
        Iterative Prediction using Numpy optimization.
        """
        if not self.is_trained:
            raise Exception("Model not trained!")
            
        id_col = next((c for c in history_df.columns if 'ID' in c or 'Employee' in c), 'Employee ID')
        
        employees = history_df[id_col].unique()
        num_employees = len(employees)
        
        import calendar
        start_date = datetime.date(year, month, 1)
        dates = [start_date + datetime.timedelta(days=d) for d in range(days_to_predict)]
        
        # Pre-calculate Date features (Static)
        # We need to maintain column order exactly as trained
        # self.feature_cols contains the list.
        
        # Identify indices for feature construction
        # Cols: Lag_1..Lag_7, DayOfWeek, WeekOfMonth, IsWeekend, Workload_7d, Recent_WO_Streak, Recent_Work_Streak
        
        # Convert model features to index map
        feat_idx = {c: i for i, c in enumerate(self.feature_cols)}
        n_features = len(self.feature_cols)
        
        # Static vectors for dates
        date_feats = []
        for d in dates:
            day_of_week = d.weekday()
            week_of_month = (d.day - 1) // 7 + 1
            is_weekend = 1 if day_of_week >= 5 else 0
            date_feats.append({
                'DayOfWeek': day_of_week,
                'WeekOfMonth': week_of_month,
                'IsWeekend': is_weekend
            })
            
        print(f"Generating Predictions for {num_employees} employees (Optimized)...")
        
        predictions = []
        
        # Buffer for input [1, n_features]
        X_buffer = np.zeros((1, n_features), dtype=np.float32)
        
        for i, emp in enumerate(employees):
            # Update Progress every 10 employees
            if progress_callback and i % 10 == 0:
                progress_callback(i / num_employees)
                
            # Get Context (Last 7 days)
            emp_history = history_df[history_df[id_col] == emp].sort_values('Date').tail(7)
            
            # Initial Lags [Lag_7 ... Lag_1]
            if len(emp_history) < 7:
                 # Pad with 0 (WO)
                 pad = [0] * (7 - len(emp_history))
                 current_vals = pad + emp_history['Shift_Enc'].astype(int).tolist()
            else:
                 current_vals = emp_history['Shift_Enc'].astype(int).tolist()
            
            # current_vals is length 7.
            # current_vals[-1] is Lag_1, current_vals[-7] is Lag_7
            
            emp_preds = []
            
            # Rolling buffer for lags
            lags_buffer = list(current_vals) # size 7
            
            for d_idx, d_obj in enumerate(dates):
                # 1. Fill Buffer
                # Lags
                for k in range(1, 8):
                    # Lag_k corresponds to lags_buffer[-k]
                    if f'Lag_{k}' in feat_idx:
                        X_buffer[0, feat_idx[f'Lag_{k}']] = lags_buffer[-k]
                        
                # Date Features
                d_f = date_feats[d_idx]
                if 'DayOfWeek' in feat_idx: X_buffer[0, feat_idx['DayOfWeek']] = d_f['DayOfWeek']
                if 'WeekOfMonth' in feat_idx: X_buffer[0, feat_idx['WeekOfMonth']] = d_f['WeekOfMonth']
                if 'IsWeekend' in feat_idx: X_buffer[0, feat_idx['IsWeekend']] = d_f['IsWeekend']
                
                # Rolling Stats (Heavy calculation?)
                # Optimize:
                # Workload_7d: sum > 0
                arr_lags = np.array(lags_buffer)
                workload = np.sum(arr_lags > 0)
                if 'Workload_7d' in feat_idx: X_buffer[0, feat_idx['Workload_7d']] = workload
                
                # Streaks (Iterate backwards)
                # JIT or Cython would be better, but simple loop on 7 items is fine
                if 'Recent_WO_Streak' in feat_idx:
                    s = 0
                    for v in reversed(lags_buffer):
                        if v == 0: s += 1
                        else: break
                    X_buffer[0, feat_idx['Recent_WO_Streak']] = s
                    
                if 'Recent_Work_Streak' in feat_idx:
                    s = 0
                    for v in reversed(lags_buffer):
                        if v > 0: s += 1
                        else: break
                    X_buffer[0, feat_idx['Recent_Work_Streak']] = s
                
                # 2. Predict
                # sklearn predict_proba is usually the bottleneck now, but much faster than DataFrame creation
                probs = self.model.predict_proba(X_buffer)[0]
                
                # Handle output
                # classes are [0, 1, 2] usually
                p0 = probs[0] if len(probs) > 0 else 0
                p1 = probs[1] if len(probs) > 1 else 0
                p2 = probs[2] if len(probs) > 2 else 0
                
                pred_class = np.argmax(probs)
                
                emp_preds.append({
                    'Employee_ID': emp,
                    'Date': d_obj,
                    'Prob_WO': p0,
                    'Prob_Day': p1,
                    'Prob_Night': p2,
                    'ML_Suggestion': pred_class
                })
                
                # Update Lags
                lags_buffer.pop(0)
                lags_buffer.append(pred_class)
                
            predictions.extend(emp_preds)
            
        return pd.DataFrame(predictions)
