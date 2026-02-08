
import pandas as pd
from predictor import RosterPredictor
from optimizer import RosterOptimizer
import calendar

def test_pipeline():
    print("--- Starting Pipeline Test ---")
    
    # 1. Load Data
    print("[1] Loading Data...")
    file_path = "Inbound Rooster.xlsx" 
    predictor = RosterPredictor()
    # Mock file object logic or load locally
    raw_df = pd.read_excel(file_path)
    
    # 2. Train (This covers Preprocessing + Feature Engineering)
    print("[2] Training...")
    try:
        score, df_long = predictor.train(raw_df)
        print(f"    Training Success! Score: {score:.2f}")
        print(f"    Processed DF Shape: {df_long.shape}")
        if 'Date' not in df_long.columns:
            print("    ERROR: 'Date' column missing in processed DF!")
            return
    except Exception as e:
        print(f"    ERROR Training: {e}")
        import traceback
        traceback.print_exc()
        return

    # 3. Headcount Inference (Mimic App Logic)
    print("[3] Inferring Headcount...")
    hist = df_long
    daily_counts = hist.groupby('Date')['Shift'].value_counts().unstack(fill_value=0)
    avg_day = int(daily_counts['Day'].mean()) if 'Day' in daily_counts else 143
    avg_night = int(daily_counts['Night'].mean()) if 'Night' in daily_counts else 120
    print(f"    Inferred: Day={avg_day}, Night={avg_night}")

    # 4. Predict
    print("[4] Predicting Next Month...")
    target_year = 2026
    target_month = 3
    num_days = calendar.monthrange(target_year, target_month)[1]
    
    try:
        preds_df = predictor.predict_next_month(df_long, target_year, target_month, num_days)
        print(f"    Prediction Success! Shape: {preds_df.shape}")
        print(preds_df.head(1))
    except Exception as e:
        print(f"    ERROR Predicting: {e}")
        import traceback
        traceback.print_exc()
        return

    # 5. Optimize
    print("[5] Optimizing...")
    optimizer = RosterOptimizer(target_day=avg_day, target_night=avg_night)
    try:
        final_df, opt_err = optimizer.optimize(preds_df, df_long, target_year, target_month)
        if opt_err:
             print(f"    Optimization Error: {opt_err}")
        else:
             print(f"    Optimization Success! Result Shape: {final_df.shape}")
             print(final_df.head(1))
    except Exception as e:
        print(f"    ERROR Optimizing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
