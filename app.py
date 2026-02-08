
import streamlit as st
import pandas as pd
import calendar
import io
import datetime
import time

# Modules
from predictor import RosterPredictor
from optimizer import RosterOptimizer
from replacement import ReplacementEngine

# --- CONFIG ---
st.set_page_config(page_title="FC Roster Command AI", page_icon="🤖", layout="wide")

# --- STATE ---
if 'predictor' not in st.session_state:
    st.session_state.predictor = RosterPredictor()
if 'optimizer' not in st.session_state:
    st.session_state.optimizer = RosterOptimizer()
if 'replacer' not in st.session_state:
    st.session_state.replacer = ReplacementEngine()
if 'roster_df' not in st.session_state:
    st.session_state.roster_df = None
if 'history_df' not in st.session_state:
    st.session_state.history_df = None

# --- HELPERS ---
def to_excel(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Roster')
        workbook = writer.book
        worksheet = writer.sheets['Roster']
        
        # Formats
        fmt_day = workbook.add_format({'bg_color': '#FFD700', 'font_color': '#000000'})
        fmt_night = workbook.add_format({'bg_color': '#4682B4', 'font_color': '#FFFFFF'})
        fmt_wo = workbook.add_format({'bg_color': '#FF4B4B', 'font_color': '#FFFFFF'})
        
        nrow, ncol = df.shape
        worksheet.conditional_format(1, 0, nrow, ncol-1, {'type': 'text', 'criteria': 'containing', 'value': 'Day', 'format': fmt_day})
        worksheet.conditional_format(1, 0, nrow, ncol-1, {'type': 'text', 'criteria': 'containing', 'value': 'Night', 'format': fmt_night})
        worksheet.conditional_format(1, 0, nrow, ncol-1, {'type': 'text', 'criteria': 'containing', 'value': 'WO', 'format': fmt_wo})
        worksheet.set_column(0, ncol-1, 12)
    return output.getvalue()

def color_grid(val):
    val = str(val)
    if 'Day' in val: return 'background-color: #FFD700; color: black'
    if 'Night' in val: return 'background-color: #4682B4; color: white'
    if 'WO' in val: return 'background-color: #FF4B4B; color: white'
    return ''

# --- UI ---
st.title("🤖 FC Roster Command: Hybrid AI")
st.markdown("### Machine Learning + Constraint Optimization Engine")

tabs = st.tabs(["🧠 Model Training", "🚀 Generate Roster", "🔄 Replacement Tool"])

# 1. TRAINING
with tabs[0]:
    st.header("Step 1: Train the AI")
    uploaded_file = st.file_uploader("Upload Historical Data (Excel/CSV)", type=['xlsx', 'csv'], key='train_up')
    
    if uploaded_file:
        if st.button("Train Model"):
            with st.status("Training Pipeline...", expanded=True) as status:
                # Load
                status.write("Loading data...")
                # We use FeatureEngineer inside Predictor
                
                # We need to load raw DF first to pass to train
                # Actually predictor.train takes raw df? No, predictor.fe.load_data takes source.
                # Let's use the fe loader
                raw_df, error = st.session_state.predictor.fe.load_data(uploaded_file)
                
                if error:
                    status.update(label="Error Loading Data", state="error")
                    st.error(error)
                else:
                    status.write(f"Loaded {len(raw_df)} samples. Engineering features...")
                    
                    # Train
                    score, df_long_processed = st.session_state.predictor.train(raw_df)
                    
                    # Store processed data for Context (ML)
                    st.session_state.history_df = df_long_processed
                    # Store RAW data for Metadata/Order (Export)
                    st.session_state.raw_history_df = raw_df
                    
                    status.write("Training Random Forest Classifier...")
                    status.update(label="Training Complete", state="complete")
                    
                    st.success(f"Model Trained! Accuracy Score: {score:.2%}")

# 2. GENERATION
with tabs[1]:
    st.header("Step 2: Generate Roster")
    
    col1, col2 = st.columns(2)
    with col1:
        target_month = st.selectbox("Target Month", list(calendar.month_name)[1:], index=2)
        target_year = st.number_input("Year", 2025, 2030, 2026)
        
    if st.button("Generate Roster", type="primary"):
        if not st.session_state.predictor.is_trained:
            st.error("Please train the model first!")
        else:
            month_idx = list(calendar.month_name).index(target_month)
            num_days = calendar.monthrange(target_year, month_idx)[1]
            
            with st.status("Hybrid Generation Pipeline...", expanded=True) as status:
                # 0. Infer Headcount Targets
                status.write("📊 Inferring Headcount Patterns from History...")
                hist = st.session_state.history_df
                
                # Check if Wide or Long format
                if 'Shift' in hist.columns and 'Date' in hist.columns:
                    # Long Format (Expected)
                    # Calculate daily counts
                    daily_counts = hist.groupby('Date')['Shift'].value_counts().unstack(fill_value=0)
                    
                    # Get averages
                    if 'Day' in daily_counts.columns:
                        avg_day = int(daily_counts['Day'].mean())
                    else:
                        avg_day = 143 # Fallback if no Day shifts found
                        
                    if 'Night' in daily_counts.columns:
                        avg_night = int(daily_counts['Night'].mean())
                    else:
                        avg_night = 120 # Fallback
                        
                else:
                    # Fallback for Wide Format (Legacy safety)
                    day_counts = []
                    night_counts = []
                    for col in hist.columns:
                        vals = hist[col].astype(str).str.lower()
                        d_c = vals.str.contains('day').sum()
                        n_c = vals.str.contains('night').sum()
                        if d_c > 0 or n_c > 0:
                            day_counts.append(d_c)
                            night_counts.append(n_c)
                    
                    if day_counts:
                        avg_day = int(sum(day_counts) / len(day_counts))
                        avg_night = int(sum(night_counts) / len(night_counts))
                    else:
                        avg_day = 143
                        avg_night = 120
                    
                status.write(f"Inferred Targets: ~{avg_day} Day, ~{avg_night} Night")

                # 1. ML Prediction
                status.write("🤖 Running ML Inference (Probabilities)...")
                
                # Progress Bar
                progress_bar = status.progress(0)
                def update_progress(p):
                    progress_bar.progress(min(p, 1.0))
                
                try:
                    preds_df = st.session_state.predictor.predict_next_month(
                        st.session_state.history_df, target_year, month_idx, num_days,
                        progress_callback=update_progress
                    )
                    status.write("Predictions generated. Feeding to Optimizer...")
                except Exception as e:
                    st.error(f"ML Error: {str(e)}")
                    status.update(state="error")
                    st.stop()
                
                # 2. Optimization
                status.write("📐 Solving Constraints (OR-Tools)...")
                # Update targets
                st.session_state.optimizer.target_day = avg_day
                st.session_state.optimizer.target_night = avg_night
                
                # Use RAW history if available (preserves order), else processed
                hist_for_opt = st.session_state.get('raw_history_df', st.session_state.history_df)
                
                final_df, opt_err = st.session_state.optimizer.optimize(
                    preds_df, hist_for_opt, target_year, month_idx
                )
                
                if opt_err:
                    st.error(opt_err)
                    status.update(state="error")
                else:
                    st.session_state.roster_df = final_df
                    status.update(label="Roster Generated!", state="complete")
                    
    if st.session_state.roster_df is not None:
        st.divider()
        st.subheader(f"Roster Preview: {target_month} {target_year}")
        st.dataframe(st.session_state.roster_df.style.applymap(color_grid), use_container_width=True)
        
        excel_data = to_excel(st.session_state.roster_df)
        st.download_button("Download Excel", excel_data, f"AI_Roster_{target_month}_{target_year}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# 3. REPLACEMENT
with tabs[2]:
    st.header("🔄 Min-Ripple Replacement")
    
    if st.session_state.roster_df is None:
        st.info("Please generate a roster first.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            r_date = st.date_input("Absent Date", datetime.date(2026, 3, 1))
        with c2:
            r_shift = st.selectbox("Shift Needed", ["Day", "Night"])
            
        if st.button("Find Substitutes"):
            date_str = str(r_date)
            subs, err = st.session_state.replacer.find_substitutes(
                st.session_state.roster_df, date_str, r_shift
            )
            
            if err:
                st.error(err)
            else:
                st.success(f"Found {len(subs)} candidates.")
                st.dataframe(subs, use_container_width=True)
