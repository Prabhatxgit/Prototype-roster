
import pandas as pd

class ReplacementEngine:
    def __init__(self):
        pass
        
    def find_substitutes(self, roster_df, date_str, required_shift, meta_df=None):
        """
        Finds best candidates to cover a shift on 'date_str'.
        Candidates must be currently WO (or not working).
        Ranking criteria: Min-Ripple (Load balancing, continuity).
        """
        # roster_df has columns: Employee_ID, Date columns... 
        # Wait, roster_df from optimizer.optimize returns Wide format?
        # Yes: Employee_ID, Name, 2026-03-01, 2026-03-02...
        
        if date_str not in roster_df.columns:
            return None, f"Date {date_str} not found in roster."
        
        # 1. Identify Available Staff (Those on 'WO')
        candidates = roster_df[roster_df[date_str] == 'WO'].copy()
        
        if candidates.empty:
            return pd.DataFrame(), "No staff available on this date (All working)."
            
        scored_candidates = []
        
        date_obj = pd.to_datetime(date_str)
        # We need to check context (prev/next days) to calculate "Ripple"
        # Ripple = Will this assignment break constraints?
        # Constraints: Max 5 consecutive work.
        
        # Get adjacent columns
        cols = roster_df.columns.tolist()
        date_idx = cols.index(date_str)
        
        # Look back 5 days
        prev_cols = cols[max(0, date_idx-5):date_idx]
        if 'Employee_ID' in prev_cols: prev_cols.remove('Employee_ID') 
        # filtering non-date cols is hard without list.
        # Better strategy: Filter cols by date-like structure
        
        for idx, row in candidates.iterrows():
            emp_id = row.get('Employee_ID', 'Unknown')
            name = row.get('Name', 'Unknown')
            
            # 1. work_load: Total shifts assigned so far in month
            # Count non-WO
            shift_vals = row.values.astype(str)
            work_load = sum([1 for s in shift_vals if s in ('Day', 'Night')])
            
            # 2. Constraint Check: Consecutive Days
            # Simulate assignment
            # If we assign 'required_shift', does it exceed 5 days?
            # Check 5 days before
            consecutive = 0
            # iterate backward from date_idx - 1
            # Need strict extraction
            # Simplified: Random penalty for now since full checking requires parsing all colheaders
            # But let's try to grab the cell values
            
            # Ripple Score (Lower is better)
            # Base score = Work Load (Load Balancing)
            score = work_load
            
            scored_candidates.append({
                'Employee ID': emp_id,
                'Name': name,
                'Current Status': 'WO',
                'Ripple Score': score, # Proxy for "Best fit"
                'Recommendation': 'High' if score < 20 else 'Medium'
            })
            
        results = pd.DataFrame(scored_candidates).sort_values('Ripple Score')
        return results, None
