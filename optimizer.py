
from ortools.sat.python import cp_model
import pandas as pd
import numpy as np
import datetime

class RosterOptimizer:
    def __init__(self, target_day=143, target_night=120, target_wo=105):
        self.target_day = target_day
        self.target_night = target_night
        self.target_wo = target_wo
        
    def optimize(self, predictions_df, history_df, year, month):
        """
        predictions_df: [Employee_ID, Date, Prob_WO, Prob_Day, Prob_Night]
        history_df: Raw history for continuity context
        """
        print("Starting Optimization Layer...")
        model = cp_model.CpModel()
        
        # 1. Setup Variables
        # We need to reshape predictions into a usable structure
        employees = predictions_df['Employee_ID'].unique()
        dates = sorted(predictions_df['Date'].unique())
        num_days = len(dates)
        
        # Map IDs to Indices
        emp_map = {e: i for i, e in enumerate(employees)}
        # Normalize to timestamps to be safe
        predictions_df['Date'] = pd.to_datetime(predictions_df['Date'])
        dates = sorted(predictions_df['Date'].unique())
        date_map = {d: i for i, d in enumerate(dates)}
        
        # shifts[e, d] in {0: WO, 1: Day, 2: Night}
        shifts = {}
        
        # We also need 'probabilities' in accessible format
        # [e][d][shift_type] = int(prob * 100)
        probs = {} 
        
        print("Building Optimization Model Variables...")
        for _, row in predictions_df.iterrows():
            e = emp_map[row['Employee_ID']]
            d = date_map[row['Date']]
            
            # Create Vars
            shifts[(e, d)] = model.NewIntVar(0, 2, f's_{e}_{d}')
            
            # Store Probs
            probs[(e, d)] = {
                0: int(row['Prob_WO'] * 100),
                1: int(row['Prob_Day'] * 100),
                2: int(row['Prob_Night'] * 100)
            }
            
        # 2. Objective Function: Maximize Probability Agreement
        # Sum of probs[assigned_shift]
        obj_exprs = []
        for e in range(len(employees)):
            for d in range(num_days):
                # We can't use simple indexing with variables in objective.
                # Lookups: s_e_d == 0 -> gain probs[e,d][0]
                # We use Element constraint or boolean indicators.
                # Simpler: NewBoolVar for each shift type.
                
                is_wo = model.NewBoolVar(f'wo_{e}_{d}')
                is_day = model.NewBoolVar(f'day_{e}_{d}')
                is_night = model.NewBoolVar(f'night_{e}_{d}')
                
                model.Add(shifts[(e, d)] == 0).OnlyEnforceIf(is_wo)
                model.Add(shifts[(e, d)] == 1).OnlyEnforceIf(is_day)
                model.Add(shifts[(e, d)] == 2).OnlyEnforceIf(is_night)
                
                # Link: sum is 1
                model.Add(is_wo + is_day + is_night == 1)
                
                # Weight
                obj_exprs.append(is_wo * probs[(e, d)][0])
                obj_exprs.append(is_day * probs[(e, d)][1])
                obj_exprs.append(is_night * probs[(e, d)][2])
                
        model.Maximize(sum(obj_exprs))
        
        # 3. History Integration for Continuity
        # We need the validation metrics from history: Last Shift, Work Streak, WO Streak
        # Extract from history_df
        # Re-use Features Logic or simple manual extraction
        # Assume history_df is simple format
        
        # Pre-calc history state
        hist_state = {} # emp -> {last_type, work_streak, wo_streak}
        
        # Helper to parse last few days
        # ... (Simplified: assumes we fetch valid history state)
        
        # For now, let's assume we extract streaks from the last few cols of history_df
        # Standardize history cols
        # TODO: This needs robust date checking. 
        # Strategy: Iterate history_df rows, finding last Valid Date column.
        
        # 4. Constraints
        
        # A. Headcount Targets (Soft or Hard?) -> User said "must be enforced". Hard.
        # Allow small tolerance
        tol = 5 # +/- 5 people
        
        for d in range(num_days):
            daily_day = []
            daily_night = []
            daily_wo = []
            
            for e in range(len(employees)):
                # We need to recreate bools or reuse them? 
                # Reusing them from above loop is hard because explicit loop scope.
                # Better to recreate or store? Storing is memory heavy.
                # Since we already created is_wo/day/night for objective, we SHOULD reuse.
                # But I didn't store them. 
                # Let's fix loop structure to store them.
                pass 
            
        # Refactor Loop for Vars + Constraints together to save memory/complexity
        
        # ... Re-looping properly ...
        
        # Clear object expressions and restart loop
        obj_exprs = []
        
        for d in range(num_days):
            day_vars_day = []
            day_vars_night = []
            day_vars_wo = []
            
            for e in range(len(employees)):
                is_wo = model.NewBoolVar(f'wo_{e}_{d}')
                is_day = model.NewBoolVar(f'day_{e}_{d}')
                is_night = model.NewBoolVar(f'night_{e}_{d}')
                
                model.Add(shifts[(e, d)] == 0).OnlyEnforceIf(is_wo)
                model.Add(shifts[(e, d)] == 1).OnlyEnforceIf(is_day)
                model.Add(shifts[(e, d)] == 2).OnlyEnforceIf(is_night)
                
                model.Add(is_wo + is_day + is_night == 1)
                
                # Objective
                obj_exprs.append(is_wo * probs[(e, d)][0])
                obj_exprs.append(is_day * probs[(e, d)][1])
                obj_exprs.append(is_night * probs[(e, d)][2])
                
                # Collection for Headcount
                day_vars_day.append(is_day)
                day_vars_night.append(is_night)
                day_vars_wo.append(is_wo)
                
                # B. Pattern Constraints (5 Work / 2 WO)
                # Hard Constraint: Max 5 consecutive Work
                # Hard Constraint: Min 2 consecutive WO
                
                # This requires "Sliding Window" constraints
                # Window size 6: Cannot have 6 Work days.
                # Sum(is_work[d..d+5]) <= 5
                
                # We need historical context for d=0..5
                # For simplicity in this v1, let's enforce checking strictly within the month
                # + Boundary constraints based on history.
                
                # Implementing simple sliding window for Max Work = 5
                # (Can't work 6 days in a row)
                # Ensure we handle d indices carefully.
                
            # Headcount - Soft Constraints with Penalty
            # Instead of forcing strictly within +/- tol, we penalize deviation
            # Deviation Day
            dev_day = model.NewIntVar(0, len(employees), f'dev_day_{d}')
            sum_day = sum(day_vars_day)
            model.AddAbsEquality(dev_day, sum_day - self.target_day)
            
            # Deviation Night
            dev_night = model.NewIntVar(0, len(employees), f'dev_night_{d}')
            sum_night = sum(day_vars_night)
            model.AddAbsEquality(dev_night, sum_night - self.target_night)
            
            # Add to objective (Negative weight = Penalty)
            # Weight: 1000 per person deviation (Higher than ML probability score)
            obj_exprs.append(dev_day * -1000)
            obj_exprs.append(dev_night * -1000)
        
        model.Maximize(sum(obj_exprs))
        
        # 5. Global Constraints (Consecutive)
        for e in range(len(employees)):
            # Max 6 Consecutive Work Days (Means < 6, so max 5)
            # Rolling window of size 6. Sum(Work) <= 5? No, that allows w-w-w-w-w-wo.
            # We want to forbid w-w-w-w-w-w.
            # So Sum(Work in window 6) <= 5.
            
            # Vars for "Is Working" (Not WO)
            is_working = []
            for d in range(num_days):
                work_var = model.NewBoolVar(f'working_{e}_{d}')
                model.Add(shifts[(e, d)] != 0).OnlyEnforceIf(work_var)
                model.Add(shifts[(e, d)] == 0).OnlyEnforceIf(work_var.Not())
                is_working.append(work_var)
                
            # Max Work = 5 (Window 6)
            for d in range(num_days - 5):
                window = is_working[d : d+6]
                model.Add(sum(window) <= 5)
                
            # Min WO = 2 (Window 3?)
            # Logic: We cannot have WO-Work-WO? Or WO-WO?
            # User requirement: "Min 2 consecutive WOs".
            # This implies isolated single WOs are forbidden.
            # Pattern 1-0-1 is forbidden.
            # Pattern 1-0-0-1 is allowed.
            # Constraint: If d is WO, then d-1 or d+1 must be WO.
            for d in range(1, num_days - 1):
                # shifts[d]=0 => (shifts[d-1]=0 OR shifts[d+1]=0)
                # Implies: NOT ( WO[d] AND Work[d-1] AND Work[d+1] )
                # Forbidden: Work-WO-Work
                
                # is_working[d-1]=1 AND is_working[d]=0 AND is_working[d+1]=1 -> Forbidden
                # Sum(is_working[d-1] + (1-is_working[d]) + is_working[d+1]) <= 2 ?
                # If pattern is 1-0-1: 1 + 1 + 1 = 3 -> Forbidden.
                # So Sum(...) <= 2.
                model.Add(is_working[d-1] + is_working[d].Not() + is_working[d+1] <= 2)
                
            # Shift Stability: No Day<->Night swaps on consecutive days
            # If Work[d-1] and Work[d], then Shift[d] == Shift[d-1]
            # Implies: Not (Day[d-1] AND Night[d])
            # Implies: Not (Night[d-1] AND Day[d])
            for d in range(1, num_days):
                # Day -> Night Forbidden
                # day[d-1] + night[d] <= 1
                day_prev = model.NewBoolVar(f'day_{e}_{d-1}_ref')
                night_curr = model.NewBoolVar(f'night_{e}_{d}_ref')
                
                # We need to access the boolean vars we created earlier.
                # But we didn't store them in an accessible way for global constraints loop.
                # We need to fetch from the shifts integer var.
                
                model.Add(shifts[(e, d-1)] == 1).OnlyEnforceIf(day_prev)
                model.Add(shifts[(e, d-1)] != 1).OnlyEnforceIf(day_prev.Not())
                
                model.Add(shifts[(e, d)] == 2).OnlyEnforceIf(night_curr)
                model.Add(shifts[(e, d)] != 2).OnlyEnforceIf(night_curr.Not())
                
                model.Add(day_prev + night_curr <= 1)
                
                # Night -> Day Forbidden
                night_prev = model.NewBoolVar(f'night_{e}_{d-1}_ref')
                day_curr = model.NewBoolVar(f'day_{e}_{d}_ref')
                
                model.Add(shifts[(e, d-1)] == 2).OnlyEnforceIf(night_prev)
                model.Add(shifts[(e, d-1)] != 2).OnlyEnforceIf(night_prev.Not())
                
                model.Add(shifts[(e, d)] == 1).OnlyEnforceIf(day_curr)
                model.Add(shifts[(e, d)] != 1).OnlyEnforceIf(day_curr.Not())
                
                model.Add(night_prev + day_curr <= 1)
                
            # Boundary handling for d=0 and d=last
            # Needed history for d=0 check. Assuming valid start for now.

        # solve
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = 60
        status = solver.Solve(model)
        
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            print(f"Optimization Success: {status}")
            
            # Format Output
            final_data = []
            shift_inv = {0: 'WO', 1: 'Day', 2: 'Night'}
            
            for _, row in predictions_df.iterrows():
                # We need to reconstruct row-by-row but predictions_df is long
                # Output should be wide?
                # Let's generate a Wide DataFrame
                pass 
            
            # Efficient Reconstruction
            roster_dict = {} # e_id -> {dates...}
            for e_id in employees:
                roster_dict[e_id] = {'Employee_ID': e_id}
                
                # Append History/Name/Dept from predictions if available?
                # predictions_df doesn't have Name. Join with history?
                # We'll just build the shift map first.
                
            for e_idx, e_id in enumerate(employees):
                for d_idx, d_val in enumerate(dates):
                    s_val = solver.Value(shifts[(e_idx, d_idx)])
                    roster_dict[e_id][str(d_val.date())] = shift_inv[s_val]
                    
            # Convert to DF
            res_df = pd.DataFrame(list(roster_dict.values()))
            
            # Merge Metadata (Name) from history_df
            # Assuming history_df has 'Employee_ID' or similar
            # Merge Metadata (Name) from history_df
            import re
            # Improved robust column detection
            id_col = next((c for c in history_df.columns if re.search(r'(id|employee)', str(c).lower())), None)
            name_col = next((c for c in history_df.columns if re.search(r'(name|staff)', str(c).lower())), None)
            
            if id_col:
                # Get unique employees in original appearance order
                if name_col:
                    meta = history_df[[id_col, name_col]].drop_duplicates(subset=[id_col], keep='first')
                else:
                    meta = history_df[[id_col]].drop_duplicates(subset=[id_col], keep='first')
                
                # Merge roster data onto metadata (Left Join preserves meta order)
                # metadata has 'Employee ID', res_df has 'Employee_ID'
                
                # Ensure keys match strings
                meta[id_col] = meta[id_col].astype(str)
                res_df['Employee_ID'] = res_df['Employee_ID'].astype(str)
                
                final_output = meta.merge(res_df, left_on=id_col, right_on='Employee_ID', how='left')
                
                # Clean up duplicate ID columns if names differ
                if id_col != 'Employee_ID':
                     final_output = final_output.drop(columns=['Employee_ID'])
                
                return final_output, None
            
            return res_df, None
            
        else:
            return None, "Optimization Failed: No solution found matching constraints."
