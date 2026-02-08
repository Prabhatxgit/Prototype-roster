
import pandas as pd
import xlsxwriter
print(f"xlsxwriter version: {xlsxwriter.__version__}")
df = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
writer = pd.ExcelWriter('test_output.xlsx', engine='xlsxwriter')
df.to_excel(writer, sheet_name='Sheet1')
writer.close()
print("Excel file written successfully.")
