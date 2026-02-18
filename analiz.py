import pandas as pd


f_lora = './evaluation_results_lora.csv'
f_zero = './evaluation_results_zero.csv'

df_zero = pd.read_csv(f_zero, names=['true', 'pred', 'acc', 'L'])
df_lora = pd.read_csv(f_lora, names=['true', 'pred', 'acc', 'L'])

df_zero['L'] = df_zero['L'].astype('int')
df_lora['L'] = df_lora['L'].astype('int')


print('Без обучения\n', df_zero['acc'].value_counts(normalize=True), round(df_zero['L'].aggregate('mean'),2 ))
print('C обучением\n', df_lora['acc'].value_counts(normalize=True), round(df_lora['L'].aggregate('mean'),2 ))


pass