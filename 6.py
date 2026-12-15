import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import normaltest

# 3
dataset = pd.read_csv('data_science_job.csv')
print(dataset[:5])
print(dataset[-5:])
print(dataset.info())
print(dataset.describe())
dataset = dataset.drop_duplicates()

# 4
dataset = dataset.rename(columns={'job_title': 'job_name'})
print(dataset)

# 5
plt.figure(figsize=(8, 6))
plt.hist(dataset['salary_in_usd'], bins=30, color='steelblue', edgecolor='black')
plt.title('Гистограмма распределения зарплаты')
plt.xlabel('Зарплата в USD')
plt.ylabel('Количество вакансий')
plt.savefig('hist_salary_in_usd.png')
plt.show()

plt.figure(figsize=(8, 6))
plt.boxplot(dataset['salary_in_usd'])
plt.title('Ящик с усами для распределения зарплаты')
plt.ylabel('Зарплата в USD')
plt.savefig('box_salary_in_usd.png')
plt.show()

exp = dataset.groupby('experience_level').size()
plt.figure(figsize=(8, 6))
plt.pie(exp, labels=exp.index, autopct='%1.1f%%')
plt.title('Распределение вакансий по уровню опыта')
plt.savefig('pie_experience_level.png')
plt.show()

numeric = dataset.select_dtypes(include=np.number)
corr = numeric.corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True)
plt.title('Тепловая карта корреляции числовых признаков')
plt.savefig('heatmap_corr.png')
plt.show()

plt.figure(figsize=(8, 6))
sns.countplot(data=dataset, x='experience_level', hue='work_setting')
plt.title('Количество вакансий по уровню опыта и формату работы')
plt.xlabel('Уровень опыта')
plt.ylabel('Количество вакансий')
plt.savefig('countplot_experience_work_setting.png')
plt.show()

# 6
print(dataset.isna().sum())

for column in dataset.columns:
    if not dataset[column].isna().any():
        continue

    if pd.api.types.is_integer_dtype(dataset[column]):
        fill_value = dataset[column].median()
    elif pd.api.types.is_float_dtype(dataset[column]):
        fill_value = dataset[column].mean()
    else:
        fill_value = dataset[column].mode()[0]

    dataset[column] = dataset[column].fillna(fill_value)

print(dataset.isna().sum())

# 7
salary_sample = dataset['salary_in_usd'][:200]
stat, p_value = normaltest(salary_sample)
print(f'normaltest для salary_in_usd: статистика = {stat}, p-value = {p_value}')
print(f'Распределение нормально: {p_value > 0.05}')

# 8
categorical = dataset.select_dtypes(include=['object', 'string']).columns
dataset = pd.get_dummies(dataset, columns=categorical)
print(dataset.head())

# 9
dataset.to_csv('data_science_job_preprocessed.csv', index=False)
print('Датасет сохранён в data_science_job_preprocessed.csv')
