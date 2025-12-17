import pandas as pd
import seaborn as sns

df = sns.load_dataset("penguins")
df.head()  

df = df.dropna()
y = df["species"]
X = df.drop(columns=["species"])
print(X.dtypes)


