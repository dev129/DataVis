import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Create a sample DataFrame
data = np.random.rand(10, 10)
df = pd.DataFrame(data, columns=[f'col_{i}' for i in range(10)])
df
# Calculate the correlation matrix (if desired)
correlation_matrix = df.corr()
fig, ax = plt.subplots() # Create a Matplotlib figure and axes
sns.heatmap(df, annot=True, ax=ax) # Generate heatmap
ax.set_title("My Heatmap")
# Create the heatmap

st.pyplot(fig)
