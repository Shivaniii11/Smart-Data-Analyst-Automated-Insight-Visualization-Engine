import matplotlib.pyplot as plt
import seaborn as sns

def plot_histogram(df, column):
    fig, ax = plt.subplots()
    df[column].hist(ax=ax)
    ax.set_title(f"Distribution of {column}")
    return fig

def plot_boxplot(df, column):
    fig, ax = plt.subplots()
    sns.boxplot(x=df[column], ax=ax)
    ax.set_title(f"Boxplot of {column}")
    return fig

def plot_correlation(df):
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True), annot=True, ax=ax)
    ax.set_title("Correlation Heatmap")
    return fig

def plot_bar(df, column):
    fig, ax = plt.subplots()
    df[column].value_counts().plot(kind='bar', ax=ax)
    ax.set_title(f"Top Categories in {column}")
    return fig

def plot_pairplot(df):
    fig = sns.pairplot(df.select_dtypes(include='number'))
    return fig