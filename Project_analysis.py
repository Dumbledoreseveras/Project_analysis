import numpy as np
import pandas as pd
import plotly.express as px
import plotly.io as pio
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import webbrowser
import os
from wordcloud import WordCloud
from datetime import datetime, timedelta
import pytz
from wordcloud import WordCloud, STOPWORDS
from nltk.corpus import stopwords
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt



nltk.download('stopwords')
nltk.download('vader_lexicon')

apps_df = pd.read_csv('/content/Play Store Data.csv')
reviews_df = pd.read_csv('/content/User Reviews.csv')




"""# 1. Generate a word cloud for the most frequent keywords found in 5-star reviews, but exclude common stopwords and app names. Additionally, filter the reviews to
include only those from apps in the "Health & Fitness" category.

"""
nltk.download('stopwords', quiet=True)

apps_df = apps_df.dropna(subset=['Rating'])
# Handle empty DataFrame before calculating mode
if not apps_df.empty:
    for column in apps_df.columns:
        # Check if column is not empty before calculating mode
        if not apps_df[column].empty:
            mode_value = apps_df[column].mode()
            # Check if mode() returned a value before accessing index 0
            if not mode_value.empty:
                apps_df[column].fillna(mode_value[0], inplace=True)
apps_df.drop_duplicates(inplace=True)
apps_df_rating = apps_df[apps_df['Rating']==5]
reviews_df.dropna(subset=['Translated_Review'], inplace=True)
# Handle empty DataFrame before calculating mode
if not apps_df.empty:
    for column in apps_df.columns:
         # Check if column is not empty before calculating mode
        if not apps_df[column].empty:
            mode_value = apps_df[column].mode()
            # Check if mode() returned a value before accessing index 0
            if not mode_value.empty:
                apps_df[column].fillna(mode_value[0], inplace=True)

apps_df['Last Updated'] = pd.to_datetime(apps_df['Last Updated'], errors = 'coerce')

reviews_df['Translated_Review'] = reviews_df['Translated_Review'].astype(str).str.replace(',','').str.replace('.','').str.replace('!','').str.replace('?','').str.replace(':','').astype(str)

apps_df_fitness = apps_df[apps_df['Category']=='Health & Fitness']

merged_df = reviews_df.merge(apps_df_fitness, on ='App', how='inner')

five_star = merged_df[merged_df['Rating'] == 5]['Translated_Review']
if five_star.empty:
    print("No 5-star reviews available for Health & Fitness apps.")
else:
    five_star_reviews = ' '.join(five_star)

    stop_words = set(stopwords.words('english')).union(STOPWORDS)
    stop_words = stop_words.union(set(apps_df_fitness['App'].str.lower()))

    wordcloud = WordCloud(
        width=800, height=400,
        background_color='white',
        stopwords=stop_words,
        min_font_size=10
    ).generate(five_star_reviews)

    wc_img = wordcloud.to_array()
    fig = px.imshow(wc_img)
    fig.update_layout(
        title="Word Cloud of 5-Star Reviews (Health & Fitness Apps)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )
    fig.show()

"""#2. Visualize the sentiment distribution (positive, neutral, negative) of user reviews using a stacked bar chart, segmented by rating groups (e.g., 1-2 stars, 3-4 stars,
4-5 stars). Include only apps with more than 1,000 reviews and group by the top 5 categories"""


nltk.download('vader_lexicon')
apps_df = pd.read_csv('/content/Play Store Data.csv')
reviews_df = pd.read_csv('/content/User Reviews.csv')
def clean_reviews(val):
    if isinstance(val, str):
        val = val.strip()
        if val.endswith('M'):
            return float(val.replace('M', '')) * 1_000_000
        elif val.endswith('k') or val.endswith('K'):
            return float(val.replace('k', '').replace('K', '')) * 1_000
    return float(val)

apps_df = apps_df.dropna(subset=['Reviews', 'Rating'])
apps_df['Reviews'] = apps_df['Reviews'].apply(clean_reviews).astype(int)
apps_df = apps_df[apps_df['Reviews'] > 1000]

# Handle empty DataFrame before calculating mode
if not apps_df.empty:
    for column in apps_df.columns:
         # Check if column is not empty before calculating mode
        if not apps_df[column].empty:
            mode_value = apps_df[column].mode()
            # Check if mode() returned a value before accessing index 0
            if not mode_value.empty:
                apps_df[column].fillna(mode_value[0], inplace=True)
apps_df.drop_duplicates(inplace=True)

top_categories = apps_df['Category'].value_counts().nlargest(5).index
apps_df = apps_df[apps_df['Category'].isin(top_categories)]

def rating_group(rating):
    if rating <= 2:
        return '1-2 stars'
    elif rating <= 4:
        return '3-4 stars'
    else:
        return '4-5 stars'

apps_df['rating_group'] = apps_df['Rating'].apply(rating_group)
sia = SentimentIntensityAnalyzer()

reviews_df['Sentiment_Score'] = reviews_df['Translated_Review'].apply(
    lambda x: sia.polarity_scores(str(x))['compound']
)

def sentiment_category(score):
    if score > 0.5:
        return 'Positive'
    elif score >= 0:
        return 'Neutral'
    else:
        return 'Negative'

reviews_df['Sentiment'] = reviews_df['Sentiment_Score'].apply(sentiment_category)
merged_df = pd.merge(apps_df, reviews_df, on='App', how='inner')
sentiment_distribution = (
    merged_df.groupby(['rating_group', 'Sentiment'])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

long_data = sentiment_distribution.melt(
    id_vars='rating_group', var_name='Sentiment', value_name='Reviews'
)

fig = px.bar(
    long_data,
    x='rating_group',
    y='Reviews',
    color='Sentiment',
    title='Sentiment Distribution by Rating Groups (Top 5 Categories)',
    labels={'rating_group': 'Rating Groups', 'Reviews': 'Number of Reviews'},
    text='Reviews'
)

fig.update_layout(
    barmode='stack',
    xaxis_title='Rating Groups',
    yaxis_title='Number of Reviews',
    legend_title='Sentiment',
    template='plotly_white'
)

fig.show()

"""#3. Create a scatter plot to visualize the relationship between revenue and the number of installs for paid apps only. Add a trendline to show the correlation and
color-code the points based on app categories."""

apps_df = apps_df[apps_df['Type'] == 'Paid']

apps_df['Installs'] = pd.to_numeric(apps_df['Installs'].astype(str).str.replace(',','').str.replace('+','').str.replace('Free', '0').astype(int), errors='coerce')
apps_df['Price'] = apps_df['Price'].astype(str).str.replace('$', '').str.replace('Everyone', '0').astype(float)

apps_df['Revenue'] = apps_df['Price']*apps_df['Installs']

fig = px.scatter(
    apps_df,
    x='Revenue',
    y='Installs',
    color='Category',
    trendline='ols',
    title='Revenue vs. Installs (Paid Apps)',
    labels= {
        'Revenue': 'Revenue',
        'Installs': 'Installs'
    }
)
fig.show()

"""#4. Use a grouped bar chart to compare the average rating and total review count for the top 10 app categories by number of installs. Filter out any categories where
the average rating is below 4.0 and size below 10 M and last update should be Jan month . this graph should work only between 3PM IST to 5 PM IST apart from that time
we should not show this graph in dashboard itself"""

def convert_size(size):
    if isinstance(size, str):
        size = size.strip()
        if size.endswith('M'):
            return float(size.replace('M', ''))
        elif size.endswith('K') or size.endswith('k'):
            return float(size.replace('K', '').replace('k', '')) / 1024
    return np.nan

apps_df['Size'] = apps_df['Size'].apply(convert_size)

apps_df['Installs'] = (
    apps_df['Installs'].astype(str)
    .str.replace(',', '')
    .str.replace('+', '')
    .str.replace('Free', '0')
)
apps_df['Installs'] = pd.to_numeric(apps_df['Installs'], errors='coerce')

apps_df['Reviews'] = (
    apps_df['Reviews'].astype(str)
    .str.replace('M', '000000')
    .str.replace('k', '000')
    .str.replace('K', '000')
)
apps_df['Reviews'] = pd.to_numeric(apps_df['Reviews'], errors='coerce')

apps_df['Last Updated'] = pd.to_datetime(apps_df['Last Updated'], errors='coerce')
apps_df['Month'] = apps_df['Last Updated'].dt.month

filter_apps_df = apps_df[
    (apps_df['Rating'] >= 4.0) &
    (apps_df['Size'] >= 10.0) &
    (apps_df['Month'] == 1)
]

time_zone_ist = pytz.timezone('Asia/Kolkata')
time = datetime.now(time_zone_ist)

if 15 <= time.hour < 17:
    installs_by_category = filter_apps_df.groupby('Category')['Installs'].sum().nlargest(10).index
    filtered_apps_df = filter_apps_df[filter_apps_df['Category'].isin(installs_by_category)]

    grouped_category = filtered_apps_df.groupby('Category')
    average_ratings = grouped_category['Rating'].mean()
    total_reviews = grouped_category['Reviews'].sum()

    category_stats = pd.DataFrame({
        'Category': average_ratings.index,
        'Average Rating': average_ratings.values,
        'Total Reviews': total_reviews.values
    })

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=category_stats['Category'],
        y=category_stats['Average Rating'],
        name='Average Rating',
        marker_color='skyblue',
        yaxis='y1'
    ))

    fig.add_trace(go.Bar(
        x=category_stats['Category'],
        y=category_stats['Total Reviews'],
        name='Total Reviews',
        marker_color='dodgerblue',
        yaxis='y2'
    ))

    fig.update_layout(
        title='Grouped Bar Chart: Average Rating and Total Reviews by Category',
        xaxis_title='Category',
        yaxis=dict(title='Average Rating', side='left', range=[0,5]),
        yaxis2=dict(title='Total Reviews', overlaying='y', side='right'),
        barmode='group',
        xaxis_tickangle=-45,
        template='plotly_white'
    )

    fig.show()
else:
    print('Graph not shown. Current time is outside 3 PM to 5 PM IST.')


"""#5. Create a dual-axis chart comparing the average installs and revenue for free vs. paid apps within the top 3 app categories.
Apply filters to exclude apps with fewer than 10,000 installs and revenue below $10,000 and android version should be more than 4.0 as well as size should be more than
15M and content rating should be Everyone and app name should not have more than 30 characters including space and special character .this graph should work only between
1 PM IST to 2 PM IST apart from that time we should not show this graph in dashboard itself"""

apps_df['Installs'] = (
    apps_df['Installs'].astype(str)
    .str.replace(',', '')
    .str.replace('+', '')
    .str.replace('Free', '0')
)
apps_df['Installs'] = pd.to_numeric(apps_df['Installs'], errors='coerce')

apps_df['Price'] = (
    apps_df['Price'].astype(str)
    .str.replace('$', '')
    .str.replace('Everyone', '0')
)
apps_df['Price'] = pd.to_numeric(apps_df['Price'], errors='coerce')

apps_df['Revenue'] = apps_df['Price'] * apps_df['Installs']

apps_df['Android Ver'] = pd.to_numeric(
    apps_df['Android Ver'].astype(str).str.extract(r'(\d+\.?\d*)', expand=False),
    errors='coerce'
)

def convert_size(size):
    if isinstance(size, str):
        size = size.strip()
        if size.endswith('M'):
            return float(size.replace('M', ''))
        elif size.endswith('K') or size.endswith('k'):
            return float(size.replace('K', '').replace('k', '')) / 1024
    return np.nan

apps_df['Size'] = apps_df['Size'].apply(convert_size)

apps_df = apps_df[
    (apps_df['Installs'] > 10000) &
    (apps_df['Revenue'] >= 10000) &
    (apps_df['Android Ver'] > 4.0) &
    (apps_df['Size'] > 15) &
    (apps_df['Content Rating'] == 'Everyone') &
    (apps_df['App'].str.len() <= 30)
]

top_categories = apps_df.groupby('Category')['Installs'].sum().nlargest(3).index
filtered_apps_df = apps_df[apps_df['Category'].isin(top_categories)]

grouped = filtered_apps_df.groupby(['Category', 'Type'])[['Installs', 'Revenue']].mean()
aggregate_data = grouped.unstack()

time_zone_ist = pytz.timezone('Asia/Kolkata')
time = datetime.now(time_zone_ist)

if 13 <= time.hour < 14:
    fig = go.Figure()

    if ('Installs', 'Free') in aggregate_data.columns:
        fig.add_trace(go.Bar(
            x=aggregate_data.index,
            y=aggregate_data[('Installs', 'Free')],
            name='Free Installs',
            marker_color='skyblue',
            yaxis='y1'
        ))
    if ('Installs', 'Paid') in aggregate_data.columns:
        fig.add_trace(go.Bar(
            x=aggregate_data.index,
            y=aggregate_data[('Installs', 'Paid')],
            name='Paid Installs',
            marker_color='dodgerblue',
            yaxis='y1'
        ))

    if ('Revenue', 'Free') in aggregate_data.columns:
        fig.add_trace(go.Scatter(
            x=aggregate_data.index,
            y=aggregate_data[('Revenue', 'Free')],
            name='Free Revenue',
            mode='lines+markers',
            line=dict(color='orange'),
            yaxis='y2'
        ))
    if ('Revenue', 'Paid') in aggregate_data.columns:
        fig.add_trace(go.Scatter(
            x=aggregate_data.index,
            y=aggregate_data[('Revenue', 'Paid')],
            name='Paid Revenue',
            mode='lines+markers',
            line=dict(color='red'),
            yaxis='y2'
        ))

    fig.update_layout(
        title='Dual-Axis Comparison of Installs and Revenue (Free vs Paid)',
        xaxis=dict(title='Category'),
        yaxis=dict(title='Average Installs', side='left'),
        yaxis2=dict(title='Average Revenue', overlaying='y', side='right'),
        barmode='group',
        template='plotly_white'
    )

    fig.show()
else:
    print("Graph not shown. Current time is outside 1 PM to 2 PM IST.")



"""#6. Create an interactive Choropleth map using Plotly to visualize global installs by Category.
Apply filters to show data for only the top 5 app categories and highlight category where the number of installs exceeds 1 million.
The app category should not start with the characters “A,” “C,” “G,” or “S.” This graph should work only between 6 PM IST and 8 PM IST;
apart from that time, we should not show it in the dashboard itself."""


apps_df['Installs'] = (
    apps_df['Installs'].astype(str)
    .str.replace(',', '', regex=False)
    .str.replace('+', '', regex=False)
    .str.replace('Free', '0', regex=False)
    .astype(int)
)

apps_df = apps_df[~apps_df['Category'].str.startswith(('A', 'C', 'G', 'S'), na=False)]

apps_df = apps_df[apps_df['Installs'] > 1_000_000]
top_categories = apps_df['Category'].value_counts().nlargest(5).index
installs_by_category = apps_df[apps_df['Category'].isin(top_categories)].copy()

installs_by_category['Country'] = 'India'
ist = pytz.timezone("Asia/Kolkata")
current_time_ist = datetime.now(ist)

if 18 <= current_time_ist.hour < 20:
    fig = px.choropleth(
        installs_by_category,
        locations="Country",
        locationmode="country names",
        color="Installs",
        hover_name="Category",
        title="Global Installs by Category (Top 5, >1M Installs)",
        color_continuous_scale="Viridis"
    )
    fig.show()
else:
    print("The Choropleth map is only available between 6 PM and 8 PM IST.")


"""#7.  Generate a heatmap to show the correlation matrix between installs, ratings, and review counts.
Filter the data to include only apps that have been updated within the last year and have at least 100,000 installs and reviews count should be more than 1k and genres
name should not be Starting with characters A , F , E , G , I , K . this graph should work only between 2 PM IST to 4 PM IST apart from that time we should not show this
graph in dashboard itself."""


apps_df['Installs'] = (
    apps_df['Installs'].astype(str)
    .str.replace(',', '', regex=False)
    .str.replace('+', '', regex=False)
    .str.replace('Free', '0', regex=False)
    .astype(int)
)

apps_df = apps_df.dropna(subset=['Rating'])

# Handle empty DataFrame before calculating mode
if not apps_df.empty:
    for column in apps_df.columns:
        # Check if column is not empty before calculating mode
        if not apps_df[column].empty:
            mode_value = apps_df[column].mode()
            # Check if mode() returned a value before accessing index 0
            if not mode_value.empty:
                apps_df[column].fillna(mode_value[0], inplace=True)


apps_df.drop_duplicates(inplace=True)

apps_df = apps_df.dropna(subset=['Reviews'])
apps_df['Reviews'] = (
    apps_df['Reviews'].astype(str)
    .str.replace('M', '', regex=False)
    .str.replace('k', '', regex=False)
    .astype(float)
    .astype(int)
)

apps_df['Last Updated'] = pd.to_datetime(apps_df['Last Updated'], errors='coerce')

one_year_ago = datetime.now() - timedelta(days=365)
apps_df = apps_df[apps_df['Last Updated'] >= one_year_ago]
apps_df = apps_df[(apps_df['Installs'] >= 100000) & (apps_df['Reviews'] >= 1000)]
apps_df = apps_df[~apps_df['Genres'].str.startswith(('A', 'F', 'E', 'G', 'I', 'K'), na=False)]
ist = pytz.timezone('Asia/Kolkata')
current_time_ist = datetime.now(ist)

if 14 <= current_time_ist.hour < 16:
    corr = apps_df[['Installs', 'Rating', 'Reviews']].corr()
    plt.figure(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap: Installs, Ratings, Reviews")
    plt.show()
else:
    print("Heatmap is only available between 2 PM and 4 PM IST.")

"""#8. Create a violin plot to visualize the distribution of ratings for each app category, but only include categories with more than 50 apps and app name should
contain letter “C” and exclude apps with fewer than 10 reviews and rating should be less 4.0. this graph should work only between 4 PM IST to 6 PM IST apart from that
time we should not show this graph in dashboard itself."""


apps_df['Reviews'] = pd.to_numeric(apps_df['Reviews'], errors='coerce')
apps_df['Rating'] = pd.to_numeric(apps_df['Rating'], errors='coerce')

filtered_df = apps_df[
    (apps_df['App'].str.contains('C', case=False, na=False)) &
    (apps_df['Reviews'] >= 10) &
    (apps_df['Rating'] < 4.0)
]

category_counts = filtered_df['Category'].value_counts()
valid_categories = category_counts[category_counts > 50].index
final_df = filtered_df[filtered_df['Category'].isin(valid_categories)].dropna(subset=['Rating'])

fig = px.violin(
    final_df,
    x='Category',
    y='Rating',
    box=True,
    points='all',
    title='Distribution of Ratings for App Categories (Filtered)',
    color='Category'
)
fig.update_layout(xaxis_title='App Category', yaxis_title='Rating')

ist = pytz.timezone('Asia/Kolkata')
current_time_ist = datetime.now(ist)

if 16 <= current_time_ist.hour < 18:
    if not final_df.empty:
        fig.show()
    else:
        print("No data available after filtering.")
else:
    if not final_df.empty:
        fig.write_html('violin_plot.html')
        print("Outside 4–6 PM IST. Plot saved as 'violin_plot.html'.")
    else:
        print("No data available after filtering.")

"""#9. Plot a bubble chart to analyze the relationship between app size (in MB) and average rating, with the bubble size representing the number of installs.
Include a filter to show only apps with a rating higher than 3.5 and that belong to the Game, Beauty ,business , commics , commication , Dating , Entertainment ,
social and event categories. Reviews should be greater than 500 and sentiment subjectivity should be more than 0.5 and Installs should be more than 50k as well as
this graph should work only between 5 PM IST to 7 PM IST apart from that time we should not show this graph in dashboard itself."""

merged_df = pd.merge(apps_df, reviews_df, on="App", how="inner")

def size_to_mb(size):
    if isinstance(size, str):
        size = size.strip().replace(',', '').replace('+', '')
        if 'M' in size:
            return float(size.replace('M', ''))
        elif 'k' in size:  # KB case
            return float(size.replace('k', '')) / 1024
        elif size.isdigit():  # bytes
            return float(size) / (1024 * 1024)
    return np.nan

merged_df['Size_MB'] = merged_df['Size'].apply(size_to_mb)

merged_df['Installs'] = merged_df['Installs'].replace('[+,]', '', regex=True)
merged_df['Installs'] = pd.to_numeric(merged_df['Installs'], errors='coerce')
merged_df['Reviews'] = merged_df['Reviews'].replace('[+,]', '', regex=True)
merged_df['Reviews'] = pd.to_numeric(merged_df['Reviews'], errors='coerce')
merged_df['Rating'] = pd.to_numeric(merged_df['Rating'], errors='coerce')
merged_df['Sentiment_Subjectivity'] = pd.to_numeric(merged_df['Sentiment_Subjectivity'], errors='coerce')
categories = ['GAME', 'BEAUTY', 'BUSINESS', 'COMICS', 'COMMUNICATION',
              'DATING', 'ENTERTAINMENT', 'SOCIAL', 'EVENT']

filtered_df = merged_df[
    (merged_df['Rating'] > 3.5) &
    (merged_df['Category'].str.upper().isin(categories)) &
    (merged_df['Reviews'] > 500) &
    (merged_df['Sentiment_Subjectivity'] > 0.5) &
    (merged_df['Installs'] > 50000)
]

ist = pytz.timezone('Asia/Kolkata')
current_time_ist = datetime.now(ist)
print(f"Current IST Time: {current_time_ist.strftime('%H:%M:%S')}")

if 17 <= current_time_ist.hour < 19:
    if not filtered_df.empty:
        fig = px.scatter(
            filtered_df,
            x='Size_MB',
            y='Rating',
            size='Installs',
            color='Category',
            hover_name='App',
            size_max=60,
            title='Bubble Chart: App Size vs Rating (5 PM - 7 PM IST)'
        )
        fig.show()
    else:
        print("No data available after filtering.")
else:
    print("This chart is only available between 5 PM and 7 PM IST.")

"""#10. Plot a time series line chart to show the trend of total installs over time, segmented by app category. Highlight periods of significant growth by shading the
areas under the curve where the increase in installs exceeds 20% month-over-month and app name should not starts with x, y ,z and app category should start with letter " E " or " C " or " B " and reviews should be more than 500 as well as this graph should work only between 6 PM IST to 9 PM IST apart from that time we should not show this graph in dashboard itself.

"""
merged_df = pd.merge(apps_df, reviews_df, on="App", how="inner")
merged_df['Installs'] = merged_df['Installs'].replace('[+,]', '', regex=True)
merged_df['Installs'] = pd.to_numeric(merged_df['Installs'], errors='coerce')
merged_df['Reviews'] = merged_df['Reviews'].replace('[+,]', '', regex=True)
merged_df['Reviews'] = pd.to_numeric(merged_df['Reviews'], errors='coerce')
merged_df['Last Updated'] = pd.to_datetime(merged_df['Last Updated'], errors='coerce')

filtered_df = merged_df[
    (~merged_df['App'].str.upper().str.startswith(('X', 'Y', 'Z'))) &
    (merged_df['Category'].str.upper().str.startswith(('E', 'C', 'B'))) &
    (merged_df['Reviews'] > 500)
].copy()

filtered_df.loc[:, 'YearMonth'] = filtered_df['Last Updated'].dt.to_period('M').astype(str)
agg_df = filtered_df.groupby(['YearMonth', 'Category'])['Installs'].sum().reset_index()

agg_df['Prev_Installs'] = agg_df.groupby('Category')['Installs'].shift(1)
agg_df['Growth_%'] = ((agg_df['Installs'] - agg_df['Prev_Installs']) / agg_df['Prev_Installs']) * 100

agg_df['Significant_Growth'] = agg_df['Growth_%'] > 20

ist = pytz.timezone('Asia/Kolkata')
current_time_ist = datetime.now(ist)
print(f"Current IST Time: {current_time_ist.strftime('%H:%M:%S')}")

if 18 <= current_time_ist.hour < 21:

    fig = px.line(
        agg_df,
        x='YearMonth',
        y='Installs',
        color='Category',
        markers=True,
        title="Total Installs Over Time by Category (Highlighting >20% MoM Growth)"
    )


    for category in agg_df['Category'].unique():
        cat_df = agg_df[agg_df['Category'] == category]
        growth_periods = cat_df[cat_df['Significant_Growth']]
        for _, row in growth_periods.iterrows():
            fig.add_vrect(
                x0=row['YearMonth'],
                x1=row['YearMonth'],
                fillcolor="lightgreen",
                opacity=0.3,
                line_width=0
            )

    fig.update_layout(
        plot_bgcolor='black',
        paper_bgcolor='black',
        font_color='white',
        template='plotly_dark'
    )

    fig.show()
else:
    print("This chart is only available between 6 PM and 9 PM IST.")







#------------------------------------------------------------------------
#------------------------------------------------------------------------
#------------------------------------------------------------------------
#------------------------------------------------------------------------
#------------------------------------------------------------------------

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk
import webbrowser
import os
from wordcloud import WordCloud, STOPWORDS
from nltk.corpus import stopwords
import pytz
from datetime import datetime, timedelta
import seaborn as sns
import matplotlib.pyplot as plt

nltk.download('stopwords', quiet=True)
nltk.download('vader_lexicon', quiet=True)

apps_df = pd.read_csv('/content/Play Store Data.csv')
reviews_df = pd.read_csv('/content/User Reviews.csv')

apps_df = apps_df.dropna(subset=['Rating'])
for column in apps_df.columns:
    apps_df = apps_df.fillna({column: apps_df[column].mode()[0]})
apps_df = apps_df.drop_duplicates()
reviews_df = reviews_df.dropna(subset=['Translated_Review'])
apps_df['Last Updated'] = pd.to_datetime(apps_df['Last Updated'], errors='coerce')

html_files_path = "./"
if not os.path.exists(html_files_path):
    os.makedirs(html_files_path)

dashboard_content = ""

def save_plot_and_add_to_dashboard(fig, task_num, task_title, insight=""):
    global dashboard_content
    
    individual_filename = f"Task{task_num}_Graph.html"
    individual_filepath = os.path.join(html_files_path, individual_filename)
    fig.write_html(individual_filepath, full_html=True, include_plotlyjs='inline')
    
    html_content = pio.to_html(fig, full_html=False, include_plotlyjs='inline')
    dashboard_content += f"""
    <div class="task-section">
        <h2>Task {task_num}: {task_title}</h2>
        <div class="plot-container">
            {html_content}
        </div>
        <div class="insights">{insight}</div>
    </div>
    """

def add_message_to_dashboard(task_num, task_title, message):
    global dashboard_content
    individual_filename = f"Task{task_num}_Graph.html"
    individual_filepath = os.path.join(html_files_path, individual_filename)
    message_html = f"""
    <!DOCTYPE html>
    <html>
    <head><title>{task_title}</title></head>
    <body style="font-family: Arial, sans-serif; padding: 20px; background-color: #333; color: white;">
        <h1>{task_title}</h1>
        <p>{message}</p>
    </body>
    </html>
    """
    with open(individual_filepath, "w", encoding="utf-8") as f:
        f.write(message_html)
    
    dashboard_content += f"""
    <div class="task-section">
        <h2>Task {task_num}: {task_title}</h2>
        <div class="message-container">
            <p>{message}</p>
        </div>
    </div>
    """



#=======================
# Task 1
#=======================

print("Processing Task 1...")
apps_df_temp = apps_df.copy()
reviews_df['Translated_Review'] = reviews_df['Translated_Review'].astype(str).str.replace(',','').str.replace('.','').str.replace('!','').str.replace('?','').str.replace(':','').astype(str)
apps_df_fitness = apps_df_temp[apps_df_temp['Category']=='Health & Fitness']
merged_df = reviews_df.merge(apps_df_fitness, on='App', how='inner')
five_star = merged_df[merged_df['Rating'] == 5]['Translated_Review']

if not five_star.empty:
    five_star_reviews = ' '.join(five_star)
    stop_words = set(stopwords.words('english')).union(STOPWORDS)
    stop_words = stop_words.union(set(apps_df_fitness['App'].str.lower()))
    
    wordcloud = WordCloud(
        width=800, height=400,
        background_color='white',
        stopwords=stop_words,
        min_font_size=10
    ).generate(five_star_reviews)
    
    wc_img = wordcloud.to_array()
    fig1 = px.imshow(wc_img)
    fig1.update_layout(
        title="Word Cloud of 5-Star Reviews (Health & Fitness Apps)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor='black',
        paper_bgcolor='black',
        font_color='white'
    )
    save_plot_and_add_to_dashboard(fig1, 1, "Word Cloud for 5-Star Health & Fitness Reviews", 
                                   "This word cloud shows the most frequent keywords in 5-star Health & Fitness app reviews.")
else:
    add_message_to_dashboard(1, "Word Cloud for 5-Star Health & Fitness Reviews", 
                            "No 5-star reviews available for Health & Fitness apps.")




#=======================
# Task 2
#=======================

print("Processing Task 2...")
def clean_reviews(val):
    if isinstance(val, str):
        val = val.strip()
        if val.endswith('M'):
            return float(val.replace('M', '')) * 1_000_000
        elif val.endswith('k') or val.endswith('K'):
            return float(val.replace('k', '').replace('K', '')) * 1_000
    return float(val)

apps_df_temp2 = apps_df.copy()
apps_df_temp2 = apps_df_temp2.dropna(subset=['Reviews', 'Rating'])
apps_df_temp2['Reviews'] = apps_df_temp2['Reviews'].apply(clean_reviews).astype(int)
apps_df_temp2 = apps_df_temp2[apps_df_temp2['Reviews'] > 1000]

top_categories = apps_df_temp2['Category'].value_counts().nlargest(5).index
apps_df_temp2 = apps_df_temp2[apps_df_temp2['Category'].isin(top_categories)]

def rating_group(rating):
    if rating <= 2:
        return '1-2 stars'
    elif rating <= 4:
        return '3-4 stars'
    else:
        return '4-5 stars'

apps_df_temp2['rating_group'] = apps_df_temp2['Rating'].apply(rating_group)

sia = SentimentIntensityAnalyzer()
reviews_df['Sentiment_Score'] = reviews_df['Translated_Review'].apply(
    lambda x: sia.polarity_scores(str(x))['compound']
)

def sentiment_category(score):
    if score > 0.5:
        return 'Positive'
    elif score >= 0:
        return 'Neutral'
    else:
        return 'Negative'

reviews_df['Sentiment'] = reviews_df['Sentiment_Score'].apply(sentiment_category)
merged_df2 = pd.merge(apps_df_temp2, reviews_df, on='App', how='inner')

sentiment_distribution = (
    merged_df2.groupby(['rating_group', 'Sentiment'])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

long_data = sentiment_distribution.melt(
    id_vars='rating_group', var_name='Sentiment', value_name='Reviews'
)

fig2 = px.bar(
    long_data,
    x='rating_group',
    y='Reviews',
    color='Sentiment',
    title='Sentiment Distribution by Rating Groups (Top 5 Categories)',
    labels={'rating_group': 'Rating Groups', 'Reviews': 'Number of Reviews'},
    text='Reviews'
)
fig2.update_layout(
    barmode='stack',
    plot_bgcolor='black',
    paper_bgcolor='black',
    font_color='white',
    template='plotly_dark'
)

save_plot_and_add_to_dashboard(fig2, 2, "Sentiment Distribution by Rating Groups", 
                               "Shows sentiment analysis across different rating groups for top app categories.")


#=======================
# Task 3
#=======================

print("Processing Task 3...")
apps_df_temp3 = apps_df.copy()
apps_df_temp3 = apps_df_temp3[apps_df_temp3['Type'] == 'Paid']
apps_df_temp3['Installs'] = pd.to_numeric(apps_df_temp3['Installs'].astype(str).str.replace(',','').str.replace('+','').str.replace('Free', '0').astype(int), errors='coerce')
apps_df_temp3['Price'] = apps_df_temp3['Price'].astype(str).str.replace('$', '').str.replace('Everyone', '0').astype(float)
apps_df_temp3['Revenue'] = apps_df_temp3['Price'] * apps_df_temp3['Installs']

fig3 = px.scatter(
    apps_df_temp3,
    x='Revenue',
    y='Installs',
    color='Category',
    trendline='ols',
    title='Revenue vs. Installs (Paid Apps)',
    labels={
        'Revenue': 'Revenue',
        'Installs': 'Installs'
    }
)
fig3.update_layout(
    plot_bgcolor='black',
    paper_bgcolor='black',
    font_color='white',
    template='plotly_dark'
)

save_plot_and_add_to_dashboard(fig3, 3, "Revenue vs Installs for Paid Apps", 
                               "Scatter plot showing correlation between revenue and installs for paid apps.")


#=======================
# Task 4
#=======================

print("Processing Task 4...")
def convert_size(size):
    if isinstance(size, str):
        size = size.strip()
        if size.endswith('M'):
            return float(size.replace('M', ''))
        elif size.endswith('K') or size.endswith('k'):
            return float(size.replace('K', '').replace('k', '')) / 1024
    return np.nan

apps_df_temp4 = apps_df.copy()
apps_df_temp4['Size'] = apps_df_temp4['Size'].apply(convert_size)
apps_df_temp4['Installs'] = pd.to_numeric(apps_df_temp4['Installs'].astype(str).str.replace(',', '').str.replace('+', '').str.replace('Free', '0'), errors='coerce')
apps_df_temp4['Reviews'] = pd.to_numeric(apps_df_temp4['Reviews'].astype(str).str.replace('M', '000000').str.replace('k', '000').str.replace('K', '000'), errors='coerce')
apps_df_temp4['Month'] = apps_df_temp4['Last Updated'].dt.month

filter_apps_df = apps_df_temp4[
    (apps_df_temp4['Rating'] >= 4.0) &
    (apps_df_temp4['Size'] >= 10.0) &
    (apps_df_temp4['Month'] == 1)
]

time_zone_ist = pytz.timezone('Asia/Kolkata')
current_time = datetime.now(time_zone_ist)

if 15 <= current_time.hour < 17:
    installs_by_category = filter_apps_df.groupby('Category')['Installs'].sum().nlargest(10).index
    filtered_apps_df = filter_apps_df[filter_apps_df['Category'].isin(installs_by_category)]
    
    grouped_category = filtered_apps_df.groupby('Category')
    average_ratings = grouped_category['Rating'].mean()
    total_reviews = grouped_category['Reviews'].sum()
    
    category_stats = pd.DataFrame({
        'Category': average_ratings.index,
        'Average Rating': average_ratings.values,
        'Total Reviews': total_reviews.values
    })
    
    fig4 = go.Figure()
    fig4.add_trace(go.Bar(
        x=category_stats['Category'],
        y=category_stats['Average Rating'],
        name='Average Rating',
        marker_color='skyblue',
        yaxis='y1'
    ))
    fig4.add_trace(go.Bar(
        x=category_stats['Category'],
        y=category_stats['Total Reviews'],
        name='Total Reviews',
        marker_color='dodgerblue',
        yaxis='y2'
    ))
    
    fig4.update_layout(
        title='Grouped Bar Chart: Average Rating and Total Reviews by Category',
        xaxis_title='Category',
        yaxis=dict(title='Average Rating', side='left', range=[0,5]),
        yaxis2=dict(title='Total Reviews', overlaying='y', side='right'),
        barmode='group',
        xaxis_tickangle=-45,
        plot_bgcolor='black',
        paper_bgcolor='black',
        font_color='white',
        template='plotly_dark'
    )
    
    save_plot_and_add_to_dashboard(fig4, 4, "Average Rating and Reviews by Category (3PM-5PM IST)", 
                                   "Shows average ratings and total reviews for top categories (available 3PM-5PM IST).")
else:
    add_message_to_dashboard(4, "Average Rating and Reviews by Category (3PM-5PM IST)", 
                            "Graph not shown. Current time is outside 3 PM to 5 PM IST.")

#=======================
# Task 5
#=======================

print("Processing Task 5...")
apps_df_temp5 = apps_df.copy()
apps_df_temp5['Installs'] = pd.to_numeric(apps_df_temp5['Installs'].astype(str).str.replace(',', '').str.replace('+', '').str.replace('Free', '0'), errors='coerce')
apps_df_temp5['Price'] = pd.to_numeric(apps_df_temp5['Price'].astype(str).str.replace('$', '').str.replace('Everyone', '0'), errors='coerce')
apps_df_temp5['Revenue'] = apps_df_temp5['Price'] * apps_df_temp5['Installs']
apps_df_temp5['Android Ver'] = pd.to_numeric(apps_df_temp5['Android Ver'].astype(str).str.extract(r'(\d+\.?\d*)', expand=False), errors='coerce')
apps_df_temp5['Size'] = apps_df_temp5['Size'].apply(convert_size)

apps_df_temp5 = apps_df_temp5[
    (apps_df_temp5['Installs'] > 10000) &
    (apps_df_temp5['Revenue'] >= 10000) &
    (apps_df_temp5['Android Ver'] > 4.0) &
    (apps_df_temp5['Size'] > 15) &
    (apps_df_temp5['Content Rating'] == 'Everyone') &
    (apps_df_temp5['App'].str.len() <= 30)
]

if 13 <= current_time.hour < 14:
    top_categories = apps_df_temp5.groupby('Category')['Installs'].sum().nlargest(3).index
    filtered_apps_df = apps_df_temp5[apps_df_temp5['Category'].isin(top_categories)]
    
    grouped = filtered_apps_df.groupby(['Category', 'Type'])[['Installs', 'Revenue']].mean()
    aggregate_data = grouped.unstack()
    
    fig5 = go.Figure()
    
    if ('Installs', 'Free') in aggregate_data.columns:
        fig5.add_trace(go.Bar(
            x=aggregate_data.index,
            y=aggregate_data[('Installs', 'Free')],
            name='Free Installs',
            marker_color='skyblue',
            yaxis='y1'
        ))
    if ('Installs', 'Paid') in aggregate_data.columns:
        fig5.add_trace(go.Bar(
            x=aggregate_data.index,
            y=aggregate_data[('Installs', 'Paid')],
            name='Paid Installs',
            marker_color='dodgerblue',
            yaxis='y1'
        ))
    
    fig5.update_layout(
        title='Dual-Axis Comparison of Installs and Revenue (Free vs Paid)',
        xaxis=dict(title='Category'),
        yaxis=dict(title='Average Installs', side='left'),
        yaxis2=dict(title='Average Revenue', overlaying='y', side='right'),
        barmode='group',
        plot_bgcolor='black',
        paper_bgcolor='black',
        font_color='white',
        template='plotly_dark'
    )
    
    save_plot_and_add_to_dashboard(fig5, 5, "Dual-Axis Installs vs Revenue (1PM-2PM IST)", 
                                   "Compares installs and revenue for free vs paid apps (available 1PM-2PM IST).")
else:
    add_message_to_dashboard(5, "Dual-Axis Installs vs Revenue (1PM-2PM IST)", 
                            "Graph not shown. Current time is outside 1 PM to 2 PM IST.")


#=======================
# Task 6
#=======================

print("Processing Task 6...")
apps_df_temp6 = apps_df.copy()
apps_df_temp6['Installs'] = apps_df_temp6['Installs'].astype(str).str.replace(',', '', regex=False).str.replace('+', '', regex=False).str.replace('Free', '0', regex=False).astype(int)
apps_df_temp6 = apps_df_temp6[~apps_df_temp6['Category'].str.startswith(('A', 'C', 'G', 'S'), na=False)]
apps_df_temp6 = apps_df_temp6[apps_df_temp6['Installs'] > 1_000_000]

top_categories = apps_df_temp6['Category'].value_counts().nlargest(5).index
installs_by_category = apps_df_temp6[apps_df_temp6['Category'].isin(top_categories)].copy()
installs_by_category['Country'] = 'India'

if 18 <= current_time.hour < 20:
    fig6 = px.choropleth(
        installs_by_category,
        locations="Country",
        locationmode="country names",
        color="Installs",
        hover_name="Category",
        title="Global Installs by Category (Top 5, >1M Installs)",
        color_continuous_scale="Viridis"
    )
    fig6.update_layout(
        plot_bgcolor='black',
        paper_bgcolor='black',
        font_color='white',
        template='plotly_dark'
    )
    
    save_plot_and_add_to_dashboard(fig6, 6, "Global Installs Choropleth (6PM-8PM IST)", 
                                   "Choropleth map showing global installs by category (available 6PM-8PM IST).")
else:
    add_message_to_dashboard(6, "Global Installs Choropleth (6PM-8PM IST)", 
                            "The Choropleth map is only available between 6 PM and 8 PM IST.")


#=======================
# Task 7
#=======================

print("Processing Task 7...")
apps_df_temp7 = apps_df.copy()
apps_df_temp7['Installs'] = apps_df_temp7['Installs'].astype(str).str.replace(',', '', regex=False).str.replace('+', '', regex=False).str.replace('Free', '0', regex=False).astype(int)
apps_df_temp7 = apps_df_temp7.dropna(subset=['Rating'])
apps_df_temp7 = apps_df_temp7.dropna(subset=['Reviews'])
apps_df_temp7['Reviews'] = apps_df_temp7['Reviews'].astype(str).str.replace('M', '', regex=False).str.replace('k', '', regex=False).astype(float).astype(int)

one_year_ago = datetime.now() - timedelta(days=365)
apps_df_temp7 = apps_df_temp7[apps_df_temp7['Last Updated'] >= one_year_ago]
apps_df_temp7 = apps_df_temp7[(apps_df_temp7['Installs'] >= 100000) & (apps_df_temp7['Reviews'] >= 1000)]
apps_df_temp7 = apps_df_temp7[~apps_df_temp7['Genres'].str.startswith(('A', 'F', 'E', 'G', 'I', 'K'), na=False)]

if 14 <= current_time.hour < 16:
    corr = apps_df_temp7[['Installs', 'Rating', 'Reviews']].corr()
    fig7 = px.imshow(corr, 
                     text_auto=True, 
                     aspect="auto",
                     title="Correlation Heatmap: Installs, Ratings, Reviews",
                     color_continuous_scale='RdBu')
    fig7.update_layout(
        plot_bgcolor='black',
        paper_bgcolor='black',
        font_color='white',
        template='plotly_dark'
    )
    
    save_plot_and_add_to_dashboard(fig7, 7, "Correlation Heatmap (2PM-4PM IST)", 
                                   "Correlation matrix between installs, ratings, and reviews (available 2PM-4PM IST).")
else:
    add_message_to_dashboard(7, "Correlation Heatmap (2PM-4PM IST)", 
                            "Heatmap is only available between 2 PM and 4 PM IST.")

#=======================
# Task 8
#=======================

print("Processing Task 8...")
apps_df_temp8 = apps_df.copy()
apps_df_temp8['Reviews'] = pd.to_numeric(apps_df_temp8['Reviews'], errors='coerce')
apps_df_temp8['Rating'] = pd.to_numeric(apps_df_temp8['Rating'], errors='coerce')

filtered_df = apps_df_temp8[
    (apps_df_temp8['App'].str.contains('C', case=False, na=False)) &
    (apps_df_temp8['Reviews'] >= 10) &
    (apps_df_temp8['Rating'] < 4.0)
]

category_counts = filtered_df['Category'].value_counts()
valid_categories = category_counts[category_counts > 50].index
final_df = filtered_df[filtered_df['Category'].isin(valid_categories)].dropna(subset=['Rating'])

if 16 <= current_time.hour < 18:
    if not final_df.empty:
        fig8 = px.violin(
            final_df,
            x='Category',
            y='Rating',
            box=True,
            points='all',
            title='Distribution of Ratings for App Categories (Filtered)',
            color='Category'
        )
        fig8.update_layout(
            xaxis_title='App Category', 
            yaxis_title='Rating',
            plot_bgcolor='black',
            paper_bgcolor='black',
            font_color='white',
            template='plotly_dark'
        )
        
        save_plot_and_add_to_dashboard(fig8, 8, "Violin Plot Distribution (4PM-6PM IST)", 
                                       "Distribution of ratings for app categories with specific filters (available 4PM-6PM IST).")
    else:
        add_message_to_dashboard(8, "Violin Plot Distribution (4PM-6PM IST)", 
                                "No data available after filtering.")
else:
    add_message_to_dashboard(8, "Violin Plot Distribution (4PM-6PM IST)", 
                            "Outside 4-6 PM IST. Violin plot not displayed.")

#=======================
# Task 9
#=======================

print("Processing Task 9...")
merged_df9 = pd.merge(apps_df, reviews_df, on="App", how="inner")

def size_to_mb(size):
    if isinstance(size, str):
        size = size.strip().replace(',', '').replace('+', '')
        if 'M' in size:
            return float(size.replace('M', ''))
        elif 'k' in size:
            return float(size.replace('k', '')) / 1024
        elif size.isdigit():
            return float(size) / (1024 * 1024)
    return np.nan

merged_df9['Size_MB'] = merged_df9['Size'].apply(size_to_mb)
merged_df9['Installs'] = merged_df9['Installs'].replace('[+,]', '', regex=True)
merged_df9['Installs'] = pd.to_numeric(merged_df9['Installs'], errors='coerce')
merged_df9['Reviews'] = pd.to_numeric(merged_df9['Reviews'], errors='coerce')
merged_df9['Rating'] = pd.to_numeric(merged_df9['Rating'], errors='coerce')
merged_df9['Sentiment_Subjectivity'] = pd.to_numeric(merged_df9['Sentiment_Subjectivity'], errors='coerce')

categories = ['GAME', 'BEAUTY', 'BUSINESS', 'COMICS', 'COMMUNICATION', 'DATING', 'ENTERTAINMENT', 'SOCIAL', 'EVENT']

filtered_df9 = merged_df9[
    (merged_df9['Rating'] > 3.5) &
    (merged_df9['Category'].str.upper().isin(categories)) &
    (merged_df9['Reviews'] > 500) &
    (merged_df9['Sentiment_Subjectivity'] > 0.5) &
    (merged_df9['Installs'] > 50000)
]

if 17 <= current_time.hour < 19:
    if not filtered_df9.empty:
        fig9 = px.scatter(
            filtered_df9,
            x='Size_MB',
            y='Rating',
            size='Installs',
            color='Category',
            hover_name='App',
            size_max=60,
            title='Bubble Chart: App Size vs Rating (5 PM - 7 PM IST)'
        )
        fig9.update_layout(
            plot_bgcolor='black',
            paper_bgcolor='black',
            font_color='white',
            template='plotly_dark'
        )
        
        save_plot_and_add_to_dashboard(fig9, 9, "Bubble Chart App Size vs Rating (5PM-7PM IST)", 
                                       "Relationship between app size and rating with installs as bubble size (available 5PM-7PM IST).")
    else:
        add_message_to_dashboard(9, "Bubble Chart App Size vs Rating (5PM-7PM IST)", 
                                "No data available after filtering.")
else:
    add_message_to_dashboard(9, "Bubble Chart App Size vs Rating (5PM-7PM IST)", 
                            "This chart is only available between 5 PM and 7 PM IST.")


#=======================
# Task 10
#=======================

print("Processing Task 10...")
merged_df10 = pd.merge(apps_df, reviews_df, on="App", how="inner")
merged_df10['Installs'] = merged_df10['Installs'].replace('[+,]', '', regex=True)
merged_df10['Installs'] = pd.to_numeric(merged_df10['Installs'], errors='coerce')
merged_df10['Reviews'] = pd.to_numeric(merged_df10['Reviews'], errors='coerce')
merged_df10['Last Updated'] = pd.to_datetime(merged_df10['Last Updated'], errors='coerce')

filtered_df10 = merged_df10[
    (~merged_df10['App'].str.upper().str.startswith(('X', 'Y', 'Z'))) &
    (merged_df10['Category'].str.upper().str.startswith(('E', 'C', 'B'))) &
    (merged_df10['Reviews'] > 500)
].copy()

filtered_df10.loc[:, 'YearMonth'] = filtered_df10['Last Updated'].dt.to_period('M').astype(str)
agg_df = filtered_df10.groupby(['YearMonth', 'Category'])['Installs'].sum().reset_index()
agg_df['Prev_Installs'] = agg_df.groupby('Category')['Installs'].shift(1)
agg_df['Growth_%'] = ((agg_df['Installs'] - agg_df['Prev_Installs']) / agg_df['Prev_Installs']) * 100
agg_df['Significant_Growth'] = agg_df['Growth_%'] > 20

if 18 <= current_time.hour < 21:
    fig10 = px.line(
        agg_df,
        x='YearMonth',
        y='Installs',
        color='Category',
        markers=True,
        title="Total Installs Over Time by Category (Highlighting >20% MoM Growth)"
    )
    
    for category in agg_df['Category'].unique():
        cat_df = agg_df[agg_df['Category'] == category]
        growth_periods = cat_df[cat_df['Significant_Growth']]
        for _, row in growth_periods.iterrows():
            fig10.add_vrect(
                x0=row['YearMonth'],
                x1=row['YearMonth'],
                fillcolor="lightgreen",
                opacity=0.3,
                line_width=0
            )
    
    fig10.update_layout(
        plot_bgcolor='black',
        paper_bgcolor='black',
        font_color='white',
        template='plotly_dark'
    )
    
    save_plot_and_add_to_dashboard(fig10, 10, "Time Series Installs Growth (6PM-9PM IST)", 
                                   "Time series showing install trends over time with growth highlights (available 6PM-9PM IST).")
else:
    add_message_to_dashboard(10, "Time Series Installs Growth (6PM-9PM IST)", 
                            "This chart is only available between 6 PM and 9 PM IST.")

print("All tasks processed. Generating combined dashboard...")


# Create Combined Dashboard HTML
dashboard_html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Google Play Store Analysis Dashboard</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            background-color: #1a1a1a;
            color: #ffffff;
            margin: 0;
            padding: 0;
            line-height: 1.6;
        }}
        .header {{
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 30px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .header img {{
            margin-right: 15px;
            height: 60px;
        }}
        .header h1 {{
            font-size: 2.5em;
            margin: 0;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }}
        .task-section {{
            background-color: #2d2d2d;
            border-radius: 12px;
            margin: 30px 0;
            padding: 25px;
            box-shadow: 0 8px 16px rgba(0,0,0,0.2);
            border-left: 4px solid #667eea;
        }}
        .task-section h2 {{
            color: #667eea;
            font-size: 1.8em;
            margin-bottom: 20px;
            border-bottom: 2px solid #444;
            padding-bottom: 10px;
        }}
        .plot-container {{
            background-color: #333;
            border-radius: 8px;
            padding: 15px;
            margin: 15px 0;
        }}
        .message-container {{
            background-color: #4a4a4a;
            border-left: 4px solid #ff6b6b;
            padding: 20px;
            border-radius: 8px;
            margin: 15px 0;
        }}
        .message-container p {{
            margin: 0;
            font-size: 1.1em;
            color: #ff6b6b;
        }}
        .insights {{
            background-color: #3a3a3a;
            border-radius: 6px;
            padding: 15px;
            margin-top: 15px;
            font-style: italic;
            border-left: 3px solid #4ecdc4;
            color: #4ecdc4;
        }}
        .footer {{
            text-align: center;
            padding: 40px 20px;
            background-color: #2d2d2d;
            margin-top: 50px;
            border-top: 1px solid #444;
        }}
        .footer p {{
            margin: 0;
            color: #888;
        }}
        
        /* Responsive Design */
        @media (max-width: 768px) {{
            .header h1 {{
                font-size: 2em;
            }}
            .container {{
                padding: 10px;
            }}
            .task-section {{
                padding: 15px;
                margin: 15px 0;
            }}
        }}
    </style>
</head>
<body>
    <div class="header">
        <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/4/4a/Logo_2013_Google.png/800px-Logo_2013_Google.png" alt="Google Logo">
        <h1>Google Play Store Analysis Dashboard</h1>
        <img src="https://upload.wikimedia.org/wikipedia/commons/thumb/7/78/Google_Play_Store_badge_EN.svg/1024px-Google_Play_Store_badge_EN.svg.png" alt="Play Store Logo">
    </div>
    
    <div class="container">
        <div style="text-align: center; margin-bottom: 30px;">
            <p style="font-size: 1.2em; color: #ccc;">
                Comprehensive analysis of Google Play Store data including sentiment analysis, 
                revenue trends, and user behavior patterns.
            </p>
            <p style="color: #888;">
                Generated on: {current_time}
            </p>
        </div>
        
        {dashboard_content}
        
    </div>
    
    <div class="footer">
        <p>&copy; 2024 Google Play Store Analysis | Data-driven insights for mobile app ecosystem</p>
    </div>
</body>
</html>
"""

current_time_formatted = datetime.now().strftime("%B %d, %Y at %I:%M %p")

final_dashboard_html = dashboard_html.format(
    dashboard_content=dashboard_content,
    current_time=current_time_formatted
)

dashboard_path = os.path.join(html_files_path, "analysis_output.html")
with open(dashboard_path, "w", encoding="utf-8") as f:
    f.write(final_dashboard_html)

print(f"\n Analysis Complete!")
print(f" Generated {len([f for f in os.listdir(html_files_path) if f.startswith('Task') and f.endswith('.html')])} individual task HTML files")
print(f" Combined dashboard saved as: analysis_output.html")
print(f" Opening dashboard in browser...")

webbrowser.open('file://' + os.path.realpath(dashboard_path))

print("\n Summary of Generated Files:")
print("=" * 50)
for i in range(1, 11):
    task_file = f"Task{i}_Graph.html"
    if os.path.exists(os.path.join(html_files_path, task_file)):
        print(f"✓ {task_file}")
print("✓ analysis_output.html (Combined Dashboard)")
print("=" * 50)
print("All files generated successfully!")