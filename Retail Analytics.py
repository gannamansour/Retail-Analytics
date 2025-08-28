import dash
from dash import dcc, html
import plotly.express as px
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from mlxtend.frequent_patterns import apriori, association_rules
from statsmodels.tsa.arima.model import ARIMA
import plotly.graph_objs as go

# Load and clean data
data = pd.read_csv('C:/Users/Lenovo/Downloads/Online Retail.csv', encoding='latin1')
df = pd.DataFrame(data)
df = df.dropna(subset=['CustomerID'])
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
df['TotalSales'] = df['Quantity'] * df['UnitPrice']
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

#Top 10 Countries by Total Sales (Bar Chart) 
sales_by_country = df.groupby('Country')['TotalSales'].sum().reset_index()
sales_by_country = sales_by_country.sort_values(by='TotalSales', ascending=False)
top_10_countries = sales_by_country.head(10)

# Monthly Revenue (Line Chart) 
monthly_revenue = df.groupby(df['InvoiceDate'].dt.to_period('M'))['TotalSales'].sum().reset_index()
monthly_revenue['InvoiceDate'] = monthly_revenue['InvoiceDate'].astype(str).apply(lambda x: pd.to_datetime(x + '-01'))

#Top 10 Countries by Unique Customer Count (Pie Chart) 
customer_counts = df.groupby('Country')['CustomerID'].nunique().reset_index(name='CustomerCount')
top_10_customer_counts = customer_counts.sort_values(by='CustomerCount', ascending=False).head(10)

# RFM Analysis
latest_date = df['InvoiceDate'].max()
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (latest_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalSales': 'sum'
}).reset_index()
rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

# Customer Segmentation (KMeans on RFM) 
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Segment'] = kmeans.fit_predict(rfm_scaled)

#  Market Basket Analysis (Modified)
market_df = df[df['Country'] == 'United Kingdom']
top_products = market_df.groupby('Description')['Quantity'].sum()\
    .sort_values(ascending=False)\
    .head(1000).index
market_df = market_df[market_df['Description'].isin(top_products)]
market_df = market_df.groupby(['InvoiceNo', 'Description'])['Quantity'].sum().unstack().fillna(0)
market_df = market_df.astype(bool)

freq_items = apriori(market_df, min_support=0.02, use_colnames=True)
rules = association_rules(freq_items, metric='lift', min_threshold=1)
rules = rules.sort_values(by='lift', ascending=False).head(10)
# Convert frozenset to string for visualization
rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(list(x)))
rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(list(x)))

#  Time Series Forecasting (ARIMA) 
monthly_ts = monthly_revenue.set_index('InvoiceDate')['TotalSales']
model = ARIMA(monthly_ts, order=(1, 1, 1))
model_fit = model.fit()
forecast = model_fit.forecast(steps=6)
forecast_dates = pd.date_range(start=monthly_ts.index[-1] + pd.offsets.MonthBegin(1), periods=6, freq='MS')
forecast_df = pd.DataFrame({'Date': forecast_dates, 'Forecast': forecast})

#Cohort Analysis
df['InvoiceMonth'] = df['InvoiceDate'].dt.to_period('M')
df['CohortMonth'] = df.groupby('CustomerID')['InvoiceDate'].transform('min').dt.to_period('M')
cohorts = df.groupby(['CohortMonth', 'InvoiceMonth'])['CustomerID'].nunique().reset_index()
cohorts['CohortIndex'] = (cohorts['InvoiceMonth'].dt.to_timestamp() - cohorts['CohortMonth'].dt.to_timestamp()).dt.days // 30
cohorts = cohorts.groupby(['CohortMonth', 'CohortIndex'])['CustomerID'].sum().reset_index()
# Convert CohortMonth to string for visualization
cohorts['CohortMonth'] = cohorts['CohortMonth'].astype(str)
cohort_pivot = cohorts.pivot(index='CohortMonth', columns='CohortIndex', values='CustomerID')

# Create Dash app
app = dash.Dash(__name__)

# App layout
app.layout = html.Div([
    html.H1("Retail Business Insights", style={'textAlign': 'center'}),

    dcc.Graph(
        id='sales-by-country',
        figure=px.bar(
            top_10_countries,
            x='Country', y='TotalSales',
            title="Top 10 Countries by Total Sales",
            text_auto='.2s', color='TotalSales', color_continuous_scale='Blues'
        )
    ),

    dcc.Graph(
        id='monthly-revenue',
        figure=px.line(
            monthly_revenue,
            x='InvoiceDate', y='TotalSales',
            title="Monthly Revenue Over Time",
            markers=True
        )
    ),

    dcc.Graph(
        id='customer-count',
        figure=px.pie(
            top_10_customer_counts,
            names='Country', values='CustomerCount',
            title="Top 10 Countries by Unique Customer Count",
            hole=0.3
        ).update_layout(height=750, width=950, title_x=0.5, showlegend=True,
                        legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.05),
                        margin=dict(t=150, b=50, l=50, r=200))
    ),

    dcc.Graph(
        id='rfm-scatter',
        figure=px.scatter_3d(
            rfm, x='Recency', y='Frequency', z='Monetary',
            color='Segment', title="Customer Segments Based on RFM"
        )
    ),

    dcc.Graph(
        id='arima-forecast',
        figure=go.Figure([
            go.Scatter(x=monthly_ts.index, y=monthly_ts, name='Historical'),
            go.Scatter(x=forecast_df['Date'], y=forecast_df['Forecast'], name='Forecast')
        ]).update_layout(title="ARIMA Forecast for Monthly Revenue")
    ),

    dcc.Graph(
        id='market-basket',
        figure=px.bar(
            rules, x='antecedents', y='lift', color='confidence',
            title='Top Market Basket Rules'
        )
    ),

    dcc.Graph(
        id='cohort-analysis',
        figure=px.imshow(
            cohort_pivot, aspect="auto", color_continuous_scale='Viridis',
            labels=dict(x="Months Since First Purchase", y="Cohort Month", color="Customers")
        ).update_layout(title="Cohort Analysis: Customer Retention")
    )
])

# Run the server
if __name__ == '__main__':
    app.run(debug=True)