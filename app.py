import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy import stats
import io

# Page configuration
st.set_page_config(
    page_title="Data Visualization Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional look
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stApp {
        background: black;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        background-color: black;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    h1 {
        color: green;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    h2, h3 {
        color: #764ba2;
        font-weight: 600;
    }
    .stMetric {
        background-color: black;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .insight-card {
        color:white;
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

def load_data(file):
    """Load CSV data with error handling"""
    try:
        df = pd.read_csv(file)
        return df, None
    except Exception as e:
        return None, str(e)

def get_column_types(df):
    """Identify numeric and categorical columns"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    datetime_cols = df.select_dtypes(include=['datetime64']).columns.tolist()
    return numeric_cols, categorical_cols, datetime_cols

def detect_outliers(df, column):
    """Detect outliers using IQR method"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[column] < Q1 - 1.5 * IQR) | (df[column] > Q3 + 1.5 * IQR)]
    return len(outliers), outliers

def find_correlations(df, threshold=0.5):
    """Find strong correlations in the dataset"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        return []
    
    corr_matrix = df[numeric_cols].corr()
    strong_corr = []
    
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) >= threshold:
                strong_corr.append({
                    'col1': corr_matrix.columns[i],
                    'col2': corr_matrix.columns[j],
                    'correlation': corr_matrix.iloc[i, j]
                })
    
    return strong_corr

def analyze_trends(df, column):
    """Analyze trends in time series or sequential data"""
    if len(df) < 2:
        return None
    
    x = np.arange(len(df))
    y = df[column].values
    
    # Remove NaN values
    mask = ~np.isnan(y)
    x_clean = x[mask]
    y_clean = y[mask]
    
    if len(x_clean) < 2:
        return None
    
    # Linear regression
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_clean, y_clean)
    
    trend = "increasing" if slope > 0 else "decreasing"
    strength = abs(r_value)
    
    return {
        'trend': trend,
        'slope': slope,
        'r_squared': r_value**2,
        'strength': 'strong' if strength > 0.7 else 'moderate' if strength > 0.4 else 'weak'
    }
plotly_config = {
    "displayModeBar": False,  # Hide the mode bar
    "scrollZoom": True,       # Enable scroll zoom
    # Add other configuration options as needed
}

# Main App
st.markdown("<h1 style='color: white;'>📊 Data Visualization Pro</h1>", unsafe_allow_html=True)
st.markdown("<span style='color: white;'>Transform your data into actionable insights</span>", unsafe_allow_html=True)
# st.markdown("### Transform your data into actionable insights")

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/data-configuration.png", width=80)
    st.title("Navigation")
    
    uploaded_file = st.file_uploader("Upload CSV File", type=['csv'])
    
    if uploaded_file:
        st.success("✅ File uploaded successfully!")
        
        # Download template option
        st.markdown("---")
        st.markdown("### Quick Actions")
        if st.button("🔄 Reset Analysis"):
            st.rerun()

# Main content
if uploaded_file is None:
    # Welcome screen
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="insight-card">
            <h3>📈 Smart Insights</h3>
            <p>Automatically detect trends, patterns, and correlations in your data</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="insight-card">
            <h3>🎨 Custom Viz</h3>
            <p>Create custom visualizations with powerful filtering options</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="insight-card">
            <h3>⚡ Fast & Easy</h3>
            <p>Professional-grade analysis with an intuitive interface</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.info("👆 Upload a CSV file in the sidebar to get started!")

else:
    # Load data
    df, error = load_data(uploaded_file)
    
    if error:
        st.error(f"Error loading file: {error}")
    else:
        # Get column types
        numeric_cols, categorical_cols, datetime_cols = get_column_types(df)
        
        # Create tabs
        tab1, tab2, tab3, tab4 = st.tabs([
            "📋 Overview", 
            "🔍 Auto Insights", 
            "📊 Quick Viz", 
            "🎯 Custom Analysis"
        ])
        
        # TAB 1: Overview
        with tab1:
            st.header("Dataset Overview")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Rows", f"{len(df)}")
            with col2:
                st.metric("Total Columns", len(df.columns))
            with col3:
                st.metric("Numeric Columns", len(numeric_cols))
            with col4:
                st.metric("Categorical Columns", len(categorical_cols))
            
            st.markdown("---")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Data Preview")
                st.dataframe(df.head(10), width='stretch')
            
            with col2:
                st.subheader("Statistical Summary")
                st.dataframe(df.describe(), width='stretch')
            
            st.markdown("---")
            
            # Missing values analysis
            st.markdown('<h3 style="color: white;">Missing Values Analysis</h3>', unsafe_allow_html=True)
            missing_data = df.isnull().sum()
            missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
            
            if len(missing_data) > 0:
                fig = px.bar(
                    x=missing_data.index,
                    y=missing_data.values,
                    labels={'x': 'Column', 'y': 'Missing Values'},
                    title="Missing Values by Column",
                    color=missing_data.values,
                    color_continuous_scale='Reds'
                )
                st.plotly_chart(fig, width='stretch',config=plotly_config)
            else:
                st.success("✨ No missing values detected!")
        
        # TAB 2: Auto Insights
        with tab2:
            st.header("🔍 Automatic Insights & Pattern Detection")
            
            with st.spinner("Analyzing your data..."):
                insights = []
                
                # 1. Correlation Analysis
                if len(numeric_cols) >= 2:
                    st.subheader("🔗 Correlation Analysis")
                    correlations = find_correlations(df, threshold=0.5)
                    
                    if correlations:
                        for corr in correlations[:5]:  # Top 5
                            correlation_strength = "Strong" if abs(corr['correlation']) > 0.7 else "Moderate"
                            direction = "positive" if corr['correlation'] > 0 else "negative"
                            st.markdown(f"""
                            <div class="insight-card">
                                <strong>{correlation_strength} {direction} correlation</strong> ({corr['correlation']:.3f}) 
                                between <strong>{corr['col1']}</strong> and <strong>{corr['col2']}</strong>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    # Correlation heatmap
                    corr_matrix = df[numeric_cols].corr()
                    fig = px.imshow(
                        corr_matrix,
                        text_auto='.2f',
                        aspect='auto',
                        color_continuous_scale='RdBu_r',
                        title="Correlation Heatmap"
                    )
                    st.plotly_chart(fig, width='stretch',config=plotly_config)
                st.markdown("---")
                # 2. Trend Analysis
                if len(numeric_cols) > 0:
                    st.subheader("📈 Trend Analysis")
                    
                    for col in numeric_cols[:3]:  # Analyze top 3 numeric columns
                        trend_info = analyze_trends(df, col)
                        if trend_info and trend_info['r_squared'] > 0.3:
                            st.markdown(f"""
                            <div class="insight-card">
                                <strong>{col}</strong> shows a <strong>{trend_info['strength']} {trend_info['trend']} trend</strong> 
                                (R² = {trend_info['r_squared']:.3f})
                            </div>
                            """, unsafe_allow_html=True)
                
                st.markdown("---")
                
                # 3. Outlier Detection
                if len(numeric_cols) > 0:
                    st.subheader("⚠️ Outlier Detection")
                    
                    outlier_summary = []
                    for col in numeric_cols:
                        n_outliers, _ = detect_outliers(df, col)
                        if n_outliers > 0:
                            outlier_summary.append({
                                'Column': col,
                                'Outliers': n_outliers,
                                'Percentage': f"{(n_outliers/len(df)*100):.1f}%"
                            })
                    
                    if outlier_summary:
                        outlier_df = pd.DataFrame(outlier_summary)
                        st.dataframe(outlier_df, width='stretch')
                        
                        # Visualize outliers for top column
                        top_outlier_col = outlier_df.iloc[0]['Column']
                        fig = px.box(df, y=top_outlier_col, title=f"Box Plot: {top_outlier_col}")
                        st.plotly_chart(fig, width='stretch',config=plotly_config)
                    else:
                        st.success("✨ No significant outliers detected!")
                
                st.markdown("---")
                
                # 4. Distribution Analysis
                if len(numeric_cols) > 0:
                    st.subheader("📊 Distribution Analysis")
                    
                    selected_dist_col = st.selectbox("Select column for distribution analysis", numeric_cols)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        fig = px.histogram(
                            df, 
                            x=selected_dist_col, 
                            marginal="box",
                            title=f"Distribution of {selected_dist_col}"
                        )
                        st.plotly_chart(fig, width='stretch',config=plotly_config)
                    
                    with col2:
                        # Q-Q plot for normality
                        fig = go.Figure()
                        stats_result = stats.probplot(df[selected_dist_col].dropna(), dist="norm")
                        fig.add_trace(go.Scatter(x=stats_result[0][0], y=stats_result[0][1], mode='markers', name='Data'))
                        fig.add_trace(go.Scatter(x=stats_result[0][0], y=stats_result[1][1] + stats_result[1][0]*stats_result[0][0], 
                                                mode='lines', name='Normal', line=dict(color='red')))
                        fig.update_layout(title="Q-Q Plot (Normality Test)", xaxis_title="Theoretical Quantiles", yaxis_title="Sample Quantiles")
                        st.plotly_chart(fig, width='stretch',config=plotly_config)
        
        # TAB 3: Quick Visualizations
        with tab3:
           
                st.subheader("📊 Multiple Metrics View")
                selected_metrics = st.multiselect("Select metrics to compare", numeric_cols, default=numeric_cols[:min(3, len(numeric_cols))])
                
                if len(selected_metrics) > 0:
                    fig = make_subplots(rows=1, cols=len(selected_metrics), subplot_titles=selected_metrics)
                    
                    for idx, metric in enumerate(selected_metrics, 1):
                        fig.add_trace(
                            go.Scatter(y=df[metric], mode='lines', name=metric),
                            row=1, col=idx
                        )
                    
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, width='stretch',config=plotly_config)
        
        # TAB 4: Custom Analysis with Filters
        with tab4:
            st.header("🎯 Custom Analysis with Filters")
            
            st.markdown("### Apply Filters to Your Data")
            
            # Filter section
            filters = {}
            
            # Numeric filters
            if len(numeric_cols) > 0:
                st.subheader("Numeric Filters")
                filter_cols = st.columns(2)
                
                for idx, col in enumerate(numeric_cols):
                    with filter_cols[idx % 2]:
                        apply_filter = st.checkbox(f"Filter {col}")
                        if apply_filter:
                            min_val = float(df[col].min())
                            max_val = float(df[col].max())
                            filter_range = st.slider(
                                f"Range for {col}",
                                min_val, max_val, (min_val, max_val),
                                key=f"num_filter_{col}"
                            )
                            filters[col] = {'type': 'numeric', 'range': filter_range}
            
            # Categorical filters
            if len(categorical_cols) > 0:
                st.markdown("---")
                st.subheader("Categorical Filters")
                filter_cols = st.columns(2)
                
                for idx, col in enumerate(categorical_cols):
                    with filter_cols[idx % 2]:
                        apply_filter = st.checkbox(f"Filter {col}", key=f"cat_check_{col}")
                        if apply_filter:
                            unique_vals = df[col].unique().tolist()
                            selected_vals = st.multiselect(
                                f"Select values for {col}",
                                unique_vals,
                                default=unique_vals,
                                key=f"cat_filter_{col}"
                            )
                            filters[col] = {'type': 'categorical', 'values': selected_vals}
            
            # Apply filters
            filtered_df = df.copy()
            for col, filter_config in filters.items():
                if filter_config['type'] == 'numeric':
                    filtered_df = filtered_df[
                        (filtered_df[col] >= filter_config['range'][0]) &
                        (filtered_df[col] <= filter_config['range'][1])
                    ]
                else:  # categorical
                    filtered_df = filtered_df[filtered_df[col].isin(filter_config['values'])]
            
            st.markdown("---")
            st.subheader("Filtered Data Overview")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Filtered Rows", f"{len(filtered_df):,}", 
                         delta=f"{len(filtered_df) - len(df):,}")
            with col2:
                st.metric("Original Rows", f"{len(df):,}")
            with col3:
                percentage = (len(filtered_df) / len(df) * 100) if len(df) > 0 else 0
                st.metric("Retention %", f"{percentage:.1f}%")
            
            # Visualization of filtered data
            if len(filtered_df) > 0:
                st.dataframe(filtered_df.head(20), width='stretch')
                
                st.markdown("---")
                st.subheader("Visualize Filtered Data")
                
                viz_col1, viz_col2 = st.columns(2)
                with viz_col1:
                    viz_x = st.selectbox("X-axis", filtered_df.columns.tolist(), key="filtered_x")
                    viz_chart = st.selectbox("Chart Type", ["Scatter", "Line", "Bar", "Box"], key="filtered_chart")
                
                with viz_col2:
                    viz_y = st.selectbox("Y-axis", numeric_cols, key="filtered_y")
                    viz_color = st.selectbox("Color by", [None] + categorical_cols, key="filtered_color")
                
                if viz_chart == "Scatter":
                    fig = px.scatter(filtered_df, x=viz_x, y=viz_y, color=viz_color)
                elif viz_chart == "Line":
                    fig = px.line(filtered_df, x=viz_x, y=viz_y, color=viz_color)
                elif viz_chart == "Bar":
                    fig = px.bar(filtered_df, x=viz_x, y=viz_y, color=viz_color)
                else:
                    fig = px.box(filtered_df, x=viz_x, y=viz_y, color=viz_color)
                
                fig.update_layout(height=500)
                st.plotly_chart(fig, width='stretch',config=plotly_config)
                
                # Download filtered data
                csv = filtered_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Filtered Data",
                    data=csv,
                    file_name="filtered_data.csv",
                    mime="text/csv"
                )
            else:
                st.warning("⚠️ No data matches the selected filters")
        
       

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: white; padding: 2rem;'>
    <p>📊 Data Visualization Pro | Built with Streamlit & Plotly</p>
    <p>Made with ❤️ for data enthusiasts</p>
</div>
""", unsafe_allow_html=True)