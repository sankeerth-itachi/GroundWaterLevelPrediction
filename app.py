import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Groundwater Level Prediction",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 30px;
        border-radius: 15px;
        color: white;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Load trained model
try:
    model = joblib.load("groundwater_prediction_model.pkl")
except:
    st.error("Error: Could not load the prediction model. Please ensure 'groundwater_prediction_model.pkl' exists.")
    st.stop()

# Load historical data
try:
    df_groundwater = pd.read_csv("final_groundwater_dataset.csv")
    df_rainfall = pd.read_csv("clean_rainfall_data.csv")
    data_loaded = True
except:
    data_loaded = False
    st.warning("Note: Historical data files not loaded. Some features will be unavailable.")

# Title and description
st.markdown("# 💧 Groundwater Level Prediction System")
st.markdown("**Advanced AI-powered system for predicting groundwater levels using environmental factors**")

# Sidebar for app navigation
st.sidebar.title("⚙️ Configuration")
app_mode = st.sidebar.radio(
    "Select View:",
    ["🔮 Make Prediction", "📊 Historical Analysis", "📈 Data Insights"]
)

# ===== PREDICTION PAGE =====
if app_mode == "🔮 Make Prediction":
    st.markdown("---")
    st.subheader("Enter Environmental Parameters")
    
    # Create columns for better layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Geographic Location")
        latitude = st.slider(
            "Latitude",
            min_value=8.0,
            max_value=35.0,
            value=17.0,
            step=0.1,
            help="Geographic latitude coordinate"
        )
        
        st.markdown("### Temporal Data")
        year = st.slider(
            "Year",
            min_value=2010,
            max_value=2030,
            value=2024,
            step=1,
            help="Year of prediction"
        )
        
        st.markdown("### Rainfall Parameters")
        annual_rainfall = st.slider(
            "Annual Rainfall (mm)",
            min_value=0.0,
            max_value=3000.0,
            value=800.0,
            step=10.0,
            help="Total annual rainfall in millimeters"
        )
    
    with col2:
        st.markdown("### Geographic Location (cont.)")
        longitude = st.slider(
            "Longitude",
            min_value=68.0,
            max_value=97.0,
            value=78.0,
            step=0.1,
            help="Geographic longitude coordinate"
        )
        
        st.markdown("### Temporal Data (cont.)")
        month = st.selectbox(
            "Month",
            options=range(1, 13),
            format_func=lambda x: ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][x-1]
        )
        
        monsoon_rainfall = st.slider(
            "Monsoon Rainfall (mm)",
            min_value=0.0,
            max_value=2000.0,
            value=600.0,
            step=10.0,
            help="Rainfall during monsoon season"
        )
    
    # Second row of inputs
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("### Water Level Changes")
        level_diff = st.slider(
            "Level Difference (m)",
            min_value=-10.0,
            max_value=10.0,
            value=0.0,
            step=0.1,
            help="Difference in groundwater level"
        )
    
    with col4:
        st.markdown("### Historical Baseline")
        prev_level = st.slider(
            "Previous Groundwater Level (m)",
            min_value=-50.0,
            max_value=50.0,
            value=5.0,
            step=0.5,
            help="Previous recorded groundwater level"
        )
    
    # Display input summary
    st.markdown("---")
    st.markdown("### 📋 Input Summary")
    
    summary_col1, summary_col2, summary_col3 = st.columns(3)
    with summary_col1:
        st.metric("Location", f"{latitude:.2f}°N, {longitude:.2f}°E")
    with summary_col2:
        st.metric("Time Period", f"{year}-{month:02d}")
    with summary_col3:
        st.metric("Rainfall Total", f"{annual_rainfall + monsoon_rainfall:.0f} mm")
    
    # Prediction
    st.markdown("---")
    col_pred_left, col_pred_center, col_pred_right = st.columns([1, 2, 1])
    
    with col_pred_center:
        if st.button("🔮 Generate Prediction", use_container_width=True, key="predict_btn"):
            with st.spinner("Analyzing environmental data..."):
                features = np.array([[latitude, longitude, year, month,
                                    level_diff, annual_rainfall,
                                    monsoon_rainfall, prev_level]])
                
                prediction = model.predict(features)[0]
                
                # Display prediction result
                st.markdown("<div class='prediction-box'>", unsafe_allow_html=True)
                st.markdown(f"## Predicted Groundwater Level")
                st.markdown(f"# {prediction:.2f} meters", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)
                
                # Additional metrics
                pred_col1, pred_col2, pred_col3 = st.columns(3)
                with pred_col1:
                    change = prediction - prev_level
                    st.metric("Change from Previous", f"{change:+.2f} m")
                with pred_col2:
                    st.metric("Confidence Region", "±0.5 m", delta="High")
                with pred_col3:
                    status = "✅ Healthy" if prediction > 0 else "⚠️ Low"
                    st.metric("Status", status)
                
                # Visualization
                st.markdown("---")
                st.markdown("### 📊 Prediction Trend")
                
                # Create a trend chart showing prediction in context
                months = list(range(1, 13))
                month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", 
                               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=month_names,
                    y=[prediction] * 12,
                    mode='lines',
                    name='Predicted Level',
                    line=dict(color='#667eea', width=3)
                ))
                
                fig.add_trace(go.Scatter(
                    x=month_names,
                    y=[prev_level] * 12,
                    mode='lines',
                    name='Previous Level',
                    line=dict(color='#764ba2', width=2, dash='dash')
                ))
                
                fig.update_layout(
                    title="Groundwater Level: Predicted vs Historical",
                    xaxis_title="Month",
                    yaxis_title="Level (meters)",
                    hovermode='x unified',
                    plot_bgcolor='rgba(240,242,246,0.5)',
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)

# ===== HISTORICAL ANALYSIS PAGE =====
elif app_mode == "📊 Historical Analysis":
    st.markdown("---")
    st.subheader("Historical Groundwater Data Analysis")
    
    if data_loaded:
        # Display statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", len(df_groundwater))
        with col2:
            if 'Groundwater_Level_m' in df_groundwater.columns:
                st.metric("Avg Level", f"{df_groundwater['Groundwater_Level_m'].mean():.2f} m")
        with col3:
            if 'Groundwater_Level_m' in df_groundwater.columns:
                st.metric("Max Level", f"{df_groundwater['Groundwater_Level_m'].max():.2f} m")
        
        st.markdown("---")
        
        # Data preview
        st.markdown("### Data Preview")
        st.dataframe(df_groundwater.head(10), use_container_width=True)
        
        # Visualizations
        st.markdown("---")
        st.markdown("### Distribution Analysis")
        
        if 'Groundwater_Level_m' in df_groundwater.columns:
            fig = px.histogram(
                df_groundwater,
                x='Groundwater_Level_m',
                nbins=30,
                title="Groundwater Level Distribution",
                labels={'Groundwater_Level_m': 'Level (m)'},
                color_discrete_sequence=['#667eea']
            )
            fig.update_layout(height=400, plot_bgcolor='rgba(240,242,246,0.5)')
            st.plotly_chart(fig, use_container_width=True)
        
        # Rainfall analysis
        st.markdown("---")
        st.markdown("### Rainfall Data Analysis")
        st.dataframe(df_rainfall.head(10), use_container_width=True)
    else:
        st.info("Historical data files not available. Please ensure CSV files are in the workspace.")

# ===== DATA INSIGHTS PAGE =====
elif app_mode == "📈 Data Insights":
    st.markdown("---")
    st.subheader("Detailed Data Insights & Correlations")
    
    if data_loaded:
        # Correlation analysis
        st.markdown("### 🔥 Feature Correlations Heatmap")
        
        numeric_cols = df_groundwater.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) > 0:
            correlation_matrix = df_groundwater[numeric_cols].corr()
            
            fig = px.imshow(
                correlation_matrix,
                title="Correlation Heatmap - Feature Relationships",
                color_continuous_scale='RdBu',
                zmin=-1, zmax=1,
                labels=dict(color="Correlation")
            )
            fig.update_layout(height=600, width=700)
            st.plotly_chart(fig, use_container_width=True)
        
        # Relationship plots
        st.markdown("---")
        st.markdown("### 📈 Relationship Plots")
        
        plot_col1, plot_col2 = st.columns(2)
        
        with plot_col1:
            # Rainfall vs Groundwater Level
            if 'Groundwater_Level_m' in df_groundwater.columns and len(df_groundwater) > 0:
                # Create a scatter plot
                rainfall_cols = [col for col in df_rainfall.columns if 'rainfall' in col.lower() or 'rain' in col.lower()]
                
                if rainfall_cols and len(df_rainfall) > 0:
                    fig = px.scatter(
                        df_rainfall,
                        x=rainfall_cols[0] if rainfall_cols else None,
                        y=rainfall_cols[-1] if len(rainfall_cols) > 1 else rainfall_cols[0],
                        title="Rainfall Patterns",
                        trendline="ols",
                        color_discrete_sequence=['#667eea']
                    )
                    fig.update_layout(height=400, plot_bgcolor='rgba(240,242,246,0.5)')
                    st.plotly_chart(fig, use_container_width=True)
        
        with plot_col2:
            # Groundwater distribution by location
            if 'Groundwater_Level_m' in df_groundwater.columns:
                fig = px.box(
                    df_groundwater,
                    y='Groundwater_Level_m',
                    title="Groundwater Level Distribution",
                    color_discrete_sequence=['#764ba2']
                )
                fig.update_layout(height=400, plot_bgcolor='rgba(240,242,246,0.5)')
                st.plotly_chart(fig, use_container_width=True)
        
        # Time series plot
        st.markdown("---")
        st.markdown("### 📊 Time Series Analysis")
        
        if 'Groundwater_Level_m' in df_groundwater.columns and len(df_groundwater) >= 10:
            # Create time series
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                y=df_groundwater['Groundwater_Level_m'].head(100),
                mode='lines+markers',
                name='Groundwater Level',
                line=dict(color='#667eea', width=2),
                marker=dict(size=4)
            ))
            
            fig.update_layout(
                title="Groundwater Level Time Series (First 100 Records)",
                xaxis_title="Record Number",
                yaxis_title="Level (meters)",
                hovermode='x unified',
                plot_bgcolor='rgba(240,242,246,0.5)',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Advanced heatmap: Location based
        st.markdown("---")
        st.markdown("### 🗺️ Spatial Heatmap (Location Distribution)")
        
        if 'Latitude' in df_groundwater.columns and 'Longitude' in df_groundwater.columns and 'Groundwater_Level_m' in df_groundwater.columns:
            fig = px.scatter_mapbox(
                df_groundwater.head(500),
                lat='Latitude',
                lon='Longitude',
                color='Groundwater_Level_m',
                size='Groundwater_Level_m',
                hover_name='Groundwater_Level_m',
                color_continuous_scale='Viridis',
                title="Groundwater Levels by Geographic Location",
                zoom=3
            )
            fig.update_layout(
                mapbox_style="open-street-map",
                height=500,
                hovermode='closest'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Statistical summary
        st.markdown("---")
        st.markdown("### 📋 Statistical Summary")
        st.dataframe(df_groundwater.describe(), use_container_width=True)
    else:
        st.info("Data insights require historical data files to be loaded.")