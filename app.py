import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os

st.set_page_config(page_title="Real Estate Investment Analyzer", page_icon="🏢", layout="wide")

@st.cache_data
def load_data():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, 'global_properties.csv')
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    return None

@st.cache_resource
def load_model():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, 'model.pkl')
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

df = load_data()
model = load_model()

st.title("🏢 Real Estate Investment Analyzer & Price Predictor")
st.markdown("A data-driven platform to estimate property prices and analyze investment opportunities.")

if df is None:
    st.error("Data not found. Please run data_generator.py first.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Market Overview 📊", "Price Predictor 🤖", "Data Explorer 📁"])

with tab1:
    st.header("Market Overview")

    col1, col2, col3, col4 = st.columns(4)
    avg_price = df['Price'].mean()
    avg_roi = df['ROI_Percent'].mean()
    avg_rent = df['Annual_Rent'].mean()
    total_props = len(df)

    col1.metric("Average Property Price", f"${avg_price:,.0f}")
    col2.metric("Average Annual Rent", f"${avg_rent:,.0f}")
    col3.metric("Average ROI", f"{avg_roi:.2f}%")
    col4.metric("Total Listings Analyzed", f"{total_props:,}")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        roi_by_type = df.groupby('Property_Type')['ROI_Percent'].mean().reset_index().sort_values('ROI_Percent', ascending=False)
        fig_roi = px.bar(roi_by_type, x='Property_Type', y='ROI_Percent', title="Average Expected ROI by Property Type", color='ROI_Percent', color_continuous_scale='Viridis')
        fig_roi.update_layout(xaxis_title="", yaxis_title="ROI (%)", xaxis_tickangle=-45)
        st.plotly_chart(fig_roi, use_container_width=True)

    with col2:
        fig_price = px.box(df, x='Property_Type', y='Price', title="Property Prices by Type")
        fig_price.update_layout(xaxis_title="", yaxis_title="Price (USD)", xaxis_tickangle=-45)
        st.plotly_chart(fig_price, use_container_width=True)

    st.markdown("---")
    st.subheader("ROI Distribution by Property Type")
    fig_violin = px.violin(df, x='Property_Type', y='ROI_Percent', box=True, color='Property_Type', title="ROI Distribution by Property Type")
    st.plotly_chart(fig_violin, use_container_width=True)

    st.subheader("Price vs ROI Scatter")
    fig_scatter = px.scatter(df, x='Price', y='ROI_Percent', color='Property_Type', hover_data=['Bedrooms', 'Area_SqFt'], title="Price vs ROI by Property Type", log_x=True)
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    st.header("Property Price Predictor")
    st.markdown("Use our machine learning model to estimate the market price for a potential property.")

    if model is None:
        st.warning("Model not found. Please run train_model.py first.")
    else:
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)

            with col1:
                type_input = st.selectbox("Property Type", sorted(df['Property_Type'].unique()))
                beds_input = st.number_input("Bedrooms", min_value=1, max_value=7, value=2)

            with col2:
                area_input = st.number_input("Area (SqFt)", min_value=300, max_value=10000, value=1200)

            submit_button = st.form_submit_button("Predict Property Price")

        if submit_button:
            try:
                input_data = pd.DataFrame({
                    'Property_Type': [type_input],
                    'Bedrooms': [beds_input],
                    'Area_SqFt': [area_input]
                })

                pred_price = model.predict(input_data)[0]
                est_annual_rent = pred_price * (df['ROI_Percent'].mean() / 100)

                st.success("Prediction Generated Successfully!")

                res_col1, res_col2, res_col3 = st.columns(3)
                res_col1.metric("Predicted Property Price", f"${pred_price:,.0f}")
                res_col2.metric("Estimated Annual Rent", f"${est_annual_rent:,.0f}")
                res_col3.metric("Monthly Rent Estimate", f"${est_annual_rent/12:,.0f}")

                type_avg_price = df[df['Property_Type'] == type_input]['Price'].mean()
                delta = pred_price - type_avg_price
                st.info(f"📊 **Market Context:** {type_input} average price is ${type_avg_price:,.0f}. Your prediction is {'above' if delta > 0 else 'below'} average by ${abs(delta):,.0f}.")

            except Exception as e:
                st.error(f"Prediction failed: {str(e)}")

with tab3:
    st.header("Raw Dataset")
    st.markdown("Explore the dataset used to power this analyzer.")
    st.dataframe(df, use_container_width=True)

    st.markdown("---")
    st.subheader("Dataset Summary")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Property Types:**", df['Property_Type'].nunique())
        st.write("**Total Listings:**", f"{len(df):,}")
    with col2:
        st.write("**Price Range:**", f"${df['Price'].min():,.0f} - ${df['Price'].max():,.0f}")
        st.write("**ROI Range:**", f"{df['ROI_Percent'].min():.2f}% - {df['ROI_Percent'].max():.2f}%")
        st.write("**Avg ROI:**", f"{df['ROI_Percent'].mean():.2f}%")