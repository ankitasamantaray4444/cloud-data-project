"""Optional dashboard:  pip install streamlit plotly  ->  streamlit run app_dashboard.py  (run run_pipeline.py first)"""
import pandas as pd, streamlit as st
A = "data/analytics/"
st.set_page_config(page_title="Cloud FinOps & SRE", layout="wide")
st.title("Cloud Service Provider - FinOps & SRE dashboard")
cube = pd.read_csv(A + "T01_cost_cube_daily.csv")
c1, c2, c3 = st.columns(3)
k = pd.read_csv(A + "T12_finops_kpis.csv").set_index("KPI")["Value"]
c1.metric("Total cost (INR)", f"{k['Total billed cost (INR)']:,.0f}"); c2.metric("Blended rate (INR/h)", k["Blended rate (INR/hour)"]); c3.metric("Anomaly days", int(pd.read_csv(A + "T07_anomaly_features.csv")["flag"].sum()))
svc = st.multiselect("Service", cube["Service"].unique(), default=list(cube["Service"].unique()))
st.line_chart(cube[cube["Service"].isin(svc)].groupby(["Date", "Service"])["total_cost"].sum().unstack())
st.subheader("Chargeback"); st.bar_chart(pd.read_csv(A + "T02_chargeback.csv").groupby("Dept")["Cost_INR"].sum())
st.subheader("Forecast"); f = pd.read_csv(A + "T10_forecast.csv"); st.line_chart(f.pivot_table(index="Date", columns="Type", values="Cost_INR"))
st.subheader("SRE KPIs"); st.dataframe(pd.read_csv(A + "T05_sre_kpis.csv"))
st.subheader("Top optimization opportunities"); st.dataframe(pd.read_csv(A + "T13_optimization_backlog.csv").head(20))
